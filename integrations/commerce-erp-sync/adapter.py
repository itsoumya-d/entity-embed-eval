"""Adapter combining entity-embed-eval semantic scoring with commerce-erp-sync REST APIs."""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from entity_embed_eval.core import Entity, RepresentationEngine, cosine_similarity

ALLOWED_PLATFORMS = frozenset(
    {"tiktok_shop", "instagram", "youtube_shopping", "amazon", "shopify"}
)
ALLOWED_STATUSES = frozenset({"pending", "completed", "refunded", "cancelled"})


class CommerceErpSyncError(RuntimeError):
    """Raised when attribution rows are malformed or commerce-erp-sync HTTP calls fail."""


@dataclass(frozen=True)
class AttributionSyncReport:
    """Accounting and qualification metrics for an attribution + ERP sync run."""

    rows_in: int
    rows_qualified: int
    rows_rejected: int
    matched_expected: int
    settled_minor_total: int
    accepted_ids: Tuple[str, ...]
    rejected_ids: Tuple[str, ...]
    creator_summaries: Dict[str, Dict[str, Any]]
    elapsed_ms: float


HttpRequester = Callable[[str, str, Optional[Dict[str, Any]], float], Dict[str, Any]]


def _default_http_requester(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]],
    timeout_sec: float,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise CommerceErpSyncError(f"Expected JSON object from {url}")
            return parsed
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise CommerceErpSyncError(
            f"HTTP {exc.code} from {url}: {detail or exc.reason}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        raise CommerceErpSyncError(f"Transport failure calling {url}: {exc}") from exc


class CommerceErpHttpClient:
    """Minimal REST client targeting commerce-erp-sync public HTTP routes."""

    def __init__(
        self,
        base_url: str,
        timeout_sec: float = 10.0,
        requester: Optional[HttpRequester] = None,
    ) -> None:
        cleaned = (base_url or "").strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise CommerceErpSyncError(f"Invalid base_url: {base_url!r}")
        self.base_url = cleaned
        self.timeout_sec = timeout_sec
        self._request = requester or _default_http_requester

    def health(self) -> Dict[str, Any]:
        return self._request("GET", f"{self.base_url}/health", None, self.timeout_sec)

    def ingest_creator_sale(self, sale_payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"{self.base_url}/api/v1/affiliate/sales",
            sale_payload,
            self.timeout_sec,
        )

    def get_creator_summary(self, creator_id: str) -> Dict[str, Any]:
        encoded = urllib.parse.quote(creator_id.strip(), safe="")
        return self._request(
            "GET",
            f"{self.base_url}/api/v1/affiliate/creators/{encoded}/summary",
            None,
            self.timeout_sec,
        )


def validate_attribution_row(raw: Any) -> Tuple[bool, str]:
    """Validate an attribution + settlement input row before scoring."""
    if not isinstance(raw, Mapping):
        return False, "row must be a mapping"

    for key in ("event_id", "order_id", "creator_id", "text"):
        val = raw.get(key)
        if not isinstance(val, str) or not val.strip():
            return False, f"missing or empty {key}"

    platform = raw.get("platform")
    if platform not in ALLOWED_PLATFORMS:
        return False, f"unsupported platform: {platform!r}"

    status = raw.get("status", "completed")
    if status not in ALLOWED_STATUSES:
        return False, f"unsupported status: {status!r}"

    amt = raw.get("amount_minor")
    if isinstance(amt, bool) or not isinstance(amt, int) or amt < 0:
        return False, "amount_minor must be a non-negative integer"

    rate = raw.get("base_commission_rate", 0.10)
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not math.isfinite(rate)
        or rate < 0.0
        or rate > 1.0
    ):
        return False, "base_commission_rate must be a finite float in [0.0, 1.0]"

    currency = raw.get("currency", "USD")
    if not isinstance(currency, str) or len(currency.strip()) != 3:
        return False, "currency must be a 3-letter ISO code"

    tags = raw.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        return False, "tags must be a list of strings"

    return True, ""


def sync_qualified_creator_sales(
    rows: Sequence[Mapping[str, Any]],
    *,
    base_url: str = "http://127.0.0.1:8000",
    anchor_text: str = "live tour music festival promoter campaign booking merchandise vinyl",
    min_similarity: float = 0.50,
    calibrated: bool = True,
    timeout_sec: float = 10.0,
    requester: Optional[HttpRequester] = None,
) -> AttributionSyncReport:
    """Score creator pitches via RepresentationEngine and settle qualified sales in commerce-erp-sync."""
    t0 = time.perf_counter()
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise CommerceErpSyncError("rows must be a sequence of mappings")

    if len(rows) == 0:
        return AttributionSyncReport(0, 0, 0, 0, 0, (), (), {}, 0.0)

    if (
        isinstance(min_similarity, bool)
        or not isinstance(min_similarity, (int, float))
        or not math.isfinite(min_similarity)
    ):
        raise CommerceErpSyncError("min_similarity must be a finite number")

    client = CommerceErpHttpClient(
        base_url=base_url, timeout_sec=timeout_sec, requester=requester
    )
    health_res = client.health()
    if health_res.get("status") != "ok":
        raise CommerceErpSyncError(f"Unhealthy commerce-erp-sync service: {health_res!r}")

    engine = RepresentationEngine(dim=64, calibrated=calibrated)
    anchor_vec = engine.embed(
        Entity("anchor-campaign", anchor_text, "topic", ["music", "booking", "commerce"])
    )

    accepted_ids: List[str] = []
    rejected_ids: List[str] = []
    creator_ids: set[str] = set()
    matched_expected = 0
    settled_minor_total = 0

    for row in rows:
        ok, err = validate_attribution_row(row)
        if not ok:
            raise CommerceErpSyncError(f"Malformed attribution row: {err}")

        eid = row["event_id"].strip()
        entity = Entity(eid, row["text"], "post", list(row.get("tags", [])))
        sim = cosine_similarity(anchor_vec, engine.embed(entity))
        qualified = sim >= float(min_similarity) and row.get("status", "completed") == "completed"

        expected = row.get("expected_qualified")
        if isinstance(expected, bool) and qualified == expected:
            matched_expected += 1

        if not qualified:
            rejected_ids.append(eid)
            continue

        sale_payload = {
            "event_id": eid,
            "order_id": row["order_id"].strip(),
            "creator_id": row["creator_id"].strip(),
            "platform": row["platform"],
            "gross_merchandise_value": round(row["amount_minor"] / 100.0, 2),
            "currency": row.get("currency", "USD").strip().upper(),
            "base_commission_rate": float(row.get("base_commission_rate", 0.10)),
            "status": row.get("status", "completed"),
        }
        client.ingest_creator_sale(sale_payload)
        accepted_ids.append(eid)
        creator_ids.add(row["creator_id"].strip())
        settled_minor_total += row["amount_minor"]

    summaries = {cid: client.get_creator_summary(cid) for cid in sorted(creator_ids)}
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return AttributionSyncReport(
        rows_in=len(rows),
        rows_qualified=len(accepted_ids),
        rows_rejected=len(rejected_ids),
        matched_expected=matched_expected,
        settled_minor_total=settled_minor_total,
        accepted_ids=tuple(accepted_ids),
        rejected_ids=tuple(rejected_ids),
        creator_summaries=summaries,
        elapsed_ms=elapsed_ms,
    )
