"""Adapter integrating entity-embed-eval embeddings with pulsenet public schemas and HTTP endpoints."""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from entity_embed_eval.core import Entity, RepresentationEngine, cosine_similarity


class PulseNetClientError(RuntimeError):
    """Raised when reading from or writing to the pulsenet HTTP interface fails."""


@dataclass(frozen=True)
class PipelineRunReport:
    """Deterministic row-accounting and drift summary for a pulsenet batch."""

    rows_in: int
    rows_out: int
    rows_rejected: int
    duplicate_skipped: int
    elapsed_ms: float
    records: List[Dict[str, Any]]
    rejected: List[Dict[str, Any]]
    drift: Dict[str, float]


def _is_valid_non_negative_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value >= 0


def _validate_count_map(mapping: Any, field_name: str) -> str:
    if not isinstance(mapping, dict):
        return f"{field_name} must be a dict"
    for key, val in mapping.items():
        if not isinstance(key, str) or not key:
            return f"{field_name} keys must be non-empty strings"
        if not _is_valid_non_negative_number(val):
            return f"{field_name}[{key}] must be a non-negative finite number"
    return ""


def validate_pulsenet_payload(raw: Any) -> Tuple[bool, str]:
    """Validate a raw record against pulsenet's public PulseNetPayload JSON schema."""
    if not isinstance(raw, dict):
        return False, "payload must be a JSON object"
    app_id = raw.get("appId")
    if not isinstance(app_id, str) or not app_id.strip():
        return False, "missing or empty appId"

    period = raw.get("period")
    if not isinstance(period, dict):
        return False, "missing period object"
    start, end = period.get("start"), period.get("end")
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
        return False, "period.start and period.end must be integers"
    if start < 0 or end < start:
        return False, "period.end must be >= period.start >= 0"

    for field_name in ("pageViews", "events"):
        err = _validate_count_map(raw.get(field_name), field_name)
        if err:
            return False, err

    sessions = raw.get("sessions")
    if not isinstance(sessions, dict):
        return False, "missing sessions object"
    if not _is_valid_non_negative_number(sessions.get("count")):
        return False, "sessions.count must be a non-negative finite number"

    return True, ""


def _record_key(payload: Dict[str, Any]) -> str:
    period = payload["period"]
    return f"{payload['appId'].strip()}:{period['start']}:{period['end']}"


def payload_to_entity(payload: Dict[str, Any]) -> Entity:
    """Convert a validated pulsenet payload into a deterministic Entity."""
    ok, reason = validate_pulsenet_payload(payload)
    if not ok:
        raise ValueError(f"Invalid pulsenet payload: {reason}")

    app_id = payload["appId"].strip()
    pages = sorted((k, float(v)) for k, v in payload["pageViews"].items())
    events = sorted((k, float(v)) for k, v in payload["events"].items())
    sess_count = float(payload["sessions"]["count"])

    tokens = [f"app {app_id}"]
    tokens.extend(f"page {k.strip('/')} {int(v)}" for k, v in pages)
    tokens.extend(f"event {k} {int(v)}" for k, v in events)
    tokens.append(f"sessions {int(sess_count)}")
    tags = [app_id] + [k for k, _ in events[:6]]

    return Entity(
        id=_record_key(payload),
        text=" ".join(tokens),
        entity_type="post",
        tags=tags,
        metadata={
            "appId": app_id,
            "start": str(payload["period"]["start"]),
            "end": str(payload["period"]["end"]),
        },
    )


def load_fixture_payloads(path: str | Path) -> List[Any]:
    """Load a JSON list of pulsenet payloads from disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Fixture file not found: {path}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Fixture payload file must contain a JSON array")
    return data


def run_pulsenet_pipeline(
    payloads: Sequence[Any],
    engine: Optional[RepresentationEngine] = None,
    seen_keys: Optional[Set[str]] = None,
) -> PipelineRunReport:
    """Validate, deduplicate, embed, and score period-to-period drift for pulsenet rows."""
    t0 = time.perf_counter()
    embedder = engine or RepresentationEngine(dim=64, calibrated=True)
    dedup = seen_keys if seen_keys is not None else set()

    valid_pairs: List[Tuple[Dict[str, Any], Entity, List[float]]] = []
    rejected: List[Dict[str, Any]] = []
    duplicate_skipped = 0

    for idx, raw in enumerate(payloads):
        ok, reason = validate_pulsenet_payload(raw)
        if not ok:
            rejected.append({"index": idx, "reason": reason})
            continue
        key = _record_key(raw)
        if key in dedup:
            duplicate_skipped += 1
            rejected.append({"index": idx, "reason": f"duplicate period key: {key}"})
            continue
        dedup.add(key)
        ent = payload_to_entity(raw)
        vec = embedder.embed(ent)
        valid_pairs.append((raw, ent, vec))

    # Deterministic ordering by (appId, start, end) so drift compares consecutive periods
    valid_pairs.sort(key=lambda item: (item[0]["appId"], item[0]["period"]["start"], item[0]["period"]["end"]))
    by_app: Dict[str, List[List[float]]] = {}
    records: List[Dict[str, Any]] = []
    for raw, ent, vec in valid_pairs:
        by_app.setdefault(raw["appId"], []).append(vec)
        records.append({
            "id": ent.id,
            "appId": raw["appId"],
            "period": dict(raw["period"]),
            "vector": [round(x, 6) for x in vec],
        })

    drift: Dict[str, float] = {}
    for app_id, vecs in sorted(by_app.items()):
        if len(vecs) >= 2:
            sims = [cosine_similarity(vecs[i - 1], vecs[i]) for i in range(1, len(vecs))]
            mean_sim = sum(sims) / len(sims)
            drift[app_id] = round(max(0.0, 1.0 - mean_sim), 6)
        else:
            drift[app_id] = 0.0

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return PipelineRunReport(
        rows_in=len(payloads),
        rows_out=len(records),
        rows_rejected=len(rejected),
        duplicate_skipped=duplicate_skipped,
        elapsed_ms=elapsed_ms,
        records=records,
        rejected=rejected,
        drift=drift,
    )


def _open_url(req: urllib.request.Request, timeout: float):
    host = urllib.parse.urlparse(req.full_url).hostname or ""
    if host in ("127.0.0.1", "localhost", "::1"):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_pulsenet_stats(base_url: str, app_id: str, timeout: float = 5.0) -> Dict[str, Any]:
    """Query pulsenet's public GET /api/stats?appId=... endpoint."""
    if not base_url.strip() or not app_id.strip():
        raise PulseNetClientError("base_url and app_id must be non-empty")
    url = f"{base_url.rstrip('/')}/api/stats?appId={urllib.parse.quote(app_id.strip())}"
    req = urllib.request.Request(url, method="GET")
    try:
        with _open_url(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise PulseNetClientError(f"Unexpected status {resp.status} from {url}")
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        raise PulseNetClientError(f"Failed to fetch stats from {url}: {exc}") from exc
    if not isinstance(data, dict) or "appId" not in data:
        raise PulseNetClientError("Malformed JSON response from /api/stats")
    return data


def build_eval_telemetry(
    app_id: str,
    report: PipelineRunReport,
    period_start: int,
    period_end: int,
) -> Dict[str, Any]:
    """Build a PulseNetPayload summary reporting embedding drift and row counts."""
    if not app_id.strip():
        raise ValueError("app_id must be non-empty")
    if period_end < period_start:
        raise ValueError("period_end must be >= period_start")
    drift_pct = round(report.drift.get(app_id, 0.0) * 100.0, 4)
    return {
        "appId": app_id.strip(),
        "period": {"start": int(period_start), "end": int(period_end)},
        "pageViews": {"/embed-eval/batch": float(report.rows_out)},
        "events": {
            "embed_rows_in": float(report.rows_in),
            "embed_rows_out": float(report.rows_out),
            "embed_rows_rejected": float(report.rows_rejected),
            "semantic_drift_pct": drift_pct,
        },
        "sessions": {
            "count": float(report.rows_out),
            "avgDurationSec": round(report.elapsed_ms / 1000.0, 6),
            "bounceRate": round(report.rows_rejected / report.rows_in, 4) if report.rows_in else 0.0,
        },
        "noiseLevel": 0.0,
    }


def push_eval_payload(base_url: str, payload: Dict[str, Any], timeout: float = 5.0) -> int:
    """POST an evaluation summary payload to pulsenet's public POST /api/collect endpoint."""
    ok, reason = validate_pulsenet_payload(payload)
    if not ok:
        raise PulseNetClientError(f"Invalid payload: {reason}")
    url = f"{base_url.rstrip('/')}/api/collect"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _open_url(req, timeout=timeout) as resp:
            if resp.status not in (200, 202):
                raise PulseNetClientError(f"Unexpected status {resp.status} from {url}")
            return int(resp.status)
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise PulseNetClientError(f"Failed to push payload to {url}: {exc}") from exc
