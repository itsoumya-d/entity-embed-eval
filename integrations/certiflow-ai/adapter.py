"""Adapter calling certiflow-ai's public verify API to govern entity-embed-eval batches."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Dict, List, Optional
import urllib.error
import urllib.request

from entity_embed_eval.core import Entity, RepresentationEngine, cosine_similarity

DEFAULT_VERIFY_URL = "http://127.0.0.1:3000/api/verify/compliance"
_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{6,}|(?:api_key|token|secret)=[^\s,;]+)", re.IGNORECASE)


class GovernanceBridgeError(Exception):
    """Raised when input validation or the certiflow-ai verify interface fails."""


def _redact(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


def _post_json(url: str, payload: Dict[str, Any], timeout_s: float = 5.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if url.startswith(("http://127.0.0.1", "http://localhost"))
        else urllib.request.build_opener()
    )
    with opener.open(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def run_certiflow_verify(
    payload: Dict[str, Any],
    verify_url: Optional[str] = None,
    transport: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Send a structured compliance payload to certiflow-ai's public verify API."""
    target_url = verify_url or DEFAULT_VERIFY_URL
    try:
        res = transport(payload) if transport is not None else _post_json(target_url, payload)
    except Exception as exc:
        raise GovernanceBridgeError(_redact(f"certiflow-ai verify failed: {exc}")) from exc
    if not isinstance(res, dict) or "compliant" not in res:
        raise GovernanceBridgeError("Malformed response from certiflow-ai verify interface")
    return {
        "compliant": bool(res["compliant"]),
        "reasons": [_redact(str(r)) for r in (res.get("reasons") or [])],
    }


def _validate_threshold(threshold: float) -> float:
    if not isinstance(threshold, (int, float)) or math.isnan(threshold) or math.isinf(threshold):
        raise GovernanceBridgeError("threshold must be a finite number")
    val = float(threshold)
    if val < 0.0 or val > 1.0:
        raise GovernanceBridgeError("threshold must be within [0.0, 1.0]")
    return val


def _validate_case(row: Dict[str, Any]) -> None:
    if not isinstance(row, dict):
        raise GovernanceBridgeError("Each case must be a JSON object")
    for key in ("case_id", "source_text", "target_text"):
        val = row.get(key)
        if not isinstance(val, str) or not val.strip():
            raise GovernanceBridgeError(f"Missing or empty '{key}' in case")


def evaluate_governed_batch(
    cases: List[Dict[str, Any]],
    threshold: float = 0.55,
    calibrated: bool = True,
    enforce_governance: bool = True,
    verify_url: Optional[str] = None,
    transport: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Score entity pairs with RepresentationEngine and apply certiflow-ai governance checks."""
    if not isinstance(cases, list) or len(cases) == 0:
        raise GovernanceBridgeError("cases list must be non-empty")
    min_sim = _validate_threshold(threshold)
    engine = RepresentationEngine(dim=64, calibrated=calibrated)

    results: List[Dict[str, Any]] = []
    approved = 0
    rejected = 0
    matched_expected = 0

    for row in cases:
        _validate_case(row)
        cid = row["case_id"].strip()
        domain = str(row.get("domain") or "general")
        src = Entity(id=f"{cid}:src", text=row["source_text"], entity_type="post", tags=[])
        tgt = Entity(id=f"{cid}:tgt", text=row["target_text"], entity_type="ad", tags=[domain])
        similarity = round(cosine_similarity(engine.embed(src), engine.embed(tgt)), 6)

        reasons: List[str] = []
        if similarity < min_sim:
            reasons.append("LOW_CALIBRATED_SIMILARITY")

        if enforce_governance:
            gov = run_certiflow_verify(
                {
                    "case_id": cid,
                    "domain": domain,
                    "jurisdiction": row.get("jurisdiction", "SG"),
                    "controls": row.get("controls", []),
                    "contains_pii": bool(row.get("contains_pii", False)),
                    "similarity": similarity,
                },
                verify_url=verify_url,
                transport=transport,
            )
            if not gov["compliant"]:
                reasons.extend(gov["reasons"] or ["GOVERNANCE_BLOCKED"])

        decision = "approved" if len(reasons) == 0 else "rejected"
        if decision == "approved":
            approved += 1
        else:
            rejected += 1
        if row.get("expected_decision") == decision:
            matched_expected += 1

        results.append(
            {
                "case_id": cid,
                "similarity": similarity,
                "decision": decision,
                "reasons": reasons,
            }
        )

    return {
        "total": len(cases),
        "approved": approved,
        "rejected": rejected,
        "matched_expected": matched_expected,
        "results": results,
    }
