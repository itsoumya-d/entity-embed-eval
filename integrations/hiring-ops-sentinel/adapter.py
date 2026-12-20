"""Adapter invoking hiring-ops-sentinel's public CLI over entity-embed-eval scored readings."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from entity_embed_eval.core import Entity, RepresentationEngine, cosine_similarity

DEFAULT_SENTINEL_DIR = os.environ.get("HIRING_OPS_SENTINEL_DIR", "")
RunnerFn = Callable[[str, List[Dict[str, Any]]], Dict[str, Any]]
_VALID_KINDS = {"fresh", "silent", "late", "garbage"}


class SentinelBridgeError(Exception):
    """Raised on invalid batch input or hiring-ops-sentinel CLI failures."""


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise SentinelBridgeError("threshold must be a finite number in [0.0, 1.0]")
    val = float(threshold)
    if math.isnan(val) or math.isinf(val) or val < 0.0 or val > 1.0:
        raise SentinelBridgeError("threshold must be a finite number in [0.0, 1.0]")
    return val


def _validate_case(row: Dict[str, Any]) -> None:
    if not isinstance(row, dict):
        raise SentinelBridgeError("each case must be a JSON object")
    for key in ("id", "candidate_id", "source_text", "target_text"):
        val = row.get(key)
        if not isinstance(val, str) or not val.strip():
            raise SentinelBridgeError(f"missing or empty '{key}' in case")
    if "received_at_ms" not in row:
        raise SentinelBridgeError("missing 'received_at_ms' in case")


def _resolve_cli_path(sentinel_dir: Optional[str] = None) -> Path:
    raw = (sentinel_dir if sentinel_dir is not None else DEFAULT_SENTINEL_DIR).strip()
    if raw:
        candidate = Path(raw) / "src" / "cli.ts"
        if candidate.is_file():
            return candidate
        raise SentinelBridgeError(f"hiring-ops-sentinel CLI not found at {candidate}")
    sibling = Path(__file__).resolve().parents[3] / "hiring-ops-sentinel" / "src" / "cli.ts"
    if sibling.is_file():
        return sibling
    raise SentinelBridgeError(
        "hiring-ops-sentinel CLI not found; pass sentinel_dir or set HIRING_OPS_SENTINEL_DIR"
    )


def run_sentinel_cli(
    country: str,
    readings: List[Dict[str, Any]],
    sentinel_dir: Optional[str] = None,
    timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Invoke `node src/cli.ts <country> <readings.json>` and return parsed JSON."""
    if not isinstance(country, str) or not country.strip():
        raise SentinelBridgeError("country code must be a non-empty string")
    if not isinstance(readings, list) or len(readings) == 0:
        raise SentinelBridgeError("readings must be a non-empty list")

    cli_path = _resolve_cli_path(sentinel_dir)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", encoding="utf-8", delete=False
        ) as handle:
            json.dump(readings, handle)
            tmp_path = Path(handle.name)
        proc = subprocess.run(
            ["node", str(cli_path), country.strip().lower(), str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SentinelBridgeError(f"node runtime unavailable: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise SentinelBridgeError(f"hiring-ops-sentinel CLI timed out after {timeout_s}s") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:240]
        raise SentinelBridgeError(
            f"hiring-ops-sentinel CLI exited {proc.returncode}: {detail}"
        )
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise SentinelBridgeError(f"invalid JSON from hiring-ops-sentinel CLI: {exc}") from exc
    return _validate_cli_output(parsed, len(readings))


def _validate_cli_output(parsed: Any, expected_count: int) -> Dict[str, Any]:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("classifications"), list):
        raise SentinelBridgeError("malformed output from hiring-ops-sentinel CLI")
    items = parsed["classifications"]
    if len(items) != expected_count:
        raise SentinelBridgeError(
            f"classification count mismatch: got {len(items)}, expected {expected_count}"
        )
    for item in items:
        if not isinstance(item, dict) or item.get("kind") not in _VALID_KINDS:
            raise SentinelBridgeError(f"invalid classification entry: {item!r}")
    return parsed


def _build_reading(row: Dict[str, Any], similarity: float) -> Dict[str, Any]:
    """Build a hiring-ops-sentinel reading while honoring explicit fault injections."""
    if "score_override" in row:
        score: Any = row["score_override"]
    else:
        score = round(max(0.0, min(1.0, similarity)) * 100.0, 2)
    return {
        "id": row["id"].strip(),
        "candidateId": row["candidate_id"].strip(),
        "receivedAtMs": row["received_at_ms"],
        "respondedAtMs": row.get("responded_at_ms"),
        "score": score,
    }


def evaluate_pipeline_batch(
    cases: List[Dict[str, Any]],
    country: str = "sg",
    similarity_threshold: float = 0.40,
    calibrated: bool = True,
    sentinel_dir: Optional[str] = None,
    runner: Optional[RunnerFn] = None,
) -> Dict[str, Any]:
    """Embed entity pairs, validate readings via hiring-ops-sentinel CLI, and decide."""
    if not isinstance(cases, list) or len(cases) == 0:
        raise SentinelBridgeError("cases must be a non-empty list")
    min_sim = _validate_threshold(similarity_threshold)
    engine = RepresentationEngine(dim=64, calibrated=calibrated)

    scored: List[Dict[str, Any]] = []
    readings: List[Dict[str, Any]] = []
    for row in cases:
        _validate_case(row)
        cid = row["id"].strip()
        src = Entity(id=f"{cid}:src", text=row["source_text"], entity_type="post")
        tgt = Entity(id=f"{cid}:tgt", text=row["target_text"], entity_type="topic")
        similarity = round(cosine_similarity(engine.embed(src), engine.embed(tgt)), 6)
        reading = _build_reading(row, similarity)
        scored.append({"row": row, "similarity": similarity, "reading": reading})
        readings.append(reading)

    if runner is not None:
        raw = runner(country.strip().lower(), readings)
        sentinel_out = _validate_cli_output(raw, len(readings))
    else:
        sentinel_out = run_sentinel_cli(country, readings, sentinel_dir=sentinel_dir)

    by_id = {c["id"]: c for c in sentinel_out["classifications"]}
    results: List[Dict[str, Any]] = []
    accepted = 0
    quarantined = 0
    matched_expected = 0
    naive_matched = 0

    for entry in scored:
        row = entry["row"]
        cid = row["id"].strip()
        sim = entry["similarity"]
        score = entry["reading"]["score"]
        verdict = by_id[cid]
        kind = verdict["kind"]

        reasons: List[str] = []
        if kind != "fresh":
            reasons.append(f"SENTINEL_{kind.upper()}")
        if sim < min_sim:
            reasons.append("LOW_CALIBRATED_SIMILARITY")

        decision = "accepted" if not reasons else "quarantined"
        if decision == "accepted":
            accepted += 1
        else:
            quarantined += 1

        naive_numeric = isinstance(score, (int, float)) and not isinstance(score, bool)
        naive_decision = "accepted" if naive_numeric and score >= (min_sim * 100.0) else "quarantined"
        expected = row.get("expected_decision")
        if expected == decision:
            matched_expected += 1
        if expected == naive_decision:
            naive_matched += 1

        results.append(
            {
                "id": cid,
                "candidate_id": row["candidate_id"].strip(),
                "similarity": sim,
                "score": score,
                "sentinel_kind": kind,
                "sentinel_action": verdict.get("action", "none"),
                "decision": decision,
                "reasons": reasons,
            }
        )

    return {
        "country": sentinel_out.get("country", country.strip().lower()),
        "total": len(cases),
        "accepted": accepted,
        "quarantined": quarantined,
        "naive_matched": naive_matched,
        "matched_expected": matched_expected,
        "alerts": sentinel_out.get("alerts", []),
        "results": results,
    }
