"""Adapter calling industrial-telemetry-sentinel via its public CLI before embedding."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional

from entity_embed_eval.core import Entity, RepresentationEngine, cosine_similarity

CliRunner = Callable[[List[str], float], subprocess.CompletedProcess[str]]


class TelemetrySentinelBridgeError(RuntimeError):
    """Raised when the industrial-telemetry-sentinel CLI fails or returns invalid JSON."""


@dataclass(frozen=True)
class TelemetryEmbedReport:
    """Summary of telemetry quality gating plus embedding retrieval evaluation."""

    rows_in: int
    rows_indexed: int
    rows_gated: int
    rows_rejected: int
    recall_baseline: float
    recall_gated: float
    k: int
    elapsed_ms: float
    gated_ids: List[str]
    rejected_ids: List[str]
    indexed_ids: List[str]


def load_telemetry_fixture(path: Path) -> Dict[str, Any]:
    """Load and validate a JSON batch fixture of telemetry records and judged queries."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Telemetry fixture not found: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Telemetry fixture root must be a JSON object")
    if not isinstance(data.get("records"), list):
        raise ValueError("Telemetry fixture must contain a 'records' list")
    if not isinstance(data.get("queries", []), list):
        raise ValueError("Telemetry fixture 'queries' must be a list")
    return data


def _default_runner(cmd: List[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def run_telemetry_verify_cli(
    payload: Dict[str, Any],
    timeout_s: float = 10.0,
    runner: Optional[CliRunner] = None,
) -> Dict[str, Any]:
    """Invoke `python3 -m telemetry_sentinel.cli verify --input <file>` through its public CLI."""
    if not isinstance(payload, dict) or not payload:
        raise ValueError("telemetry_payload must be a non-empty JSON object")
    exec_runner = runner or _default_runner
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=True) as tmp:
        json.dump(payload, tmp)
        tmp.flush()
        cmd = [sys.executable, "-m", "telemetry_sentinel.cli", "verify", "--input", tmp.name]
        try:
            proc = exec_runner(cmd, timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise TelemetrySentinelBridgeError(f"telemetry_sentinel CLI timed out after {timeout_s}s") from exc
        except OSError as exc:
            raise TelemetrySentinelBridgeError(f"Failed to launch telemetry_sentinel CLI: {exc}") from exc

    if proc.returncode not in (0, 2):
        raise TelemetrySentinelBridgeError(
            f"telemetry_sentinel CLI exited with code {proc.returncode}: {proc.stderr.strip()}"
        )
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise TelemetrySentinelBridgeError(f"telemetry_sentinel CLI returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict) or "passed" not in parsed or "score" not in parsed:
        raise TelemetrySentinelBridgeError("telemetry_sentinel CLI JSON missing required 'score'/'passed' keys")
    return parsed


def evaluate_recall_at_k(
    entities: List[Entity],
    queries: List[Dict[str, Any]],
    k: int = 3,
    dim: int = 64,
) -> float:
    """Compute macro Recall@k over judged queries using RepresentationEngine."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not queries or not entities:
        return 0.0
    engine = RepresentationEngine(dim=dim, calibrated=True)
    doc_vecs = [(e.id, engine.embed(e)) for e in entities]
    hits = 0.0
    valid_q = 0
    for q in queries:
        q_text = str(q.get("query") or "").strip()
        rel = set(str(r) for r in (q.get("relevant_ids") or []) if r)
        if not q_text or not rel:
            continue
        q_vec = engine.embed(Entity(id="query", text=q_text, entity_type="topic"))
        ranked = sorted(
            ((doc_id, cosine_similarity(q_vec, dv)) for doc_id, dv in doc_vecs),
            key=lambda item: (-item[1], item[0]),
        )
        top_ids = {doc_id for doc_id, _ in ranked[:k]}
        hits += len(top_ids & rel) / len(rel)
        valid_q += 1
    return round(hits / valid_q, 4) if valid_q else 0.0


def run_telemetry_embedding_pipeline(
    fixture: Dict[str, Any],
    runner: Optional[CliRunner] = None,
    k: int = 3,
    timeout_s: float = 10.0,
) -> TelemetryEmbedReport:
    """Gate telemetry records through industrial-telemetry-sentinel CLI, then evaluate Recall@k."""
    if not isinstance(fixture, dict) or not isinstance(fixture.get("records"), list):
        raise ValueError("Fixture must be a dict containing a 'records' list")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    t0 = time.perf_counter()
    records = fixture["records"]
    queries = fixture.get("queries") or []
    all_entities: List[Entity] = []
    indexed_entities: List[Entity] = []
    gated_ids: List[str] = []
    rejected_ids: List[str] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            rejected_ids.append(f"invalid-{idx}")
            continue
        rec_id = str(rec.get("id") or "").strip()
        text = str(rec.get("text") or "").strip()
        payload = rec.get("telemetry_payload")
        if not rec_id or not text or not isinstance(payload, dict) or not payload:
            rejected_ids.append(rec_id or f"invalid-{idx}")
            continue

        tags = [str(t) for t in (rec.get("tags") or []) if str(t).strip()]
        entity = Entity(
            id=rec_id,
            text=text,
            entity_type="post",
            tags=tags,
            metadata={"device_id": str(rec.get("device_id") or "")},
        )
        all_entities.append(entity)

        verdict = run_telemetry_verify_cli(payload, timeout_s=timeout_s, runner=runner)
        if bool(verdict.get("passed")):
            indexed_entities.append(entity)
        else:
            gated_ids.append(rec_id)

    recall_before = evaluate_recall_at_k(all_entities, queries, k=k)
    recall_after = evaluate_recall_at_k(indexed_entities, queries, k=k)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return TelemetryEmbedReport(
        rows_in=len(records),
        rows_indexed=len(indexed_entities),
        rows_gated=len(gated_ids),
        rows_rejected=len(rejected_ids),
        recall_baseline=recall_before,
        recall_gated=recall_after,
        k=k,
        elapsed_ms=elapsed_ms,
        gated_ids=gated_ids,
        rejected_ids=rejected_ids,
        indexed_ids=[e.id for e in indexed_entities],
    )
