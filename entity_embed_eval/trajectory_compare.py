"""Inspect and compare agent evaluation trajectories across experimental conditions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

ARTEFACT_ERROR_KINDS = frozenset({"timeout", "tool_crash", "truncated", "harness_error", "invalid_json"})
VALID_ERROR_KINDS = ARTEFACT_ERROR_KINDS | frozenset({"none"})


class TrajectoryCompareError(ValueError):
    """Typed error raised with a machine-readable stage on invalid input or loader failure."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


@dataclass(frozen=True)
class TrajectoryRecord:
    task_id: str
    condition: str
    trial_id: str
    score: float
    steps: int
    tool_calls: int
    latency_ms: float
    error_kind: str = "none"


@dataclass(frozen=True)
class TrajectoryPolicy:
    pass_threshold: float = 0.70


@dataclass(frozen=True)
class ConditionSummary:
    total_runs: int
    passed_runs: int
    model_failure_runs: int
    artefact_runs: int
    raw_pass_rate: float
    adjusted_pass_rate: float | None
    artefact_rate: float
    mean_steps: float
    mean_tool_calls: float
    p95_latency_ms: float
    error_histogram: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class PairedOutcomeSummary:
    shared_tasks: int
    both_passed: int
    baseline_only: int
    candidate_only: int
    both_failed: int
    artefact_masked: int
    artefact_masked_tasks: tuple[str, ...]


@dataclass(frozen=True)
class TrajectoryComparisonReport:
    baseline: ConditionSummary
    candidate: ConditionSummary
    paired: PairedOutcomeSummary
    raw_delta: float
    adjusted_delta: float | None
    manifest_digest: str


def _is_nonneg_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _is_finite_num(v: object) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _validate_records(label: str, records: Sequence[TrajectoryRecord]) -> list[TrajectoryRecord]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise TrajectoryCompareError("empty_input", f"{label} trajectory list must be non-empty.")
    out: list[TrajectoryRecord] = []
    for rec in records:
        if not isinstance(rec, TrajectoryRecord):
            raise TrajectoryCompareError("malformed_input", f"{label} entry must be TrajectoryRecord.")
        if any(not (isinstance(s, str) and s.strip()) for s in (rec.task_id, rec.condition, rec.trial_id)):
            raise TrajectoryCompareError("malformed_input", f"{label} record has blank identifier.")
        if not _is_finite_num(rec.score) or not (0.0 <= float(rec.score) <= 1.0):
            raise TrajectoryCompareError("malformed_input", f"{label} score must be finite in [0, 1].")
        if not _is_nonneg_int(rec.steps) or not _is_nonneg_int(rec.tool_calls):
            raise TrajectoryCompareError("malformed_input", f"{label} steps and tool_calls must be >= 0 ints.")
        if not _is_finite_num(rec.latency_ms) or float(rec.latency_ms) < 0.0:
            raise TrajectoryCompareError("malformed_input", f"{label} latency_ms must be finite and >= 0.")
        if rec.error_kind not in VALID_ERROR_KINDS:
            raise TrajectoryCompareError("malformed_input", f"{label} unknown error_kind {rec.error_kind!r}.")
        out.append(rec)
    return out


def _summarize(records: Sequence[TrajectoryRecord], threshold: float) -> ConditionSummary:
    passed = model_fail = artefact = 0
    errors: Counter[str] = Counter()
    for r in records:
        if r.error_kind in ARTEFACT_ERROR_KINDS:
            artefact += 1
            errors[r.error_kind] += 1
        elif float(r.score) + 1e-12 >= threshold:
            passed += 1
        else:
            model_fail += 1
    total, clean = len(records), len(records) - artefact
    lats = sorted(float(r.latency_ms) for r in records)
    p95 = round(lats[min(total - 1, max(0, math.ceil(0.95 * total) - 1))], 4)
    return ConditionSummary(
        total, passed, model_fail, artefact,
        round(passed / total, 6), round(passed / clean, 6) if clean > 0 else None,
        round(artefact / total, 6), round(sum(r.steps for r in records) / total, 4),
        round(sum(r.tool_calls for r in records) / total, 4), p95, tuple(sorted(errors.items())),
    )


def _classify_task(runs: Sequence[TrajectoryRecord], threshold: float) -> str:
    if any(r.error_kind in ARTEFACT_ERROR_KINDS for r in runs):
        return "artefact"
    return "pass" if (sum(float(r.score) for r in runs) / len(runs)) + 1e-12 >= threshold else "fail"


def _digest(records: Sequence[TrajectoryRecord]) -> str:
    rows = sorted(
        (r.condition, r.task_id, r.trial_id, round(float(r.score), 6), r.steps, r.tool_calls, round(float(r.latency_ms), 4), r.error_kind)
        for r in records
    )
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def compare_trajectory_conditions(
    baseline: Sequence[TrajectoryRecord],
    candidate: Sequence[TrajectoryRecord],
    policy: TrajectoryPolicy | None = None,
) -> TrajectoryComparisonReport:
    """Compare baseline and candidate trajectories while isolating harness artefacts."""
    cfg = policy if policy is not None else TrajectoryPolicy()
    if not isinstance(cfg, TrajectoryPolicy) or not _is_finite_num(cfg.pass_threshold) or not (0.0 <= cfg.pass_threshold <= 1.0):
        raise TrajectoryCompareError("malformed_input", "pass_threshold must be in [0, 1].")
    base, cand = _validate_records("baseline", baseline), _validate_records("candidate", candidate)
    b_sum, c_sum = _summarize(base, cfg.pass_threshold), _summarize(cand, cfg.pass_threshold)
    b_map: dict[str, list[TrajectoryRecord]] = {}
    c_map: dict[str, list[TrajectoryRecord]] = {}
    for r in base:
        b_map.setdefault(r.task_id, []).append(r)
    for r in cand:
        c_map.setdefault(r.task_id, []).append(r)
    shared = sorted(set(b_map) & set(c_map))
    both_p = base_only = cand_only = both_f = 0
    masked: list[str] = []
    for tid in shared:
        bs, cs = _classify_task(b_map[tid], cfg.pass_threshold), _classify_task(c_map[tid], cfg.pass_threshold)
        if bs == "artefact" or cs == "artefact":
            masked.append(tid)
        elif bs == "pass" and cs == "pass":
            both_p += 1
        elif bs == "pass":
            base_only += 1
        elif cs == "pass":
            cand_only += 1
        else:
            both_f += 1
    adj_delta = (
        round(c_sum.adjusted_pass_rate - b_sum.adjusted_pass_rate, 6)
        if b_sum.adjusted_pass_rate is not None and c_sum.adjusted_pass_rate is not None else None
    )
    return TrajectoryComparisonReport(
        b_sum, c_sum, PairedOutcomeSummary(len(shared), both_p, base_only, cand_only, both_f, len(masked), tuple(masked)),
        round(c_sum.raw_pass_rate - b_sum.raw_pass_rate, 6), adj_delta, _digest(base + cand),
    )


def load_trajectories_jsonl(path: Path) -> list[TrajectoryRecord]:
    """Load typed TrajectoryRecord rows from a JSONL file."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise TrajectoryCompareError("loader_failed", f"could not read trajectory file: {exc}") from exc
    out: list[TrajectoryRecord] = []
    for idx, line in enumerate(lines, start=1):
        if line.strip():
            try:
                out.append(TrajectoryRecord(**json.loads(line)))
            except Exception as exc:
                raise TrajectoryCompareError("loader_failed", f"invalid JSONL row at line {idx}: {exc}") from exc
    return out


def run_trajectory_compare_eval() -> dict[str, int]:
    """Benchmark raw pass-rate delta vs artefact-aware paired comparison on 12 cases."""
    def r(tid: str, cond: str, score: float, err: str = "none") -> TrajectoryRecord:
        return TrajectoryRecord(tid, cond, "r1", score, 3, 1, 100.0, err)

    cases = [
        ([r("t1", "b", 0.2), r("t2", "b", 0.3)], [r("t1", "c", 0.9), r("t2", "c", 0.8)], True),
        ([r("t1", "b", 0.0, "timeout"), r("t2", "b", 0.9)], [r("t1", "c", 0.9), r("t2", "c", 0.9)], False),
        ([r("t1", "b", 0.9), r("t2", "b", 0.9)], [r("t1", "c", 0.0, "tool_crash"), r("t2", "c", 0.9)], False),
        ([r("t1", "b", 0.0, "truncated"), r("t2", "b", 0.2)], [r("t1", "c", 0.8), r("t2", "c", 0.9)], True),
        ([r("t1", "b", 0.2), r("t2", "b", 0.9)], [r("t1", "c", 0.9), r("t2", "c", 0.2)], False),
        ([r("t1", "b", 0.0, "harness_error"), r("t2", "b", 0.0, "invalid_json")], [r("t1", "c", 0.9), r("t2", "c", 0.9)], False),
        ([r("t1", "b", 0.8), r("t2", "b", 0.8)], [r("t1", "c", 0.8), r("t2", "c", 0.8)], False),
        ([r("t1", "b", 0.2), r("t2", "b", 0.2)], [r("t1", "c", 0.9), r("t2", "c", 0.0, "timeout")], True),
        ([r("t1", "b", 0.0, "timeout"), r("t2", "b", 0.0, "timeout")], [r("t1", "c", 0.2), r("t2", "c", 0.2)], False),
        ([r("t1", "b", 0.2), r("t2", "b", 0.2), r("t3", "b", 0.8)], [r("t1", "c", 0.9), r("t2", "c", 0.9), r("t3", "c", 0.9)], True),
        ([r("t1", "b", 0.0, "invalid_json"), r("t2", "b", 0.2), r("t3", "b", 0.2)], [r("t1", "c", 0.9), r("t2", "c", 0.2), r("t3", "c", 0.2)], False),
        ([r("t1", "b", 0.8), r("t2", "b", 0.1), r("t3", "b", 0.0, "truncated")], [r("t1", "c", 0.9), r("t2", "c", 0.9), r("t3", "c", 0.9)], True),
    ]
    naive_ok = compare_ok = 0
    for b, c, exp in cases:
        rep = compare_trajectory_conditions(b, c)
        naive_ok += int((rep.raw_delta > 0.0) == exp)
        compare_ok += int((rep.paired.candidate_only > rep.paired.baseline_only and (rep.adjusted_delta or 0.0) > 0.0) == exp)
    return {"total": len(cases), "naive_correct": naive_ok, "compare_correct": compare_ok}


if __name__ == "__main__":
    print(run_trajectory_compare_eval())
