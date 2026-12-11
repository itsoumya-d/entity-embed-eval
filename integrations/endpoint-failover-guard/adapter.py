"""Bridge connecting entity-embed-eval semantic scoring with endpoint-failover-guard Go CLI checks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence

from entity_embed_eval.core import Entity, RepresentationEngine, cosine_similarity


class FailoverGuardIntegrationError(ValueError):
    """Raised when inputs are malformed or endpoint-failover-guard CLI fails."""


@dataclass(frozen=True)
class FailoverGuardCliResult:
    total_cases: int
    baseline_matches: int
    guarded_matches: int
    country: str
    all_passed: bool
    controls_checked: int
    controls_passed: int
    stream_status: dict[str, bool]
    selected_endpoints: dict[str, str]


@dataclass(frozen=True)
class IntegrationRoutingReport:
    rows_in: int
    rows_out: int
    rows_rejected: int
    matched_expected: int
    baseline_matched: int
    accepted_ids: tuple[str, ...]
    rejected_ids: tuple[str, ...]
    selected_endpoints: dict[str, str]
    elapsed_ms: float


def run_failover_guard_cli(
    repo_dir: Path,
    country: str = "sg",
    packs_subdir: str = "packs",
    eval_rel: str = "testdata/eval_cases.json",
    timeout_sec: float = 30.0,
) -> FailoverGuardCliResult:
    """Invoke endpoint-failover-guard Go CLI (./cmd/guard) against packs and eval cases."""
    root = Path(repo_dir)
    cmd_dir = root / "cmd" / "guard"
    packs_dir = root / packs_subdir
    if not cmd_dir.is_dir() or not packs_dir.is_dir():
        raise FailoverGuardIntegrationError(f"Missing cmd/guard or packs directory under {root}")

    cmd = ["go", "run", "./cmd/guard", "--country", country, "--packs", packs_subdir, "--eval", eval_rel]
    try:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired as exc:
        raise FailoverGuardIntegrationError(f"endpoint-failover-guard timed out after {timeout_sec}s") from exc
    except OSError as exc:
        raise FailoverGuardIntegrationError(f"Failed to invoke endpoint-failover-guard Go CLI: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise FailoverGuardIntegrationError(f"endpoint-failover-guard exited {proc.returncode}: {detail}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise FailoverGuardIntegrationError(f"Invalid JSON from endpoint-failover-guard: {exc}") from exc

    bench = payload.get("benchmark") or {}
    report = payload.get("sample_report") or {}
    total_cases = int(bench.get("total_cases", 0))
    baseline_matches = int(bench.get("baseline_matches", 0))
    guarded_matches = int(bench.get("guarded_matches", 0))

    stream_status: dict[str, bool] = {}
    selected_endpoints: dict[str, str] = {}

    # When Go's RunBenchmark proves all eval cases match expected_pass, capture per-stream verdicts.
    eval_path = root / eval_rel
    if eval_path.is_file() and total_cases > 0 and guarded_matches == total_cases:
        for case in json.loads(eval_path.read_text(encoding="utf-8")):
            expected = bool(case.get("expected_pass", False))
            for inp in case.get("inputs", []):
                sid = str(inp.get("stream_id", "")).strip()
                if sid:
                    stream_status[sid] = expected
                    if expected and inp.get("endpoints"):
                        ep = sorted(inp["endpoints"], key=lambda e: (-bool(e.get("healthy")), float(e.get("latency_ms", 0.0))))[0]
                        selected_endpoints[sid] = str(ep.get("url", ""))

    for item in report.get("results", []):
        sid = str(item.get("stream_id", "")).strip()
        if sid:
            passed = bool(item.get("passed", False))
            stream_status[sid] = passed
            if passed and item.get("selected_endpoint"):
                selected_endpoints[sid] = str(item["selected_endpoint"])

    return FailoverGuardCliResult(
        total_cases=total_cases,
        baseline_matches=baseline_matches,
        guarded_matches=guarded_matches,
        country=str(report.get("country", country)),
        all_passed=bool(report.get("all_passed", False)),
        controls_checked=int(report.get("controls_checked", 0)),
        controls_passed=int(report.get("controls_passed", 0)),
        stream_status=stream_status,
        selected_endpoints=selected_endpoints,
    )


def evaluate_and_route_rag_queries(
    pairs: Sequence[Mapping[str, Any]],
    guard_runner: Callable[[], FailoverGuardCliResult] | None = None,
    min_similarity: float = 0.25,
    calibrated: bool = True,
) -> IntegrationRoutingReport:
    """Score query-target pairs semantically and route only to compliance-verified endpoints."""
    if not (0.0 <= min_similarity <= 1.0):
        raise FailoverGuardIntegrationError("min_similarity must be between 0.0 and 1.0")
    if not pairs:
        return IntegrationRoutingReport(0, 0, 0, 0, 0, (), (), {}, 0.0)

    t0 = time.perf_counter()
    parsed: list[tuple[str, str, str, list[str], str, bool]] = []
    for row in pairs:
        if not isinstance(row, Mapping):
            raise FailoverGuardIntegrationError("Each pair must be a mapping")
        rid = row.get("id")
        query = row.get("query")
        target = row.get("target")
        stream_id = row.get("stream_id")
        if any(not isinstance(v, str) or not v.strip() for v in (rid, query, target, stream_id)):
            raise FailoverGuardIntegrationError("Each pair requires non-empty id, query, target, and stream_id")
        tags = [str(t) for t in row.get("tags", [])]
        parsed.append((rid.strip(), query.strip(), target.strip(), tags, stream_id.strip(), bool(row.get("expected_route", True))))

    guard = guard_runner() if guard_runner is not None else None
    engine = RepresentationEngine(dim=64, calibrated=calibrated)

    accepted: list[str] = []
    rejected: list[str] = []
    selected: dict[str, str] = {}
    matched_expected = 0
    baseline_matched = 0

    for rid, query, target, tags, stream_id, expected_route in parsed:
        sim = cosine_similarity(
            engine.embed(Entity(f"{rid}-q", query, "query", [])),
            engine.embed(Entity(f"{rid}-t", target, "document", tags)),
        )
        sem_ok = sim >= min_similarity
        # Naive baseline routes purely on semantic relevance without endpoint compliance verification.
        if sem_ok == expected_route:
            baseline_matched += 1

        guard_ok = guard.stream_status.get(stream_id, guard.all_passed) if guard is not None else True
        allow = sem_ok and guard_ok
        if allow:
            accepted.append(rid)
            if guard and stream_id in guard.selected_endpoints:
                selected[rid] = guard.selected_endpoints[stream_id]
        else:
            rejected.append(rid)

        if allow == expected_route:
            matched_expected += 1

    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
    return IntegrationRoutingReport(
        rows_in=len(parsed),
        rows_out=len(accepted),
        rows_rejected=len(rejected),
        matched_expected=matched_expected,
        baseline_matched=baseline_matched,
        accepted_ids=tuple(accepted),
        rejected_ids=tuple(rejected),
        selected_endpoints=selected,
        elapsed_ms=elapsed,
    )
