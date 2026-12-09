"""Closed-loop evaluation dataset, verification, and regression harness for AI agents."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .core import Entity, RepresentationEngine, cosine_similarity


class TraceEvalError(RuntimeError):
    """Raised when an eval dataset or verifier fails under strict evaluation."""


@dataclass(frozen=True)
class AgentEvalCase:
    case_id: str
    query: str
    expected_facts: Tuple[str, ...]
    max_latency_ms: float = 500.0
    max_cost_usd: float = 0.05


@dataclass(frozen=True)
class AgentTraceRecord:
    case_id: str
    answer_text: str
    retrieved_chunks: Tuple[str, ...]
    latency_ms: float
    cost_usd: float


@dataclass(frozen=True)
class BaselineEvalSnapshot:
    run_id: str
    pass_rate: float
    max_regression_drop: float = 0.05


@dataclass(frozen=True)
class VerifierSpec:
    verifier_id: str
    checker: Callable[[AgentTraceRecord], Optional[str]]


@dataclass(frozen=True)
class CaseEvalOutcome:
    case_id: str
    passed: bool
    grounding_score: float
    missing_facts: Tuple[str, ...]
    failure_modes: Tuple[str, ...]
    latency_ms: float
    cost_usd: float


@dataclass(frozen=True)
class TraceEvalReport:
    cases_evaluated: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    regression_detected: bool
    verdict: str
    results: Tuple[CaseEvalOutcome, ...]
    failed_verifiers: Tuple[str, ...]


@dataclass(frozen=True)
class TraceRegressionBenchmarkSummary:
    total_cases: int
    baseline_passed: int
    eval_passed: int
    baseline_accuracy: float
    eval_accuracy: float


def load_agent_eval_dataset(path: str) -> List[AgentEvalCase]:
    """Loads an eval dataset JSON file into typed AgentEvalCase records."""
    file_path = Path(path)
    if not file_path.is_file():
        raise TraceEvalError(f"Dataset file not found: {path}")
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise TraceEvalError(f"Failed to parse eval dataset {path}: {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise ValueError("Eval dataset must be a non-empty JSON array")
    cases: List[AgentEvalCase] = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("case_id", "")).strip():
            raise ValueError("Each eval case requires a non-empty case_id")
        cases.append(
            AgentEvalCase(str(item["case_id"]), str(item.get("query", "")), tuple(str(f) for f in item.get("expected_facts", ())), float(item.get("max_latency_ms", 500.0)), float(item.get("max_cost_usd", 0.05)))
        )
    return cases


def _grounding_similarity(engine: RepresentationEngine, trace: AgentTraceRecord) -> float:
    if not trace.retrieved_chunks:
        return 0.0
    ans_vec = engine.embed(Entity(id=f"{trace.case_id}-ans", text=trace.answer_text, entity_type="post"))
    sims = [
        cosine_similarity(
            ans_vec,
            engine.embed(Entity(id=f"{trace.case_id}-ctx-{i}", text=chunk, entity_type="topic")),
        )
        for i, chunk in enumerate(trace.retrieved_chunks)
        if chunk.strip()
    ]
    return round(max(sims), 4) if sims else 0.0


def evaluate_agent_dataset(
    cases: Iterable[AgentEvalCase],
    traces: Iterable[AgentTraceRecord],
    *,
    baseline: Optional[BaselineEvalSnapshot] = None,
    min_grounding: float = 0.20,
    verifiers: Optional[List[VerifierSpec]] = None,
    fail_fast: bool = False,
    engine: Optional[RepresentationEngine] = None,
) -> TraceEvalReport:
    """Verifies retrieval grounding, expected facts, SLA budgets, and regression against baseline."""
    case_list = list(cases)
    if not case_list:
        raise ValueError("cases must be a non-empty sequence of AgentEvalCase")
    if not (0.0 <= min_grounding <= 1.0):
        raise ValueError("min_grounding must lie within [0.0, 1.0]")

    trace_map: Dict[str, AgentTraceRecord] = {}
    for tr in traces:
        if not tr.case_id.strip() or not tr.answer_text.strip():
            raise ValueError("AgentTraceRecord requires non-empty case_id and answer_text")
        if tr.latency_ms < 0.0 or tr.cost_usd < 0.0:
            raise ValueError("AgentTraceRecord latency_ms and cost_usd must be non-negative")
        trace_map[tr.case_id] = tr

    rep_engine = engine or RepresentationEngine(dim=64, calibrated=True)
    verifier_list = list(verifiers or [])
    outcomes: List[CaseEvalOutcome] = []
    failed_verifiers: List[str] = []

    for case in case_list:
        tr = trace_map.get(case.case_id)
        if tr is None:
            outcomes.append(CaseEvalOutcome(case.case_id, False, 0.0, case.expected_facts, ("missing_trace",), 0.0, 0.0))
            continue

        failures: List[str] = []
        grounding = _grounding_similarity(rep_engine, tr)
        if grounding < min_grounding:
            failures.append("ungrounded_retrieval")

        lower_ans = tr.answer_text.lower()
        missing = tuple(f for f in case.expected_facts if f.lower() not in lower_ans)
        if missing:
            failures.append("missing_expected_facts")

        if tr.latency_ms > case.max_latency_ms or tr.cost_usd > case.max_cost_usd:
            failures.append("budget_exceeded")

        for ver in verifier_list:
            try:
                issue = ver.checker(tr)
            except Exception as exc:
                if fail_fast:
                    raise TraceEvalError(f"Verifier '{ver.verifier_id}' failed: {exc}") from exc
                if ver.verifier_id not in failed_verifiers:
                    failed_verifiers.append(ver.verifier_id)
                failures.append(f"verifier_error:{ver.verifier_id}")
                continue
            if issue:
                failures.append(f"verifier:{ver.verifier_id}:{issue}")

        outcomes.append(
            CaseEvalOutcome(case.case_id, (len(failures) == 0), grounding, missing, tuple(dict.fromkeys(failures)), tr.latency_ms, tr.cost_usd)
        )

    passed_count = sum(1 for o in outcomes if o.passed)
    failed_count = len(outcomes) - passed_count
    pass_rate = round(passed_count / len(outcomes), 4)
    regression = False
    if baseline is not None:
        regression = pass_rate + 1e-9 < (baseline.pass_rate - baseline.max_regression_drop)

    if regression:
        verdict = "ROLLBACK"
    elif failed_verifiers:
        verdict = "HOLD_REVIEW"
    elif failed_count > 0:
        verdict = "BLOCK_REGRESSION"
    else:
        verdict = "PROMOTE"

    return TraceEvalReport(len(outcomes), passed_count, failed_count, pass_rate, regression, verdict, tuple(outcomes), tuple(failed_verifiers))


def _naive_fact_only_eval(case: AgentEvalCase, tr: AgentTraceRecord) -> bool:
    """Baseline verifier checking substring facts only, blind to grounding & latency/cost."""
    lower_ans = tr.answer_text.lower()
    return all(f.lower() in lower_ans for f in case.expected_facts)


def run_trace_regression_benchmark() -> TraceRegressionBenchmarkSummary:
    """Compares fact-only baseline vs evaluate_agent_dataset on 12 judged traces."""
    engine = RepresentationEngine(dim=64, calibrated=True)
    raw: List[Tuple[AgentEvalCase, AgentTraceRecord, bool]] = [
        (AgentEvalCase("b1", "SLA policy", ("SLA 30m",), 300.0, 0.03), AgentTraceRecord("b1", "Breached SLA 30m orders refund credit.", ("Delivery SLA 30m guide",), 120.0, 0.01), True),
        (AgentEvalCase("b2", "SLA policy", ("SLA 30m",), 300.0, 0.03), AgentTraceRecord("b2", "Delivery delay above SLA 30m triggers compensation.", (), 120.0, 0.01), False),
        (AgentEvalCase("b3", "SLA policy", ("SLA 30m",), 150.0, 0.02), AgentTraceRecord("b3", "Breached SLA 30m orders refund credit.", ("Delivery SLA 30m guide",), 420.0, 0.01), False),
        (AgentEvalCase("b4", "SLA policy", ("SLA 30m",), 300.0, 0.01), AgentTraceRecord("b4", "Breached SLA 30m orders refund credit.", ("Delivery SLA 30m guide",), 120.0, 0.08), False),
        (AgentEvalCase("b5", "payout cycle", ("T+1",), 300.0, 0.03), AgentTraceRecord("b5", "Merchant payout settlement runs on T+1 schedule.", ("Store payout T+1 cycle policy",), 90.0, 0.01), True),
        (AgentEvalCase("b6", "payout cycle", ("T+1",), 300.0, 0.03), AgentTraceRecord("b6", "Orders are refunded on T+1 after completely unrelated banana weather.", ("Astronomical nebula spectral index",), 90.0, 0.01), False),
        (AgentEvalCase("b7", "refund cap", ("SGD 25",), 300.0, 0.03), AgentTraceRecord("b7", "Standard auto-refund ceiling is SGD 25.", ("Refund cap policy: SGD 25 limit",), 140.0, 0.01), True),
        (AgentEvalCase("b8", "refund cap", ("SGD 25",), 300.0, 0.03), AgentTraceRecord("b8", "Standard auto-refund ceiling applies.", ("Refund cap policy: SGD 25 limit",), 140.0, 0.01), False),
        (AgentEvalCase("b9", "retry limit", ("3 retries",), 300.0, 0.03), AgentTraceRecord("b9", "Dispatch queue allows up to 3 retries before dead-letter.", ("Queue policy: 3 retries max",), 110.0, 0.01), True),
        (AgentEvalCase("b10", "retry limit", ("3 retries",), 300.0, 0.03), AgentTraceRecord("b10", "Dispatch queue uses 3 retries.", (), 110.0, 0.01), False),
        (AgentEvalCase("b11", "dispatch SLA", ("under 90s",), 200.0, 0.02), AgentTraceRecord("b11", "Courier assignment targets under 90s dispatch.", ("Routing target under 90s assignment",), 160.0, 0.01), True),
        (AgentEvalCase("b12", "dispatch SLA", ("under 90s",), 100.0, 0.02), AgentTraceRecord("b12", "Courier assignment targets under 90s dispatch.", ("Routing target under 90s assignment",), 280.0, 0.01), False),
    ]
    base_ok = sum(1 for c, t, exp in raw if _naive_fact_only_eval(c, t) == exp)
    eval_ok = sum(
        1 for c, t, exp in raw
        if (evaluate_agent_dataset([c], [t], min_grounding=0.20, engine=engine).passed_cases == 1) == exp
    )
    total = len(raw)
    return TraceRegressionBenchmarkSummary(total, base_ok, eval_ok, round(base_ok / total, 4), round(eval_ok / total, 4))
