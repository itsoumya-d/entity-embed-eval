import json
import pytest

from entity_embed_eval import (
    AgentEvalCase,
    AgentTraceRecord,
    BaselineEvalSnapshot,
    TraceEvalError,
    VerifierSpec,
    evaluate_agent_dataset,
    load_agent_eval_dataset,
    run_trace_regression_benchmark,
)


def _sample_cases_and_traces():
    cases = [
        AgentEvalCase("q-1", "order SLA breach policy", ("SLA 30m", "refund credit"), max_latency_ms=400.0, max_cost_usd=0.03),
        AgentEvalCase("q-2", "merchant payout schedule", ("T+1 settlement",), max_latency_ms=400.0, max_cost_usd=0.03),
    ]
    traces = [
        AgentTraceRecord(
            case_id="q-1",
            answer_text="Orders exceeding SLA 30m automatically issue a refund credit.",
            retrieved_chunks=("Delivery SLA 30m rule triggers refund credit workflow.",),
            latency_ms=180.0,
            cost_usd=0.012,
        ),
        AgentTraceRecord(
            case_id="q-2",
            answer_text="Merchant payouts run on T+1 settlement cycles.",
            retrieved_chunks=("Settlement policy specifies T+1 settlement for verified stores.",),
            latency_ms=210.0,
            cost_usd=0.015,
        ),
    ]
    return cases, traces


def test_eval_loop_normal_passing_dataset_and_grounding():
    cases, traces = _sample_cases_and_traces()
    baseline = BaselineEvalSnapshot(run_id="main-v1", pass_rate=0.90, max_regression_drop=0.05)
    report = evaluate_agent_dataset(cases, traces, baseline=baseline, min_grounding=0.20)
    assert report.verdict == "PROMOTE"
    assert report.cases_evaluated == 2
    assert report.passed_cases == 2
    assert report.failed_cases == 0
    assert report.regression_detected is False
    assert all(r.grounding_score >= 0.20 for r in report.results)


def test_eval_loop_empty_inputs():
    cases, traces = _sample_cases_and_traces()
    with pytest.raises(ValueError, match="cases"):
        evaluate_agent_dataset([], traces)
    with pytest.raises(ValueError, match="answer_text"):
        evaluate_agent_dataset(cases, [
            AgentTraceRecord("q-1", "   ", ("SLA 30m",), 100.0, 0.01),
            traces[1],
        ])
    no_context = [
        AgentTraceRecord("q-1", "Orders exceeding SLA 30m get refund credit.", (), 100.0, 0.01),
        traces[1],
    ]
    report = evaluate_agent_dataset(cases, no_context, min_grounding=0.20)
    assert report.results[0].passed is False
    assert "ungrounded_retrieval" in report.results[0].failure_modes


def test_eval_loop_malformed_inputs(tmp_path):
    cases, _ = _sample_cases_and_traces()
    with pytest.raises(ValueError, match="min_grounding"):
        evaluate_agent_dataset(cases, [], min_grounding=1.5)
    with pytest.raises(ValueError, match="latency_ms"):
        evaluate_agent_dataset(cases, [AgentTraceRecord("q-1", "SLA 30m refund credit", ("SLA 30m",), -5.0, 0.01)])
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(TraceEvalError, match="parse"):
        load_agent_eval_dataset(str(bad_file))


def test_eval_loop_boundary_grounding_budget_and_regression():
    case = AgentEvalCase("q-b", "SLA refund rule", ("SLA 30m",), max_latency_ms=250.0, max_cost_usd=0.02)
    at_limit = AgentTraceRecord("q-b", "Policy uses SLA 30m threshold.", ("Policy SLA 30m guide.",), latency_ms=250.0, cost_usd=0.02)
    res_ok = evaluate_agent_dataset([case], [at_limit], min_grounding=0.10)
    assert res_ok.passed_cases == 1

    over_cost = AgentTraceRecord("q-b", "Policy uses SLA 30m threshold.", ("Policy SLA 30m guide.",), latency_ms=250.0, cost_usd=0.0201)
    baseline = BaselineEvalSnapshot("base", pass_rate=1.0, max_regression_drop=0.0)
    res_fail = evaluate_agent_dataset([case], [over_cost], baseline=baseline, min_grounding=0.10)
    assert res_fail.verdict == "ROLLBACK"
    assert res_fail.regression_detected is True
    assert "budget_exceeded" in res_fail.results[0].failure_modes


def test_eval_loop_dependency_failure_missing_file_and_verifier_timeout(tmp_path):
    missing = tmp_path / "missing_dataset.json"
    with pytest.raises(TraceEvalError, match="Dataset file"):
        load_agent_eval_dataset(str(missing))

    cases, traces = _sample_cases_and_traces()

    def timeout_judge(_trace: AgentTraceRecord):
        raise TimeoutError("safety judge timed out")

    verifier = [VerifierSpec("safety_judge", timeout_judge)]
    contained = evaluate_agent_dataset(cases, traces, verifiers=verifier, min_grounding=0.10, fail_fast=False)
    assert contained.failed_verifiers == ("safety_judge",)
    assert contained.verdict == "HOLD_REVIEW"

    with pytest.raises(TraceEvalError, match="safety_judge"):
        evaluate_agent_dataset(cases, traces, verifiers=verifier, min_grounding=0.10, fail_fast=True)


def test_eval_loop_property_conservation_and_benchmark(tmp_path):
    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text(
        json.dumps([{"case_id": "d-1", "query": "refund rule", "expected_facts": ["SLA 30m"], "max_latency_ms": 300.0, "max_cost_usd": 0.05}]),
        encoding="utf-8",
    )
    loaded = load_agent_eval_dataset(str(dataset_file))
    assert len(loaded) == 1

    cases, traces = _sample_cases_and_traces()
    broken = [traces[0], AgentTraceRecord("q-2", "Unrelated answer", ("Completely different chunk",), 120.0, 0.01)]
    rep = evaluate_agent_dataset(cases, broken, min_grounding=0.20)
    assert rep.cases_evaluated == rep.passed_cases + rep.failed_cases

    bench = run_trace_regression_benchmark()
    assert bench.total_cases == 12
    assert bench.eval_passed == 12
    assert bench.eval_accuracy > bench.baseline_accuracy
