"""Tests for agent quality-cost-latency Pareto selection and weekly live-drift gate."""
import math
import random
import pytest

from entity_embed_eval.pareto_eval_gate import (
    AgentConfigMetrics,
    LiveWindowSnapshot,
    ParetoEvalError,
    WeeklyGatePolicy,
    evaluate_weekly_live_gate,
    run_pareto_eval_suite,
    select_pareto_config,
)


def test_normal_pareto_frontier_and_weekly_promote() -> None:
    pol = WeeklyGatePolicy()
    cands = [
        AgentConfigMetrics("cfg-heavy", "lg", "hybrid", "v1", 0.94, 0.048, 1900.0, 0.01),
        AgentConfigMetrics("cfg-balanced", "md", "hybrid", "v2", 0.93, 0.012, 650.0, 0.01),
        AgentConfigMetrics("cfg-fast", "sm", "bm25", "v2", 0.87, 0.004, 280.0, 0.02),
        AgentConfigMetrics("cfg-dominated", "lg", "dense", "v1", 0.90, 0.030, 1200.0, 0.02),
        AgentConfigMetrics("cfg-low-qual", "xs", "none", "v1", 0.72, 0.001, 150.0, 0.03),
    ]
    sel = select_pareto_config(cands, pol)
    assert set(sel.frontier_ids) == {"cfg-heavy", "cfg-balanced", "cfg-fast"}
    assert "cfg-dominated" in sel.dominated_ids and "cfg-low-qual" in sel.rejected_ids
    assert sel.recommended_id == "cfg-balanced"
    verdict = evaluate_weekly_live_gate(cands[1], LiveWindowSnapshot("2026-W52", "cfg-balanced", 0.92, 0.013, 700.0, 0.015, 120), pol)
    assert verdict.action == "promote" and verdict.triggers == ()


def test_empty_and_malformed_inputs_raise_coded_errors() -> None:
    pol = WeeklyGatePolicy()
    with pytest.raises(ParetoEvalError) as e1:
        select_pareto_config([], pol)
    assert e1.value.code == "EMPTY_INPUT"
    cfg = AgentConfigMetrics("c1", "md", "bm25", "v1", 0.90, 0.01, 500.0, 0.01)
    with pytest.raises(ParetoEvalError) as e2:
        evaluate_weekly_live_gate(cfg, None, pol)
    assert e2.value.code == "EMPTY_INPUT"
    with pytest.raises(ParetoEvalError) as e3:
        select_pareto_config([{"config_id": "bad"}], pol)  # type: ignore[list-item]
    assert e3.value.code == "MALFORMED_SPEC"
    with pytest.raises(ParetoEvalError) as e4:
        select_pareto_config([AgentConfigMetrics("   ", "md", "bm25", "v1", 0.90, 0.01, 500.0, 0.01)], pol)
    assert e4.value.code == "MALFORMED_SPEC"


def test_boundary_values_and_out_of_range() -> None:
    pol = WeeklyGatePolicy()
    edge = AgentConfigMetrics("edge", "md", "bm25", "v1", 0.85, 0.05, 2000.0, 0.05)
    assert select_pareto_config([edge], pol).recommended_id == "edge"
    assert evaluate_weekly_live_gate(edge, LiveWindowSnapshot("2026-W52", "edge", 0.90, 0.02, 800.0, 0.01, 29), pol).action == "hold"
    for bad in (
        AgentConfigMetrics("b1", "md", "bm25", "v1", 1.2, 0.01, 500.0, 0.01),
        AgentConfigMetrics("b2", "md", "bm25", "v1", 0.9, -0.01, 500.0, 0.01),
        AgentConfigMetrics("b3", "md", "bm25", "v1", 0.9, 0.01, 0.0, 0.01),
        AgentConfigMetrics("b4", "md", "bm25", "v1", math.nan, 0.01, 500.0, 0.01),
    ):
        with pytest.raises(ParetoEvalError) as exc:
            select_pareto_config([bad], pol)
        assert exc.value.code == "OUT_OF_RANGE"


def test_dependency_failure_wrapped_clearly() -> None:
    base, pol = AgentConfigMetrics("c1", "md", "hybrid", "v1", 0.92, 0.01, 500.0, 0.01), WeeklyGatePolicy()
    with pytest.raises(ParetoEvalError) as e1:
        evaluate_weekly_live_gate(base, None, pol, telemetry_loader=lambda: (_ for _ in ()).throw(TimeoutError("warehouse timeout")))
    assert e1.value.code == "LOADER_FAILED" and "warehouse timeout" in str(e1.value)
    with pytest.raises(ParetoEvalError) as e2:
        evaluate_weekly_live_gate(base, None, pol, telemetry_loader=lambda: {"wrong": "shape"})  # type: ignore[arg-type,return-value]
    assert e2.value.code == "LOADER_FAILED"


def test_permutation_and_dominance_invariants() -> None:
    pol = WeeklyGatePolicy()
    base = [
        AgentConfigMetrics("a", "lg", "hybrid", "v1", 0.95, 0.045, 1800.0, 0.01),
        AgentConfigMetrics("b", "md", "hybrid", "v2", 0.93, 0.012, 600.0, 0.01),
        AgentConfigMetrics("c", "sm", "bm25", "v2", 0.88, 0.004, 250.0, 0.02),
        AgentConfigMetrics("d-worse", "md", "dense", "v1", 0.91, 0.020, 900.0, 0.02),
    ]
    ref, rng = select_pareto_config(base, pol), random.Random(42)
    for _ in range(10):
        shuffled = list(base)
        rng.shuffle(shuffled)
        got = select_pareto_config(shuffled, pol)
        assert set(got.frontier_ids) == set(ref.frontier_ids) and got.recommended_id == ref.recommended_id
    assert "d-worse" not in ref.frontier_ids


def test_weekly_regression_triggers_rollback() -> None:
    base, pol = AgentConfigMetrics("b", "md", "hybrid", "v2", 0.93, 0.012, 600.0, 0.01), WeeklyGatePolicy()
    verdict = evaluate_weekly_live_gate(base, LiveWindowSnapshot("2026-W52", "b", 0.87, 0.020, 950.0, 0.06, 200), pol)
    assert verdict.action == "rollback"
    assert {"pass_rate_drop", "cost_spike", "latency_spike", "error_rate_breach"}.issubset(verdict.triggers)


def test_fixed_eval_suite_beats_naive_baseline() -> None:
    summary = run_pareto_eval_suite()
    assert summary["total_cases"] == 12 and summary["gate_correct"] == 12 and summary["naive_correct"] < summary["gate_correct"]
