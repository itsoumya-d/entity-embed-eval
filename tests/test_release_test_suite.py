from __future__ import annotations

import pytest

from entity_embed_eval import (
    ReleaseTestPlan,
    SuiteOutcome,
    TestCaseSpec,
    TestSuiteGateError,
    evaluate_release_test_suite_benchmark,
    evaluate_test_plan,
)


def _sample_cases() -> list[TestCaseSpec]:
    return [
        TestCaseSpec("fn-login", "functional", "pytest", critical=True, latency_budget_ms=1000.0),
        TestCaseSpec("int-api", "integration", "postman", critical=True, latency_budget_ms=1500.0),
        TestCaseSpec("reg-checkout", "regression", "playwright", critical=True, latency_budget_ms=2000.0),
        TestCaseSpec("acc-dashboard", "acceptance", "playwright", critical=False, latency_budget_ms=2500.0),
    ]


def test_normal_multi_suite_release_gate_passes() -> None:
    plan = ReleaseTestPlan(
        plan_id="rel-2026-12",
        min_pass_rate=0.95,
        required_suites=("functional", "integration", "regression", "acceptance"),
        max_duration_ms=3000.0,
    )
    cases = _sample_cases()
    outcomes = [
        SuiteOutcome("fn-login", True, 180.0),
        SuiteOutcome("int-api", True, 410.0),
        SuiteOutcome("reg-checkout", True, 920.0),
        SuiteOutcome("acc-dashboard", True, 1100.0),
    ]
    report = evaluate_test_plan(plan, cases, outcomes)
    assert report.release_ready is True
    assert report.passed_cases == 4
    assert report.failed_cases == 0
    assert report.missing_suites == ()
    assert report.blocking_defects == ()
    assert report.pass_rate == 1.0


def test_empty_input_rejected_with_clear_error() -> None:
    plan = ReleaseTestPlan("rel-empty", 0.9, ("functional",))
    with pytest.raises(TestSuiteGateError) as exc_info:
        evaluate_test_plan(plan, [], [])
    assert exc_info.value.code == "EMPTY_INPUT"

    with pytest.raises(TestSuiteGateError) as exc_none:
        evaluate_test_plan(None, _sample_cases(), [])
    assert exc_none.value.code == "EMPTY_INPUT"


def test_malformed_spec_and_duplicate_ids_rejected() -> None:
    plan = ReleaseTestPlan("rel-bad", 0.9, ("functional",))
    with pytest.raises(TestSuiteGateError) as exc_suite:
        evaluate_test_plan(plan, [TestCaseSpec("c-1", "chaos", "pytest")], [SuiteOutcome("c-1", True, 10.0)])
    assert exc_suite.value.code == "MALFORMED_SPEC"

    with pytest.raises(TestSuiteGateError) as exc_tool:
        evaluate_test_plan(plan, [TestCaseSpec("c-1", "functional", "selenium")], [SuiteOutcome("c-1", True, 10.0)])
    assert exc_tool.value.code == "MALFORMED_SPEC"

    dup = [TestCaseSpec("c-1", "functional", "pytest"), TestCaseSpec("c-1", "functional", "pytest")]
    with pytest.raises(TestSuiteGateError) as exc_dup:
        evaluate_test_plan(plan, dup, [SuiteOutcome("c-1", True, 10.0)])
    assert exc_dup.value.code == "MALFORMED_SPEC"


def test_boundary_values_for_pass_rate_duration_and_critical_quarantine() -> None:
    plan = ReleaseTestPlan("rel-bound", 0.75, ("functional", "integration", "regression"), max_duration_ms=1000.0)
    cases = [
        TestCaseSpec("fn-1", "functional", "pytest", critical=True, latency_budget_ms=1000.0),
        TestCaseSpec("int-1", "integration", "postman", critical=True, latency_budget_ms=1000.0),
        TestCaseSpec("reg-1", "regression", "playwright", critical=True, latency_budget_ms=1000.0),
        TestCaseSpec("acc-1", "acceptance", "playwright", critical=False, latency_budget_ms=1000.0),
    ]
    # Exact budget (1000.0ms) and exact min_pass_rate (3/4 = 0.75) pass when only non-critical fails
    outcomes_at_boundary = [
        SuiteOutcome("fn-1", True, 1000.0),
        SuiteOutcome("int-1", True, 500.0),
        SuiteOutcome("reg-1", True, 999.0),
        SuiteOutcome("acc-1", False, 100.0, root_cause="selector_changed"),
    ]
    ok_rep = evaluate_test_plan(plan, cases, outcomes_at_boundary)
    assert ok_rep.release_ready is True
    assert ok_rep.pass_rate == 0.75
    assert ok_rep.root_cause_summary == {"selector_changed": 1}

    # Exceeding budget by 0.1ms blocks critical case release
    breach_outcomes = [
        SuiteOutcome("fn-1", True, 1000.1),
        *outcomes_at_boundary[1:3],
        SuiteOutcome("acc-1", True, 100.0),
    ]
    breach_rep = evaluate_test_plan(plan, cases, breach_outcomes)
    assert breach_rep.release_ready is False
    assert breach_rep.blocking_defects == ("fn-1:latency_sla_breach",)


def test_runner_dependency_failure_raises_coded_error() -> None:
    plan = ReleaseTestPlan("rel-runner", 1.0, ("functional",))
    cases = [TestCaseSpec("fn-1", "functional", "playwright", critical=True)]

    def broken_runner(_: TestCaseSpec) -> SuiteOutcome:
        raise TimeoutError("browser hub unreachable")

    with pytest.raises(TestSuiteGateError) as exc_info:
        evaluate_test_plan(plan, cases, suite_runner=broken_runner)
    assert exc_info.value.code == "RUNNER_FAILED"
    assert "browser hub unreachable" in str(exc_info.value)


def test_invariant_accounting_and_benchmark() -> None:
    plan = ReleaseTestPlan("rel-inv", 0.80, ("functional", "integration", "regression"))
    cases = [
        *_sample_cases()[:3],
        TestCaseSpec("acc-flaky", "acceptance", "playwright", critical=False, quarantine=True),
    ]
    outcomes = [
        SuiteOutcome("fn-login", True, 100.0),
        SuiteOutcome("int-api", True, 200.0),
        SuiteOutcome("reg-checkout", False, 300.0, root_cause="payment_gateway_502", defect_id="BUG-401"),
    ]
    rep = evaluate_test_plan(plan, cases, outcomes)
    assert (rep.passed_cases + rep.failed_cases + rep.quarantined_cases) == rep.total_cases
    assert rep.release_ready is False
    assert rep.blocking_defects == ("reg-checkout:BUG-401:payment_gateway_502",)

    bench = evaluate_release_test_suite_benchmark()
    assert bench == {"total_scenarios": 12, "baseline_correct": 8, "gated_correct": 12}
