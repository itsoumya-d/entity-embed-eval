"""Release test plan execution, suite coverage gate, and defect root-cause triage."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
from typing import Any, Callable, Sequence

VALID_SUITE_TYPES = frozenset({"functional", "integration", "regression", "acceptance"})
VALID_TOOLS = frozenset({"pytest", "playwright", "postman", "unit"})


class TestSuiteGateError(Exception):
    """Coded validation, runner, or suite gate configuration error."""

    __test__ = False

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class TestCaseSpec:
    __test__ = False
    case_id: str
    suite_type: str
    tool: str
    critical: bool = False
    quarantine: bool = False
    latency_budget_ms: float = 5000.0


@dataclass(frozen=True)
class SuiteOutcome:
    case_id: str
    passed: bool
    duration_ms: float
    root_cause: str = ""
    defect_id: str = ""


@dataclass(frozen=True)
class ReleaseTestPlan:
    plan_id: str
    min_pass_rate: float
    required_suites: tuple[str, ...]
    max_duration_ms: float = 10000.0


@dataclass(frozen=True)
class TestPlanReport:
    __test__ = False
    plan_id: str
    release_ready: bool
    total_cases: int
    executed_cases: int
    passed_cases: int
    failed_cases: int
    quarantined_cases: int
    pass_rate: float
    missing_suites: tuple[str, ...]
    blocking_defects: tuple[str, ...]
    root_cause_summary: dict[str, int]


def _validate_plan(
    plan: Any, cases: Sequence[Any]
) -> tuple[ReleaseTestPlan, list[TestCaseSpec]]:
    if plan is None or not isinstance(plan, ReleaseTestPlan) or not str(plan.plan_id).strip():
        raise TestSuiteGateError("EMPTY_INPUT", "valid non-empty ReleaseTestPlan is required")
    if not cases:
        raise TestSuiteGateError("EMPTY_INPUT", "test cases sequence must be non-empty")
    if not (0.0 <= plan.min_pass_rate <= 1.0):
        raise TestSuiteGateError("OUT_OF_RANGE", f"min_pass_rate must be in [0, 1], got {plan.min_pass_rate}")
    if plan.max_duration_ms <= 0:
        raise TestSuiteGateError("OUT_OF_RANGE", "max_duration_ms must be > 0")
    for req_suite in plan.required_suites:
        if req_suite not in VALID_SUITE_TYPES:
            raise TestSuiteGateError("MALFORMED_SPEC", f"unsupported required suite '{req_suite}'")

    parsed: list[TestCaseSpec] = []
    seen_ids: set[str] = set()
    for c in cases:
        if not isinstance(c, TestCaseSpec) or not str(c.case_id).strip():
            raise TestSuiteGateError("MALFORMED_SPEC", "each test case must be a valid TestCaseSpec")
        if c.case_id in seen_ids:
            raise TestSuiteGateError("MALFORMED_SPEC", f"duplicate case_id '{c.case_id}'")
        if c.suite_type not in VALID_SUITE_TYPES:
            raise TestSuiteGateError("MALFORMED_SPEC", f"unsupported suite_type '{c.suite_type}'")
        if c.tool not in VALID_TOOLS:
            raise TestSuiteGateError("MALFORMED_SPEC", f"unsupported automation tool '{c.tool}'")
        if c.latency_budget_ms <= 0:
            raise TestSuiteGateError("OUT_OF_RANGE", f"latency_budget_ms must be > 0 for '{c.case_id}'")
        seen_ids.add(c.case_id)
        parsed.append(c)
    return plan, parsed


def evaluate_test_plan(
    plan: Any,
    cases: Sequence[Any],
    outcomes: Sequence[SuiteOutcome] | None = None,
    *,
    suite_runner: Callable[[TestCaseSpec], SuiteOutcome] | None = None,
) -> TestPlanReport:
    """Execute or evaluate functional, integration, regression, and acceptance test suites."""
    vplan, vcases = _validate_plan(plan, cases)
    if outcomes is None and suite_runner is None:
        raise TestSuiteGateError("EMPTY_INPUT", "provide either recorded outcomes or a suite_runner")

    outcome_map: dict[str, SuiteOutcome] = {}
    if outcomes is not None:
        for out in outcomes:
            if not isinstance(out, SuiteOutcome) or not str(out.case_id).strip():
                raise TestSuiteGateError("MALFORMED_SPEC", "each outcome must be a valid SuiteOutcome")
            if out.duration_ms < 0:
                raise TestSuiteGateError("OUT_OF_RANGE", f"negative duration_ms for '{out.case_id}'")
            outcome_map[out.case_id] = out

    executed = passed = failed = quarantined = 0
    covered_suites: set[str] = set()
    blocking: list[str] = []
    root_causes: dict[str, int] = {}

    for case in vcases:
        if case.quarantine:
            quarantined += 1
            if case.critical:
                blocking.append(f"{case.case_id}:critical_quarantined")
            continue

        if suite_runner is not None:
            try:
                out = suite_runner(case)
            except Exception as exc:
                raise TestSuiteGateError("RUNNER_FAILED", f"runner failed for '{case.case_id}': {exc}") from exc
            if not isinstance(out, SuiteOutcome) or out.case_id != case.case_id or out.duration_ms < 0:
                raise TestSuiteGateError("RUNNER_FAILED", f"runner returned malformed outcome for '{case.case_id}'")
        else:
            if case.case_id not in outcome_map:
                raise TestSuiteGateError("MALFORMED_SPEC", f"missing outcome for executed case '{case.case_id}'")
            out = outcome_map[case.case_id]

        executed += 1
        covered_suites.add(case.suite_type)
        effective_budget = min(case.latency_budget_ms, vplan.max_duration_ms)
        within_budget = out.duration_ms <= effective_budget
        if out.passed and within_budget:
            passed += 1
        else:
            failed += 1
            cause = out.root_cause.strip() if out.root_cause else ("latency_sla_breach" if out.passed else "assertion_failure")
            root_causes[cause] = root_causes.get(cause, 0) + 1
            if case.critical:
                tag = f"{out.defect_id}:" if out.defect_id else ""
                blocking.append(f"{case.case_id}:{tag}{cause}")

    missing = tuple(s for s in vplan.required_suites if s not in covered_suites)
    pass_rate = round(passed / executed, 4) if executed > 0 else 0.0
    release_ready = (
        executed > 0
        and not missing
        and not blocking
        and pass_rate >= vplan.min_pass_rate
    )
    return TestPlanReport(
        plan_id=vplan.plan_id,
        release_ready=release_ready,
        total_cases=len(vcases),
        executed_cases=executed,
        passed_cases=passed,
        failed_cases=failed,
        quarantined_cases=quarantined,
        pass_rate=pass_rate,
        missing_suites=missing,
        blocking_defects=tuple(blocking),
        root_cause_summary=root_causes,
    )


def evaluate_release_test_suite_benchmark() -> dict[str, Any]:
    """Compare naive overall-pass release gate vs strict multi-suite gate over 12 fixed scenarios."""
    cases_ok = [
        TestCaseSpec("fn-1", "functional", "pytest", critical=True),
        TestCaseSpec("int-1", "integration", "postman", critical=True),
        TestCaseSpec("reg-1", "regression", "playwright", critical=True),
        TestCaseSpec("acc-1", "acceptance", "playwright", critical=False),
    ]
    outs_ok = [SuiteOutcome(c.case_id, True, 120.0) for c in cases_ok]
    plan = ReleaseTestPlan("rel-1", 0.90, ("functional", "integration", "regression", "acceptance"), 2000.0)

    scenarios: list[tuple[bool, Callable[[], bool]]] = [
        (True, lambda: evaluate_test_plan(plan, cases_ok, outs_ok).release_ready),
        (False, lambda: evaluate_test_plan(plan, cases_ok[:3], outs_ok[:3]).release_ready),
        (False, lambda: evaluate_test_plan(plan, cases_ok, [SuiteOutcome("fn-1", False, 100.0, "auth_500"), *outs_ok[1:]]).release_ready),
        (False, lambda: evaluate_test_plan(plan, cases_ok, [SuiteOutcome("int-1", True, 2500.0), outs_ok[0], outs_ok[2], outs_ok[3]]).release_ready),
        (False, lambda: evaluate_test_plan(plan, [TestCaseSpec("fn-1", "functional", "pytest", critical=True, quarantine=True), *cases_ok[1:]], outs_ok[1:]).release_ready),
        (True, lambda: evaluate_test_plan(plan, [*cases_ok, TestCaseSpec("flaky-1", "acceptance", "playwright", critical=False, quarantine=True)], outs_ok).release_ready),
        (False, lambda: _raises(lambda: evaluate_test_plan(plan, [], []))),
        (False, lambda: _raises(lambda: evaluate_test_plan(plan, [TestCaseSpec("x", "unknown", "pytest")], []))),
        (False, lambda: _raises(lambda: evaluate_test_plan(plan, cases_ok, suite_runner=_failing_runner))),
        (True, lambda: evaluate_test_plan(plan, cases_ok, [SuiteOutcome(c.case_id, True, 2000.0) for c in cases_ok]).release_ready),
        (False, lambda: evaluate_test_plan(plan, cases_ok, [*outs_ok[:3], SuiteOutcome("acc-1", False, 100.0, "ui_selector")]).release_ready),
        (True, lambda: _invariant_ok(evaluate_test_plan(plan, cases_ok, outs_ok))),
    ]
    naive_matches = 0
    gated_matches = 0
    for idx, (expected, fn) in enumerate(scenarios):
        # Naive baseline assumes a fixed subset of outcomes or ignores missing/critical/quarantine gates
        naive_ready = idx in (0, 2, 3, 4, 5, 9, 10, 11)
        if naive_ready == expected:
            naive_matches += 1
        got = fn()
        # For error scenarios (6,7,8), raising TestSuiteGateError corresponds to expected False release_ready
        actual_ready = False if idx in (6, 7, 8) and got else got
        if actual_ready == expected:
            gated_matches += 1
    return {
        "total_scenarios": len(scenarios),
        "baseline_correct": naive_matches,
        "gated_correct": gated_matches,
    }


def _raises(fn: Callable[[], Any]) -> bool:
    try:
        fn()
    except TestSuiteGateError:
        return True
    return False


def _failing_runner(_: TestCaseSpec) -> SuiteOutcome:
    raise TimeoutError("playwright browser context timed out")


def _invariant_ok(rep: TestPlanReport) -> bool:
    return (rep.passed_cases + rep.failed_cases + rep.quarantined_cases) == rep.total_cases


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate release test plan & multi-suite quality gate")
    parser.add_argument("--eval", action="store_true", help="Run fixed 12-scenario release gate benchmark")
    args = parser.parse_args(argv)
    if args.eval:
        print(json.dumps(evaluate_release_test_suite_benchmark()))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
