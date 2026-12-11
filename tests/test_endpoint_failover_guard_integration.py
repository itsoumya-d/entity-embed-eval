from pathlib import Path
import importlib.util
import json
import sys

import pytest

_ADAPTER_PATH = (
    Path(__file__).resolve().parents[1]
    / "integrations"
    / "endpoint-failover-guard"
    / "adapter.py"
)
_SPEC = importlib.util.spec_from_file_location("efg_adapter", _ADAPTER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

FailoverGuardCliResult = _MOD.FailoverGuardCliResult
FailoverGuardIntegrationError = _MOD.FailoverGuardIntegrationError
evaluate_and_route_rag_queries = _MOD.evaluate_and_route_rag_queries
run_failover_guard_cli = _MOD.run_failover_guard_cli

_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "failover_guard_cases.json"


def _make_stub_guard(passed_map: dict[str, bool], all_passed: bool = True):
    def _runner():
        return FailoverGuardCliResult(
            total_cases=12,
            baseline_matches=0,
            guarded_matches=12,
            country="sg",
            all_passed=all_passed,
            controls_checked=6,
            controls_passed=6 if all_passed else 4,
            stream_status=passed_map,
            selected_endpoints={k: f"https://{k}.internal" for k, v in passed_map.items() if v},
        )

    return _runner


def test_normal_case_routes_relevant_compliant_pairs():
    data = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    stream_map = {row["stream_id"]: row["guard_passed"] for row in data["pairs"]}
    report = evaluate_and_route_rag_queries(
        data["pairs"],
        guard_runner=_make_stub_guard(stream_map),
        min_similarity=0.25,
    )
    assert report.rows_in == 10
    assert report.rows_out == 5
    assert report.rows_rejected == 5
    assert report.rows_in == report.rows_out + report.rows_rejected
    assert report.matched_expected == 10
    assert report.baseline_matched < report.matched_expected


def test_empty_input_returns_zeroed_report():
    report = evaluate_and_route_rag_queries([], guard_runner=_make_stub_guard({}))
    assert report.rows_in == 0
    assert report.rows_out == 0
    assert report.rows_rejected == 0
    assert report.matched_expected == 0


def test_malformed_input_raises_integration_error():
    with pytest.raises(FailoverGuardIntegrationError, match="non-empty"):
        evaluate_and_route_rag_queries(
            [{"id": "", "query": "ok", "target": "ok", "stream_id": "beacon-a"}],
            guard_runner=_make_stub_guard({"beacon-a": True}),
        )

    with pytest.raises(FailoverGuardIntegrationError, match="min_similarity"):
        evaluate_and_route_rag_queries(
            [{"id": "p1", "query": "a", "target": "b", "stream_id": "beacon-a"}],
            guard_runner=_make_stub_guard({"beacon-a": True}),
            min_similarity=1.5,
        )


def test_boundary_similarity_and_guard_failure_block_routing():
    report_fail = evaluate_and_route_rag_queries(
        [
            {
                "id": "p-bound",
                "query": "hybrid retrieval pgvector",
                "target": "hybrid retrieval pgvector",
                "tags": ["rag"],
                "stream_id": "s6",
                "expected_route": False,
            }
        ],
        guard_runner=_make_stub_guard({"s6": False}, all_passed=False),
        min_similarity=0.99,
    )
    assert report_fail.rows_out == 0
    assert report_fail.rows_rejected == 1
    assert report_fail.matched_expected == 1


def test_dependency_failure_missing_dir_or_bad_runner_raises_clear_error(tmp_path):
    with pytest.raises(FailoverGuardIntegrationError, match="Missing"):
        run_failover_guard_cli(tmp_path / "does-not-exist")

    def _broken_runner():
        raise FailoverGuardIntegrationError("guard process exited 1")

    with pytest.raises(FailoverGuardIntegrationError, match="exited 1"):
        evaluate_and_route_rag_queries(
            [{"id": "p1", "query": "rag", "target": "rag", "stream_id": "beacon-a"}],
            guard_runner=_broken_runner,
        )


def test_invariant_row_conservation_and_determinism():
    data = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    stream_map = {row["stream_id"]: row["guard_passed"] for row in data["pairs"]}
    r1 = evaluate_and_route_rag_queries(data["pairs"], guard_runner=_make_stub_guard(stream_map))
    r2 = evaluate_and_route_rag_queries(data["pairs"], guard_runner=_make_stub_guard(stream_map))
    assert r1.rows_in == r1.rows_out + r1.rows_rejected
    assert r1.accepted_ids == r2.accepted_ids
    assert r1.rejected_ids == r2.rejected_ids
