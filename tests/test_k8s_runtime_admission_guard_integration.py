"""Integration tests for the public-contract k8s-runtime-admission-guard adapter."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_PATH = ROOT / "integrations" / "k8s-runtime-admission-guard" / "adapter.py"
FIXTURE_PATH = ROOT / "integrations" / "k8s-runtime-admission-guard" / "fixtures" / "admission_fixture.json"

spec = importlib.util.spec_from_file_location("admission_guard_adapter", ADAPTER_PATH)
assert spec is not None and spec.loader is not None
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def test_fixture_blocks_disallowed_workload_and_evaluates_admitted_pairs() -> None:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    summary = adapter.summarize(adapter.evaluate_admitted_workloads(payload["workloads"]))

    assert summary["workloads_in"] == 3
    assert summary["evaluated"] == 2
    assert summary["blocked"] == 1

    by_uid = {item["uid"]: item for item in summary["results"]}
    assert by_uid["eval-job-001"]["decision"] == "ADMITTED_EVALUATED"
    assert -1.0 <= by_uid["eval-job-001"]["similarity"] <= 1.0
    assert by_uid["eval-job-002"]["decision"] == "ADMITTED_EVALUATED"
    assert by_uid["eval-job-001"]["similarity"] > by_uid["eval-job-002"]["similarity"]
    assert by_uid["eval-job-003"]["decision"] == "BLOCKED_BY_ADMISSION_GUARD"
    assert by_uid["eval-job-003"]["similarity"] is None


def test_check_admission_via_cli_parses_stdout_and_rejects_nonzero_exit() -> None:
    ok_json = json.dumps({"uid": "eval-99", "allowed": True, "status_code": 200, "message": "ok"})
    verdict = adapter.check_admission_via_cli(
        [sys.executable, "-c", f"print({ok_json!r})"],
        "dummy.json",
        expected_uid="eval-99",
    )
    assert verdict["allowed"] is True
    assert verdict["uid"] == "eval-99"

    with pytest.raises(adapter.AdmissionGuardAdapterError, match="boom"):
        adapter.check_admission_via_cli(
            [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(2)"],
            "dummy.json",
        )


def test_invalid_or_mismatched_admission_response_raises_error() -> None:
    with pytest.raises(adapter.AdmissionGuardAdapterError, match="does not match"):
        adapter.evaluate_admitted_workloads([
            {
                "uid": "eval-a",
                "admission": {"uid": "eval-b", "allowed": True, "status_code": 200},
            }
        ])

    with pytest.raises(adapter.AdmissionGuardAdapterError, match="boolean"):
        adapter.evaluate_admitted_workloads([
            {
                "uid": "eval-a",
                "admission": {"uid": "eval-a", "allowed": "yes", "status_code": 200},
            }
        ])
