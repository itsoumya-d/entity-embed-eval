"""Integration tests for the public-contract gcp-workspace-identity-governor adapter."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_PATH = ROOT / "integrations" / "gcp-workspace-identity-governor" / "adapter.py"
EXAMPLE_PATH = ROOT / "integrations" / "gcp-workspace-identity-governor" / "example.py"
FIXTURE_PATH = ROOT / "integrations" / "gcp-workspace-identity-governor" / "fixtures" / "pipeline_eval_fixture.json"

spec = importlib.util.spec_from_file_location("identity_governor_adapter", ADAPTER_PATH)
assert spec is not None and spec.loader is not None
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def test_fixture_approves_compliant_and_blocks_violating_pipelines() -> None:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    summary = adapter.summarize(adapter.evaluate_governed_pipelines(payload["workloads"]))

    assert summary["pipelines_in"] == 4
    assert summary["evaluated"] == 2
    assert summary["blocked"] == 2
    assert summary["ungated_blocked"] == 0

    by_id = {item["pipeline_id"]: item for item in summary["results"]}
    assert by_id["embed-pipe-001"]["status"] == "APPROVED_EVALUATED"
    assert by_id["embed-pipe-002"]["status"] == "APPROVED_EVALUATED"
    assert by_id["embed-pipe-001"]["similarity"] > by_id["embed-pipe-002"]["similarity"]
    assert by_id["embed-pipe-003"]["status"] == "BLOCKED_BY_IDENTITY_GOVERNOR"
    assert by_id["embed-pipe-003"]["similarity"] is None
    assert by_id["embed-pipe-003"]["finding_controls"] == ["least_privilege_iam", "reproducibility_pinning"]
    assert by_id["embed-pipe-004"]["status"] == "BLOCKED_BY_IDENTITY_GOVERNOR"
    assert by_id["embed-pipe-004"]["similarity"] is None
    assert by_id["embed-pipe-004"]["finding_controls"] == ["iac_managed_infra"]


def test_cli_handles_approve_exit_0_and_block_exit_1() -> None:
    approve_json = json.dumps(
        {
            "pipeline_id": "pipe-ok",
            "cloud": "gcp",
            "decision": "APPROVE",
            "exit_code": 0,
            "passed_controls": 7,
            "total_controls": 7,
            "findings": [],
        }
    )
    ok = adapter.check_pipeline_via_cli(
        [sys.executable, "-c", f"print({approve_json!r})"],
        "manifest.json",
        expected_pipeline_id="pipe-ok",
    )
    assert ok["decision"] == "APPROVE"
    assert ok["exit_code"] == 0

    block_json = json.dumps(
        {
            "pipeline_id": "pipe-bad",
            "cloud": "aws",
            "decision": "BLOCK",
            "exit_code": 1,
            "passed_controls": 6,
            "total_controls": 7,
            "findings": [{"control_id": "least_privilege_iam", "detail": "wildcard role", "next_step": "scope down"}],
        }
    )
    blocked = adapter.check_pipeline_via_cli(
        [sys.executable, "-c", f"import sys; print({block_json!r}); sys.exit(1)"],
        "manifest.json",
        expected_pipeline_id="pipe-bad",
    )
    assert blocked["decision"] == "BLOCK"
    assert blocked["exit_code"] == 1
    assert blocked["findings"][0]["control_id"] == "least_privilege_iam"


def test_cli_rejects_usage_error_and_invalid_json() -> None:
    with pytest.raises(adapter.IdentityGovernorAdapterError, match="usage boom"):
        adapter.check_pipeline_via_cli(
            [sys.executable, "-c", "import sys; sys.stderr.write('usage boom'); sys.exit(2)"],
            "manifest.json",
        )

    with pytest.raises(adapter.IdentityGovernorAdapterError, match="invalid JSON"):
        adapter.check_pipeline_via_cli(
            [sys.executable, "-c", "print('not-json')"],
            "manifest.json",
        )


def test_mismatched_pipeline_id_or_bad_decision_raises_error() -> None:
    with pytest.raises(adapter.IdentityGovernorAdapterError, match="does not match"):
        adapter.evaluate_governed_pipelines(
            [
                {
                    "pipeline_id": "pipe-a",
                    "governor_decision": {
                        "pipeline_id": "pipe-b",
                        "cloud": "gcp",
                        "decision": "APPROVE",
                        "exit_code": 0,
                        "passed_controls": 7,
                        "total_controls": 7,
                        "findings": [],
                    },
                }
            ]
        )

    with pytest.raises(adapter.IdentityGovernorAdapterError, match="does not match decision"):
        adapter.evaluate_governed_pipelines(
            [
                {
                    "pipeline_id": "pipe-a",
                    "governor_decision": {
                        "pipeline_id": "pipe-a",
                        "cloud": "gcp",
                        "decision": "APPROVE",
                        "exit_code": 1,
                        "passed_controls": 7,
                        "total_controls": 7,
                        "findings": [],
                    },
                }
            ]
        )

    with pytest.raises(adapter.IdentityGovernorAdapterError, match="APPROVE decision cannot"):
        adapter.evaluate_governed_pipelines(
            [
                {
                    "pipeline_id": "pipe-a",
                    "governor_decision": {
                        "pipeline_id": "pipe-a",
                        "cloud": "gcp",
                        "decision": "APPROVE",
                        "exit_code": 0,
                        "passed_controls": 6,
                        "total_controls": 7,
                        "findings": [{"control_id": "eval_gate", "detail": "low score", "next_step": "retrain"}],
                    },
                }
            ]
        )


def test_example_script_runs_end_to_end() -> None:
    proc = subprocess.run([sys.executable, str(EXAMPLE_PATH)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    summary = json.loads(proc.stdout)
    assert summary["pipelines_in"] == 4
    assert summary["evaluated"] == 2
    assert summary["blocked"] == 2
