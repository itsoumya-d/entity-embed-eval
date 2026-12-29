"""Integration tests for entity-embed-eval + industrial-telemetry-sentinel CLI adapter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import List

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_ADAPTER_PATH = _ROOT / "integrations" / "industrial-telemetry-sentinel" / "adapter.py"
_SPEC = importlib.util.spec_from_file_location("telemetry_sentinel_adapter", _ADAPTER_PATH)
assert _SPEC and _SPEC.loader
adapter = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = adapter
_SPEC.loader.exec_module(adapter)


def _mock_cli_runner(cmd: List[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    del timeout_s
    input_path = Path(cmd[cmd.index("--input") + 1])
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    score = float(payload.get("quality_score", 0.0))
    frozen = bool(payload.get("frozen", False))
    passed = score >= 80.0 and not frozen
    stdout = json.dumps({"score": score, "threshold": 80.0, "passed": passed, "checks": []})
    return subprocess.CompletedProcess(args=cmd, returncode=0 if passed else 2, stdout=stdout, stderr="")


def test_end_to_end_pipeline_lifts_or_preserves_recall() -> None:
    fixture = adapter.load_telemetry_fixture(_ROOT / "tests" / "fixtures" / "industrial_telemetry_sentinel_batch.json")
    report = adapter.run_telemetry_embedding_pipeline(fixture, runner=_mock_cli_runner, k=1)
    assert report.rows_in == 12
    assert report.rows_indexed == 6
    assert report.rows_gated == 6
    assert report.rows_rejected == 0
    assert report.recall_baseline == 0.7
    assert report.recall_gated == 1.0
    assert report.recall_gated > report.recall_baseline


def test_cli_subprocess_called_with_public_interface() -> None:
    captured_cmds: List[List[str]] = []

    def spy_runner(cmd: List[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        return _mock_cli_runner(cmd, timeout_s)

    verdict = adapter.run_telemetry_verify_cli({"quality_score": 95.0, "frozen": False}, runner=spy_runner)
    assert verdict["passed"] is True
    assert len(captured_cmds) == 1
    assert captured_cmds[0][1:5] == ["-m", "telemetry_sentinel.cli", "verify", "--input"]


def test_missing_fixture_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Telemetry fixture not found"):
        adapter.load_telemetry_fixture(tmp_path / "missing.json")


def test_malformed_fixture_raises_value_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not_records": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="records"):
        adapter.load_telemetry_fixture(bad)

    with pytest.raises(ValueError, match="non-empty"):
        adapter.run_telemetry_verify_cli({})


def test_cli_timeout_and_bad_json_fail_clearly() -> None:
    def timeout_runner(cmd: List[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout_s)

    with pytest.raises(adapter.TelemetrySentinelBridgeError, match="timed out"):
        adapter.run_telemetry_verify_cli({"quality_score": 90.0}, timeout_s=0.1, runner=timeout_runner)

    def bad_json_runner(cmd: List[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        del timeout_s
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="not-json", stderr="")

    with pytest.raises(adapter.TelemetrySentinelBridgeError, match="invalid JSON"):
        adapter.run_telemetry_verify_cli({"quality_score": 90.0}, runner=bad_json_runner)

    def crash_runner(cmd: List[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        del timeout_s
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="boom")

    with pytest.raises(adapter.TelemetrySentinelBridgeError, match="code 1"):
        adapter.run_telemetry_verify_cli({"quality_score": 90.0}, runner=crash_runner)


def test_boundary_empty_records_and_invalid_k() -> None:
    report = adapter.run_telemetry_embedding_pipeline({"records": [], "queries": []}, runner=_mock_cli_runner)
    assert report.rows_in == 0
    assert report.rows_indexed == 0
    assert report.recall_gated == 0.0

    with pytest.raises(ValueError, match="k must be >= 1"):
        adapter.run_telemetry_embedding_pipeline({"records": [], "queries": []}, runner=_mock_cli_runner, k=0)


def test_row_conservation_invariant() -> None:
    fixture = adapter.load_telemetry_fixture(_ROOT / "tests" / "fixtures" / "industrial_telemetry_sentinel_batch.json")
    fixture["records"].append({"id": "", "text": "missing id"})
    fixture["records"].append("not-a-dict")
    report = adapter.run_telemetry_embedding_pipeline(fixture, runner=_mock_cli_runner, k=3)
    assert report.rows_rejected == 2
    assert report.rows_in == report.rows_indexed + report.rows_gated + report.rows_rejected
