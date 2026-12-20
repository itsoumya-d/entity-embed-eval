"""Integration tests for entity-embed-eval + hiring-ops-sentinel CLI bridge."""

from __future__ import annotations

import json
import shutil
import subprocess
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, List

import pytest

adapter = import_module("integrations.hiring-ops-sentinel.adapter")
SentinelBridgeError = adapter.SentinelBridgeError
evaluate_pipeline_batch = adapter.evaluate_pipeline_batch
run_sentinel_cli = adapter.run_sentinel_cli

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "integrations" / "hiring-ops-sentinel" / "fixtures" / "cases.json"
SIBLING_SENTINEL = ROOT.parent / "hiring-ops-sentinel"


def _load_cases() -> List[Dict[str, Any]]:
    return json.loads(FIXTURES.read_text(encoding="utf-8"))


def _contract_runner(country: str, readings: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Deterministic double mirroring `node src/cli.ts` sg pack (lateMs=1000, timeoutMs=10000)."""
    classifications = []
    alerts = []
    for r in readings:
        rid = r["id"]
        cid = r["candidateId"]
        recv = r["receivedAtMs"]
        resp = r.get("respondedAtMs")
        score = r.get("score")
        if resp is None:
            kind, action = "silent", "retry reading"
        elif resp < recv:
            kind, action = "garbage", "discard negative latency"
        elif isinstance(score, bool) or not isinstance(score, (int, float)) or score < 0 or score > 100:
            kind, action = "garbage", "discard invalid score"
        elif (resp - recv) > 1000:
            kind, action = "late", "alert on latency budget"
        else:
            kind, action = "fresh", "none"
        classifications.append({"id": rid, "kind": kind, "action": action})
        if kind != "fresh":
            alerts.append({"key": f"{kind}:{cid}", "kind": kind, "id": rid, "action": action})
    return {"country": country, "classifications": classifications, "alerts": alerts, "suppressed": 0}


def test_fixture_batch_improves_accuracy_from_naive_baseline():
    summary = evaluate_pipeline_batch(_load_cases(), country="sg", runner=_contract_runner)
    assert summary["total"] == 12
    assert summary["matched_expected"] == 12
    assert summary["naive_matched"] < summary["matched_expected"]
    assert summary["accepted"] == 4
    assert summary["quarantined"] == 8
    assert len(summary["alerts"]) == 6


def test_quarantines_silent_late_and_garbage_with_sentinel_reasons():
    by_id = {
        row["id"]: row
        for row in evaluate_pipeline_batch(_load_cases(), country="sg", runner=_contract_runner)["results"]
    }
    assert by_id["p-06"]["reasons"] == ["SENTINEL_SILENT"]
    assert by_id["p-07"]["reasons"] == ["SENTINEL_LATE"]
    assert by_id["p-08"]["reasons"] == ["SENTINEL_LATE"]
    assert by_id["p-09"]["reasons"] == ["SENTINEL_GARBAGE"]
    assert by_id["p-10"]["reasons"] == ["SENTINEL_GARBAGE"]
    assert by_id["p-11"]["reasons"] == ["SENTINEL_GARBAGE"]


def test_quarantines_fresh_but_low_calibrated_similarity():
    by_id = {
        row["id"]: row
        for row in evaluate_pipeline_batch(_load_cases(), country="sg", runner=_contract_runner)["results"]
    }
    assert by_id["p-04"]["sentinel_kind"] == "fresh"
    assert by_id["p-04"]["decision"] == "quarantined"
    assert "LOW_CALIBRATED_SIMILARITY" in by_id["p-04"]["reasons"]
    assert by_id["p-05"]["sentinel_kind"] == "fresh"
    assert by_id["p-05"]["decision"] == "quarantined"


def test_rejects_empty_cases_and_invalid_threshold():
    with pytest.raises(SentinelBridgeError, match="non-empty"):
        evaluate_pipeline_batch([], runner=_contract_runner)
    for bad in (-0.1, 1.2, float("nan"), float("inf"), True):
        with pytest.raises(SentinelBridgeError, match="threshold"):
            evaluate_pipeline_batch(_load_cases()[:1], similarity_threshold=bad, runner=_contract_runner)


def test_rejects_case_missing_required_fields():
    bad_case = {"id": "x-1", "candidate_id": "c-1", "source_text": "hello", "target_text": "world"}
    with pytest.raises(SentinelBridgeError, match="received_at_ms"):
        evaluate_pipeline_batch([bad_case], runner=_contract_runner)


def test_rejects_malformed_or_mismatched_cli_output():
    def bad_count(_country: str, _readings: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {"country": "sg", "classifications": [], "alerts": []}

    with pytest.raises(SentinelBridgeError, match="count mismatch"):
        evaluate_pipeline_batch(_load_cases()[:1], runner=bad_count)

    def bad_kind(_country: str, _readings: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {"country": "sg", "classifications": [{"id": "p-01", "kind": "unknown"}], "alerts": []}

    with pytest.raises(SentinelBridgeError, match="invalid classification"):
        evaluate_pipeline_batch(_load_cases()[:1], runner=bad_kind)


def test_run_sentinel_cli_missing_directory_raises():
    with pytest.raises(SentinelBridgeError, match="not found"):
        run_sentinel_cli(
            "sg",
            [{"id": "r-1", "candidateId": "c-1", "receivedAtMs": 0, "respondedAtMs": 50, "score": 80}],
            sentinel_dir="/nonexistent/hiring-ops-sentinel",
        )


def test_run_sentinel_cli_nonzero_exit_raises(monkeypatch, tmp_path):
    fake_cli = tmp_path / "src" / "cli.ts"
    fake_cli.parent.mkdir(parents=True)
    fake_cli.write_text("", encoding="utf-8")

    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(args=["node"], returncode=2, stdout="", stderr="unknown pack xx")

    monkeypatch.setattr(adapter.subprocess, "run", fake_run)
    with pytest.raises(SentinelBridgeError, match="exited 2"):
        run_sentinel_cli(
            "xx",
            [{"id": "r-1", "candidateId": "c-1", "receivedAtMs": 0, "respondedAtMs": 50, "score": 80}],
            sentinel_dir=str(tmp_path),
        )


@pytest.mark.skipif(
    not (SIBLING_SENTINEL / "src" / "cli.ts").is_file() or shutil.which("node") is None,
    reason="sibling hiring-ops-sentinel checkout or node 22+ not present",
)
def test_live_sentinel_cli_end_to_end():
    summary = evaluate_pipeline_batch(
        _load_cases(),
        country="sg",
        sentinel_dir=str(SIBLING_SENTINEL),
    )
    assert summary["total"] == 12
    assert summary["matched_expected"] == 12
    assert summary["naive_matched"] == 8
    assert summary["accepted"] == 4
    assert summary["quarantined"] == 8
