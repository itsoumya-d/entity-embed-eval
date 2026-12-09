"""Tests for durable, checkpointed multi-channel agent workflows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from entity_embed_eval import (
    ChannelAction,
    ChannelConnectorError,
    DurableWorkflowEngine,
    DurableWorkflowError,
    benchmark_durable_workflow,
    cli_main,
)


def _connectors(state=None):
    log = state if state is not None else {"calls": [], "fail_once": set(), "always_down": set()}

    def make(channel_name: str):
        def _handle(act: ChannelAction):
            log["calls"].append((channel_name, act.step_id, act.action))
            if channel_name in log["always_down"] or act.step_id in log["always_down"]:
                raise TimeoutError(f"{channel_name} connector timed out")
            if act.step_id in log["fail_once"]:
                log["fail_once"].remove(act.step_id)
                raise TimeoutError(f"transient {channel_name} timeout")
            return {"channel": channel_name, "step_id": act.step_id, "ok": True}

        return _handle

    return {ch: make(ch) for ch in ("inbox", "telephony", "tms", "erp", "edi", "sftp", "api", "queue")}


def test_1_normal_multichannel_workflow_and_checkpoint_resume(tmp_path: Path):
    """1. Normal case: runs multi-channel actions and skips checkpointed steps on resume."""
    state = {"calls": [], "fail_once": set(), "always_down": set()}
    engine = DurableWorkflowEngine(_connectors(state), checkpoint_dir=tmp_path)
    steps = [
        ChannelAction("s1", "inbox", "triage_email", {"thread": "t-1"}),
        ChannelAction("s2", "edi", "parse_asn", {"doc": "856"}),
        ChannelAction("s3", "tms", "book_load", {"load": "L-9"}, requires_approval=True),
        ChannelAction("s4", "erp", "post_invoice", {"inv": "I-4"}),
        ChannelAction("s5", "queue", "emit_done", {"topic": "ops"}),
    ]
    paused = engine.execute("wf-norm-1", steps)
    assert paused.status == "PAUSED_ESCALATION"
    assert paused.steps_completed == 2
    assert paused.escalations_triggered == 1

    resumed = engine.execute("wf-norm-1", steps, resume_approved=True)
    assert resumed.status == "COMPLETED" and resumed.steps_completed == 5 and resumed.skipped_from_checkpoint == 2
    assert state["calls"] == [("inbox", "s1", "triage_email"), ("edi", "s2", "parse_asn"), ("tms", "s3", "book_load"), ("erp", "s4", "post_invoice"), ("queue", "s5", "emit_done")]


def test_2_empty_actions_or_blank_ids_rejected():
    """2. Empty input: empty workflows, blank IDs, or empty payloads raise DurableWorkflowError."""
    engine = DurableWorkflowEngine(_connectors())
    with pytest.raises(DurableWorkflowError, match="actions"):
        engine.execute("wf-empty", [])
    with pytest.raises(DurableWorkflowError, match="workflow_id"):
        engine.execute("   ", [ChannelAction("s1", "inbox", "read", {"a": 1})])
    with pytest.raises(DurableWorkflowError, match="step_id"):
        ChannelAction(" ", "inbox", "read", {"a": 1})
    with pytest.raises(DurableWorkflowError, match="payload"):
        ChannelAction("s1", "inbox", "read", {})


def test_3_malformed_channel_timeout_or_corrupt_checkpoint_rejected(tmp_path: Path):
    """3. Malformed input: unknown channel, bad timeout, duplicate step_id, or corrupt checkpoint fails."""
    with pytest.raises(DurableWorkflowError, match="channel"):
        ChannelAction("s1", "carrier_pigeon", "send", {"msg": "hi"})
    with pytest.raises(DurableWorkflowError, match="timeout_ms"):
        ChannelAction("s1", "api", "post", {"x": 1}, timeout_ms=0)

    engine = DurableWorkflowEngine(_connectors(), checkpoint_dir=tmp_path)
    with pytest.raises(DurableWorkflowError, match="Duplicate step_id"):
        engine.execute("wf-dup", [ChannelAction("s1", "api", "a", {"x": 1}), ChannelAction("s1", "erp", "b", {"y": 2})])

    (tmp_path / "wf-corrupt.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(DurableWorkflowError, match="corrupt checkpoint"):
        engine.execute("wf-corrupt", [ChannelAction("s1", "sftp", "put", {"file": "a.csv"})])


def test_4_boundary_max_attempts_escalation_pause_and_resume(tmp_path: Path):
    """4. Boundary value: max_attempts=1 fails without retry; 2 recovers transient connector error."""
    state = {"calls": [], "fail_once": {"s1"}, "always_down": set()}
    strict_engine = DurableWorkflowEngine(_connectors(state), checkpoint_dir=tmp_path)
    with pytest.raises(ChannelConnectorError, match="s1"):
        strict_engine.execute("wf-bound-1", [ChannelAction("s1", "telephony", "call", {"to": "+49"}, max_attempts=1)])

    retry_state = {"calls": [], "fail_once": {"s1"}, "always_down": set()}
    retry_engine = DurableWorkflowEngine(_connectors(retry_state), checkpoint_dir=tmp_path)
    ok = retry_engine.execute("wf-bound-2", [ChannelAction("s1", "telephony", "call", {"to": "+49"}, max_attempts=2)])
    assert ok.status == "COMPLETED"
    assert len(retry_state["calls"]) == 2


def test_5_dependency_timeout_fallback_and_missing_handler_error(tmp_path: Path):
    """5. Dependency failure: primary timeout routes to fallback_channel; missing handler raises clearly."""
    state = {"calls": [], "fail_once": set(), "always_down": {"sftp"}}
    engine = DurableWorkflowEngine(_connectors(state), checkpoint_dir=tmp_path)
    rep = engine.execute("wf-fb", [ChannelAction("s1", "sftp", "upload_edi", {"batch": 4}, fallback_channel="api", max_attempts=1)])
    assert rep.status == "COMPLETED" and rep.fallback_used_count == 1 and state["calls"][-1][0] == "api"

    partial_engine = DurableWorkflowEngine({"inbox": _connectors()["inbox"]}, checkpoint_dir=tmp_path)
    with pytest.raises(ChannelConnectorError, match="No connector registered for channel 'erp'"):
        partial_engine.execute("wf-miss", [ChannelAction("s1", "erp", "post", {"id": 9})])
    saved = json.loads((tmp_path / "wf-miss.json").read_text(encoding="utf-8"))
    assert saved["status"] == "FAILED"


def test_6_invariant_step_conservation_and_digest_determinism(tmp_path: Path):
    """6. Invariant: executed + skipped == completed <= total, and identical workflows yield same digest."""
    eng_a = DurableWorkflowEngine(_connectors(), checkpoint_dir=tmp_path / "a")
    eng_b = DurableWorkflowEngine(_connectors(), checkpoint_dir=tmp_path / "b")
    steps = [
        ChannelAction("a1", "inbox", "read", {"id": 1}),
        ChannelAction("a2", "api", "sync", {"id": 2}),
        ChannelAction("a3", "queue", "ack", {"id": 3}),
    ]
    ra = eng_a.execute("wf-inv", steps)
    rb = eng_b.execute("wf-inv", steps)
    assert ra.steps_executed + ra.skipped_from_checkpoint == ra.steps_completed <= ra.steps_total
    assert ra.checkpoint_digest == rb.checkpoint_digest and len(ra.checkpoint_digest) == 64


def test_7_benchmark_12_cases_and_cli_durable_eval(capsys):
    """Benchmark measures 12 fixed multi-channel workflow cases and CLI exits 0 cleanly."""
    base_summary, dur_summary = benchmark_durable_workflow()
    assert base_summary.total_cases == 12 and dur_summary.total_cases == 12
    assert dur_summary.passed_cases > base_summary.passed_cases and dur_summary.accuracy == 1.0
    assert cli_main(["durable-eval"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["durable_accuracy"] == 1.0 and out["total_cases"] == 12
