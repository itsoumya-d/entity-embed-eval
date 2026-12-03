"""Tests for governed tool-calling agent workflow harness and eval gate."""

import pytest

from entity_embed_eval import (
    GovernedContext,
    GovernedToolRunner,
    ToolCallStep,
    ToolSpec,
    WorkflowDependencyError,
    benchmark_tool_workflow,
)


def _sample_tools(counter=None):
    calls = counter if counter is not None else {"n": 0}

    def flaky_sync(args, _ctx):
        calls["n"] += 1
        if calls["n"] < 2:
            raise TimeoutError("upstream connector timed out")
        return {"synced": args["target"], "attempt": calls["n"]}

    return [
        ToolSpec("fetch_order", "orders:read", {"order_id": str}, lambda a, c: {"order_id": a["order_id"], "actor": c.actor_id}),
        ToolSpec("flaky_sync", "sync:write", {"target": str}, flaky_sync, idempotent=True),
        ToolSpec("broken_tool", "orders:read", {"id": str}, lambda _a, _c: (_ for _ in ()).throw(RuntimeError("database unavailable"))),
        ToolSpec("mutate_ticket", "tickets:write", {"ticket_id": int}, lambda _a, _c: calls.__setitem__("n", calls["n"] + 1) or (_ for _ in ()).throw(TimeoutError("transient write timeout")), idempotent=False),
    ]


def test_governed_workflow_normal_multistep_execution():
    res = GovernedToolRunner(_sample_tools()).run(
        [ToolCallStep("s1", "fetch_order", {"order_id": "ORD-42"}), ToolCallStep("s2", "flaky_sync", {"target": "warehouse-eu"})],
        GovernedContext("agent-ops", ("orders:read", "sync:write"), max_steps=3),
    )
    assert res.succeeded is True
    assert [t.status for t in res.traces] == ["ok", "ok"]
    assert res.traces[1].attempts == 2
    assert len(res.audit_digest) == 64


def test_workflow_empty_inputs_raise_value_error():
    with pytest.raises(ValueError, match="tools cannot be empty"):
        GovernedToolRunner([])
    with pytest.raises(ValueError, match="steps cannot be empty"):
        GovernedToolRunner(_sample_tools()).run([], GovernedContext("agent-ops", ("orders:read",)))


def test_workflow_malformed_spec_and_bad_args_rejected():
    with pytest.raises(ValueError, match="ToolSpec name"):
        ToolSpec("", "orders:read", {}, lambda a, c: a)
    runner = GovernedToolRunner(_sample_tools())
    ctx = GovernedContext("agent-ops", ("orders:read", "tickets:write"))

    bad_str = runner.run([ToolCallStep("s1", "fetch_order", {"order_id": "  "})], ctx)
    assert bad_str.succeeded is False and bad_str.traces[0].status == "invalid_args" and "order_id" in bad_str.blocked_reason

    bool_as_int = runner.run([ToolCallStep("s1", "mutate_ticket", {"ticket_id": True})], ctx)
    assert bool_as_int.succeeded is False and bool_as_int.traces[0].status == "invalid_args"


def test_workflow_boundary_max_steps_and_non_idempotent_retry():
    calls = {"n": 0}
    runner = GovernedToolRunner(_sample_tools(calls), max_retries=2)
    ctx_ok = GovernedContext("agent-ops", ("orders:read",), max_steps=1)
    assert runner.run([ToolCallStep("s1", "fetch_order", {"order_id": "A-1"})], ctx_ok).succeeded is True

    over = runner.run([ToolCallStep("s1", "fetch_order", {"order_id": "A-1"}), ToolCallStep("s2", "fetch_order", {"order_id": "A-2"})], ctx_ok)
    assert over.succeeded is False and "Step budget exceeded" in over.blocked_reason

    res = runner.run([ToolCallStep("s1", "mutate_ticket", {"ticket_id": 7})], GovernedContext("agent-ops", ("tickets:write",)))
    assert res.succeeded is False and calls["n"] == 1


def test_workflow_dependency_failure_raises_clear_error():
    runner = GovernedToolRunner(_sample_tools(), max_retries=1)
    ctx = GovernedContext("agent-ops", ("orders:read",))
    with pytest.raises(WorkflowDependencyError, match="Unknown tool"):
        runner.run([ToolCallStep("s1", "missing_tool", {})], ctx, raise_on_error=True)
    with pytest.raises(WorkflowDependencyError, match="database unavailable"):
        runner.run([ToolCallStep("s1", "broken_tool", {"id": "1"})], ctx, raise_on_error=True)


def test_workflow_invariant_governance_and_determinism():
    runner = GovernedToolRunner(_sample_tools())
    ctx = GovernedContext("agent-ops", ("orders:read",))
    assert runner.run([ToolCallStep("s1", "flaky_sync", {"target": "prod"})], ctx).traces[0].status == "blocked"
    assert runner.run([ToolCallStep("s1", "fetch_order", {"order_id": "1", "api_key": "raw"})], ctx).traces[0].status == "blocked"
    assert runner.run([ToolCallStep("s1", "fetch_order", {"order_id": "ORD-9"})], ctx).audit_digest == runner.run([ToolCallStep("s1", "fetch_order", {"order_id": "ORD-9"})], ctx).audit_digest


def test_workflow_eval_suite_baseline_vs_governed_golden_path():
    base_summary, gov_summary = benchmark_tool_workflow()
    assert base_summary.total == 12 and gov_summary.total == 12
    assert 0.0 <= base_summary.pass_rate <= 1.0
    assert gov_summary.pass_rate > base_summary.pass_rate and gov_summary.pass_rate == 1.0
