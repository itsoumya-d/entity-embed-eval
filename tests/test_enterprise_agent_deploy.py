"""Tests for multi-cloud enterprise agentic AI deployment readiness verifier."""

from __future__ import annotations

import pytest

from entity_embed_eval.enterprise_agent_deploy import (
    AgentDeploymentSpec,
    CloudTarget,
    DeploymentEvalSummary,
    DeploymentValidationError,
    ModelEndpointSpec,
    run_enterprise_deploy_eval,
    validate_agent_deployment,
)


def _valid_spec(**overrides: object) -> AgentDeploymentSpec:
    base = dict(
        agent_id="support-triage-agent",
        cloud=CloudTarget(provider="aws", region="us-east-1", vpc_isolated=True),
        endpoints=(ModelEndpointSpec("anthropic", "claude-3-5-sonnet", 8000, 2), ModelEndpointSpec("aws_bedrock", "claude-3-sonnet", 8000, 1)),
        mcp_tools=("kb_search", "ticket_read"),
        allowed_mcp_tools=("kb_search", "ticket_read", "ticket_draft"),
        high_risk_tools=("ticket_send", "refund_issue"),
        hitl_required=True,
        eval_score=0.91,
        min_eval_score=0.85,
        task_description="Retrieve policy answers from enterprise knowledge base and draft grounded support replies.",
        policy_description="Enterprise customer support triage using approved knowledge base retrieval and draft-only responses.",
        min_policy_similarity=0.25,
        tracing_enabled=True,
        secret_ref="aws-secrets://prod/agent-llm-key",
    )
    base.update(overrides)
    return AgentDeploymentSpec(**base)


def test_normal_multi_cloud_deployments_pass() -> None:
    for provider, region, fallback in (("aws", "us-east-1", "aws_bedrock"), ("azure", "eastus2", "azure_openai"), ("gcp", "us-central1", "vertex_ai")):
        spec = _valid_spec(agent_id=f"agent-{provider}", cloud=CloudTarget(provider, region, True),
                           endpoints=(ModelEndpointSpec("openai", "gpt-4o"), ModelEndpointSpec(fallback, "enterprise-fallback")))
        report = validate_agent_deployment(spec)
        assert report.approved is True and report.blockers == ()
        assert report.cloud_provider == provider and report.fallback_count == 1
        assert report.policy_similarity >= 0.25 and len(report.config_digest) == 64


def test_empty_inputs_rejected() -> None:
    with pytest.raises(DeploymentValidationError, match="agent_id"):
        validate_agent_deployment(_valid_spec(agent_id="   "))
    with pytest.raises(DeploymentValidationError, match="endpoints"):
        validate_agent_deployment(_valid_spec(endpoints=()))
    with pytest.raises(DeploymentValidationError, match="allowed_mcp_tools"):
        validate_agent_deployment(_valid_spec(allowed_mcp_tools=()))
    with pytest.raises(DeploymentValidationError, match="cases"):
        run_enterprise_deploy_eval([])


def test_malformed_inputs_rejected() -> None:
    with pytest.raises(DeploymentValidationError, match="cloud provider"):
        validate_agent_deployment(_valid_spec(cloud=CloudTarget("onprem", "local")))
    with pytest.raises(DeploymentValidationError, match="model provider"):
        validate_agent_deployment(_valid_spec(endpoints=(ModelEndpointSpec("unknown_llm", "m1", 1000, 0),)))
    with pytest.raises(DeploymentValidationError, match="min_eval_score"):
        validate_agent_deployment(_valid_spec(min_eval_score=1.2))
    with pytest.raises(DeploymentValidationError, match="timeout_ms"):
        validate_agent_deployment(_valid_spec(endpoints=(ModelEndpointSpec("openai", "gpt-4o", 0, 1),)))
    with pytest.raises(DeploymentValidationError, match="secret_ref"):
        validate_agent_deployment(_valid_spec(secret_ref="sk-live-1234567890abcdef"))


def test_boundary_eval_threshold_and_retries() -> None:
    at_bound = validate_agent_deployment(_valid_spec(eval_score=0.85, min_eval_score=0.85,
        endpoints=(ModelEndpointSpec("openai", "gpt-4o", 1000, 0), ModelEndpointSpec("anthropic", "claude-3-5-haiku", 1000, 0))))
    assert at_bound.approved is True and at_bound.blockers == ()
    below = validate_agent_deployment(_valid_spec(eval_score=0.8499, min_eval_score=0.85))
    assert below.approved is False and any("eval_score" in b for b in below.blockers)
    with pytest.raises(DeploymentValidationError, match="max_retries"):
        validate_agent_deployment(_valid_spec(endpoints=(ModelEndpointSpec("openai", "gpt-4o", 1000, -1),)))


def test_dependency_cloud_probe_failure_handled_without_leaking_secrets() -> None:
    def failing_probe(target: CloudTarget) -> dict[str, object]:
        raise TimeoutError("endpoint timed out for token=secret-value-xyz")
    rep = validate_agent_deployment(_valid_spec(), cloud_probe=failing_probe)
    assert rep.approved is False and any("cloud_probe" in b for b in rep.blockers)
    assert "secret-value-xyz" not in " ".join(rep.blockers)
    bad = validate_agent_deployment(_valid_spec(), cloud_probe=lambda _: {"status": "unknown"})
    assert bad.approved is False and any("malformed" in b for b in bad.blockers)


def test_invariants_deterministic_and_secret_safe() -> None:
    r1 = validate_agent_deployment(_valid_spec())
    r2 = validate_agent_deployment(_valid_spec())
    assert r1 == r2 and r1.approved == (len(r1.blockers) == 0)
    assert r1.cloud_provider in {"aws", "azure", "gcp"} and r1.endpoint_count >= 1
    assert "aws-secrets://" not in r1.config_digest
    unapproved = validate_agent_deployment(_valid_spec(mcp_tools=("kb_search", "shell_exec")))
    assert not unapproved.approved and any("unapproved_mcp_tool" in b for b in unapproved.blockers)
    no_hitl = validate_agent_deployment(_valid_spec(mcp_tools=("kb_search", "ticket_send"), allowed_mcp_tools=("kb_search", "ticket_send"), hitl_required=False))
    assert not no_hitl.approved and any("hitl" in b for b in no_hitl.blockers)


def test_eval_suite_beats_naive_baseline() -> None:
    summary = run_enterprise_deploy_eval()
    assert isinstance(summary, DeploymentEvalSummary) and summary.total_cases == 12
    assert summary.after_correct == 12 and summary.after_correct > summary.before_correct
    assert summary.after_accuracy == 1.0 and summary.elapsed_ms >= 0.0
