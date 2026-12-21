"""Multi-cloud enterprise agentic AI deployment readiness verifier."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from .core import Entity, RepresentationEngine, cosine_similarity

SUPPORTED_CLOUD_PROVIDERS = frozenset({"aws", "azure", "gcp"})
SUPPORTED_MODEL_PROVIDERS = frozenset(
    {"openai", "azure_openai", "anthropic", "aws_bedrock", "vertex_ai", "gemini"}
)
ALLOWED_SECRET_SCHEMES = ("aws-secrets://", "azure-kv://", "gcp-sm://", "vault://")


class DeploymentValidationError(ValueError):
    """Raised when an agent deployment specification is empty or malformed."""


@dataclass(frozen=True)
class CloudTarget:
    provider: str
    region: str
    vpc_isolated: bool = True


@dataclass(frozen=True)
class ModelEndpointSpec:
    provider: str
    model: str
    timeout_ms: int = 8000
    max_retries: int = 2


@dataclass(frozen=True)
class AgentDeploymentSpec:
    agent_id: str
    cloud: CloudTarget
    endpoints: tuple[ModelEndpointSpec, ...]
    mcp_tools: tuple[str, ...]
    allowed_mcp_tools: tuple[str, ...]
    high_risk_tools: tuple[str, ...] = ()
    hitl_required: bool = True
    eval_score: float = 0.0
    min_eval_score: float = 0.85
    task_description: str = ""
    policy_description: str = ""
    min_policy_similarity: float = 0.25
    tracing_enabled: bool = True
    secret_ref: str = ""


@dataclass(frozen=True)
class DeploymentReadinessReport:
    agent_id: str
    cloud_provider: str
    endpoint_count: int
    fallback_count: int
    policy_similarity: float
    approved: bool
    blockers: tuple[str, ...]
    config_digest: str


@dataclass(frozen=True)
class DeploymentEvalSummary:
    total_cases: int
    before_correct: int
    after_correct: int
    before_accuracy: float
    after_accuracy: float
    elapsed_ms: float


def _check_spec(spec: AgentDeploymentSpec) -> None:
    if not spec.agent_id or not spec.agent_id.strip():
        raise DeploymentValidationError("agent_id must be non-empty")
    if spec.cloud.provider not in SUPPORTED_CLOUD_PROVIDERS:
        raise DeploymentValidationError(f"unsupported cloud provider: {spec.cloud.provider!r}")
    if not spec.cloud.region or not spec.cloud.region.strip():
        raise DeploymentValidationError("cloud region must be non-empty")
    if not spec.endpoints:
        raise DeploymentValidationError("endpoints must contain at least one model endpoint")
    for ep in spec.endpoints:
        if ep.provider not in SUPPORTED_MODEL_PROVIDERS:
            raise DeploymentValidationError(f"unsupported model provider: {ep.provider!r}")
        if not ep.model or not ep.model.strip():
            raise DeploymentValidationError("endpoint model must be non-empty")
        if ep.timeout_ms <= 0:
            raise DeploymentValidationError(f"timeout_ms must be positive, got {ep.timeout_ms}")
        if ep.max_retries < 0:
            raise DeploymentValidationError(f"max_retries must be >= 0, got {ep.max_retries}")
    if not spec.allowed_mcp_tools or any(not t.strip() for t in spec.allowed_mcp_tools):
        raise DeploymentValidationError("allowed_mcp_tools must be non-empty strings")
    if any(not t.strip() for t in spec.mcp_tools):
        raise DeploymentValidationError("mcp_tools must not contain blank entries")
    if not (0.0 <= spec.eval_score <= 1.0) or not (0.0 <= spec.min_eval_score <= 1.0):
        raise DeploymentValidationError("eval_score and min_eval_score must be in [0.0, 1.0]")
    if not (0.0 <= spec.min_policy_similarity <= 1.0):
        raise DeploymentValidationError("min_policy_similarity must be in [0.0, 1.0]")
    if spec.secret_ref and not spec.secret_ref.startswith(ALLOWED_SECRET_SCHEMES):
        raise DeploymentValidationError("secret_ref must use a vault or cloud secret-manager URI")


def _digest_spec(spec: AgentDeploymentSpec) -> str:
    payload = {
        "agent_id": spec.agent_id, "provider": spec.cloud.provider, "region": spec.cloud.region,
        "vpc_isolated": spec.cloud.vpc_isolated, "mcp_tools": sorted(spec.mcp_tools),
        "endpoints": [(e.provider, e.model, e.timeout_ms, e.max_retries) for e in spec.endpoints],
        "hitl_required": spec.hitl_required, "eval_score": round(spec.eval_score, 6),
        "min_eval_score": round(spec.min_eval_score, 6), "tracing_enabled": spec.tracing_enabled,
        "has_secret_ref": bool(spec.secret_ref),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_agent_deployment(
    spec: AgentDeploymentSpec,
    *,
    cloud_probe: Callable[[CloudTarget], Mapping[str, object]] | None = None,
    engine: RepresentationEngine | None = None,
) -> DeploymentReadinessReport:
    """Validate an enterprise multi-cloud AI agent deployment specification."""
    _check_spec(spec)
    blockers: list[str] = []
    if not spec.cloud.vpc_isolated:
        blockers.append("network: vpc_isolated must be true")
    if len(spec.endpoints) < 2:
        blockers.append("resilience: missing fallback model endpoint")
    if not spec.secret_ref:
        blockers.append("security: missing secret_ref vault URI")
    if not spec.tracing_enabled:
        blockers.append("observability: tracing_enabled must be true")
    allowed = set(spec.allowed_mcp_tools)
    blockers.extend(f"unapproved_mcp_tool: {t}" for t in spec.mcp_tools if t not in allowed)
    if set(spec.mcp_tools).intersection(spec.high_risk_tools) and not spec.hitl_required:
        blockers.append("hitl: high-risk MCP tool requires hitl_required=true")
    if spec.eval_score < spec.min_eval_score:
        blockers.append(f"eval_score: {spec.eval_score:.4f} < {spec.min_eval_score:.4f}")
    embedder = engine or RepresentationEngine(dim=64, calibrated=True)
    sim = round(cosine_similarity(embedder.embed(Entity("t", spec.task_description)), embedder.embed(Entity("p", spec.policy_description))), 4)
    if sim < spec.min_policy_similarity:
        blockers.append(f"policy_drift: similarity {sim:.4f} < {spec.min_policy_similarity:.4f}")
    if cloud_probe is not None:
        try:
            res = cloud_probe(spec.cloud)
        except Exception as exc:
            blockers.append(f"cloud_probe: probe failed ({type(exc).__name__})")
        else:
            if not isinstance(res, Mapping) or not isinstance(res.get("healthy"), bool):
                blockers.append("cloud_probe: malformed probe response")
            elif not res["healthy"]:
                blockers.append("cloud_probe: target reported unhealthy")
    return DeploymentReadinessReport(
        spec.agent_id, spec.cloud.provider, len(spec.endpoints), max(0, len(spec.endpoints) - 1),
        sim, not blockers, tuple(blockers), _digest_spec(spec),
    )


def default_deploy_eval_cases() -> list[tuple[AgentDeploymentSpec, bool]]:
    base_ep = (ModelEndpointSpec("openai", "gpt-4o"), ModelEndpointSpec("aws_bedrock", "anthropic.claude-3-sonnet"))
    policy = "Enterprise customer support triage using approved knowledge base retrieval and draft replies."
    task = "Retrieve policy answers from enterprise knowledge base and draft grounded support replies."
    def mk(aid: str, **kw: object) -> AgentDeploymentSpec:
        return AgentDeploymentSpec(**{
            "agent_id": aid, "cloud": CloudTarget("aws", "us-east-1", True), "endpoints": base_ep,
            "mcp_tools": ("kb_search", "ticket_read"), "allowed_mcp_tools": ("kb_search", "ticket_read", "ticket_send"),
            "high_risk_tools": ("ticket_send",), "hitl_required": True, "eval_score": 0.90, "min_eval_score": 0.85,
            "task_description": task, "policy_description": policy, "min_policy_similarity": 0.25,
            "tracing_enabled": True, "secret_ref": "aws-secrets://prod/llm", **kw,
        })
    return [
        (mk("aws-ok"), True),
        (mk("azure-ok", cloud=CloudTarget("azure", "eastus2"), secret_ref="azure-kv://prod/llm",
            endpoints=(ModelEndpointSpec("azure_openai", "gpt-4o"), ModelEndpointSpec("anthropic", "claude-3-5-sonnet"))), True),
        (mk("gcp-ok", cloud=CloudTarget("gcp", "us-central1"), secret_ref="gcp-sm://prod/llm",
            endpoints=(ModelEndpointSpec("vertex_ai", "gemini-1.5-pro"), ModelEndpointSpec("openai", "gpt-4o"))), True),
        (mk("aws-boundary", eval_score=0.85, min_eval_score=0.85), True),
        (mk("no-fallback", endpoints=(base_ep[0],)), False),
        (mk("no-vpc", cloud=CloudTarget("aws", "us-east-1", False)), False),
        (mk("no-secret", secret_ref=""), False),
        (mk("no-tracing", tracing_enabled=False), False),
        (mk("unapproved-tool", mcp_tools=("kb_search", "shell_exec")), False),
        (mk("no-hitl", mcp_tools=("ticket_send",), hitl_required=False), False),
        (mk("low-eval", eval_score=0.72), False),
        (mk("policy-drift", task_description="Bake sourdough bread starter with rye flour and roast coffee beans."), False),
    ]


def run_enterprise_deploy_eval(cases: Sequence[tuple[AgentDeploymentSpec, bool]] | None = None) -> DeploymentEvalSummary:
    dataset = default_deploy_eval_cases() if cases is None else list(cases)
    if not dataset:
        raise DeploymentValidationError("cases must be non-empty")
    t0 = time.perf_counter()
    engine = RepresentationEngine(dim=64, calibrated=True)
    before = sum(1 for s, e in dataset if (s.cloud.provider in SUPPORTED_CLOUD_PROVIDERS and bool(s.endpoints)) == e)
    after = sum(1 for s, e in dataset if validate_agent_deployment(s, engine=engine).approved == e)
    n = len(dataset)
    return DeploymentEvalSummary(n, before, after, round(before / n, 4), round(after / n, 4), round((time.perf_counter() - t0) * 1000.0, 3))


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--eval" not in args and args:
        print("usage: python3 -m entity_embed_eval.enterprise_agent_deploy --eval", file=sys.stderr)
        return 2
    s = run_enterprise_deploy_eval()
    print(f"cases={s.total_cases} before={s.before_correct}/{s.total_cases} ({s.before_accuracy:.4f}) after={s.after_correct}/{s.total_cases} ({s.after_accuracy:.4f}) elapsed_ms={s.elapsed_ms:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
