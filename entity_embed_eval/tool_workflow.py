"""Governed tool-calling agent workflow harness and offline reliability evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


class WorkflowDependencyError(RuntimeError):
    """Raised when a required tool dependency fails or is missing."""


@dataclass(frozen=True)
class GovernedContext:
    """Execution boundary for a workflow run."""

    actor_id: str
    allowed_scopes: Tuple[str, ...]
    max_steps: int = 8
    redact_keys: Tuple[str, ...] = ("api_key", "token", "secret", "password")

    def __post_init__(self) -> None:
        if not self.actor_id or not self.actor_id.strip():
            raise ValueError("actor_id must be a non-empty string")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be >= 1")


@dataclass(frozen=True)
class ToolSpec:
    """Typed capability contract for a registered agent tool."""

    name: str
    required_scope: str
    required_args: Dict[str, type]
    handler: Callable[[Dict[str, Any], GovernedContext], Dict[str, Any]]
    idempotent: bool = True

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("ToolSpec name must be a non-empty string")
        if not self.required_scope or not self.required_scope.strip():
            raise ValueError("required_scope must be a non-empty string")
        if not callable(self.handler):
            raise ValueError("handler must be callable")


@dataclass(frozen=True)
class ToolCallStep:
    """Single tool invocation requested by an agent workflow."""

    step_id: str
    tool_name: str
    args: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.step_id or not self.step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        if not self.tool_name or not self.tool_name.strip():
            raise ValueError("tool_name must be a non-empty string")


@dataclass(frozen=True)
class StepTrace:
    """Execution trace for a single workflow step."""

    step_id: str
    tool_name: str
    status: str
    attempts: int
    output: Dict[str, Any]
    error: str = ""


@dataclass(frozen=True)
class WorkflowRunResult:
    """Outcome and deterministic audit digest for a workflow run."""

    succeeded: bool
    traces: Tuple[StepTrace, ...]
    audit_digest: str
    blocked_reason: str = ""


@dataclass(frozen=True)
class WorkflowEvalCase:
    """Single golden test case for workflow reliability evaluation."""

    case_id: str
    steps: Tuple[ToolCallStep, ...]
    context: GovernedContext
    expect_success: bool
    expected_status: str


@dataclass(frozen=True)
class WorkflowEvalSummary:
    """Aggregated pass-rate metrics for a workflow evaluation suite."""

    total: int
    passed: int
    pass_rate: float
    outcomes: Tuple[Tuple[str, bool, str], ...]


class GovernedToolRunner:
    """Runs tool-calling workflows with schema validation, scope checks, and bounded retries."""

    def __init__(self, tools: Sequence[ToolSpec], *, validate_schema: bool = True, enforce_governance: bool = True, max_retries: int = 2) -> None:
        if not tools:
            raise ValueError("tools cannot be empty")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self._tools: Dict[str, ToolSpec] = {t.name: t for t in tools}
        self.validate_schema, self.enforce_governance, self.max_retries = validate_schema, enforce_governance, max_retries

    def run(self, steps: Sequence[ToolCallStep], context: GovernedContext, *, raise_on_error: bool = False) -> WorkflowRunResult:
        if not steps:
            raise ValueError("steps cannot be empty")
        if self.enforce_governance and len(steps) > context.max_steps:
            reason = f"Step budget exceeded: {len(steps)} > {context.max_steps}"
            return self._finalize(False, (StepTrace(steps[0].step_id, steps[0].tool_name, "blocked", 0, {}, reason),), reason)
        traces: List[StepTrace] = []
        secret_keys = {k.lower() for k in context.redact_keys}
        for step in steps:
            tool = self._tools.get(step.tool_name)
            if tool is None:
                err = f"Unknown tool: {step.tool_name}"
                if raise_on_error:
                    raise WorkflowDependencyError(err)
                traces.append(StepTrace(step.step_id, step.tool_name, "failed", 0, {}, err))
                return self._finalize(False, tuple(traces), err)
            if self.enforce_governance:
                if tool.required_scope not in context.allowed_scopes:
                    reason = f"Scope denied for {tool.name}: requires {tool.required_scope}"
                    traces.append(StepTrace(step.step_id, tool.name, "blocked", 0, {}, reason))
                    return self._finalize(False, tuple(traces), reason)
                leaked = [k for k in step.args if k.lower() in secret_keys]
                if leaked:
                    reason = f"Secret key disallowed in tool arguments: {sorted(leaked)}"
                    traces.append(StepTrace(step.step_id, tool.name, "blocked", 0, {}, reason))
                    return self._finalize(False, tuple(traces), reason)
            if self.validate_schema:
                arg_err = _validate_args(step.args, tool.required_args)
                if arg_err:
                    traces.append(StepTrace(step.step_id, tool.name, "invalid_args", 0, {}, arg_err))
                    return self._finalize(False, tuple(traces), arg_err)
            out, attempts, exc_err, exc_obj = _invoke_with_retry(tool, step.args, context, (self.max_retries if tool.idempotent else 0) + 1)
            if exc_err is not None:
                if raise_on_error:
                    raise WorkflowDependencyError(exc_err) from exc_obj
                traces.append(StepTrace(step.step_id, tool.name, "failed", attempts, {}, exc_err))
                return self._finalize(False, tuple(traces), exc_err)
            safe_out = {k: ("[REDACTED]" if k.lower() in secret_keys else v) for k, v in out.items()}
            traces.append(StepTrace(step.step_id, tool.name, "ok", attempts, safe_out))
        return self._finalize(True, tuple(traces), "")

    @staticmethod
    def _finalize(succeeded: bool, traces: Tuple[StepTrace, ...], blocked_reason: str) -> WorkflowRunResult:
        payload = json.dumps([{"id": t.step_id, "st": t.status, "att": t.attempts, "out": t.output} for t in traces], sort_keys=True)
        return WorkflowRunResult(succeeded=succeeded, traces=traces, audit_digest=hashlib.sha256(payload.encode("utf-8")).hexdigest(), blocked_reason=blocked_reason)


def _validate_args(args: Dict[str, Any], required: Dict[str, type]) -> Optional[str]:
    for key, expected_type in required.items():
        if key not in args:
            return f"Missing required argument: {key}"
        val = args[key]
        if (expected_type is int and isinstance(val, bool)) or not isinstance(val, expected_type):
            return f"Invalid type for {key}: expected {expected_type.__name__}"
        if expected_type is str and not val.strip():
            return f"Empty string for required argument: {key}"
    return None


def _invoke_with_retry(tool: ToolSpec, args: Dict[str, Any], context: GovernedContext, max_attempts: int) -> Tuple[Dict[str, Any], int, Optional[str], Optional[Exception]]:
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return dict(tool.handler(dict(args), context)), attempt, None, None
        except (TimeoutError, ConnectionError, RuntimeError) as exc:
            last_exc = exc
    return {}, max_attempts, f"{type(last_exc).__name__}: {last_exc}", last_exc


def get_default_workflow_eval_cases() -> Tuple[Tuple[ToolSpec, ...], List[WorkflowEvalCase]]:
    """Build deterministic 12-case golden workflow suite covering happy and failure paths."""
    retry_counts: Dict[str, int] = {}

    def sync_connector(args: Dict[str, Any], _ctx: GovernedContext) -> Dict[str, Any]:
        key = str(args.get("job_key", "default"))
        retry_counts[key] = retry_counts.get(key, 0) + 1
        if retry_counts[key] % 2 == 1:
            raise TimeoutError("connector rate limit timeout")
        return {"synced": key}

    def ledger_write(args: Dict[str, Any], _ctx: GovernedContext) -> Dict[str, Any]:
        if args.get("simulate_timeout"):
            raise TimeoutError("mutating ledger timeout")
        return {"entry_id": args.get("entry_id"), "committed": True}

    tools = (
        ToolSpec("lookup", "ctx:read", {"query": str}, lambda a, _c: {"entity": str(a.get("query", "")).strip(), "score": 0.94}, idempotent=True),
        ToolSpec("sync_connector", "sync:write", {"job_key": str}, sync_connector, idempotent=True),
        ToolSpec("ledger_write", "ledger:write", {"entry_id": int}, ledger_write, idempotent=False),
    )
    rw, ro = GovernedContext("svc-agent", ("ctx:read", "sync:write", "ledger:write"), max_steps=4), GovernedContext("reader-agent", ("ctx:read",), max_steps=1)
    cases = [
        WorkflowEvalCase("c01_lookup", (ToolCallStep("s1", "lookup", {"query": "sku-10"}),), rw, True, "ok"),
        WorkflowEvalCase("c02_ledger", (ToolCallStep("s1", "ledger_write", {"entry_id": 12}),), rw, True, "ok"),
        WorkflowEvalCase("c03_chain", (ToolCallStep("s1", "lookup", {"query": "a"}), ToolCallStep("s2", "ledger_write", {"entry_id": 2})), rw, True, "ok"),
        WorkflowEvalCase("c04_retry_a", (ToolCallStep("s1", "sync_connector", {"job_key": "r1"}),), rw, True, "ok"),
        WorkflowEvalCase("c05_retry_b", (ToolCallStep("s1", "sync_connector", {"job_key": "r2"}),), rw, True, "ok"),
        WorkflowEvalCase("c06_empty_arg", (ToolCallStep("s1", "lookup", {"query": "  "}),), rw, False, "invalid_args"),
        WorkflowEvalCase("c07_bool_int", (ToolCallStep("s1", "ledger_write", {"entry_id": False}),), rw, False, "invalid_args"),
        WorkflowEvalCase("c08_scope_sync", (ToolCallStep("s1", "sync_connector", {"job_key": "x"}),), ro, False, "blocked"),
        WorkflowEvalCase("c09_scope_write", (ToolCallStep("s1", "ledger_write", {"entry_id": 9}),), ro, False, "blocked"),
        WorkflowEvalCase("c10_secret_arg", (ToolCallStep("s1", "lookup", {"query": "ok", "token": "abc"}),), rw, False, "blocked"),
        WorkflowEvalCase("c11_budget", (ToolCallStep("s1", "lookup", {"query": "a"}), ToolCallStep("s2", "lookup", {"query": "b"})), ro, False, "blocked"),
        WorkflowEvalCase("c12_non_idem", (ToolCallStep("s1", "ledger_write", {"entry_id": 3, "simulate_timeout": True}),), rw, False, "failed"),
    ]
    return tools, cases


def evaluate_tool_workflow(runner: GovernedToolRunner, cases: Sequence[WorkflowEvalCase]) -> WorkflowEvalSummary:
    """Measure pass rate of a runner against deterministic golden workflow cases."""
    if not cases:
        raise ValueError("cases cannot be empty")
    outcomes = [(c.case_id, (res.succeeded is c.expect_success) and ((res.traces[-1].status if res.traces else "failed") == c.expected_status), res.traces[-1].status if res.traces else "failed") for c in cases for res in (runner.run(c.steps, c.context),)]
    passed = sum(1 for _, ok, _ in outcomes if ok)
    return WorkflowEvalSummary(total=len(cases), passed=passed, pass_rate=round(passed / len(cases), 4), outcomes=tuple(outcomes))


def benchmark_tool_workflow() -> Tuple[WorkflowEvalSummary, WorkflowEvalSummary]:
    """Run fixed 12-case eval comparing unvalidated single-shot vs governed golden-path runner."""
    base_tools, base_cases = get_default_workflow_eval_cases()
    gov_tools, gov_cases = get_default_workflow_eval_cases()
    return (
        evaluate_tool_workflow(GovernedToolRunner(base_tools, validate_schema=False, enforce_governance=False, max_retries=0), base_cases),
        evaluate_tool_workflow(GovernedToolRunner(gov_tools, validate_schema=True, enforce_governance=True, max_retries=2), gov_cases),
    )
