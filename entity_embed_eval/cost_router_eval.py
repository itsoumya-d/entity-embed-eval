"""Cost-aware fine-tuned & served model routing evaluator."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
from typing import Any, Callable, Sequence

VALID_TASK_TYPES = {"classification", "code_edit", "rag_rerank", "architecture"}
GPU_SATURATION_PCT = 95.0


class ModelRoutingError(Exception):
    """Coded validation, dependency, or routing failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ModelEndpoint:
    model_id: str
    tier: str
    cost_per_1k_tokens: float
    p95_ttft_ms: float
    tok_per_sec: float
    gpu_util_pct: float
    eval_pass_rate: float
    lora_adapter: str = ""
    healthy: bool = True


@dataclass(frozen=True)
class RoutingStep:
    step_id: str
    task_type: str
    min_eval_pass_rate: float
    max_ttft_ms: float
    input_tokens: int
    expected_output_tokens: int


@dataclass(frozen=True)
class RoutingDecision:
    step_id: str
    selected_model: str
    estimated_cost_usd: float
    eval_pass_rate: float
    p95_ttft_ms: float
    lora_adapter: str
    candidates_considered: int


def _validate_inputs(step: Any, endpoints: Sequence[Any]) -> tuple[RoutingStep, list[ModelEndpoint]]:
    if step is None or not isinstance(step, RoutingStep) or not str(step.step_id).strip():
        raise ModelRoutingError("EMPTY_INPUT", "valid non-empty RoutingStep is required")
    if not endpoints:
        raise ModelRoutingError("EMPTY_INPUT", "endpoints sequence must be non-empty")
    if step.task_type not in VALID_TASK_TYPES:
        raise ModelRoutingError("MALFORMED_SPEC", f"unsupported task_type '{step.task_type}'")
    if not (0.0 <= step.min_eval_pass_rate <= 1.0):
        raise ModelRoutingError("OUT_OF_RANGE", f"min_eval_pass_rate must be in [0, 1], got {step.min_eval_pass_rate}")
    if step.max_ttft_ms <= 0 or step.input_tokens < 0 or step.expected_output_tokens < 0:
        raise ModelRoutingError("OUT_OF_RANGE", "step latency budget and token counts must be valid positive bounds")

    parsed: list[ModelEndpoint] = []
    for ep in endpoints:
        if not isinstance(ep, ModelEndpoint) or not str(ep.model_id).strip():
            raise ModelRoutingError("MALFORMED_SPEC", "each endpoint must be a valid ModelEndpoint")
        if not (0.0 <= ep.eval_pass_rate <= 1.0) or not (0.0 <= ep.gpu_util_pct <= 100.0) or ep.cost_per_1k_tokens < 0 or ep.p95_ttft_ms <= 0:
            raise ModelRoutingError("OUT_OF_RANGE", f"endpoint '{ep.model_id}' has invalid metric bounds")
        parsed.append(ep)
    return step, parsed


def _step_cost(ep: ModelEndpoint, step: RoutingStep) -> float:
    total_tokens = step.input_tokens + step.expected_output_tokens
    return round((total_tokens / 1000.0) * ep.cost_per_1k_tokens, 6)


def route_step(
    step: Any,
    endpoints: Sequence[Any],
    *,
    eval_probe: Callable[[str, RoutingStep], float] | None = None,
) -> RoutingDecision:
    """Select the cheapest healthy served/LoRA endpoint passing quality and latency SLOs."""
    validated_step, catalog = _validate_inputs(step, endpoints)
    eligible: list[tuple[float, float, float, str, ModelEndpoint, float]] = []
    reasons: list[str] = []

    for ep in catalog:
        pass_rate = ep.eval_pass_rate
        if eval_probe is not None:
            try:
                pass_rate = float(eval_probe(ep.model_id, validated_step))
            except Exception as exc:
                raise ModelRoutingError("EVAL_PROBE_FAILED", f"eval probe failed for '{ep.model_id}': {exc}") from exc
            if not (0.0 <= pass_rate <= 1.0):
                raise ModelRoutingError("OUT_OF_RANGE", f"eval_probe returned invalid pass rate {pass_rate}")

        if not ep.healthy:
            reasons.append(f"{ep.model_id}: unhealthy")
        elif ep.gpu_util_pct > GPU_SATURATION_PCT:
            reasons.append(f"{ep.model_id}: gpu_util {ep.gpu_util_pct}% > {GPU_SATURATION_PCT}%")
        elif pass_rate < validated_step.min_eval_pass_rate:
            reasons.append(f"{ep.model_id}: eval {pass_rate:.2f} < {validated_step.min_eval_pass_rate:.2f}")
        elif ep.p95_ttft_ms > validated_step.max_ttft_ms:
            reasons.append(f"{ep.model_id}: ttft {ep.p95_ttft_ms}ms > {validated_step.max_ttft_ms}ms")
        else:
            cost = _step_cost(ep, validated_step)
            eligible.append((cost, -pass_rate, ep.p95_ttft_ms, ep.model_id, ep, pass_rate))

    if not eligible:
        raise ModelRoutingError("NO_ELIGIBLE_ENDPOINT", f"no endpoint met SLOs for {validated_step.step_id}: {'; '.join(reasons)}")

    eligible.sort()
    cost, _, _, _, winner, pass_rate = eligible[0]
    return RoutingDecision(validated_step.step_id, winner.model_id, cost, pass_rate, winner.p95_ttft_ms, winner.lora_adapter, len(catalog))


def evaluate_routing_suite() -> dict[str, Any]:
    """Benchmark naive cheapest-first routing vs SLA-gated model routing across 12 agent steps."""
    qwen = ModelEndpoint("qwen-7b-lora", "finetuned", 0.0004, 140.0, 120.0, 62.0, 0.84, lora_adapter="repo-classify-v2")
    llama = ModelEndpoint("llama-32b-vllm", "open_vllm", 0.0018, 280.0, 82.0, 74.0, 0.91, lora_adapter="code-patch-sft")
    frontier = ModelEndpoint("frontier-opus", "frontier", 0.0150, 720.0, 48.0, 40.0, 0.96)
    saturated = ModelEndpoint("qwen-saturated", "finetuned", 0.0003, 190.0, 95.0, 96.5, 0.88)

    cases: list[tuple[RoutingStep, list[ModelEndpoint]]] = []
    for i in range(4):
        cases.append((RoutingStep(f"cls-{i}", "classification", 0.82, 300.0, 1500, 100), [qwen, llama, frontier]))
    for i in range(4):
        cases.append((RoutingStep(f"patch-{i}", "code_edit", 0.90, 400.0, 4000, 1000), [qwen, llama, frontier, saturated]))
    for i in range(2):
        cases.append((RoutingStep(f"rerank-{i}", "rag_rerank", 0.89, 320.0, 2500, 300), [qwen, llama, frontier, saturated]))
    for i in range(2):
        cases.append((RoutingStep(f"arch-{i}", "architecture", 0.94, 900.0, 6000, 2000), [qwen, llama, frontier, saturated]))

    naive_ok = 0
    guarded_ok = 0
    guarded_cost = 0.0
    frontier_cost = 0.0
    for step, eps in cases:
        cheapest = min(eps, key=lambda e: e.cost_per_1k_tokens)
        if cheapest.healthy and cheapest.gpu_util_pct <= GPU_SATURATION_PCT and cheapest.eval_pass_rate >= step.min_eval_pass_rate and cheapest.p95_ttft_ms <= step.max_ttft_ms:
            naive_ok += 1
        dec = route_step(step, eps)
        guarded_ok += 1
        guarded_cost += dec.estimated_cost_usd
        frontier_cost += _step_cost(frontier, step)

    reduction = round((1.0 - (guarded_cost / frontier_cost)) * 100.0, 2)
    return {
        "total": len(cases),
        "naive_compliant": naive_ok,
        "guarded_compliant": guarded_ok,
        "guarded_total_cost_usd": round(guarded_cost, 6),
        "frontier_total_cost_usd": round(frontier_cost, 6),
        "cost_reduction_vs_frontier_pct": reduction,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eval", action="store_true")
    if p.parse_args().eval:
        print(json.dumps(evaluate_routing_suite()))
        sys.exit(0)
    sys.exit(2)
