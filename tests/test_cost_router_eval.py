from __future__ import annotations

import json
import subprocess
import sys
import pytest

from entity_embed_eval import ModelEndpoint, ModelRoutingError, RoutingStep, evaluate_routing_suite, route_step


def _endpoints():
    return [
        ModelEndpoint("qwen-7b-lora", "finetuned", 0.0004, 140.0, 120.0, 62.0, 0.84, lora_adapter="repo-classify-v2"),
        ModelEndpoint("llama-32b-vllm", "open_vllm", 0.0018, 280.0, 82.0, 74.0, 0.91, lora_adapter="code-patch-sft"),
        ModelEndpoint("frontier-opus", "frontier", 0.0150, 720.0, 48.0, 40.0, 0.96),
        ModelEndpoint("qwen-saturated", "finetuned", 0.0003, 190.0, 95.0, 96.5, 0.88),
    ]


def _step(**kw):
    vals = dict(step_id="step-patch-1", task_type="code_edit", min_eval_pass_rate=0.90, max_ttft_ms=500.0, input_tokens=4000, expected_output_tokens=1000)
    vals.update(kw)
    return RoutingStep(**vals)


def test_1_normal_case_picks_cheapest_quality_and_sla_compliant_endpoint():
    dec = route_step(_step(), _endpoints())
    assert dec.selected_model == "llama-32b-vllm"
    assert dec.eval_pass_rate >= 0.90
    assert dec.p95_ttft_ms <= 500.0
    assert dec.estimated_cost_usd < 0.015


def test_2_empty_input_raises_empty_input():
    with pytest.raises(ModelRoutingError) as e1:
        route_step(_step(), [])
    assert e1.value.code == "EMPTY_INPUT"
    with pytest.raises(ModelRoutingError) as e2:
        route_step(None, _endpoints())
    assert e2.value.code == "EMPTY_INPUT"
    with pytest.raises(ModelRoutingError) as e3:
        route_step(_step(step_id="  "), _endpoints())
    assert e3.value.code == "EMPTY_INPUT"


def test_3_malformed_input_raises_malformed_spec():
    with pytest.raises(ModelRoutingError) as e1:
        route_step(_step(task_type="unsupported_task"), _endpoints())
    assert e1.value.code == "MALFORMED_SPEC"
    with pytest.raises(ModelRoutingError) as e2:
        route_step(_step(), [_endpoints()[0], "not-an-endpoint"])  # type: ignore[list-item]
    assert e2.value.code == "MALFORMED_SPEC"


def test_4_boundary_values_gpu_saturation_95_vs_95_1_and_pass_rate():
    at_cap = [ModelEndpoint("m-at-95", "open_vllm", 0.001, 500.0, 80.0, 95.0, 0.90)]
    dec = route_step(_step(min_eval_pass_rate=0.90, max_ttft_ms=500.0), at_cap)
    assert dec.selected_model == "m-at-95"

    over_cap = [ModelEndpoint("m-over-95", "open_vllm", 0.001, 500.0, 80.0, 95.1, 0.90)]
    with pytest.raises(ModelRoutingError) as exc:
        route_step(_step(min_eval_pass_rate=0.90, max_ttft_ms=500.0), over_cap)
    assert exc.value.code == "NO_ELIGIBLE_ENDPOINT"

    with pytest.raises(ModelRoutingError) as oor:
        route_step(_step(min_eval_pass_rate=1.2), _endpoints())
    assert oor.value.code == "OUT_OF_RANGE"


def test_5_dependency_failure_eval_probe_raises_coded_error():
    def broken_probe(_model_id: str, _step: RoutingStep) -> float:
        raise TimeoutError("vLLM eval probe timed out")

    with pytest.raises(ModelRoutingError) as exc:
        route_step(_step(), _endpoints(), eval_probe=broken_probe)
    assert exc.value.code == "EVAL_PROBE_FAILED"
    assert isinstance(exc.value.__cause__, TimeoutError)


def test_6_property_cheaper_than_frontier_and_eval_suite_hits_12_of_12():
    summary = evaluate_routing_suite()
    assert summary["total"] == 12
    assert summary["naive_compliant"] == 4
    assert summary["guarded_compliant"] == 12
    assert summary["cost_reduction_vs_frontier_pct"] > 50.0

    proc = subprocess.run([sys.executable, "-m", "entity_embed_eval.cost_router_eval", "--eval"], capture_output=True, text=True, check=True)
    parsed = json.loads(proc.stdout)
    assert parsed["guarded_compliant"] == 12
