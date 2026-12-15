"""Tests for vLLM KV-cache capacity & LLM inference lab verifier."""

import pytest

from entity_embed_eval import vllm_inference_lab as lab


def _sample_spec(**overrides) -> lab.ServingLabConfig:
    base = dict(
        model_name="llama-3-8b-fp8",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=1,
        model_weights_gb=9.0,
        gpu_vram_gb=24.0,
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        target_concurrent_seqs=8,
        shared_prefix_ratio=0.5,
        enable_prefix_caching=True,
        continuous_batching=True,
        observed_ttft_ms=140.0,
        observed_tpot_ms=18.0,
        ttft_sla_ms=250.0,
        tpot_sla_ms=30.0,
    )
    base.update(overrides)
    return lab.ServingLabConfig(**base)


def test_normal_serving_lab_passes_and_underprovisioned_fails():
    ok = lab.evaluate_vllm_serving_config(_sample_spec())
    assert ok.deployable is True
    assert ok.kv_cache_bytes_per_token == 2 * 32 * 8 * 128 * 1
    assert ok.max_concurrent_tokens > 0
    assert ok.violations == []

    oom = lab.evaluate_vllm_serving_config(
        _sample_spec(model_weights_gb=21.5, gpu_vram_gb=24.0, target_concurrent_seqs=32, enable_prefix_caching=False)
    )
    assert oom.deployable is False
    assert any("KV cache" in v for v in oom.violations)


def test_empty_model_name_rejected():
    with pytest.raises(lab.InferenceLabError):
        lab.evaluate_vllm_serving_config(_sample_spec(model_name="   "))


def test_malformed_serving_bounds_and_nan_rejected():
    with pytest.raises(lab.InferenceLabError):
        lab.evaluate_vllm_serving_config(_sample_spec(num_layers=0))
    with pytest.raises(lab.InferenceLabError):
        lab.evaluate_vllm_serving_config(_sample_spec(gpu_memory_utilization=1.2))
    with pytest.raises(lab.InferenceLabError):
        lab.evaluate_vllm_serving_config(_sample_spec(observed_ttft_ms=float("nan")))
    with pytest.raises(lab.InferenceLabError):
        lab.evaluate_vllm_serving_config(_sample_spec(kv_dtype_bytes=3))


def test_boundary_exact_ttft_tpot_and_kv_utilization():
    at_sla = lab.evaluate_vllm_serving_config(
        _sample_spec(observed_ttft_ms=250.0, observed_tpot_ms=30.0, shared_prefix_ratio=0.0, enable_prefix_caching=False)
    )
    assert at_sla.deployable is True

    over_sla = lab.evaluate_vllm_serving_config(_sample_spec(observed_ttft_ms=250.1))
    assert over_sla.deployable is False
    assert any("TTFT" in v for v in over_sla.violations)


def test_dependency_runtime_probe_failure_and_secret_redaction():
    def failing_probe(_cfg):
        raise RuntimeError("engine health check timeout with api_key=sk-secret556677")

    with pytest.raises(lab.InferenceLabError) as exc:
        lab.evaluate_vllm_serving_config(_sample_spec(), runtime_probe=failing_probe)
    assert "sk-secret556677" not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)


def test_twelve_case_inference_lab_benchmark_invariant():
    summary = lab.run_inference_lab_suite()
    assert summary["total_cases"] == 12
    assert summary["deployable_count"] + summary["blocked_count"] == 12
    assert summary["naive_matched"] == 5
    assert summary["governed_matched"] == 12
