"""Runnable LLM inference serving lab and KV-cache capacity verifier."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import re
from typing import Any, Callable, Dict, List, Optional

_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{6,}|(?:api_key|token|secret)=[^\s,;]+)", re.IGNORECASE)
_VALID_KV_BYTES = {1, 2, 4}


class InferenceLabError(ValueError):
    """Raised on empty names, invalid GPU/KV bounds, NaN latencies, or probe failures."""


def _redact(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


@dataclass(frozen=True)
class ServingLabConfig:
    model_name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype_bytes: int
    model_weights_gb: float
    gpu_vram_gb: float
    gpu_memory_utilization: float
    max_model_len: int
    target_concurrent_seqs: int
    shared_prefix_ratio: float
    enable_prefix_caching: bool
    continuous_batching: bool
    observed_ttft_ms: float
    observed_tpot_ms: float
    ttft_sla_ms: float
    tpot_sla_ms: float


@dataclass(frozen=True)
class ServingLabReport:
    model_name: str
    kv_cache_bytes_per_token: int
    max_concurrent_tokens: int
    required_concurrent_tokens: int
    deployable: bool
    violations: List[str] = field(default_factory=list)


def _check_finite_pos(val: float, name: str, allow_zero: bool = False) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
        raise InferenceLabError(f"{name} must be finite")
    if allow_zero and val < 0:
        raise InferenceLabError(f"{name} must be >= 0")
    if not allow_zero and val <= 0:
        raise InferenceLabError(f"{name} must be > 0")


def _validate_config(cfg: ServingLabConfig) -> None:
    if not isinstance(cfg.model_name, str) or not cfg.model_name.strip():
        raise InferenceLabError("model_name must be non-empty")
    if cfg.num_layers <= 0 or cfg.num_kv_heads <= 0 or cfg.head_dim <= 0:
        raise InferenceLabError("num_layers, num_kv_heads, and head_dim must be > 0")
    if cfg.kv_dtype_bytes not in _VALID_KV_BYTES:
        raise InferenceLabError(f"kv_dtype_bytes must be one of {sorted(_VALID_KV_BYTES)}")
    _check_finite_pos(cfg.model_weights_gb, "model_weights_gb")
    _check_finite_pos(cfg.gpu_vram_gb, "gpu_vram_gb")
    _check_finite_pos(cfg.gpu_memory_utilization, "gpu_memory_utilization")
    if cfg.gpu_memory_utilization > 1.0:
        raise InferenceLabError("gpu_memory_utilization must be <= 1.0")
    if cfg.max_model_len <= 0 or cfg.target_concurrent_seqs <= 0:
        raise InferenceLabError("max_model_len and target_concurrent_seqs must be > 0")
    _check_finite_pos(cfg.shared_prefix_ratio, "shared_prefix_ratio", allow_zero=True)
    if cfg.shared_prefix_ratio > 0.95:
        raise InferenceLabError("shared_prefix_ratio must be <= 0.95")
    for label, num in (
        ("observed_ttft_ms", cfg.observed_ttft_ms),
        ("observed_tpot_ms", cfg.observed_tpot_ms),
        ("ttft_sla_ms", cfg.ttft_sla_ms),
        ("tpot_sla_ms", cfg.tpot_sla_ms),
    ):
        _check_finite_pos(num, label)


def evaluate_vllm_serving_config(
    config: ServingLabConfig,
    runtime_probe: Optional[Callable[[ServingLabConfig], Dict[str, Any]]] = None,
) -> ServingLabReport:
    """Evaluate KV-cache headroom, prefix caching, continuous batching, and TTFT/TPOT SLAs."""
    _validate_config(config)
    kv_per_tok = 2 * config.num_layers * config.num_kv_heads * config.head_dim * config.kv_dtype_bytes
    usable_vram_gb = config.gpu_vram_gb * config.gpu_memory_utilization
    free_kv_bytes = (usable_vram_gb - config.model_weights_gb) * 1_000_000_000
    max_tokens = int(max(0.0, free_kv_bytes) // kv_per_tok)
    prefix_discount = config.shared_prefix_ratio if config.enable_prefix_caching else 0.0
    required_tokens = math.ceil(config.target_concurrent_seqs * config.max_model_len * (1.0 - prefix_discount))

    violations: List[str] = []
    if free_kv_bytes <= 0:
        violations.append("KV cache budget exhausted before allocation (weights exceed usable VRAM)")
    elif max_tokens < required_tokens:
        violations.append(f"KV cache capacity insufficient: {max_tokens} < required {required_tokens} tokens")
    if not config.continuous_batching:
        violations.append("continuous_batching disabled: head-of-line blocking risks tail latency")
    if config.observed_ttft_ms > config.ttft_sla_ms:
        violations.append(f"TTFT SLA exceeded: {config.observed_ttft_ms}ms > {config.ttft_sla_ms}ms")
    if config.observed_tpot_ms > config.tpot_sla_ms:
        violations.append(f"TPOT SLA exceeded: {config.observed_tpot_ms}ms > {config.tpot_sla_ms}ms")

    if runtime_probe is not None:
        try:
            probe_out = runtime_probe(config)
        except Exception as exc:
            raise InferenceLabError(_redact(f"Runtime probe failed: {exc}")) from exc
        if not isinstance(probe_out, dict) or "healthy" not in probe_out:
            raise InferenceLabError("Malformed runtime_probe response")
        if not probe_out["healthy"]:
            violations.append(_redact(str(probe_out.get("reason") or "runtime_probe marked unhealthy")))

    return ServingLabReport(
        model_name=config.model_name,
        kv_cache_bytes_per_token=kv_per_tok,
        max_concurrent_tokens=max_tokens,
        required_concurrent_tokens=required_tokens,
        deployable=len(violations) == 0,
        violations=violations,
    )


def run_inference_lab_suite() -> Dict[str, int]:
    """Compare weight-only sizing baseline against full KV-cache & latency SLA checks across 12 cases."""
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
    cases = [
        (ServingLabConfig(**base), True),
        (ServingLabConfig(**{**base, "model_name": "qwen-14b-int8", "model_weights_gb": 16.0, "gpu_vram_gb": 48.0}), True),
        (ServingLabConfig(**{**base, "target_concurrent_seqs": 24, "enable_prefix_caching": True}), True),
        (ServingLabConfig(**{**base, "observed_ttft_ms": 250.0, "observed_tpot_ms": 30.0}), True),
        (ServingLabConfig(**{**base, "kv_dtype_bytes": 2, "target_concurrent_seqs": 10}), True),
        (ServingLabConfig(**{**base, "model_weights_gb": 22.0, "gpu_vram_gb": 24.0}), False),
        (ServingLabConfig(**{**base, "model_weights_gb": 14.0, "kv_dtype_bytes": 2, "target_concurrent_seqs": 64, "enable_prefix_caching": False}), False),
        (ServingLabConfig(**{**base, "continuous_batching": False}), False),
        (ServingLabConfig(**{**base, "observed_ttft_ms": 420.0}), False),
        (ServingLabConfig(**{**base, "observed_tpot_ms": 55.0}), False),
        (ServingLabConfig(**{**base, "max_model_len": 32768, "target_concurrent_seqs": 16, "kv_dtype_bytes": 2}), False),
        (ServingLabConfig(**{**base, "gpu_memory_utilization": 0.5, "model_weights_gb": 13.0}), False),
    ]

    naive_matched = 0
    governed_matched = 0
    deployable_count = 0
    blocked_count = 0

    for cfg, expected in cases:
        naive_deployable = cfg.model_weights_gb <= cfg.gpu_vram_gb
        if naive_deployable == expected:
            naive_matched += 1
        rep = evaluate_vllm_serving_config(cfg)
        if rep.deployable:
            deployable_count += 1
        else:
            blocked_count += 1
        if rep.deployable == expected:
            governed_matched += 1

    return {
        "total_cases": len(cases),
        "deployable_count": deployable_count,
        "blocked_count": blocked_count,
        "naive_matched": naive_matched,
        "governed_matched": governed_matched,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run vLLM KV-cache and serving SLA lab benchmark")
    ap.add_argument("--eval", action="store_true", help="Print JSON summary")
    ap.parse_args()
    print(json.dumps(run_inference_lab_suite()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
