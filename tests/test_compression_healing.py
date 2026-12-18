"""Tests for post-compression quantization, pruning, and low-rank residual healing evaluation."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest

from entity_embed_eval import (
    CompressionConfig,
    CompressionEvalSummary,
    CompressionHealingError,
    Entity,
    RepresentationEngine,
    RelevancePair,
    compress_and_heal_vectors,
    evaluate_compression_and_healing,
    run_compression_healing_eval,
)


def _sample_pairs() -> list[RelevancePair]:
    return [
        RelevancePair(
            Entity("g1", "240hz gaming monitor tactile switches fps response", tags=["gaming"]),
            Entity("g2", "pro gaming monitor 165hz mechanical keyboard hardware", tags=["gaming"]),
            is_relevant=True,
            category="gaming",
        ),
        RelevancePair(
            Entity("c1", "kubernetes kafka streaming microservices cluster devops", tags=["cloud"]),
            Entity("c2", "managed kafka streaming deployment cloud monitoring", tags=["cloud"]),
            is_relevant=True,
            category="cloud",
        ),
        RelevancePair(
            Entity("f1", "etf index portfolio retirement bonds liquidity yield", tags=["finance"]),
            Entity("f2", "diversified retirement portfolio funds low commission", tags=["finance"]),
            is_relevant=True,
            category="finance",
        ),
        RelevancePair(
            Entity("n1", "240hz gaming monitor tactile keyboard", tags=["gaming"]),
            Entity("n2", "retirement etf bonds yield portfolio", tags=["finance"]),
            is_relevant=False,
            category="cross",
        ),
        RelevancePair(
            Entity("n3", "kubernetes cluster streaming devops", tags=["cloud"]),
            Entity("n4", "sourdough starter yeast fermentation baking flour", tags=["food"]),
            is_relevant=False,
            category="cross",
        ),
        RelevancePair(
            Entity("n5", "marathon pacing nutrition gel training", tags=["fitness"]),
            Entity("n6", "car suspension sway bar automotive mechanic", tags=["automotive"]),
            is_relevant=False,
            category="cross",
        ),
    ]


def test_normal_compression_and_healing_recovers_accuracy() -> None:
    """Healed low-bit quantization + pruning recovers accuracy while cutting footprint."""
    engine = RepresentationEngine(dim=64, calibrated=True)
    cfg = CompressionConfig(bits=3, prune_ratio=0.55, healing_rank=2, similarity_threshold=0.45)
    report = evaluate_compression_and_healing(engine, _sample_pairs(), cfg)

    assert isinstance(report.total_pairs, int) and report.total_pairs == 6
    assert report.healed_accuracy >= report.naive_accuracy
    assert report.healed_bytes < report.fp32_bytes
    assert report.compression_ratio > 1.0


def test_empty_input_raises_clear_error() -> None:
    """Empty vector matrices or empty evaluation pair sets raise CompressionHealingError."""
    engine = RepresentationEngine(dim=64, calibrated=True)
    cfg = CompressionConfig(bits=4, prune_ratio=0.3, healing_rank=1)

    with pytest.raises(CompressionHealingError, match="empty"):
        compress_and_heal_vectors([], cfg)
    with pytest.raises(CompressionHealingError, match="empty"):
        evaluate_compression_and_healing(engine, [], cfg)


def test_malformed_inputs_rejected_clearly() -> None:
    """Inconsistent dimensions, non-finite values, or unsupported bit widths fail loudly."""
    with pytest.raises(CompressionHealingError, match="bits"):
        compress_and_heal_vectors([[0.1, 0.2]], CompressionConfig(bits=5))
    with pytest.raises(CompressionHealingError, match="dimension"):
        compress_and_heal_vectors([[0.1, 0.2], [0.1]], CompressionConfig(bits=4))
    with pytest.raises(CompressionHealingError, match="finite"):
        compress_and_heal_vectors([[0.1, float("nan")]], CompressionConfig(bits=4))


def test_boundary_values_and_rank_zero_behavior() -> None:
    """Exact boundary settings (prune_ratio=0.0, bits=2, rank=0) execute deterministically."""
    vectors = [[0.8, 0.6, 0.0, 0.0], [0.0, 0.0, 0.6, 0.8]]
    out = compress_and_heal_vectors(
        vectors,
        CompressionConfig(bits=2, prune_ratio=0.0, healing_rank=0, outlier_percentile=1.0),
    )
    assert len(out.healed_vectors) == 2
    assert len(out.naive_vectors) == 2
    assert out.compressed_bytes <= out.fp32_bytes

    with pytest.raises(CompressionHealingError, match="prune_ratio"):
        compress_and_heal_vectors(vectors, CompressionConfig(bits=4, prune_ratio=1.0))


def test_dependency_probe_failure_redacts_secrets_and_fails_clearly() -> None:
    """Upstream calibration backend timeouts or bad responses fail cleanly with redacted secrets."""
    engine = RepresentationEngine(dim=64, calibrated=True)
    cfg = CompressionConfig(bits=4, prune_ratio=0.3, healing_rank=1)

    def _failing_probe(_payload: dict[str, object]) -> dict[str, object]:
        raise TimeoutError("calibration RPC timed out token=sk-secret-abc123456")

    with pytest.raises(CompressionHealingError) as exc_info:
        evaluate_compression_and_healing(engine, _sample_pairs(), cfg, calibration_probe=_failing_probe)
    msg = str(exc_info.value)
    assert "calibration probe failed" in msg.lower()
    assert "sk-secret-abc123456" not in msg
    assert "[REDACTED]" in msg

    def _malformed_probe(_payload: dict[str, object]) -> dict[str, object]:
        return {"ok": False}

    with pytest.raises(CompressionHealingError, match="invalid"):
        evaluate_compression_and_healing(engine, _sample_pairs(), cfg, calibration_probe=_malformed_probe)


def test_invariant_unit_norms_and_eval_cli_improvement() -> None:
    """Non-zero healed vectors preserve L2 unit norm and CLI eval reports healed lift."""
    summary = run_compression_healing_eval()
    assert isinstance(summary, CompressionEvalSummary)
    assert summary.total_pairs >= 10
    assert summary.healed_accuracy > summary.naive_accuracy
    assert summary.compression_ratio >= 2.0

    vectors = [RepresentationEngine(dim=64).embed(p.entity_a) for p in _sample_pairs()]
    res = compress_and_heal_vectors(vectors, CompressionConfig(bits=4, prune_ratio=0.4, healing_rank=2))
    for vec in res.healed_vectors:
        norm = math.sqrt(sum(v * v for v in vec))
        assert math.isclose(norm, 1.0, abs_tol=1e-5)

    proc = subprocess.run(
        [sys.executable, "-m", "entity_embed_eval.compression_healing", "--eval"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["healed_accuracy"] > parsed["naive_accuracy"]
