"""Post-compression model quantization, magnitude pruning, and low-rank residual healing."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .core import Entity, RepresentationEngine, cosine_similarity
from .evaluation import RelevancePair

SUPPORTED_BITS = (2, 3, 4, 8)
_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{8,}|(?:api[_-]?key|token|secret|password)\s*[=:]\s*\S+)",
    re.IGNORECASE,
)


class CompressionHealingError(ValueError):
    """Raised when compression inputs, bit budgets, or calibration probes fail."""


@dataclass(frozen=True)
class CompressionConfig:
    """Configuration for quantization, pruning, and low-rank residual healing."""

    bits: int = 3
    prune_ratio: float = 0.55
    healing_rank: int = 2
    outlier_percentile: float = 0.96
    similarity_threshold: float = 0.45
    power_iterations: int = 12


@dataclass(frozen=True)
class CompressedMatrixResult:
    """Naive and healed vectors together with measured byte budgets and cosine drift."""

    naive_vectors: Tuple[Tuple[float, ...], ...]
    healed_vectors: Tuple[Tuple[float, ...], ...]
    fp32_bytes: int
    naive_bytes: int
    compressed_bytes: int
    mean_naive_cosine_fidelity: float
    mean_healed_cosine_fidelity: float


@dataclass(frozen=True)
class CompressionEvalSummary:
    """End-to-end compression vs healing accuracy, F1, and byte footprint report."""

    total_pairs: int
    fp32_accuracy: float
    naive_accuracy: float
    healed_accuracy: float
    naive_f1: float
    healed_f1: float
    fp32_bytes: int
    healed_bytes: int
    compression_ratio: float
    mean_naive_cosine_fidelity: float
    mean_healed_cosine_fidelity: float
    probe_metadata: Dict[str, str] = field(default_factory=dict)


def _redact(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


def _validate_inputs(vectors: Sequence[Sequence[float]], cfg: CompressionConfig) -> List[List[float]]:
    if not vectors:
        raise CompressionHealingError("vectors must not be empty")
    if cfg.bits not in SUPPORTED_BITS:
        raise CompressionHealingError(f"bits must be one of {SUPPORTED_BITS}, got {cfg.bits}")
    if not 0.0 <= cfg.prune_ratio < 1.0:
        raise CompressionHealingError(f"prune_ratio must be in [0.0, 1.0), got {cfg.prune_ratio}")
    if cfg.healing_rank < 0:
        raise CompressionHealingError(f"healing_rank must be >= 0, got {cfg.healing_rank}")
    if not 0.5 <= cfg.outlier_percentile <= 1.0:
        raise CompressionHealingError(f"outlier_percentile must be in [0.5, 1.0], got {cfg.outlier_percentile}")

    dim = len(vectors[0])
    if dim == 0:
        raise CompressionHealingError("vector dimension must be positive")
    cleaned: List[List[float]] = []
    for row_idx, row in enumerate(vectors):
        if len(row) != dim:
            raise CompressionHealingError(f"dimension mismatch at row {row_idx}: expected {dim}, got {len(row)}")
        vals: List[float] = []
        for col_idx, val in enumerate(row):
            fval = float(val)
            if not math.isfinite(fval):
                raise CompressionHealingError(f"non-finite value at row {row_idx}, col {col_idx}")
            vals.append(fval)
        cleaned.append(vals)
    return cleaned


def _l2_normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [0.0] * len(vec)
    return [v / norm for v in vec]


def _quantize_naive_row(row: Sequence[float], bits: int, prune_ratio: float, global_max_abs: float) -> List[float]:
    qmax = (1 << (bits - 1)) - 1
    step = (global_max_abs / qmax) if (global_max_abs > 0.0 and qmax > 0) else 1.0
    mags = sorted(abs(v) for v in row)
    cutoff = mags[min(int(len(row) * prune_ratio), len(row) - 1)] if prune_ratio > 0.0 else -1.0
    out: List[float] = []
    for val in row:
        if prune_ratio > 0.0 and abs(val) <= cutoff:
            out.append(0.0)
        else:
            q = max(-qmax, min(qmax, int(round(val / step))))
            out.append(q * step)
    return out


def _quantize_clipped_row(row: Sequence[float], bits: int, outlier_percentile: float) -> List[float]:
    qmax = (1 << (bits - 1)) - 1
    abs_sorted = sorted(abs(v) for v in row)
    pct_idx = min(int(math.floor(outlier_percentile * (len(abs_sorted) - 1))), len(abs_sorted) - 1)
    clip_bound = abs_sorted[pct_idx] or max(abs_sorted) or 1.0
    step = clip_bound / qmax if qmax > 0 else 1.0
    out: List[float] = []
    for val in row:
        clipped = max(-clip_bound, min(clip_bound, val))
        q = max(-qmax, min(qmax, int(round(clipped / step))))
        out.append(q * step)
    return out


def _low_rank_residual_heal(
    residuals: List[List[float]],
    quantized: List[List[float]],
    rank: int,
    power_iters: int,
) -> List[List[float]]:
    if rank <= 0 or not residuals:
        return [_l2_normalize(row) for row in quantized]
    n_rows, dim = len(residuals), len(residuals[0])
    eff_rank = min(rank, n_rows, dim)
    working = [list(r) for r in residuals]
    recovered = [list(r) for r in quantized]

    for comp_idx in range(eff_rank):
        basis = [1.0 if j == (comp_idx % dim) else 0.0 for j in range(dim)]
        for _ in range(max(4, power_iters)):
            # Compute v_next = working^T @ (working @ basis) deterministically.
            proj = [sum(row[j] * basis[j] for j in range(dim)) for row in working]
            v_next = [0.0] * dim
            for i, p_val in enumerate(proj):
                if p_val == 0.0:
                    continue
                row = working[i]
                for j in range(dim):
                    v_next[j] += row[j] * p_val
            basis = _l2_normalize(v_next)
            if sum(x * x for x in basis) == 0.0:
                break
        if sum(x * x for x in basis) == 0.0:
            break
        coeffs = [sum(row[j] * basis[j] for j in range(dim)) for row in working]
        for i, c in enumerate(coeffs):
            for j in range(dim):
                delta = c * basis[j]
                recovered[i][j] += delta
                working[i][j] -= delta

    return [_l2_normalize(row) for row in recovered]


def compress_and_heal_vectors(
    vectors: Sequence[Sequence[float]],
    config: CompressionConfig = CompressionConfig(),
) -> CompressedMatrixResult:
    """Apply baseline naive quantization+pruning alongside clipped+low-rank residual healing."""
    rows = _validate_inputs(vectors, config)
    n_rows, dim = len(rows), len(rows[0])
    global_max = max(max(abs(v) for v in row) for row in rows) or 1.0

    naive_raw = [_quantize_naive_row(r, config.bits, config.prune_ratio, global_max) for r in rows]
    clipped_base = [_quantize_clipped_row(r, config.bits, config.outlier_percentile) for r in rows]
    residuals = [[rows[i][j] - clipped_base[i][j] for j in range(dim)] for i in range(n_rows)]
    healed_rows = _low_rank_residual_heal(residuals, clipped_base, config.healing_rank, config.power_iterations)

    fp32_bytes = n_rows * dim * 4
    packed_base_bytes = math.ceil((n_rows * dim * config.bits) / 8)
    adapter_bytes = min(config.healing_rank, n_rows, dim) * (n_rows + dim) * 2
    compressed_bytes = min(fp32_bytes, packed_base_bytes + adapter_bytes)

    naive_fids = [cosine_similarity(rows[i], naive_raw[i]) for i in range(n_rows)]
    healed_fids = [cosine_similarity(rows[i], healed_rows[i]) for i in range(n_rows)]

    return CompressedMatrixResult(
        naive_vectors=tuple(tuple(r) for r in naive_raw),
        healed_vectors=tuple(tuple(r) for r in healed_rows),
        fp32_bytes=fp32_bytes,
        naive_bytes=packed_base_bytes,
        compressed_bytes=compressed_bytes,
        mean_naive_cosine_fidelity=round(sum(naive_fids) / n_rows, 4),
        mean_healed_cosine_fidelity=round(sum(healed_fids) / n_rows, 4),
    )


def _score_pairs(
    vecs: Sequence[Sequence[float]],
    labels: Sequence[bool],
    threshold: float,
) -> Tuple[float, float]:
    tp = fp = fn = tn = 0
    for idx, is_rel in enumerate(labels):
        sim = cosine_similarity(list(vecs[2 * idx]), list(vecs[2 * idx + 1]))
        pred = sim >= threshold
        if pred and is_rel:
            tp += 1
        elif pred and not is_rel:
            fp += 1
        elif not pred and is_rel:
            fn += 1
        else:
            tn += 1
    total = len(labels)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return round(acc, 4), round(f1, 4)


def evaluate_compression_and_healing(
    engine: RepresentationEngine,
    pairs: Sequence[RelevancePair],
    config: CompressionConfig = CompressionConfig(),
    calibration_probe: Optional[Callable[[Mapping[str, object]], Mapping[str, object]]] = None,
) -> CompressionEvalSummary:
    """Measure pair accuracy and F1 before and after quantization and residual healing."""
    if not pairs:
        raise CompressionHealingError("pairs dataset must not be empty")

    probe_meta: Dict[str, str] = {}
    if calibration_probe is not None:
        try:
            reply = calibration_probe({"bits": config.bits, "pairs": len(pairs), "rank": config.healing_rank})
        except Exception as exc:
            raise CompressionHealingError(f"calibration probe failed: {_redact(str(exc))}") from exc
        if not isinstance(reply, Mapping) or reply.get("ok") is False:
            raise CompressionHealingError("calibration probe returned invalid calibration response")
        probe_meta = {str(k): _redact(str(v)) for k, v in reply.items() if k != "ok"}

    fp_vecs: List[List[float]] = []
    labels: List[bool] = []
    for pair in pairs:
        fp_vecs.append(engine.embed(pair.entity_a))
        fp_vecs.append(engine.embed(pair.entity_b))
        labels.append(pair.is_relevant)

    matrix_res = compress_and_heal_vectors(fp_vecs, config)
    fp_acc, _ = _score_pairs(fp_vecs, labels, config.similarity_threshold)
    naive_acc, naive_f1 = _score_pairs(matrix_res.naive_vectors, labels, config.similarity_threshold)
    healed_acc, healed_f1 = _score_pairs(matrix_res.healed_vectors, labels, config.similarity_threshold)
    ratio = round(matrix_res.fp32_bytes / max(matrix_res.compressed_bytes, 1), 2)

    return CompressionEvalSummary(
        total_pairs=len(pairs),
        fp32_accuracy=fp_acc,
        naive_accuracy=naive_acc,
        healed_accuracy=healed_acc,
        naive_f1=naive_f1,
        healed_f1=healed_f1,
        fp32_bytes=matrix_res.fp32_bytes,
        healed_bytes=matrix_res.compressed_bytes,
        compression_ratio=ratio,
        mean_naive_cosine_fidelity=matrix_res.mean_naive_cosine_fidelity,
        mean_healed_cosine_fidelity=matrix_res.mean_healed_cosine_fidelity,
        probe_metadata=probe_meta,
    )


def get_default_compression_eval_pairs() -> List[RelevancePair]:
    """Fixed 12-pair outlier-heavy eval fixture showing naive compression collapse vs healing."""
    return [
        RelevancePair(Entity("p1", "quantized kv kv kv kv throughput latency tuning batching"),
                      Entity("p2", "gpu throughput latency tuning scheduling batching inference"), True, "serving"),
        RelevancePair(Entity("p3", "tensor parallelism gradient gradient gradient gradient allreduce memory"),
                      Entity("p4", "parallelism gradient memory optimization allreduce bucketing"), True, "distributed"),
        RelevancePair(Entity("p5", "pruning calibration matrix matrix matrix matrix svd recovery"),
                      Entity("p6", "residual svd recovery matrix pruning error calibration"), True, "compression"),
        RelevancePair(Entity("p7", "replay deterministic replay replay replay checkpoint workflow"),
                      Entity("p8", "deterministic checkpoint workflow retry state replay"), True, "workflows"),
        RelevancePair(Entity("p9", "embedding normalization index index index index retrieval vector"),
                      Entity("p10", "dense vector retrieval index embedding normalization threshold"), True, "retrieval"),
        RelevancePair(Entity("p11", "schema validation parser parser parser parser rules strict"),
                      Entity("p12", "strict parser validation rules schema diagnostics"), True, "validation"),
        RelevancePair(Entity("n1", "quantized kv kv kv kv throughput latency scheduling"),
                      Entity("n2", "shipping freight customs cargo tariff container"), False, "cross"),
        RelevancePair(Entity("n3", "tensor parallelism gradient gradient gradient allreduce"),
                      Entity("n4", "dental implant ceramic crown prophylaxis hygiene"), False, "cross"),
        RelevancePair(Entity("n5", "pruning calibration matrix matrix matrix recovery"),
                      Entity("n6", "botanical orchard citrus irrigation soil harvest"), False, "cross"),
        RelevancePair(Entity("n7", "replay deterministic replay replay checkpoint workflow"),
                      Entity("n8", "baroque harpsichord fugue counterpoint sonata"), False, "cross"),
        RelevancePair(Entity("n9", "embedding index index index retrieval vector"),
                      Entity("n10", "geology basalt tectonic subduction fault magma"), False, "cross"),
        RelevancePair(Entity("n11", "schema parser parser parser validation rules"),
                      Entity("n12", "alpine mountaineering crampon glacier belay rope"), False, "cross"),
    ]


def run_compression_healing_eval() -> CompressionEvalSummary:
    """Execute the built-in 12-pair compression vs healing evaluation benchmark."""
    engine = RepresentationEngine(dim=64, calibrated=True)
    cfg = CompressionConfig(bits=2, prune_ratio=0.90, healing_rank=6, similarity_threshold=0.38)
    return evaluate_compression_and_healing(engine, get_default_compression_eval_pairs(), cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate post-compression model healing")
    parser.add_argument("--eval", action="store_true", help="Run fixed 12-pair compression eval suite")
    if parser.parse_args().eval:
        res = run_compression_healing_eval()
        print(json.dumps(res.__dict__, indent=2))
        raise SystemExit(0)
    raise SystemExit(2)
