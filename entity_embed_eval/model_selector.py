"""Offline eval gate for comparing prompt/model candidates before promotion."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

from .core import Entity, RepresentationEngine
from .evaluation import BenchmarkResult, RelevancePair, evaluate_embeddings


@dataclass(frozen=True)
class CandidateSpec:
    """Typed model and prompt variant evaluated on golden relevance pairs."""

    name: str
    dim: int = 64
    calibrated: bool = True
    similarity_threshold: float = 0.35
    prompt_prefix: str = ""
    engine_factory: Optional[Callable[[], RepresentationEngine]] = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Candidate name cannot be empty")
        if self.dim <= 0:
            raise ValueError(f"Candidate '{self.name}' dim must be positive, got {self.dim}")
        if not (0.0 <= self.similarity_threshold <= 1.0):
            raise ValueError(
                f"Candidate '{self.name}' similarity_threshold must be in [0.0, 1.0], got {self.similarity_threshold}"
            )


@dataclass(frozen=True)
class EvalGatePolicy:
    """Minimum quality thresholds a candidate must pass to beat baseline."""

    min_f1: float = 0.70
    min_precision: float = 0.70
    min_margin: float = 0.05
    min_f1_lift: float = 0.001

    def __post_init__(self) -> None:
        for name, val in (
            ("min_f1", self.min_f1),
            ("min_precision", self.min_precision),
        ):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")


@dataclass(frozen=True)
class CandidateEvaluation:
    """Measured offline benchmark scores and gate pass/fail reasons for one variant."""

    name: str
    metrics: BenchmarkResult
    margin: float
    passed_gates: bool
    f1_lift: float
    precision_lift: float
    reasons: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class SelectionDecision:
    """Deterministic promotion decision comparing incumbent baseline vs candidates."""

    winner: str
    promoted: bool
    baseline: CandidateEvaluation
    evaluations: List[CandidateEvaluation]


def load_eval_suite(path: Union[str, Path]) -> List[RelevancePair]:
    """Load golden RelevancePair test cases from a JSON fixture file."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Eval suite file not found: {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed eval suite JSON in {target}: {exc}") from exc

    if not isinstance(raw, list) or not raw:
        raise ValueError("Eval suite JSON must be a non-empty list of relevance pairs")

    pairs: List[RelevancePair] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Pair index {idx} must be an object")
        try:
            ea = item["entity_a"]
            eb = item["entity_b"]
            pairs.append(
                RelevancePair(
                    entity_a=Entity(
                        id=str(ea["id"]),
                        text=str(ea["text"]),
                        entity_type=str(ea.get("entity_type", "post")),
                        tags=list(ea.get("tags", [])),
                    ),
                    entity_b=Entity(
                        id=str(eb["id"]),
                        text=str(eb["text"]),
                        entity_type=str(eb.get("entity_type", "ad")),
                        tags=list(eb.get("tags", [])),
                    ),
                    is_relevant=bool(item["is_relevant"]),
                    category=str(item.get("category", "general")),
                )
            )
        except KeyError as exc:
            raise ValueError(f"Pair index {idx} missing required field {exc}") from exc
    return pairs


def _apply_prompt_prefix(pairs: Sequence[RelevancePair], prefix: str) -> List[RelevancePair]:
    clean = prefix.strip()
    if not clean:
        return list(pairs)
    return [
        RelevancePair(
            entity_a=Entity(
                id=p.entity_a.id,
                text=f"{clean} {p.entity_a.text}",
                entity_type=p.entity_a.entity_type,
                tags=list(p.entity_a.tags),
            ),
            entity_b=p.entity_b,
            is_relevant=p.is_relevant,
            category=p.category,
        )
        for p in pairs
    ]


def _score_candidate(
    spec: CandidateSpec,
    pairs: Sequence[RelevancePair],
    policy: EvalGatePolicy,
    baseline_metrics: Optional[BenchmarkResult],
) -> CandidateEvaluation:
    scoped_pairs = _apply_prompt_prefix(pairs, spec.prompt_prefix)
    try:
        engine = (
            spec.engine_factory()
            if spec.engine_factory is not None
            else RepresentationEngine(dim=spec.dim, calibrated=spec.calibrated)
        )
        metrics = evaluate_embeddings(engine, scoped_pairs, similarity_threshold=spec.similarity_threshold)
    except Exception as exc:
        raise RuntimeError(f"Evaluation failed for candidate '{spec.name}': {exc}") from exc

    margin = round(metrics.mean_positive_sim - metrics.mean_negative_sim, 4)
    reasons: List[str] = []
    if metrics.f1_score < policy.min_f1:
        reasons.append(f"f1 {metrics.f1_score:.4f} < min_f1 {policy.min_f1:.4f}")
    if metrics.precision < policy.min_precision:
        reasons.append(f"precision {metrics.precision:.4f} < min_precision {policy.min_precision:.4f}")
    if margin < policy.min_margin:
        reasons.append(f"margin {margin:.4f} < min_margin {policy.min_margin:.4f}")

    base_f1 = baseline_metrics.f1_score if baseline_metrics is not None else metrics.f1_score
    base_prec = baseline_metrics.precision if baseline_metrics is not None else metrics.precision
    f1_lift = round(metrics.f1_score - base_f1, 4)
    prec_lift = round(metrics.precision - base_prec, 4)

    return CandidateEvaluation(
        name=spec.name,
        metrics=metrics,
        margin=margin,
        passed_gates=len(reasons) == 0,
        f1_lift=f1_lift,
        precision_lift=prec_lift,
        reasons=reasons,
    )


def select_best_variant(
    baseline: CandidateSpec,
    candidates: Sequence[CandidateSpec],
    pairs: Sequence[RelevancePair],
    policy: Optional[EvalGatePolicy] = None,
) -> SelectionDecision:
    """Evaluate baseline and candidate model/prompt variants and promote best passing improvement."""
    if not pairs:
        raise ValueError("Evaluation pairs cannot be empty")
    if not candidates:
        raise ValueError("Candidates list cannot be empty")

    seen: Dict[str, CandidateSpec] = {baseline.name: baseline}
    for c in candidates:
        if c.name in seen:
            raise ValueError(f"Duplicate candidate name '{c.name}'")
        seen[c.name] = c

    active_policy = policy if policy is not None else EvalGatePolicy()
    base_eval = _score_candidate(baseline, pairs, active_policy, baseline_metrics=None)
    evals = [_score_candidate(c, pairs, active_policy, baseline_metrics=base_eval.metrics) for c in candidates]

    eligible = [
        ev
        for ev in evals
        if ev.passed_gates and ev.f1_lift >= active_policy.min_f1_lift and ev.precision_lift >= 0.0
    ]
    if not eligible:
        return SelectionDecision(
            winner=baseline.name,
            promoted=False,
            baseline=base_eval,
            evaluations=evals,
        )

    best = sorted(eligible, key=lambda ev: (-ev.metrics.f1_score, -ev.metrics.precision, -ev.margin, ev.name))[0]
    return SelectionDecision(
        winner=best.name,
        promoted=True,
        baseline=base_eval,
        evaluations=evals,
    )
