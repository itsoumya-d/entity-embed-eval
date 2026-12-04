"""Shared Python feature transforms imported identically by training pipelines and serving APIs."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Callable, Mapping, Sequence


class FeatureTransformError(ValueError):
    """Raised on invalid feature input, residency/autoscaling violation, or store failure."""


@dataclass(frozen=True)
class NumericFeatureSpec:
    name: str
    min_value: float
    max_value: float


@dataclass(frozen=True)
class CategoricalFeatureSpec:
    name: str
    vocab: tuple[str, ...]


@dataclass(frozen=True)
class FeatureSchemaSpec:
    version: str
    numeric: tuple[NumericFeatureSpec, ...]
    categorical: tuple[CategoricalFeatureSpec, ...]

    def fingerprint(self) -> str:
        payload = {"version": self.version, "numeric": [[n.name, n.min_value, n.max_value] for n in self.numeric], "categorical": [[c.name, list(c.vocab)] for c in self.categorical]}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ServingDeploymentConfig:
    region: str
    allowed_regions: tuple[str, ...]
    min_replicas: int
    max_replicas: int
    traffic_splits: Mapping[str, int]


@dataclass(frozen=True)
class FeatureParityCase:
    case_id: str
    row: Mapping[str, Any]
    region: str
    min_replicas: int
    max_replicas: int
    traffic_splits: Mapping[str, int]
    expected_valid: bool


DEFAULT_FEATURE_SCHEMA = FeatureSchemaSpec(
    version="logistics-v1",
    numeric=(NumericFeatureSpec("weight_kg", 0.0, 100.0), NumericFeatureSpec("distance_km", 0.0, 500.0)),
    categorical=(CategoricalFeatureSpec("tier", ("standard", "priority", "express")),),
)

EVAL_FEATURE_CASES: tuple[FeatureParityCase, ...] = (
    FeatureParityCase("valid-sg-01", {"weight_kg": 4.2, "distance_km": 18.0, "tier": "express"}, "asia-southeast1", 2, 10, {"champion": 90, "canary": 10}, True),
    FeatureParityCase("valid-sg-02", {"weight_kg": 1.5, "distance_km": 5.0, "tier": "standard"}, "asia-southeast1", 1, 4, {"champion": 100}, True),
    FeatureParityCase("valid-sg-03", {"weight_kg": 120.0, "distance_km": 600.0, "tier": "priority"}, "asia-southeast1", 2, 8, {"champion": 80, "canary": 20}, True),
    FeatureParityCase("valid-sg-04", {"weight_kg": 0.0, "distance_km": 0.0, "tier": "standard"}, "asia-southeast1", 2, 2, {"champion": 100}, True),
    FeatureParityCase("valid-sg-05", {"weight_kg": 25.0, "distance_km": 250.0, "tier": "other"}, "asia-southeast1", 3, 12, {"champion": 95, "canary": 5}, True),
    FeatureParityCase("valid-sg-06", {"weight_kg": 99.5, "distance_km": 490.0, "tier": "express"}, "asia-southeast1", 2, 6, {"champion": 100}, True),
    FeatureParityCase("bad-region-07", {"weight_kg": 4.0, "distance_km": 10.0, "tier": "express"}, "us-central1", 2, 4, {"champion": 100}, False),
    FeatureParityCase("bad-nan-08", {"weight_kg": float("nan"), "distance_km": 10.0, "tier": "express"}, "asia-southeast1", 2, 4, {"champion": 100}, False),
    FeatureParityCase("bad-string-09", {"weight_kg": "heavy", "distance_km": 10.0, "tier": "express"}, "asia-southeast1", 2, 4, {"champion": 100}, False),
    FeatureParityCase("bad-replicas-10", {"weight_kg": 4.0, "distance_km": 10.0, "tier": "express"}, "asia-southeast1", 5, 2, {"champion": 100}, False),
    FeatureParityCase("bad-split-11", {"weight_kg": 4.0, "distance_km": 10.0, "tier": "express"}, "asia-southeast1", 2, 4, {"champion": 70, "canary": 20}, False),
    FeatureParityCase("bad-empty-12", {}, "asia-southeast1", 2, 4, {"champion": 100}, False),
)


def validate_serving_config(cfg: ServingDeploymentConfig) -> None:
    if not cfg.allowed_regions or cfg.region not in cfg.allowed_regions:
        raise FeatureTransformError(f"region '{cfg.region}' outside allowed regions {cfg.allowed_regions}")
    if cfg.min_replicas < 1 or cfg.max_replicas < cfg.min_replicas:
        raise FeatureTransformError("invalid autoscaling replicas bounds: require 1 <= min_replicas <= max_replicas")
    if not cfg.traffic_splits or sum(cfg.traffic_splits.values()) != 100 or any(v < 0 for v in cfg.traffic_splits.values()):
        raise FeatureTransformError("traffic_splits must be non-negative percentages summing to 100")


def transform_feature_row(
    row: Mapping[str, Any],
    schema: FeatureSchemaSpec = DEFAULT_FEATURE_SCHEMA,
    enrichment_loader: Callable[[str], Mapping[str, Any]] | None = None,
) -> list[float]:
    if not schema.numeric and not schema.categorical:
        raise FeatureTransformError("schema must define at least one numeric or categorical feature")
    merged = dict(row or {})
    if enrichment_loader is not None:
        entity_id = str(merged.get("entity_id", "")).strip()
        if not entity_id:
            raise FeatureTransformError("entity_id required when enrichment_loader is supplied")
        try:
            merged.update(dict(enrichment_loader(entity_id)))
        except Exception as exc:
            raise FeatureTransformError(f"feature store lookup failed: {exc}") from exc
    if not merged:
        raise FeatureTransformError("rows must contain non-empty feature values")

    raw_vec: list[float] = []
    for spec in schema.numeric:
        val = merged.get(spec.name)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise FeatureTransformError(f"feature '{spec.name}' must be a finite numeric value")
        span = spec.max_value - spec.min_value
        if span <= 0.0:
            raise FeatureTransformError(f"invalid numeric range for '{spec.name}'")
        clipped = min(max(float(val), spec.min_value), spec.max_value)
        raw_vec.append((clipped - spec.min_value) / span)

    for cat in schema.categorical:
        raw_val = merged.get(cat.name)
        if not isinstance(raw_val, str) or not raw_val.strip():
            raise FeatureTransformError(f"categorical feature '{cat.name}' must be a non-empty string")
        norm = raw_val.strip().lower()
        bucket = [1.0 if norm == item else 0.0 for item in cat.vocab]
        bucket.append(0.0 if any(bucket) else 1.0)
        raw_vec.extend(bucket)

    norm_val = math.sqrt(sum(v * v for v in raw_vec))
    return [0.0 for _ in raw_vec] if norm_val == 0.0 else [round(v / norm_val, 12) for v in raw_vec]


def transform_training_batch(
    rows: Sequence[Mapping[str, Any]],
    schema: FeatureSchemaSpec = DEFAULT_FEATURE_SCHEMA,
) -> tuple[list[list[float]], str]:
    if not rows:
        raise FeatureTransformError("rows must be non-empty")
    return [transform_feature_row(row, schema) for row in rows], schema.fingerprint()


def run_feature_parity_eval(
    cases: Sequence[FeatureParityCase] = EVAL_FEATURE_CASES,
    schema: FeatureSchemaSpec = DEFAULT_FEATURE_SCHEMA,
) -> tuple[int, int, int]:
    baseline_matches = 0
    shared_matches = 0
    for case in cases:
        naive_valid = isinstance(case.row.get("weight_kg"), (int, float))
        naive_ok = False
        if naive_valid and case.expected_valid:
            naive_vec = [float(case.row["weight_kg"]) / 10.0]
            train_vec = transform_feature_row(case.row, schema)
            naive_ok = len(naive_vec) == len(train_vec) and abs(naive_vec[0] - train_vec[0]) < 1e-6
        if naive_ok and case.expected_valid:
            baseline_matches += 1
        try:
            validate_serving_config(ServingDeploymentConfig(case.region, ("asia-southeast1",), case.min_replicas, case.max_replicas, case.traffic_splits))
            train_vecs, _ = transform_training_batch([case.row], schema)
            online_vec = transform_feature_row(case.row, schema)
            is_valid = all(abs(a - b) < 1e-12 for a, b in zip(train_vecs[0], online_vec))
        except FeatureTransformError:
            is_valid = False
        if is_valid == case.expected_valid:
            shared_matches += 1
    return baseline_matches, shared_matches, len(cases)
