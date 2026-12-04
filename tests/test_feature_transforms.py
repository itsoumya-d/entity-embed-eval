import math
from fastapi.testclient import TestClient
import pytest

from entity_embed_eval import (
    DEFAULT_FEATURE_SCHEMA,
    EVAL_FEATURE_CASES,
    FeatureSchemaSpec,
    FeatureTransformError,
    ServingDeploymentConfig,
    run_feature_parity_eval,
    transform_feature_row,
    transform_training_batch,
    validate_serving_config,
)
from entity_embed_eval.service import app


def test_shared_training_serving_parity_and_fastapi() -> None:
    rows = [
        {"weight_kg": 4.2, "distance_km": 18.0, "tier": "express"},
        {"weight_kg": 1.5, "distance_km": 5.0, "tier": "standard"},
    ]
    batch_vecs, digest = transform_training_batch(rows, DEFAULT_FEATURE_SCHEMA)
    client = TestClient(app)
    resp = client.post("/features/transform", json={"rows": [rows[0]]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["schema_fingerprint"] == digest
    assert body["vectors"][0] == pytest.approx(batch_vecs[0], abs=1e-12)

    cfg = ServingDeploymentConfig(
        region="asia-southeast1",
        allowed_regions=("asia-southeast1",),
        min_replicas=2,
        max_replicas=10,
        traffic_splits={"champion": 90, "canary": 10},
    )
    validate_serving_config(cfg)

    baseline_score, shared_score, total = run_feature_parity_eval(EVAL_FEATURE_CASES)
    assert total == 12
    assert baseline_score == 0
    assert shared_score == 12


def test_empty_batch_and_missing_schema_raises() -> None:
    with pytest.raises(FeatureTransformError, match="rows"):
        transform_training_batch([], DEFAULT_FEATURE_SCHEMA)
    with pytest.raises(FeatureTransformError, match="schema"):
        transform_feature_row({"weight_kg": 1.0}, FeatureSchemaSpec("empty", (), ()))


def test_malformed_feature_values_and_endpoint_config_rejected() -> None:
    with pytest.raises(FeatureTransformError, match="finite numeric"):
        transform_feature_row(
            {"weight_kg": float("nan"), "distance_km": 5.0, "tier": "express"},
            DEFAULT_FEATURE_SCHEMA,
        )
    client = TestClient(app)
    bad_resp = client.post("/features/transform", json={"rows": [{"weight_kg": "oops"}]})
    assert bad_resp.status_code == 422

    with pytest.raises(FeatureTransformError, match="region"):
        validate_serving_config(
            ServingDeploymentConfig(
                region="us-central1",
                allowed_regions=("asia-southeast1",),
                min_replicas=1,
                max_replicas=4,
                traffic_splits={"champion": 100},
            )
        )
    with pytest.raises(FeatureTransformError, match="traffic_splits"):
        validate_serving_config(
            ServingDeploymentConfig(
                region="asia-southeast1",
                allowed_regions=("asia-southeast1",),
                min_replicas=1,
                max_replicas=4,
                traffic_splits={"champion": 70, "canary": 20},
            )
        )


def test_min_max_clipping_and_replica_boundaries() -> None:
    at_bound = transform_feature_row(
        {"weight_kg": 100.0, "distance_km": 0.0, "tier": "express"},
        DEFAULT_FEATURE_SCHEMA,
    )
    above_bound = transform_feature_row(
        {"weight_kg": 250.0, "distance_km": 0.0, "tier": "express"},
        DEFAULT_FEATURE_SCHEMA,
    )
    assert at_bound == pytest.approx(above_bound, abs=1e-12)

    equal_replicas = ServingDeploymentConfig(
        region="asia-southeast1",
        allowed_regions=("asia-southeast1",),
        min_replicas=2,
        max_replicas=2,
        traffic_splits={"champion": 100},
    )
    validate_serving_config(equal_replicas)
    with pytest.raises(FeatureTransformError, match="replicas"):
        validate_serving_config(
            ServingDeploymentConfig(
                region="asia-southeast1",
                allowed_regions=("asia-southeast1",),
                min_replicas=3,
                max_replicas=2,
                traffic_splits={"champion": 100},
            )
        )


def test_feature_store_loader_timeout_wrapped() -> None:
    def broken_store(_entity_id: str) -> dict:
        raise TimeoutError("feature store timed out")

    with pytest.raises(FeatureTransformError, match="feature store lookup failed"):
        transform_feature_row(
            {"entity_id": "pkg-99"},
            DEFAULT_FEATURE_SCHEMA,
            enrichment_loader=broken_store,
        )


def test_training_serving_skew_and_l2_invariants() -> None:
    sample = [
        {"weight_kg": 2.5, "distance_km": 12.0, "tier": "priority"},
        {"weight_kg": 9.8, "distance_km": 42.0, "tier": "standard"},
    ]
    vecs_a, digest_a = transform_training_batch(sample, DEFAULT_FEATURE_SCHEMA)
    vecs_b, digest_b = transform_training_batch(sample, DEFAULT_FEATURE_SCHEMA)
    assert digest_a == digest_b
    assert len(vecs_a) == len(sample)
    for row, vec in zip(sample, vecs_a):
        assert vec == pytest.approx(transform_feature_row(row, DEFAULT_FEATURE_SCHEMA), abs=1e-12)
        norm = math.sqrt(sum(v * v for v in vec))
        assert abs(norm - 1.0) < 1e-6
