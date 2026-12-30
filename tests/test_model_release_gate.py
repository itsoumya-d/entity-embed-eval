from __future__ import annotations

import json
from pathlib import Path
import pytest

from entity_embed_eval.model_release_gate import (
    ModelReleaseError,
    ModelReleaseSpec,
    evaluate_model_release,
    evaluate_release_file,
    run_model_release_eval,
)

DIGEST = "a" * 64
DATA_DIGEST = "b" * 64


def _spec(**kw) -> ModelReleaseSpec:
    base = dict(
        model_id="ranker-v2",
        version="2.1.0",
        artifact_sha256=DIGEST,
        dataset_sha256=DATA_DIGEST,
        baseline_f1=0.84,
        candidate_f1=0.87,
        baseline_p95_ms=120.0,
        candidate_p95_ms=95.0,
        null_rate=0.01,
        duplicate_rate=0.005,
        required_features=("query_len", "doc_age_days", "bm25_score"),
        present_features=("query_len", "doc_age_days", "bm25_score"),
    )
    return ModelReleaseSpec(**{**base, **kw})


def test_normal_optimized_model_release_approved():
    d = evaluate_model_release(_spec())
    assert d.decision == "APPROVE"
    assert d.exit_code == 0
    assert d.passed_checks == d.total_checks == 7
    assert d.findings == ()


def test_empty_and_missing_inputs_rejected():
    for bad in (
        lambda: evaluate_model_release(_spec(model_id="  ")),
        lambda: evaluate_model_release(_spec(version="")),
        lambda: evaluate_model_release(_spec(required_features=())),
        lambda: evaluate_release_file(Path("/tmp/no-such-release-99999.json")),
    ):
        with pytest.raises(ModelReleaseError):
            bad()


def test_malformed_inputs_and_invalid_json_rejected(tmp_path: Path):
    for bad in (
        lambda: evaluate_model_release(_spec(candidate_f1=1.2)),
        lambda: evaluate_model_release(_spec(baseline_p95_ms=0.0)),
        lambda: evaluate_model_release(_spec(null_rate=-0.1)),
        lambda: evaluate_model_release(_spec(duplicate_rate=1.1)),
        lambda: evaluate_model_release(_spec(version="bad")),
    ):
        with pytest.raises(ModelReleaseError):
            bad()
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ModelReleaseError):
        evaluate_release_file(bad_json)


def test_boundary_values_refuse_before_allow():
    assert evaluate_model_release(_spec(candidate_p95_ms=150.0)).decision == "APPROVE"
    assert evaluate_model_release(_spec(candidate_p95_ms=150.1)).decision == "BLOCK"
    assert evaluate_model_release(_spec(null_rate=0.05)).decision == "APPROVE"
    assert evaluate_model_release(_spec(null_rate=0.051)).decision == "BLOCK"
    assert evaluate_model_release(_spec(duplicate_rate=0.02)).decision == "APPROVE"
    assert evaluate_model_release(_spec(duplicate_rate=0.021)).decision == "BLOCK"
    assert evaluate_model_release(_spec(artifact_sha256="a" * 63)).decision == "BLOCK"


def test_dependency_failure_and_secret_redaction():
    def _timeout(_model_id: str):
        raise TimeoutError("metrics timeout sk-live1234567890 AKIAIOSFODNN7EXAMPLE")

    with pytest.raises(ModelReleaseError) as exc:
        evaluate_model_release(_spec(), metric_loader=_timeout)
    assert "sk-live1234567890" not in str(exc.value)
    assert "AKIAIOSFODNN7EXAMPLE" not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)

    with pytest.raises(ModelReleaseError):
        evaluate_model_release(_spec(), metric_loader=lambda _: "bad-type")  # type: ignore[arg-type]


def test_property_higher_f1_never_overrides_missing_features_or_latency(tmp_path: Path):
    bench = run_model_release_eval()
    assert bench == {
        "baseline_blocked": 2,
        "gated_blocked": 8,
        "unsafe_total": 8,
        "valid_approved": 4,
        "valid_total": 4,
    }
    assert evaluate_model_release(_spec(candidate_f1=0.99, present_features=("query_len",))).decision == "BLOCK"
    assert evaluate_model_release(_spec(candidate_f1=0.99, candidate_p95_ms=260.0)).decision == "BLOCK"

    f = tmp_path / "rel.json"
    f.write_text(json.dumps({
        "model_id": "ranker-v2",
        "version": "2.1.0",
        "artifact_sha256": DIGEST,
        "dataset_sha256": DATA_DIGEST,
        "baseline_f1": 0.84,
        "candidate_f1": 0.87,
        "baseline_p95_ms": 120.0,
        "candidate_p95_ms": 95.0,
        "null_rate": 0.01,
        "duplicate_rate": 0.005,
        "required_features": ["query_len"],
        "present_features": ["query_len"],
    }), encoding="utf-8")
    assert evaluate_release_file(f).exit_code == 0
