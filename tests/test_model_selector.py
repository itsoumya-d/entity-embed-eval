"""Tests for offline candidate model/prompt evaluation gate and selector."""

import json
from pathlib import Path
import pytest

from entity_embed_eval import (
    CandidateSpec,
    EvalGatePolicy,
    load_eval_suite,
    select_best_variant,
)
from entity_embed_eval.evaluation import get_default_benchmark_dataset


def test_selector_picks_winning_candidate_over_baseline():
    pairs = get_default_benchmark_dataset()
    baseline = CandidateSpec(name="uncalibrated-baseline", dim=64, calibrated=False, similarity_threshold=0.35)
    calibrated = CandidateSpec(name="calibrated-64d", dim=64, calibrated=True, similarity_threshold=0.35)

    decision = select_best_variant(baseline, [calibrated], pairs)
    assert decision.promoted is True
    assert decision.winner == "calibrated-64d"
    assert decision.evaluations[0].f1_lift > 0.0
    assert decision.evaluations[0].metrics.precision > decision.baseline.metrics.precision


def test_selector_empty_dataset_raises_value_error():
    pairs = get_default_benchmark_dataset()
    baseline = CandidateSpec(name="base", calibrated=False)
    cand = CandidateSpec(name="cand", calibrated=True)

    with pytest.raises(ValueError, match="pairs cannot be empty"):
        select_best_variant(baseline, [cand], [])
    with pytest.raises(ValueError, match="Candidates list cannot be empty"):
        select_best_variant(baseline, [], pairs)


def test_selector_malformed_candidate_or_json_raises_value_error(tmp_path: Path):
    with pytest.raises(ValueError, match="Candidate name"):
        CandidateSpec(name="  ")
    with pytest.raises(ValueError, match="similarity_threshold"):
        CandidateSpec(name="bad-thresh", similarity_threshold=1.5)

    bad_json = tmp_path / "bad_suite.json"
    bad_json.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed eval suite JSON"):
        load_eval_suite(bad_json)


def test_selector_boundary_tie_and_zero_regression_gate():
    pairs = get_default_benchmark_dataset()
    baseline = CandidateSpec(name="calibrated-base", dim=64, calibrated=True, similarity_threshold=0.35)
    twin = CandidateSpec(name="calibrated-twin", dim=64, calibrated=True, similarity_threshold=0.35)
    strict_policy = EvalGatePolicy(min_f1=0.95, min_precision=0.95, min_margin=0.90)

    tie_decision = select_best_variant(baseline, [twin], pairs)
    assert tie_decision.promoted is False
    assert tie_decision.winner == "calibrated-base"

    high_bar_decision = select_best_variant(
        CandidateSpec(name="uncalibrated", calibrated=False),
        [CandidateSpec(name="calibrated", calibrated=True)],
        pairs,
        policy=strict_policy,
    )
    assert high_bar_decision.promoted is False
    assert high_bar_decision.winner == "uncalibrated"


def test_selector_missing_file_or_candidate_scorer_failure_raises_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_eval_suite(tmp_path / "nonexistent_suite.json")

    def broken_factory():
        raise TimeoutError("upstream embedding endpoint timed out")

    pairs = get_default_benchmark_dataset()
    baseline = CandidateSpec(name="base", calibrated=False)
    broken_cand = CandidateSpec(name="remote-timeout-model", engine_factory=broken_factory)

    with pytest.raises(RuntimeError, match="remote-timeout-model"):
        select_best_variant(baseline, [broken_cand], pairs)


def test_selector_invariant_scores_bounded_and_deterministic():
    pairs = get_default_benchmark_dataset()
    baseline = CandidateSpec(name="uncalibrated", calibrated=False)
    candidates = [
        CandidateSpec(name="cand-low", calibrated=True, similarity_threshold=0.25),
        CandidateSpec(name="cand-mid", calibrated=True, similarity_threshold=0.35),
    ]

    first = select_best_variant(baseline, candidates, pairs)
    second = select_best_variant(baseline, candidates, pairs)

    assert first.winner == second.winner
    assert first.baseline.metrics.f1_score == second.baseline.metrics.f1_score
    for ev in [first.baseline, *first.evaluations]:
        assert 0.0 <= ev.metrics.precision <= 1.0
        assert 0.0 <= ev.metrics.recall <= 1.0
        assert 0.0 <= ev.metrics.f1_score <= 1.0
