"""Tests for cross-domain slice generalization auditing."""

import json
import math
from pathlib import Path

import pytest

from entity_embed_eval.core import Entity, RepresentationEngine
from entity_embed_eval.slice_generalization import (
    RetrievalQuery,
    compare_engines,
    evaluate_slice_generalization,
    get_default_slice_dataset,
    load_slice_dataset,
    main,
)


def test_normal_case_in_domain_and_ood_slices() -> None:
    corpus, queries = get_default_slice_dataset()
    engine = RepresentationEngine(dim=64, calibrated=True)
    report = evaluate_slice_generalization(corpus, queries, engine=engine, k=1)

    assert report.total_queries == 16
    assert len(report.slices) == 4
    splits = {s.split for s in report.slices}
    assert splits == {"in_domain", "ood"}
    assert report.in_domain_recall >= 0.75
    assert report.worst_slice in {s.slice_name for s in report.slices}


def test_empty_queries_or_corpus_raises_value_error() -> None:
    corpus, queries = get_default_slice_dataset()
    engine = RepresentationEngine(dim=64, calibrated=True)

    with pytest.raises(ValueError, match="corpus"):
        evaluate_slice_generalization([], queries, engine=engine, k=3)
    with pytest.raises(ValueError, match="queries"):
        evaluate_slice_generalization(corpus, [], engine=engine, k=3)


def test_malformed_dataset_entries_raise_value_error(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_slice_dataset(bad_json)

    bad_split = tmp_path / "bad_split.json"
    bad_split.write_text(
        json.dumps(
            {
                "corpus": [{"id": "d1", "text": "alpha beta"}],
                "queries": [
                    {
                        "id": "q1",
                        "text": "alpha",
                        "slice": "s1",
                        "split": "unknown_split",
                        "relevant_ids": ["d1"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split"):
        load_slice_dataset(bad_split)

    unknown_rel = tmp_path / "unknown_rel.json"
    unknown_rel.write_text(
        json.dumps(
            {
                "corpus": [{"id": "d1", "text": "alpha beta"}],
                "queries": [
                    {
                        "id": "q1",
                        "text": "alpha",
                        "slice": "s1",
                        "split": "ood",
                        "relevant_ids": ["missing_doc"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown relevant_id"):
        load_slice_dataset(unknown_rel)


def test_boundary_k_clamped_and_invalid_k_rejected() -> None:
    corpus = [Entity(id="d1", text="orbital telescope spectroscopy"), Entity(id="d2", text="servo actuator kinematics")]
    queries = [
        RetrievalQuery(
            id="q1",
            text="orbital spectroscopy",
            tags=[],
            slice_name="astronomy",
            split="ood",
            relevant_ids=["d1"],
        ),
        RetrievalQuery(
            id="q2",
            text="actuator kinematics",
            tags=[],
            slice_name="robotics",
            split="in_domain",
            relevant_ids=["d2"],
        ),
    ]
    engine = RepresentationEngine(dim=64, calibrated=True)

    with pytest.raises(ValueError, match="k must be >= 1"):
        evaluate_slice_generalization(corpus, queries, engine=engine, k=0)
    with pytest.raises(ValueError, match="k must be >= 1"):
        evaluate_slice_generalization(corpus, queries, engine=engine, k=-2)

    report = evaluate_slice_generalization(corpus, queries, engine=engine, k=99)
    assert report.k == len(corpus)
    assert report.in_domain_recall == 1.0
    assert report.ood_recall == 1.0


def test_missing_dataset_file_raises_clear_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError, match="does_not_exist.json"):
        load_slice_dataset(missing)


def test_compare_engines_reports_calibrated_vs_baseline_metrics() -> None:
    corpus, queries = get_default_slice_dataset()
    result = compare_engines(corpus, queries, dim=64, k=1)

    assert set(result.keys()) == {"baseline", "calibrated", "delta"}
    assert result["baseline"]["engine_calibrated"] is False
    assert result["calibrated"]["engine_calibrated"] is True
    assert "in_domain_mrr" in result["delta"]
    assert "ood_mrr" in result["delta"]
    assert "recall_gap" in result["delta"]


def test_property_metrics_bounded_and_gap_matches_slice_means() -> None:
    corpus, queries = get_default_slice_dataset()
    for calibrated in (False, True):
        report = evaluate_slice_generalization(
            corpus,
            queries,
            engine=RepresentationEngine(dim=64, calibrated=calibrated),
            k=2,
        )
        for s in report.slices:
            assert 0.0 <= s.recall_at_k <= 1.0
            assert 0.0 <= s.mrr <= 1.0
            assert len(s.failure_ids) <= s.query_count

        in_dom = [s for s in report.slices if s.split == "in_domain"]
        ood = [s for s in report.slices if s.split == "ood"]
        expected_in = sum(s.recall_at_k * s.query_count for s in in_dom) / sum(s.query_count for s in in_dom)
        expected_ood = sum(s.recall_at_k * s.query_count for s in ood) / sum(s.query_count for s in ood)
        assert math.isclose(report.in_domain_recall, expected_in, rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(report.ood_recall, expected_ood, rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(report.recall_gap, expected_in - expected_ood, rel_tol=1e-6, abs_tol=1e-6)
        assert report.worst_slice_recall == min(s.recall_at_k for s in report.slices)


def test_cli_runs_end_to_end_and_fails_bad_path(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code = main(["--compare", "--k", "1"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["calibrated"]["total_queries"] == 16

    bad_code = main(["--dataset", str(tmp_path / "missing.json")])
    bad_err = capsys.readouterr()
    assert bad_code == 2
    assert "missing.json" in bad_err.err
