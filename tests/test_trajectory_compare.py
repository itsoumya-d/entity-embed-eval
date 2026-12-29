"""Tests for trajectory inspection and cross-condition comparison."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from entity_embed_eval.trajectory_compare import (
    TrajectoryCompareError,
    TrajectoryPolicy,
    TrajectoryRecord,
    compare_trajectory_conditions,
    load_trajectories_jsonl,
    run_trajectory_compare_eval,
)


def _r(tid: str, cond: str, trial: str = "r1", score: float = 1.0, steps: int = 4, tools: int = 2, lat: float = 120.0, err: str = "none") -> TrajectoryRecord:
    return TrajectoryRecord(tid, cond, trial, score, steps, tools, lat, err)


class TestTrajectoryCompare(unittest.TestCase):
    def test_normal_case_separates_model_failure_from_artefact(self) -> None:
        base = [_r("t1", "b", score=1.0, steps=3, tools=1, lat=100.0), _r("t2", "b", score=0.2, steps=8, tools=4, lat=400.0),
                _r("t3", "b", score=0.0, steps=2, tools=1, lat=900.0, err="timeout"), _r("t4", "b", score=1.0, steps=5, tools=2, lat=200.0)]
        cand = [_r("t1", "c", score=1.0, steps=2, tools=1, lat=90.0), _r("t2", "c", score=0.9, steps=5, tools=2, lat=220.0),
                _r("t3", "c", score=0.9, steps=4, tools=2, lat=180.0), _r("t4", "c", score=0.0, steps=1, tools=0, lat=50.0, err="tool_crash")]
        rep = compare_trajectory_conditions(base, cand)
        self.assertEqual((rep.baseline.total_runs, rep.baseline.passed_runs, rep.baseline.model_failure_runs, rep.baseline.artefact_runs), (4, 2, 1, 1))
        self.assertAlmostEqual(rep.baseline.raw_pass_rate, 0.5)
        self.assertAlmostEqual(rep.baseline.adjusted_pass_rate or 0.0, 2 / 3, places=4)
        self.assertEqual((rep.paired.both_passed, rep.paired.candidate_only, rep.paired.baseline_only, rep.paired.artefact_masked), (1, 1, 0, 2))
        self.assertEqual(rep.paired.artefact_masked_tasks, ("t3", "t4"))
        self.assertEqual(len(rep.manifest_digest), 64)

    def test_empty_input_raises_typed_error(self) -> None:
        for b, c in (([], [_r("t1", "c")]), ([_r("t1", "b")], [])):
            with self.assertRaises(TrajectoryCompareError) as ctx:
                compare_trajectory_conditions(b, c)
            self.assertEqual(ctx.exception.stage, "empty_input")

    def test_malformed_input_raises_typed_error(self) -> None:
        bads = [_r("", "b"), _r("t1", "b", score=float("nan")), _r("t1", "b", score=1.5),
                _r("t1", "b", steps=-1), _r("t1", "b", lat=float("inf")),
                _r("t1", "b", err="unknown_boom"), _r("t1", "b", tools=True)]  # type: ignore[arg-type]
        for bad in bads:
            with self.assertRaises(TrajectoryCompareError) as ctx:
                compare_trajectory_conditions([bad], [_r("t1", "c")])
            self.assertEqual(ctx.exception.stage, "malformed_input")

    def test_boundary_values_exact_threshold_and_all_artefacts(self) -> None:
        rep = compare_trajectory_conditions([_r("t1", "b", score=0.75)], [_r("t1", "c", score=0.0, err="truncated")], TrajectoryPolicy(0.75))
        self.assertEqual((rep.baseline.passed_runs, rep.candidate.artefact_runs, rep.paired.artefact_masked), (1, 1, 1))
        self.assertIsNone(rep.candidate.adjusted_pass_rate)
        self.assertIsNone(rep.adjusted_delta)

    def test_loader_failure_and_missing_file_raise_typed_error(self) -> None:
        with self.assertRaises(TrajectoryCompareError) as ctx:
            load_trajectories_jsonl(Path("/nonexistent/trajectories.jsonl"))
        self.assertEqual(ctx.exception.stage, "loader_failed")
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "corrupt.jsonl"
            bad.write_text("{bad json\n", encoding="utf-8")
            with self.assertRaises(TrajectoryCompareError) as ctx2:
                load_trajectories_jsonl(bad)
            self.assertEqual(ctx2.exception.stage, "loader_failed")
            good = Path(td) / "valid.jsonl"
            good.write_text(json.dumps({"task_id": "t1", "condition": "b", "trial_id": "r1", "score": 0.8, "steps": 3, "tool_calls": 1, "latency_ms": 100.0, "error_kind": "none"}) + "\n", encoding="utf-8")
            self.assertEqual(len(load_trajectories_jsonl(good)), 1)

    def test_property_partition_conservation_and_order_invariance(self) -> None:
        base = [_r("t1", "b", "r1", 1.0, 2, 1, 50.0), _r("t1", "b", "r2", 0.5, 4, 2, 150.0),
                _r("t2", "b", "r1", 0.2, 6, 3, 250.0), _r("t3", "b", "r1", 0.0, 1, 0, 500.0, "harness_error"),
                _r("t4", "b", "r1", 0.9, 3, 1, 120.0)]
        cand = [_r("t1", "c", "r1", 0.9, 3, 1, 60.0), _r("t2", "c", "r1", 0.8, 4, 2, 180.0),
                _r("t3", "c", "r1", 0.9, 3, 1, 140.0), _r("t4", "c", "r1", 0.2, 7, 3, 300.0),
                _r("t5", "c", "r1", 1.0, 2, 1, 80.0)]
        ref = compare_trajectory_conditions(base, cand)
        for cond in (ref.baseline, ref.candidate):
            self.assertEqual(cond.passed_runs + cond.model_failure_runs + cond.artefact_runs, cond.total_runs)
        p = ref.paired
        self.assertEqual(p.both_passed + p.baseline_only + p.candidate_only + p.both_failed + p.artefact_masked, p.shared_tasks)
        rng = random.Random(7)
        for _ in range(5):
            bs, cs = list(base), list(cand)
            rng.shuffle(bs)
            rng.shuffle(cs)
            cur = compare_trajectory_conditions(bs, cs)
            self.assertEqual((cur.manifest_digest, cur.paired, cur.baseline, cur.candidate), (ref.manifest_digest, ref.paired, ref.baseline, ref.candidate))

    def test_eval_benchmark_beats_naive_raw_delta(self) -> None:
        s = run_trajectory_compare_eval()
        self.assertEqual((s["total"], s["compare_correct"]), (12, 12))
        self.assertLess(s["naive_correct"], s["compare_correct"])


if __name__ == "__main__":
    unittest.main()
