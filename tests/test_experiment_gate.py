"""Tests for deterministic paired-bootstrap evaluation gate."""

import unittest

from entity_embed_eval.experiment_gate import (
    ExperimentGateError,
    ExperimentPolicy,
    evaluate_experiment_change,
    evaluate_experiment_from_loaders,
    run_experiment_gate_eval,
)

POLICY = ExperimentPolicy(
    min_delta=0.05,
    alpha=0.05,
    max_task_regression=0.10,
    max_trial_std=0.20,
    bootstrap_samples=400,
    seed=42,
)


class TestExperimentGate(unittest.TestCase):
    def test_promotes_consistent_improvement(self) -> None:
        base = {f"t{i}": [0.50, 0.52, 0.48] for i in range(8)}
        cand = {f"t{i}": [0.70, 0.72, 0.68] for i in range(8)}
        v = evaluate_experiment_change(base, cand, POLICY)
        self.assertTrue(v.promote)
        self.assertGreater(v.delta_mean, 0.19)
        self.assertGreater(v.ci_low, 0.0)
        self.assertLessEqual(v.p_value_one_sided, POLICY.alpha)
        self.assertEqual(v.unstable_tasks, ())

    def test_rejects_empty_input(self) -> None:
        with self.assertRaises(ExperimentGateError) as ctx:
            evaluate_experiment_change({}, {}, POLICY)
        self.assertEqual(ctx.exception.stage, "empty_input")

    def test_rejects_malformed_and_mismatched_inputs(self) -> None:
        with self.assertRaises(ExperimentGateError) as ctx1:
            evaluate_experiment_change({"t1": [0.5]}, {"t2": [0.6]}, POLICY)
        self.assertEqual(ctx1.exception.stage, "malformed_input")
        with self.assertRaises(ExperimentGateError) as ctx2:
            evaluate_experiment_change({"t1": [float("nan")]}, {"t1": [0.6]}, POLICY)
        self.assertEqual(ctx2.exception.stage, "malformed_input")
        with self.assertRaises(ExperimentGateError) as ctx3:
            evaluate_experiment_change({"t1": []}, {"t1": [0.6]}, POLICY)
        self.assertEqual(ctx3.exception.stage, "empty_input")

    def test_enforces_exact_min_delta_and_invalid_policy(self) -> None:
        with self.assertRaises(ExperimentGateError) as ctx:
            evaluate_experiment_change({"t1": [0.5]}, {"t1": [0.6]}, ExperimentPolicy(alpha=0.0))
        self.assertEqual(ctx.exception.stage, "invalid_policy")
        base = {f"t{i}": [0.50, 0.50] for i in range(6)}
        cand_eq = {f"t{i}": [0.55, 0.55] for i in range(6)}
        self.assertTrue(evaluate_experiment_change(base, cand_eq, POLICY).promote)
        cand_low = {f"t{i}": [0.549, 0.549] for i in range(6)}
        self.assertFalse(evaluate_experiment_change(base, cand_low, POLICY).promote)

    def test_wraps_loader_failures(self) -> None:
        def boom() -> dict[str, list[float]]:
            raise FileNotFoundError("eval_results.json missing")

        with self.assertRaises(ExperimentGateError) as ctx:
            evaluate_experiment_from_loaders(boom, lambda: {"t1": [0.5]}, POLICY)
        self.assertEqual(ctx.exception.stage, "loader_failed")
        self.assertIn("eval_results.json", str(ctx.exception))

    def test_antisymmetry_and_determinism_invariant(self) -> None:
        base = {"t1": [0.4, 0.42], "t2": [0.6, 0.58], "t3": [0.5, 0.52], "t4": [0.7, 0.68]}
        cand = {"t1": [0.6, 0.62], "t2": [0.7, 0.68], "t3": [0.65, 0.67], "t4": [0.75, 0.73]}
        ab1 = evaluate_experiment_change(base, cand, POLICY)
        ab2 = evaluate_experiment_change(base, cand, POLICY)
        ba = evaluate_experiment_change(cand, base, POLICY)
        self.assertEqual(ab1, ab2)
        self.assertAlmostEqual(ab1.delta_mean, -ba.delta_mean, places=6)
        self.assertAlmostEqual(ab1.ci_low, -ba.ci_high, places=6)
        self.assertAlmostEqual(ab1.ci_high, -ba.ci_low, places=6)

    def test_eval_suite_beats_naive_mean_delta(self) -> None:
        summary = run_experiment_gate_eval()
        print(f"experiment_gate eval: naive={summary['naive_correct']}/{summary['total']} -> gate={summary['gate_correct']}/{summary['total']}")
        self.assertLess(summary["naive_correct"], summary["total"])
        self.assertEqual(summary["gate_correct"], summary["total"])


if __name__ == "__main__":
    unittest.main()
