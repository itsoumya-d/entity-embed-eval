"""Deterministic paired-bootstrap evaluation gate for non-deterministic agent runs."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Mapping, Sequence


class ExperimentGateError(ValueError):
    """Typed error raised with a machine-readable stage when experiment evaluation fails."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


@dataclass(frozen=True)
class ExperimentPolicy:
    """Acceptance criteria for promoting a candidate configuration over a baseline."""

    min_delta: float = 0.05
    alpha: float = 0.05
    max_task_regression: float = 0.10
    max_trial_std: float = 0.20
    bootstrap_samples: int = 400
    seed: int = 42


@dataclass(frozen=True)
class ExperimentVerdict:
    """Structured promotion verdict and paired bootstrap statistics."""

    promote: bool
    reason: str
    delta_mean: float
    ci_low: float
    ci_high: float
    p_value_one_sided: float
    max_regression_seen: float
    worst_task_id: str
    task_count: int
    unstable_tasks: tuple[str, ...]


def _validate_policy(policy: ExperimentPolicy) -> None:
    if not isinstance(policy, ExperimentPolicy):
        raise ExperimentGateError("invalid_policy", "policy must be an ExperimentPolicy instance.")
    if not (math.isfinite(policy.min_delta) and policy.min_delta >= 0.0):
        raise ExperimentGateError("invalid_policy", "min_delta must be finite and >= 0.")
    if not (math.isfinite(policy.alpha) and 0.0 < policy.alpha < 1.0):
        raise ExperimentGateError("invalid_policy", "alpha must be strictly between 0 and 1.")
    if not (math.isfinite(policy.max_task_regression) and policy.max_task_regression >= 0.0):
        raise ExperimentGateError("invalid_policy", "max_task_regression must be finite and >= 0.")
    if not (math.isfinite(policy.max_trial_std) and policy.max_trial_std >= 0.0):
        raise ExperimentGateError("invalid_policy", "max_trial_std must be finite and >= 0.")
    if not isinstance(policy.bootstrap_samples, int) or policy.bootstrap_samples < 50:
        raise ExperimentGateError("invalid_policy", "bootstrap_samples must be an int >= 50.")


def _validate_trials(name: str, data: Mapping[str, Sequence[float]]) -> dict[str, list[float]]:
    if not isinstance(data, Mapping) or len(data) == 0:
        raise ExperimentGateError("empty_input", f"{name} trials mapping must be non-empty.")
    cleaned: dict[str, list[float]] = {}
    for task_id, values in data.items():
        if not isinstance(task_id, str) or not task_id.strip():
            raise ExperimentGateError("malformed_input", f"{name} contains a blank task id.")
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) == 0:
            raise ExperimentGateError("empty_input", f"{name} task '{task_id}' has no trial scores.")
        parsed: list[float] = []
        for raw in values:
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise ExperimentGateError("malformed_input", f"{name} task '{task_id}' has non-finite score {raw!r}.")
            parsed.append(float(raw))
        cleaned[task_id] = parsed
    return cleaned


def _mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / len(values)
    return mean, math.sqrt(var)


def evaluate_experiment_change(
    baseline_trials: Mapping[str, Sequence[float]],
    candidate_trials: Mapping[str, Sequence[float]],
    policy: ExperimentPolicy | None = None,
) -> ExperimentVerdict:
    """Compare multi-trial candidate vs baseline scores using paired bootstrap resampling."""
    cfg = policy if policy is not None else ExperimentPolicy()
    _validate_policy(cfg)
    base = _validate_trials("baseline", baseline_trials)
    cand = _validate_trials("candidate", candidate_trials)
    if set(base.keys()) != set(cand.keys()):
        raise ExperimentGateError("malformed_input", "baseline and candidate task id sets must match exactly.")

    task_ids = sorted(base.keys())
    deltas: list[float] = []
    unstable: list[str] = []
    worst_delta = float("inf")
    worst_task = task_ids[0]
    for tid in task_ids:
        b_mean, b_std = _mean_and_std(base[tid])
        c_mean, c_std = _mean_and_std(cand[tid])
        diff = c_mean - b_mean
        deltas.append(diff)
        if b_std > cfg.max_trial_std + 1e-12 or c_std > cfg.max_trial_std + 1e-12:
            unstable.append(tid)
        if diff < worst_delta:
            worst_delta = diff
            worst_task = tid

    n = len(deltas)
    delta_mean = sum(deltas) / n
    rng = random.Random(cfg.seed)
    boot_means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(cfg.bootstrap_samples))
    lo_idx = min(cfg.bootstrap_samples - 1, max(0, int(math.floor((cfg.alpha / 2.0) * cfg.bootstrap_samples))))
    hi_idx = min(cfg.bootstrap_samples - 1, max(0, int(math.ceil((1.0 - cfg.alpha / 2.0) * cfg.bootstrap_samples)) - 1))
    ci_low, ci_high = boot_means[lo_idx], boot_means[hi_idx]
    p_one_sided = sum(1 for m in boot_means if m <= 0.0) / cfg.bootstrap_samples
    max_regression_seen = max(0.0, -worst_delta)

    if unstable:
        promote, reason = False, f"trial variance exceeded max_trial_std on {len(unstable)} task(s)"
    elif max_regression_seen > cfg.max_task_regression + 1e-12:
        promote, reason = False, f"task '{worst_task}' regressed by {max_regression_seen:.4f}"
    elif delta_mean + 1e-12 < cfg.min_delta:
        promote, reason = False, f"mean lift {delta_mean:.4f} below min_delta {cfg.min_delta:.4f}"
    elif p_one_sided > cfg.alpha + 1e-12:
        promote, reason = False, f"lift not significant (p={p_one_sided:.4f} > alpha={cfg.alpha:.4f})"
    else:
        promote, reason = True, "promote: significant lift within regression and variance budgets"

    return ExperimentVerdict(
        promote=promote,
        reason=reason,
        delta_mean=round(delta_mean, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        p_value_one_sided=round(p_one_sided, 6),
        max_regression_seen=round(max_regression_seen, 6),
        worst_task_id=worst_task,
        task_count=n,
        unstable_tasks=tuple(unstable),
    )


def evaluate_experiment_from_loaders(
    load_baseline: Callable[[], Mapping[str, Sequence[float]]],
    load_candidate: Callable[[], Mapping[str, Sequence[float]]],
    policy: ExperimentPolicy | None = None,
) -> ExperimentVerdict:
    """Load baseline and candidate trial dicts and run evaluate_experiment_change."""
    try:
        base = load_baseline()
        cand = load_candidate()
    except Exception as exc:  # pragma: no cover - surfaced with explicit stage
        raise ExperimentGateError("loader_failed", f"failed to load experiment trials: {exc}") from exc
    return evaluate_experiment_change(base, cand, policy)


def run_experiment_gate_eval() -> dict[str, int]:
    """Run a 12-case fixed evaluation comparing naive mean-delta vs paired bootstrap gate."""
    cfg = ExperimentPolicy(min_delta=0.05, alpha=0.05, max_task_regression=0.10, max_trial_std=0.20, bootstrap_samples=400, seed=42)
    b6 = {f"t{i}": [0.50, 0.52, 0.48] for i in range(6)}
    cases: list[tuple[Mapping[str, Sequence[float]], Mapping[str, Sequence[float]], bool]] = [
        (b6, {f"t{i}": [0.70, 0.72, 0.68] for i in range(6)}, True),
        (b6, {f"t{i}": [0.55, 0.57, 0.53] for i in range(6)}, True),
        (b6, {f"t{i}": [0.52, 0.54, 0.50] for i in range(6)}, False),
        (b6, {f"t{i}": [0.50, 0.52, 0.48] for i in range(6)}, False),
        (b6, {f"t{i}": [0.40, 0.42, 0.38] for i in range(6)}, False),
        (b6, {**{f"t{i}": [0.72, 0.72, 0.72] for i in range(5)}, "t5": [0.30, 0.30, 0.30]}, False),
        (b6, {f"t{i}": [0.20, 0.90, 0.85] for i in range(6)}, False),
        ({f"t{i}": [0.50, 0.50] for i in range(6)}, {"t0": [0.90, 0.90], "t1": [0.49, 0.49], "t2": [0.49, 0.49], "t3": [0.49, 0.49], "t4": [0.49, 0.49], "t5": [0.49, 0.49]}, False),
        (b6, {**{f"t{i}": [0.68, 0.69, 0.67] for i in range(5)}, "t5": [0.45, 0.47, 0.43]}, True),
        ({f"t{i}": [0.30, 0.31] for i in range(6)}, {f"t{i}": [0.45, 0.46] for i in range(6)}, True),
        (b6, {**{f"t{i}": [0.56, 0.56, 0.56] for i in range(5)}, "t5": [0.38, 0.38, 0.38]}, False),
        ({f"t{i}": [0.50, 0.50] for i in range(6)}, {f"t{i}": [0.50, 0.50] if i < 4 else [0.70, 0.70] for i in range(6)}, False),
    ]
    naive_ok = sum(
        1 for b, c, exp in cases
        if ((sum(sum(v) / len(v) for v in c.values()) - sum(sum(v) / len(v) for v in b.values())) / len(b) > 0.0) == exp
    )
    gate_ok = sum(1 for b, c, exp in cases if evaluate_experiment_change(b, c, cfg).promote == exp)
    return {"total": len(cases), "naive_correct": naive_ok, "gate_correct": gate_ok}


if __name__ == "__main__":
    print(run_experiment_gate_eval())
