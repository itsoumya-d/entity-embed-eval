"""Quality-cost-latency Pareto selector and weekly live-drift gate for AI agents."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import sys
from typing import Any, Callable, Sequence


class ParetoEvalError(Exception):
    """Coded validation, dependency, or policy error for Pareto eval gating."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AgentConfigMetrics:
    config_id: str
    model: str
    retrieval: str
    prompt_version: str
    eval_pass_rate: float
    avg_cost_usd: float
    p95_latency_ms: float
    error_rate: float = 0.0


@dataclass(frozen=True)
class LiveWindowSnapshot:
    week_id: str
    config_id: str
    eval_pass_rate: float
    avg_cost_usd: float
    p95_latency_ms: float
    error_rate: float
    sample_count: int


@dataclass(frozen=True)
class WeeklyGatePolicy:
    min_pass_rate: float = 0.85
    max_cost_usd: float = 0.05
    max_p95_latency_ms: float = 2000.0
    max_error_rate: float = 0.05
    max_pass_rate_drop: float = 0.04
    max_cost_increase_ratio: float = 1.25
    max_latency_increase_ratio: float = 1.30
    min_live_samples: int = 30


@dataclass(frozen=True)
class ParetoSelection:
    frontier_ids: tuple[str, ...]
    recommended_id: str | None
    dominated_ids: tuple[str, ...]
    rejected_ids: tuple[str, ...]
    reasons: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class WeeklyGateVerdict:
    week_id: str
    config_id: str
    action: str  # "promote" | "hold" | "rollback"
    triggers: tuple[str, ...]
    metrics_delta: dict[str, float]


def _check_metrics(pr: float, cost: float, lat: float, err: float, label: str) -> None:
    for val, name in ((pr, "eval_pass_rate"), (cost, "avg_cost_usd"), (lat, "p95_latency_ms"), (err, "error_rate")):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise ParetoEvalError("OUT_OF_RANGE", f"{label}.{name} must be finite, got {val!r}")
    if not (0.0 <= pr <= 1.0) or not (0.0 <= err <= 1.0) or cost < 0.0 or lat <= 0.0:
        raise ParetoEvalError("OUT_OF_RANGE", f"{label} metrics out of valid range")


def _validate_policy(policy: Any) -> WeeklyGatePolicy:
    if not isinstance(policy, WeeklyGatePolicy):
        raise ParetoEvalError("MALFORMED_SPEC", "policy must be a WeeklyGatePolicy instance")
    _check_metrics(policy.min_pass_rate, policy.max_cost_usd, policy.max_p95_latency_ms, policy.max_error_rate, "policy")
    if policy.min_live_samples < 1:
        raise ParetoEvalError("OUT_OF_RANGE", "min_live_samples must be >= 1")
    return policy


def _validate_config(cfg: Any) -> AgentConfigMetrics:
    if not isinstance(cfg, AgentConfigMetrics) or not str(cfg.config_id).strip():
        raise ParetoEvalError("MALFORMED_SPEC", "candidate must be an AgentConfigMetrics with non-empty config_id")
    _check_metrics(cfg.eval_pass_rate, cfg.avg_cost_usd, cfg.p95_latency_ms, cfg.error_rate, cfg.config_id)
    return cfg


def _dominates(a: AgentConfigMetrics, b: AgentConfigMetrics) -> bool:
    return (
        a.eval_pass_rate >= b.eval_pass_rate and a.avg_cost_usd <= b.avg_cost_usd
        and a.p95_latency_ms <= b.p95_latency_ms and a.error_rate <= b.error_rate
        and (a.eval_pass_rate > b.eval_pass_rate or a.avg_cost_usd < b.avg_cost_usd
             or a.p95_latency_ms < b.p95_latency_ms or a.error_rate < b.error_rate)
    )


def select_pareto_config(candidates: Sequence[AgentConfigMetrics], policy: WeeklyGatePolicy) -> ParetoSelection:
    """Filter candidates by hard SLOs, compute exact Pareto frontier, and pick knee config."""
    pol = _validate_policy(policy)
    if not candidates:
        raise ParetoEvalError("EMPTY_INPUT", "candidates sequence must be non-empty")

    seen: set[str] = set()
    eligible: list[AgentConfigMetrics] = []
    rejected: list[str] = []
    reasons: dict[str, tuple[str, ...]] = {}
    for raw in candidates:
        cfg = _validate_config(raw)
        if cfg.config_id in seen:
            raise ParetoEvalError("MALFORMED_SPEC", f"duplicate config_id '{cfg.config_id}'")
        seen.add(cfg.config_id)
        fails = tuple(flag for flag, hit in (
            ("below_min_pass_rate", cfg.eval_pass_rate < pol.min_pass_rate),
            ("above_max_cost", cfg.avg_cost_usd > pol.max_cost_usd),
            ("above_max_latency", cfg.p95_latency_ms > pol.max_p95_latency_ms),
            ("above_max_error_rate", cfg.error_rate > pol.max_error_rate),
        ) if hit)
        if fails:
            rejected.append(cfg.config_id)
            reasons[cfg.config_id] = fails
        else:
            eligible.append(cfg)

    frontier = sorted((c for c in eligible if not any(_dominates(o, c) for o in eligible if o.config_id != c.config_id)), key=lambda c: c.config_id)
    frontier_set = {c.config_id for c in frontier}
    dominated = sorted(c.config_id for c in eligible if c.config_id not in frontier_set)
    for cid in dominated:
        reasons[cid] = ("pareto_dominated",)

    recommended: str | None = None
    if frontier:
        lo_pr, hi_pr = min(c.eval_pass_rate for c in frontier), max(c.eval_pass_rate for c in frontier)
        lo_c, hi_c = min(c.avg_cost_usd for c in frontier), max(c.avg_cost_usd for c in frontier)
        lo_l, hi_l = min(c.p95_latency_ms for c in frontier), max(c.p95_latency_ms for c in frontier)
        lo_e, hi_e = min(c.error_rate for c in frontier), max(c.error_rate for c in frontier)
        def _dist(c: AgentConfigMetrics) -> tuple[float, str]:
            axes = (
                (hi_pr - c.eval_pass_rate) / (hi_pr - lo_pr) if hi_pr > lo_pr else 0.0,
                (c.avg_cost_usd - lo_c) / (hi_c - lo_c) if hi_c > lo_c else 0.0,
                (c.p95_latency_ms - lo_l) / (hi_l - lo_l) if hi_l > lo_l else 0.0,
                (c.error_rate - lo_e) / (hi_e - lo_e) if hi_e > lo_e else 0.0,
            )
            return (math.sqrt(sum(a * a for a in axes)), c.config_id)
        recommended = min(frontier, key=_dist).config_id

    return ParetoSelection(tuple(c.config_id for c in frontier), recommended, tuple(dominated), tuple(sorted(rejected)), reasons)


def evaluate_weekly_live_gate(
    baseline: AgentConfigMetrics,
    live_window: LiveWindowSnapshot | None,
    policy: WeeklyGatePolicy,
    *,
    telemetry_loader: Callable[[], LiveWindowSnapshot] | None = None,
) -> WeeklyGateVerdict:
    """Gate a weekly live telemetry window against its eval baseline and hard SLOs."""
    base, pol = _validate_config(baseline), _validate_policy(policy)
    snap_raw = live_window
    if snap_raw is None:
        if telemetry_loader is None:
            raise ParetoEvalError("EMPTY_INPUT", "live_window or telemetry_loader is required")
        try:
            snap_raw = telemetry_loader()
        except Exception as exc:
            raise ParetoEvalError("LOADER_FAILED", f"telemetry loader failed: {exc}") from exc
    if not isinstance(snap_raw, LiveWindowSnapshot):
        raise ParetoEvalError("LOADER_FAILED", "live snapshot must be a LiveWindowSnapshot instance")
    if not str(snap_raw.week_id).strip() or not str(snap_raw.config_id).strip():
        raise ParetoEvalError("MALFORMED_SPEC", "week_id and config_id must be non-empty")
    _check_metrics(snap_raw.eval_pass_rate, snap_raw.avg_cost_usd, snap_raw.p95_latency_ms, snap_raw.error_rate, "live")
    if snap_raw.sample_count < 0:
        raise ParetoEvalError("OUT_OF_RANGE", "live.sample_count must be >= 0")

    if snap_raw.sample_count < pol.min_live_samples:
        return WeeklyGateVerdict(snap_raw.week_id, snap_raw.config_id, "hold", ("insufficient_samples",), {"sample_count": float(snap_raw.sample_count)})

    pass_drop = round(base.eval_pass_rate - snap_raw.eval_pass_rate, 6)
    cost_ratio = round(snap_raw.avg_cost_usd / base.avg_cost_usd, 6) if base.avg_cost_usd > 0 else (1.0 if snap_raw.avg_cost_usd == 0 else math.inf)
    lat_ratio = round(snap_raw.p95_latency_ms / base.p95_latency_ms, 6)
    triggers = tuple(flag for flag, hit in (
        ("pass_rate_breach", snap_raw.eval_pass_rate < pol.min_pass_rate),
        ("pass_rate_drop", pass_drop > pol.max_pass_rate_drop),
        ("cost_breach", snap_raw.avg_cost_usd > pol.max_cost_usd),
        ("cost_spike", cost_ratio > pol.max_cost_increase_ratio),
        ("latency_breach", snap_raw.p95_latency_ms > pol.max_p95_latency_ms),
        ("latency_spike", lat_ratio > pol.max_latency_increase_ratio),
        ("error_rate_breach", snap_raw.error_rate > pol.max_error_rate),
    ) if hit)
    return WeeklyGateVerdict(snap_raw.week_id, snap_raw.config_id, "rollback" if triggers else "promote", triggers, {"pass_rate_drop": pass_drop, "cost_ratio": cost_ratio, "latency_ratio": lat_ratio, "error_rate": snap_raw.error_rate})


def run_pareto_eval_suite() -> dict[str, Any]:
    """Run 12 fixed deterministic scenarios comparing quality-only baseline vs Pareto gate."""
    pol = WeeklyGatePolicy()
    base_cfg = AgentConfigMetrics("balanced", "md", "hybrid", "v2", 0.93, 0.012, 650.0, 0.01)
    cands = [
        AgentConfigMetrics("heavy", "lg", "hybrid", "v1", 0.95, 0.048, 1950.0, 0.01),
        base_cfg,
        AgentConfigMetrics("fast", "sm", "bm25", "v2", 0.87, 0.004, 280.0, 0.02),
        AgentConfigMetrics("overbudget", "xl", "hybrid", "v1", 0.97, 0.120, 3200.0, 0.01),
    ]
    sel = select_pareto_config(cands, pol)
    naive_pick = max(cands, key=lambda c: c.eval_pass_rate).config_id
    cases = [
        ("balanced", sel.recommended_id or "", naive_pick),
        ("rejected", "rejected" if "overbudget" in sel.rejected_ids else "accepted", "accepted"),
        ("excluded", "excluded" if "overbudget" not in sel.frontier_ids else "included", "included"),
    ]
    for snap, expected in (
        (LiveWindowSnapshot("W01", "balanced", 0.92, 0.013, 700.0, 0.015, 120), "promote"),
        (LiveWindowSnapshot("W02", "balanced", 0.93, 0.012, 640.0, 0.01, 15), "hold"),
        (LiveWindowSnapshot("W03", "balanced", 0.86, 0.012, 650.0, 0.01, 100), "rollback"),
        (LiveWindowSnapshot("W04", "balanced", 0.93, 0.018, 650.0, 0.01, 100), "rollback"),
        (LiveWindowSnapshot("W05", "balanced", 0.93, 0.012, 950.0, 0.01, 100), "rollback"),
        (LiveWindowSnapshot("W06", "balanced", 0.93, 0.012, 650.0, 0.07, 100), "rollback"),
        (LiveWindowSnapshot("W07", "balanced", 0.89, 0.015, 845.0, 0.05, 30), "promote"),
        (LiveWindowSnapshot("W08", "balanced", 0.94, 0.06, 600.0, 0.01, 80), "rollback"),
        (LiveWindowSnapshot("W09", "balanced", 0.93, 0.012, 660.0, 0.02, 50), "promote"),
    ):
        cases.append((expected, evaluate_weekly_live_gate(base_cfg, snap, pol).action, "promote"))
    gate_ok = sum(1 for exp, got, _ in cases if got == exp)
    naive_ok = sum(1 for exp, _, nv in cases if nv == exp)
    return {
        "total_cases": len(cases),
        "naive_correct": naive_ok,
        "gate_correct": gate_ok,
        "naive_accuracy": round(naive_ok / len(cases), 4),
        "gate_accuracy": round(gate_ok / len(cases), 4),
        "recommended_config": sel.recommended_id,
        "frontier_ids": list(sel.frontier_ids),
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pareto eval selection & weekly live-drift gate")
    parser.add_argument("--eval", action="store_true", help="Run fixed 12-case eval suite")
    args = parser.parse_args(argv)
    if args.eval:
        print(json.dumps(run_pareto_eval_suite(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
