"""Multi-domain AI deployment ROI and EBITDA impact evaluator using exact integer cents."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

MONEY_KEYS = (
    "monthly_gross_savings_cents",
    "monthly_revenue_uplift_cents",
    "monthly_inference_cost_cents",
    "monthly_ops_cost_cents",
    "one_time_build_cost_cents",
)
REQUIRED_KEYS = ("deployment_id", "domain", "eval_f1_before", "eval_f1_after") + MONEY_KEYS


class DeploymentInputError(ValueError):
    """Raised when a deployment ROI record or JSON file is missing or malformed."""


def _req_non_neg_int(item: Dict[str, Any], key: str) -> int:
    val = item.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise DeploymentInputError(f"field '{key}' must be an integer")
    if val < 0:
        raise DeploymentInputError(f"field '{key}' must not be negative")
    return val


def _req_f1(item: Dict[str, Any], key: str) -> float:
    val = item.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise DeploymentInputError(f"field '{key}' must be a finite number")
    f = float(val)
    if not (0.0 <= f <= 1.0):
        raise DeploymentInputError(f"field '{key}' must be in [0.0, 1.0]")
    return f


def _evaluate_one(item: Dict[str, Any], min_f1_lift: float, max_payback_months: int) -> Dict[str, Any]:
    if not isinstance(item, dict):
        raise DeploymentInputError("deployment entry must be a dict")
    missing = [k for k in REQUIRED_KEYS if k not in item]
    if missing:
        raise DeploymentInputError(f"missing required fields: {', '.join(missing)}")
    dep_id = str(item["deployment_id"]).strip()
    domain = str(item["domain"]).strip().lower()
    if not dep_id or not domain:
        raise DeploymentInputError("deployment_id and domain must be non-empty")

    savings = _req_non_neg_int(item, "monthly_gross_savings_cents")
    uplift = _req_non_neg_int(item, "monthly_revenue_uplift_cents")
    inf_cost = _req_non_neg_int(item, "monthly_inference_cost_cents")
    ops_cost = _req_non_neg_int(item, "monthly_ops_cost_cents")
    build_cost = _req_non_neg_int(item, "one_time_build_cost_cents")
    f1_before = _req_f1(item, "eval_f1_before")
    f1_after = _req_f1(item, "eval_f1_after")

    f1_lift = round(f1_after - f1_before, 6)
    monthly_delta = (savings + uplift) - (inf_cost + ops_cost)
    if build_cost == 0:
        payback: Optional[int] = 0
    elif monthly_delta <= 0:
        payback = None
    else:
        payback = (build_cost + monthly_delta - 1) // monthly_delta

    if monthly_delta <= 0:
        decision = "hold_negative_roi"
    elif f1_lift < min_f1_lift:
        decision = "hold_low_lift"
    elif payback is None or payback > max_payback_months:
        decision = "hold_slow_payback"
    else:
        decision = "ship"

    return {
        "deployment_id": dep_id,
        "domain": domain,
        "monthly_ebitda_delta_cents": monthly_delta,
        "annual_ebitda_delta_cents": monthly_delta * 12,
        "one_time_build_cost_cents": build_cost,
        "payback_months": payback,
        "f1_lift": f1_lift,
        "decision": decision,
    }


def evaluate_deployment_portfolio(
    deployments: List[Dict[str, Any]],
    min_f1_lift: float = 0.05,
    max_payback_months: int = 12,
) -> Dict[str, Any]:
    """Evaluates AI deployments across domains with exact integer-cent EBITDA impact and payback gates."""
    if not isinstance(deployments, list) or not deployments:
        raise DeploymentInputError("deployments list must not be empty")
    if max_payback_months < 0:
        raise DeploymentInputError("max_payback_months must be non-negative")

    results = [_evaluate_one(item, min_f1_lift, max_payback_months) for item in deployments]
    counts: Dict[str, int] = {"ship": 0, "hold_negative_roi": 0, "hold_low_lift": 0, "hold_slow_payback": 0}
    by_domain: Dict[str, Dict[str, int]] = {}
    total_monthly = 0
    for row in results:
        counts[row["decision"]] += 1
        total_monthly += row["monthly_ebitda_delta_cents"]
        dom = by_domain.setdefault(row["domain"], {"count": 0, "monthly_ebitda_delta_cents": 0})
        dom["count"] += 1
        dom["monthly_ebitda_delta_cents"] += row["monthly_ebitda_delta_cents"]

    return {
        "portfolio_approved": counts["ship"] == len(results),
        "total_deployments": len(results),
        "counts": counts,
        "total_monthly_ebitda_delta_cents": total_monthly,
        "total_annual_ebitda_delta_cents": total_monthly * 12,
        "by_domain": dict(sorted(by_domain.items())),
        "deployments": results,
    }


def load_deployments_file(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise DeploymentInputError(f"missing deployments file: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DeploymentInputError(f"malformed JSON in {path}: {exc}") from exc
    if not isinstance(raw, list):
        raise DeploymentInputError("deployments file root must be a JSON list")
    return raw


def evaluate_roi_suite() -> Dict[str, Any]:
    def mk(did: str, domain: str, sav: int, up: int, inf: int, ops: int, bld: int, fb: float, fa: float) -> Dict[str, Any]:  # noqa: E501
        return {
            "deployment_id": did, "domain": domain,
            "monthly_gross_savings_cents": sav, "monthly_revenue_uplift_cents": up,
            "monthly_inference_cost_cents": inf, "monthly_ops_cost_cents": ops,
            "one_time_build_cost_cents": bld, "eval_f1_before": fb, "eval_f1_after": fa,
        }

    cases = [
        (mk("c1", "healthcare", 2_500_000, 500_000, 400_000, 200_000, 4_800_000, 0.72, 0.89), "ship"),
        (mk("c2", "financial", 1_800_000, 900_000, 300_000, 200_000, 6_000_000, 0.65, 0.81), "ship"),
        (mk("c3", "software", 900_000, 0, 100_000, 100_000, 0, 0.50, 0.62), "ship"),
        (mk("c4", "consumer", 4_000_000, 1_000_000, 1_000_000, 500_000, 12_000_000, 0.70, 0.75), "ship"),
        (mk("c5", "healthcare", 200_000, 0, 300_000, 100_000, 1_000_000, 0.60, 0.90), "hold_negative_roi"),
        (mk("c6", "financial", 500_000, 0, 400_000, 100_000, 500_000, 0.65, 0.85), "hold_negative_roi"),
        (mk("c7", "software", 3_000_000, 0, 200_000, 100_000, 2_000_000, 0.80, 0.82), "hold_low_lift"),
        (mk("c8", "consumer", 1_500_000, 0, 100_000, 100_000, 1_000_000, 0.85, 0.84), "hold_low_lift"),
        (mk("c9", "healthcare", 600_000, 0, 200_000, 100_000, 9_000_000, 0.60, 0.85), "hold_slow_payback"),
        (mk("c10", "services", 800_000, 0, 200_000, 100_000, 8_000_000, 0.55, 0.78), "hold_slow_payback"),
        (mk("c11", "services", 0, 0, 150_000, 50_000, 500_000, 0.50, 0.95), "hold_negative_roi"),
        (mk("c12", "software", 1_000_000, 0, 200_000, 100_000, 10_000_000, 0.60, 0.79), "hold_slow_payback"),
    ]
    baseline_caught = evaluator_caught = 0
    for item, want in cases:
        # Baseline only checks offline F1 lift >= 0.05 without cost or payback gating
        base_ship = (item["eval_f1_after"] - item["eval_f1_before"]) >= 0.05
        if (base_ship and want == "ship") or (not base_ship and want != "ship"):
            baseline_caught += 1
        got = evaluate_deployment_portfolio([item])["deployments"][0]["decision"]
        if got == want:
            evaluator_caught += 1
    return {"total_cases": len(cases), "baseline_caught": baseline_caught, "evaluator_caught": evaluator_caught}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-domain AI deployment ROI & EBITDA impact evaluator")
    parser.add_argument("--eval", action="store_true", help="Run the fixed 12-case ROI & lift suite")
    parser.add_argument("--input", type=Path, help="Evaluate a JSON list of deployment records")
    args = parser.parse_args(argv)
    if args.eval:
        print(json.dumps(evaluate_roi_suite(), indent=2, sort_keys=True))
        return 0
    if args.input:
        res = evaluate_deployment_portfolio(load_deployments_file(args.input))
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["portfolio_approved"] else 1
    parser.error("pass --eval or --input <path>")
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
