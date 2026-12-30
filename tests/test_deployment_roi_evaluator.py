"""Tests for multi-domain AI deployment ROI and EBITDA impact evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from entity_embed_eval.deployment_roi_evaluator import (
    DeploymentInputError,
    evaluate_deployment_portfolio,
    evaluate_roi_suite,
    load_deployments_file,
    main,
)


def _dep(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "deployment_id": "hc-rag-1",
        "domain": "healthcare",
        "monthly_gross_savings_cents": 2_500_000,
        "monthly_revenue_uplift_cents": 500_000,
        "monthly_inference_cost_cents": 400_000,
        "monthly_ops_cost_cents": 200_000,
        "one_time_build_cost_cents": 4_800_000,
        "eval_f1_before": 0.72,
        "eval_f1_after": 0.89,
    }
    base.update(overrides)
    return base


def test_normal_profitable_deployment_computes_exact_cents_and_payback() -> None:
    res = evaluate_deployment_portfolio([_dep()], min_f1_lift=0.05)
    assert res["portfolio_approved"] is True
    assert res["total_monthly_ebitda_delta_cents"] == 2_400_000
    assert res["total_annual_ebitda_delta_cents"] == 28_800_000
    row = res["deployments"][0]
    assert row["decision"] == "ship"
    assert row["payback_months"] == 2


def test_empty_input_rejected() -> None:
    with pytest.raises(DeploymentInputError, match="empty"):
        evaluate_deployment_portfolio([])


def test_malformed_input_types_and_missing_keys_rejected() -> None:
    with pytest.raises(DeploymentInputError, match="missing"):
        evaluate_deployment_portfolio([{"deployment_id": "x"}])
    with pytest.raises(DeploymentInputError, match="integer"):
        evaluate_deployment_portfolio([_dep(monthly_inference_cost_cents=123.45)])
    with pytest.raises(DeploymentInputError, match="negative"):
        evaluate_deployment_portfolio([_dep(monthly_ops_cost_cents=-1)])


def test_boundary_breakeven_zero_build_cost_and_f1_bounds() -> None:
    zero_build = _dep(one_time_build_cost_cents=0, eval_f1_before=0.0, eval_f1_after=1.0)
    res_zero = evaluate_deployment_portfolio([zero_build])
    assert res_zero["deployments"][0]["payback_months"] == 0
    assert res_zero["deployments"][0]["decision"] == "ship"

    with pytest.raises(DeploymentInputError, match="eval_f1"):
        evaluate_deployment_portfolio([_dep(eval_f1_after=1.01)])


def test_missing_or_corrupt_file_raises_error(tmp_path: Path) -> None:
    with pytest.raises(DeploymentInputError, match="missing"):
        load_deployments_file(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{broken", encoding="utf-8")
    with pytest.raises(DeploymentInputError, match="malformed"):
        load_deployments_file(bad)
    obj = tmp_path / "obj.json"
    obj.write_text("{}", encoding="utf-8")
    with pytest.raises(DeploymentInputError, match="list"):
        load_deployments_file(obj)


def test_property_domain_and_portfolio_conservation_and_blocks() -> None:
    items = [
        _dep(deployment_id="hc-ok", domain="healthcare"),
        _dep(deployment_id="fin-loss", domain="financial", monthly_gross_savings_cents=100_000, monthly_revenue_uplift_cents=0),  # noqa: E501
        _dep(deployment_id="sw-no-lift", domain="software", eval_f1_before=0.80, eval_f1_after=0.81),
    ]
    res = evaluate_deployment_portfolio(items, min_f1_lift=0.05)
    assert res["portfolio_approved"] is False
    assert sum(res["counts"].values()) == len(items)
    assert sum(d["monthly_ebitda_delta_cents"] for d in res["by_domain"].values()) == res["total_monthly_ebitda_delta_cents"]  # noqa: E501
    by_id = {d["deployment_id"]: d["decision"] for d in res["deployments"]}
    assert by_id == {"hc-ok": "ship", "fin-loss": "hold_negative_roi", "sw-no-lift": "hold_low_lift"}


def test_eval_suite_and_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = evaluate_roi_suite()
    assert report["baseline_caught"] < report["evaluator_caught"] == report["total_cases"]
    assert main(["--eval"]) == 0
    assert json.loads(capsys.readouterr().out)["evaluator_caught"] == report["total_cases"]
    loss_file = tmp_path / "loss.json"
    loss_file.write_text(json.dumps([_dep(monthly_gross_savings_cents=0, monthly_revenue_uplift_cents=0)]), encoding="utf-8")  # noqa: E501
    assert main(["--input", str(loss_file)]) == 1
