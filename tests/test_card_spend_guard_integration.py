import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_ADAPTER_PATH = Path(__file__).resolve().parent.parent / "integrations" / "card-spend-control-guard" / "adapter.py"
_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "spend_guard_cases.json"


def _load_adapter():
    spec = importlib.util.spec_from_file_location("spend_guard_adapter", _ADAPTER_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["spend_guard_adapter"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_normal_batch_conserves_counts_and_lifts_eval_over_baseline():
    mod = _load_adapter()
    rows = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    ok_guard = lambda: mod.SpendGuardCliResult(ops=10000, elapsed_ms=95, ledger_residual=0, guarded_passed=12, guarded_total=12)

    base = mod.score_and_guard_batch(rows, guard_runner=None, min_finance_similarity=0.25, calibrated=False)
    gated = mod.score_and_guard_batch(rows, guard_runner=ok_guard, min_finance_similarity=0.25, calibrated=True)

    assert base.rows_in == 12 and base.rows_in == base.rows_out + base.rows_rejected
    assert gated.rows_in == 12 and gated.rows_out == 7 and gated.rows_rejected == 5
    assert gated.rows_in == gated.rows_out + gated.rows_rejected
    assert gated.matched_expected == 12 and base.matched_expected < gated.matched_expected


def test_empty_batch_returns_zero_report():
    mod = _load_adapter()
    ok_guard = lambda: mod.SpendGuardCliResult(ops=10000, elapsed_ms=10, ledger_residual=0, guarded_passed=12, guarded_total=12)
    out = mod.score_and_guard_batch([], guard_runner=ok_guard)
    assert out.rows_in == 0 and out.rows_out == 0 and out.rows_rejected == 0 and out.matched_expected == 0


def test_malformed_row_and_missing_repo_dir_raise():
    mod = _load_adapter()
    with pytest.raises(mod.SpendGuardIntegrationError):
        mod.run_spend_guard_cli(Path("/nonexistent/card-spend-control-guard"))
    ok_guard = lambda: mod.SpendGuardCliResult(ops=10, elapsed_ms=1, ledger_residual=0, guarded_passed=12, guarded_total=12)
    with pytest.raises(mod.SpendGuardIntegrationError):
        mod.score_and_guard_batch([{"entity_id": "", "text": "x", "amount_minor": 10}], guard_runner=ok_guard)
    with pytest.raises(mod.SpendGuardIntegrationError):
        mod.score_and_guard_batch([{"entity_id": "a", "text": "x", "amount_minor": True}], guard_runner=ok_guard)


def test_boundary_similarity_and_nonzero_residual_blocks_all():
    mod = _load_adapter()
    rows = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))[:2]
    bad_ledger = lambda: mod.SpendGuardCliResult(ops=10000, elapsed_ms=80, ledger_residual=1, guarded_passed=12, guarded_total=12)
    blocked = mod.score_and_guard_batch(rows, guard_runner=bad_ledger, min_finance_similarity=0.0)
    assert blocked.rows_out == 0 and blocked.rows_rejected == 2 and not blocked.guard_passed

    ok_guard = lambda: mod.SpendGuardCliResult(ops=10000, elapsed_ms=80, ledger_residual=0, guarded_passed=12, guarded_total=12)
    strict = mod.score_and_guard_batch(rows, guard_runner=ok_guard, min_finance_similarity=0.9999)
    assert strict.rows_out == 0 and strict.rows_rejected == 2


def test_cli_dependency_failure_timeout_and_bad_exit(monkeypatch, tmp_path):
    mod = _load_adapter()
    (tmp_path / "target" / "classes").mkdir(parents=True)
    (tmp_path / "packs").mkdir()

    def timeout_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="java", timeout=1)

    monkeypatch.setattr(subprocess, "run", timeout_run)
    with pytest.raises(mod.SpendGuardIntegrationError, match="timed out"):
        mod.run_spend_guard_cli(tmp_path, timeout_sec=1.0)

    def fail_run(*args, **kwargs):
        return subprocess.CompletedProcess(args=args[0], returncode=1, stdout="", stderr="broken jvm")

    monkeypatch.setattr(subprocess, "run", fail_run)
    with pytest.raises(mod.SpendGuardIntegrationError, match="broken jvm"):
        mod.run_spend_guard_cli(tmp_path)


def test_invariant_no_input_mutation_and_deterministic_repeat():
    mod = _load_adapter()
    rows = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    before = copy.deepcopy(rows)
    ok_guard = lambda: mod.SpendGuardCliResult(ops=10000, elapsed_ms=50, ledger_residual=0, guarded_passed=12, guarded_total=12)
    r1 = mod.score_and_guard_batch(rows, guard_runner=ok_guard)
    r2 = mod.score_and_guard_batch(rows, guard_runner=ok_guard)
    assert rows == before
    assert r1.accepted_ids == r2.accepted_ids and r1.rejected_ids == r2.rejected_ids
