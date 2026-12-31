"""Integration tests for entity-embed-eval + intercoll-repayment-ops adapter."""

from __future__ import annotations

import importlib.util
import sys
import threading
from http.server import HTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
INTEG_DIR = ROOT / "integrations" / "intercoll-repayment-ops"


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


adapter = _load("ee_ro_adapter_test", INTEG_DIR / "adapter.py")
example = _load("ee_ro_example_test", INTEG_DIR / "example.py")


@pytest.fixture()
def upstream_url():
    server = HTTPServer(("127.0.0.1", 0), example.make_handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def test_normal_fetch_and_resolution(upstream_url: str) -> None:
    client = adapter.RepaymentOpsEntityClient(upstream_url)
    assert client.health() == {"status": "ok"}
    accounts = client.fetch_accounts()
    assert len(accounts) == 3
    res = adapter.resolve_against_accounts("c1", "M. Sngh", accounts)
    assert res.matched_account_id == "DM-2087"
    assert res.governance_hold is True
    assert res.reason == "matched_hold:FinancialHardship"


def test_empty_query_and_empty_accounts() -> None:
    assert adapter.resolve_against_accounts("e1", "", example.SAMPLE_ACCOUNTS).reason == "empty_query"
    assert adapter.resolve_against_accounts("e2", "A. Taylor", []).reason == "empty_accounts"


def test_invalid_base_url_and_unreachable_upstream() -> None:
    with pytest.raises(adapter.RepaymentOpsIntegrationError, match="http://"):
        adapter.RepaymentOpsEntityClient("ftp://bad")
    client = adapter.RepaymentOpsEntityClient("http://127.0.0.1:9", timeout_s=0.3)
    with pytest.raises(adapter.RepaymentOpsIntegrationError, match="upstream GET /api/accounts failed"):
        client.fetch_accounts()


def test_audit_endpoint_public_contract(upstream_url: str) -> None:
    client = adapter.RepaymentOpsEntityClient(upstream_url)
    audit = client.fetch_audit()
    assert len(audit) == 1
    assert audit[0]["accountId"] == "DM-2087"


def test_trigram_similarity_property_bounds() -> None:
    assert adapter.trigram_cosine("A. Taylor", "A. Taylor") == 1.0
    assert adapter.trigram_cosine("", "A. Taylor") == 0.0
    score = adapter.trigram_cosine("M. Sngh", "M. Singh")
    assert 0.0 < score <= 1.0


def test_eval_fixtures_baseline_vs_adapter(upstream_url: str) -> None:
    client = adapter.RepaymentOpsEntityClient(upstream_url)
    report = adapter.evaluate_entity_fixtures(
        INTEG_DIR / "fixtures" / "eval_cases.json",
        client.fetch_accounts(),
    )
    assert report["total"] == 8
    assert report["baseline_matched"] == 4
    assert report["adapter_matched"] == 8
