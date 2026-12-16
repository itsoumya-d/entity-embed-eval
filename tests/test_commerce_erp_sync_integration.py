import copy
import importlib.util
import json
from pathlib import Path
import sys
import urllib.error

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_ADAPTER_PATH = _ROOT / "integrations" / "commerce-erp-sync" / "adapter.py"
_EXAMPLE_PATH = _ROOT / "integrations" / "commerce-erp-sync" / "example.py"
_FIXTURE_PATH = _ROOT / "tests" / "fixtures" / "commerce_erp_sync_cases.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_normal_batch_qualifies_and_syncs_via_http():
    mod = _load_module("commerce_erp_adapter", _ADAPTER_PATH)
    ex = _load_module("commerce_erp_example", _EXAMPLE_PATH)
    rows = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))

    server, base_url = ex.start_local_commerce_stub()
    try:
        baseline = mod.sync_qualified_creator_sales(
            rows, base_url=base_url, min_similarity=0.0, calibrated=False
        )
        gated = mod.sync_qualified_creator_sales(
            rows, base_url=base_url, min_similarity=0.50, calibrated=True
        )
    finally:
        server.shutdown()
        server.server_close()

    assert baseline.matched_expected == 6
    assert gated.rows_in == 10
    assert gated.rows_qualified == 5
    assert gated.rows_rejected == 5
    assert gated.rows_in == gated.rows_qualified + gated.rows_rejected
    assert gated.matched_expected == 10
    assert gated.settled_minor_total == 62300
    assert sorted(gated.creator_summaries.keys()) == [
        "creator-berlin-01",
        "creator-eu-02",
        "creator-uk-03",
    ]


def test_empty_batch_returns_zero_report():
    mod = _load_module("commerce_erp_adapter", _ADAPTER_PATH)
    called = False

    def fail_if_called(*_args):
        nonlocal called
        called = True
        return {}

    out = mod.sync_qualified_creator_sales([], requester=fail_if_called)
    assert out.rows_in == 0 and out.rows_qualified == 0 and out.rows_rejected == 0
    assert out.settled_minor_total == 0
    assert called is False


def test_malformed_row_raises_explicit_error():
    mod = _load_module("commerce_erp_adapter", _ADAPTER_PATH)
    ok_req = lambda _m, _u, _p, _t: {"status": "ok"}

    with pytest.raises(mod.CommerceErpSyncError, match="Invalid base_url"):
        mod.CommerceErpHttpClient("ftp://invalid")

    bad_rows = [
        {"event_id": "", "order_id": "o1", "creator_id": "c1", "platform": "shopify", "text": "x", "amount_minor": 100},
        {"event_id": "e1", "order_id": "o1", "creator_id": "c1", "platform": "unknown", "text": "x", "amount_minor": 100},
        {"event_id": "e1", "order_id": "o1", "creator_id": "c1", "platform": "shopify", "text": "x", "amount_minor": True},
        {"event_id": "e1", "order_id": "o1", "creator_id": "c1", "platform": "shopify", "text": "x", "amount_minor": -5},
    ]
    for row in bad_rows:
        with pytest.raises(mod.CommerceErpSyncError, match="Malformed attribution row"):
            mod.sync_qualified_creator_sales([row], requester=ok_req)


def test_boundary_similarity_and_refund_status():
    mod = _load_module("commerce_erp_adapter", _ADAPTER_PATH)
    rows = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))

    zero_amt_row = dict(rows[0], amount_minor=0)
    calls = []

    def stub_req(method, url, payload, _timeout):
        calls.append((method, url))
        if url.endswith("/health"):
            return {"status": "ok"}
        return {"creator_id": "creator-berlin-01", "total_gmv": 0.0}

    out_zero = mod.sync_qualified_creator_sales([zero_amt_row], min_similarity=0.50, requester=stub_req)
    assert out_zero.rows_qualified == 1 and out_zero.settled_minor_total == 0

    strict = mod.sync_qualified_creator_sales(rows, min_similarity=0.9999, requester=stub_req)
    assert strict.rows_qualified == 0 and strict.rows_rejected == 10


def test_http_dependency_failure_timeout_and_bad_status(monkeypatch):
    mod = _load_module("commerce_erp_adapter", _ADAPTER_PATH)
    rows = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))[:1]

    def timeout_urlopen(*_args, **_kwargs):
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", timeout_urlopen)
    with pytest.raises(mod.CommerceErpSyncError, match="Transport failure"):
        mod.sync_qualified_creator_sales(rows, base_url="http://127.0.0.1:9")

    def unhealthy_req(_m, url, _p, _t):
        if url.endswith("/health"):
            return {"status": "degraded"}
        return {}

    with pytest.raises(mod.CommerceErpSyncError, match="Unhealthy"):
        mod.sync_qualified_creator_sales(rows, requester=unhealthy_req)


def test_invariant_no_input_mutation_and_deterministic_repeat():
    mod = _load_module("commerce_erp_adapter", _ADAPTER_PATH)
    ex = _load_module("commerce_erp_example", _EXAMPLE_PATH)
    rows = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    before = copy.deepcopy(rows)

    server, base_url = ex.start_local_commerce_stub()
    try:
        r1 = mod.sync_qualified_creator_sales(rows, base_url=base_url, min_similarity=0.50)
        r2 = mod.sync_qualified_creator_sales(rows, base_url=base_url, min_similarity=0.50)
    finally:
        server.shutdown()
        server.server_close()

    assert rows == before
    assert r1.accepted_ids == r2.accepted_ids
    assert r1.rejected_ids == r2.rejected_ids
    assert r1.settled_minor_total == r2.settled_minor_total
