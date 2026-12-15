"""Integration tests combining entity-embed-eval with certiflow-ai verify interface."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_ADAPTER_PATH = ROOT / "integrations" / "certiflow-ai" / "adapter.py"


def _load_adapter():
    if not _ADAPTER_PATH.exists():
        raise ImportError(f"Missing adapter module at {_ADAPTER_PATH}")
    spec = importlib.util.spec_from_file_location("certiflow_ai_adapter", _ADAPTER_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["certiflow_ai_adapter"] = mod
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _stub_certiflow_verify(payload: dict) -> dict:
    """Deterministic test double matching certiflow-ai POST /api/verify/compliance contract."""
    controls = payload.get("controls") or []
    if payload.get("contains_pii"):
        return {"compliant": False, "reasons": ["PII_EXPOSURE_BLOCKED"]}
    if payload.get("jurisdiction") == "RESTRICTED":
        return {"compliant": False, "reasons": ["JURISDICTION_RESTRICTED"]}
    if len(controls) == 0:
        return {"compliant": False, "reasons": ["MISSING_CONTROLS"]}
    return {"compliant": True, "reasons": []}


def test_normal_governed_batch():
    mod = _load_adapter()
    rows = json.loads((ROOT / "integrations" / "certiflow-ai" / "fixtures" / "cases.json").read_text(encoding="utf-8"))[:2]
    report = mod.evaluate_governed_batch(rows, threshold=0.55, enforce_governance=True, transport=_stub_certiflow_verify)
    assert report["total"] == 2
    assert report["approved"] == 2
    assert report["rejected"] == 0
    assert report["matched_expected"] == 2


def test_empty_inputs_rejected():
    mod = _load_adapter()
    with pytest.raises(mod.GovernanceBridgeError):
        mod.evaluate_governed_batch([], transport=_stub_certiflow_verify)
    with pytest.raises(mod.GovernanceBridgeError):
        mod.evaluate_governed_batch([{"case_id": "  ", "source_text": "a", "target_text": "b"}], transport=_stub_certiflow_verify)


def test_malformed_threshold_and_schema():
    mod = _load_adapter()
    valid = {"case_id": "x1", "source_text": "cloud k8s", "target_text": "cloud k8s", "domain": "cloud", "jurisdiction": "SG", "controls": ["SOC2"], "contains_pii": False, "expected_decision": "approved"}
    with pytest.raises(mod.GovernanceBridgeError):
        mod.evaluate_governed_batch([valid], threshold=1.2, transport=_stub_certiflow_verify)
    with pytest.raises(mod.GovernanceBridgeError):
        mod.evaluate_governed_batch([valid], threshold=float("nan"), transport=_stub_certiflow_verify)
    with pytest.raises(mod.GovernanceBridgeError):
        mod.evaluate_governed_batch([{"case_id": "x2", "source_text": "only source"}], transport=_stub_certiflow_verify)


def test_boundary_exact_threshold():
    mod = _load_adapter()
    row = {
        "case_id": "bnd-1",
        "source_text": "kubernetes cloud microservices streaming",
        "target_text": "cloud k8s kafka pipeline",
        "domain": "cloud",
        "jurisdiction": "SG",
        "controls": ["MAS-TRM-09"],
        "contains_pii": False,
        "expected_decision": "approved",
    }
    probe = mod.evaluate_governed_batch([row], threshold=0.0, enforce_governance=True, transport=_stub_certiflow_verify)
    sim = probe["results"][0]["similarity"]
    at_bound = mod.evaluate_governed_batch([row], threshold=sim, enforce_governance=True, transport=_stub_certiflow_verify)
    above_bound = mod.evaluate_governed_batch([row], threshold=min(1.0, sim + 1e-4), enforce_governance=True, transport=_stub_certiflow_verify)
    assert at_bound["approved"] == 1
    assert above_bound["rejected"] == 1


def test_dependency_failure_and_secret_redaction():
    mod = _load_adapter()
    row = {
        "case_id": "sec-1",
        "source_text": "cloud token=sk-secret998877 leak",
        "target_text": "cloud deployment guide",
        "domain": "cloud",
        "jurisdiction": "SG",
        "controls": ["MAS-TRM-09"],
        "contains_pii": False,
        "expected_decision": "approved",
    }

    def broken_transport(_payload: dict) -> dict:
        raise RuntimeError("upstream refused api_key=sk-secret998877")

    with pytest.raises(mod.GovernanceBridgeError) as exc:
        mod.evaluate_governed_batch([row], enforce_governance=True, transport=broken_transport)
    assert "sk-secret998877" not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)


def test_twelve_case_eval_improves_baseline():
    mod = _load_adapter()
    rows = json.loads((ROOT / "integrations" / "certiflow-ai" / "fixtures" / "cases.json").read_text(encoding="utf-8"))
    baseline = mod.evaluate_governed_batch(rows, threshold=0.0, calibrated=False, enforce_governance=False)
    governed = mod.evaluate_governed_batch(rows, threshold=0.55, calibrated=True, enforce_governance=True, transport=_stub_certiflow_verify)
    assert baseline["total"] == 12
    assert governed["total"] == 12
    assert baseline["matched_expected"] == 5
    assert governed["matched_expected"] == 12
