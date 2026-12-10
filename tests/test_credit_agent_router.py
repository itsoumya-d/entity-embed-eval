"""Unit tests for multi-market credit & AI agent workflow router."""

import pytest
from fastapi.testclient import TestClient

from entity_embed_eval import (
    CreditAgentError,
    CreditAgentRequest,
    evaluate_credit_agent_request,
    run_credit_agent_benchmark,
)
from entity_embed_eval.service import app


def test_normal_market_approval_and_fastapi_endpoint():
    res = evaluate_credit_agent_request(
        CreditAgentRequest("req-1", "SG", 1_000_000, 1800, 12, "sme credit bureau verification", ("sme credit bureau verification rules",), "fetch_credit_bureau")
    )
    assert res.decision == "APPROVED_WITH_CONTEXT"
    assert res.groundedness >= 0.5
    assert len(res.audit_sha256) == 64

    client = TestClient(app)
    http = client.post(
        "/v1/credit-agent/evaluate",
        json={
            "request_id": "api-1",
            "market": "SG",
            "principal_cents": 500000,
            "apr_bps": 1500,
            "term_months": 6,
            "prompt_text": "verify merchant credit bureau limit",
            "context_docs": ["verify merchant credit bureau limit"],
            "requested_tool": "compute_dti",
        },
    )
    assert http.status_code == 200
    assert http.json()["decision"] == "APPROVED_WITH_CONTEXT"


def test_empty_inputs_raise_value_error():
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_credit_agent_request(CreditAgentRequest("  ", "SG", 100, 500, 6, "ok", ("ok",)))
    with pytest.raises(ValueError, match="context_docs"):
        evaluate_credit_agent_request(CreditAgentRequest("r1", "SG", 100, 500, 6, "ok", ()))


def test_malformed_market_and_unapproved_tool_blocked():
    with pytest.raises(ValueError, match="Unsupported market"):
        evaluate_credit_agent_request(CreditAgentRequest("r2", "XX", 100, 500, 6, "ok", ("ok",)))
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_credit_agent_request(CreditAgentRequest("r3", "SG", -10, 500, 6, "ok", ("ok",)))
    blocked = evaluate_credit_agent_request(
        CreditAgentRequest("r4", "ID", 1000, 500, 6, "run export ledger", ("run export ledger",), "raw_sql_shell")
    )
    assert blocked.decision == "BLOCKED_TOOL"


def test_exact_statutory_exposure_and_apr_boundaries():
    at_limit = evaluate_credit_agent_request(
        CreditAgentRequest("bnd-1", "SG", 1_500_000, 2400, 24, "sme loan limit", ("sme loan limit",))
    )
    assert at_limit.decision == "APPROVED_WITH_CONTEXT"

    over_exposure = evaluate_credit_agent_request(
        CreditAgentRequest("bnd-2", "SG", 1_500_001, 2400, 24, "sme loan limit", ("sme loan limit",))
    )
    assert over_exposure.decision == "REQUIRES_HUMAN_REVIEW"

    over_apr = evaluate_credit_agent_request(
        CreditAgentRequest("bnd-3", "SG", 1_000_000, 2401, 12, "sme loan limit", ("sme loan limit",))
    )
    assert over_apr.decision == "REQUIRES_HUMAN_REVIEW"


def test_external_provider_timeout_raises_credit_agent_error():
    def timeout_provider(_mkt: str, _prompt: str):
        raise TimeoutError("inference gateway timed out after 5s")

    with pytest.raises(CreditAgentError, match="timed out"):
        evaluate_credit_agent_request(
            CreditAgentRequest("ext-1", "SG", 50000, 1200, 6, "sme loan", ("sme loan",)),
            provider_caller=timeout_provider,
        )
    with pytest.raises(CreditAgentError, match="malformed"):
        evaluate_credit_agent_request(
            CreditAgentRequest("ext-2", "SG", 50000, 1200, 6, "sme loan", ("sme loan",)),
            provider_caller=lambda _m, _p: {"summary": 123},
        )


def test_order_invariant_audit_digest_and_12_case_benchmark():
    a = evaluate_credit_agent_request(CreditAgentRequest("inv", "sg", 1000, 1200, 6, "loan doc", ("doc a", "loan b")))
    b = evaluate_credit_agent_request(CreditAgentRequest("inv", "SG", 1000, 1200, 6, "loan doc", ("loan b", "doc a")))
    assert a.audit_sha256 == b.audit_sha256
    bench = run_credit_agent_benchmark()
    assert bench.total_cases == 12
    assert bench.baseline_passed == 4
    assert bench.router_passed == 12
    assert bench.router_accuracy == 1.0
