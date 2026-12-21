"""Tests for OAuth-guarded ticket intake classification and 12-case evaluation."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from entity_embed_eval import (
    BoardWritePolicy,
    InboundMessage,
    IntakeConfigError,
    IntakeDependencyError,
    OAuthServiceContext,
    classify_and_route_intake,
    run_intake_classifier_eval,
)
from entity_embed_eval.service import app


def _valid_auth() -> OAuthServiceContext:
    return OAuthServiceContext(principal="svc-intake-bot", scopes=("boards:write", "tickets:classify"), token_ttl_seconds=900)


def _valid_policy() -> BoardWritePolicy:
    return BoardWritePolicy(allowed_boards=("grant_ops", "ip_filings"), allowed_columns=("triage", "urgent", "review"))


def test_normal_intake_routes_via_fastapi_and_audits_write() -> None:
    client = TestClient(app)
    resp = client.post(
        "/intake/classify",
        json={
            "message_id": "msg-001",
            "sender": "founder@campus.example",
            "subject": "Patent filing deadline for semiconductor IP disclosure",
            "body": "Need provisional patent application filing before conference disclosure next week.",
            "target_board": "ip_filings",
            "target_column": "urgent",
            "operation": "upsert_item",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["category"] == "ip_disclosure"
    assert data["write_committed"] is True
    assert data["operation"] == "upsert_item"
    assert len(data["ticket_digest"]) == 64


def test_empty_input_rejected() -> None:
    with pytest.raises(IntakeConfigError, match="subject and body"):
        classify_and_route_intake(
            InboundMessage("m1", "a@b.example", "   ", "", "ip_filings", "triage", "upsert_item"),
            _valid_auth(),
            _valid_policy(),
        )
    with pytest.raises(IntakeConfigError, match="message_id"):
        classify_and_route_intake(
            InboundMessage("", "a@b.example", "Subj", "Body text", "ip_filings", "triage", "upsert_item"),
            _valid_auth(),
            _valid_policy(),
        )


def test_malformed_operation_disallowed_board_and_expired_oauth_rejected() -> None:
    delete_msg = InboundMessage("m2", "ops@example.com", "Grant report due", "Submit milestone budget", "grant_ops", "triage", "delete_board")
    res_del = classify_and_route_intake(delete_msg, _valid_auth(), _valid_policy())
    assert res_del.write_committed is False
    assert "delete_forbidden" in res_del.guardrail_reasons

    bad_board = InboundMessage("m3", "ops@example.com", "Grant report", "Budget review", "payroll_secret", "triage", "upsert_item")
    res_board = classify_and_route_intake(bad_board, _valid_auth(), _valid_policy())
    assert res_board.write_committed is False
    assert "board_not_allowlisted" in res_board.guardrail_reasons

    with pytest.raises(IntakeConfigError, match="token_ttl_seconds"):
        classify_and_route_intake(
            InboundMessage("m4", "ops@example.com", "Patent filing", "Disclosure text", "ip_filings", "triage", "upsert_item"),
            OAuthServiceContext("svc-bot", ("boards:write",), token_ttl_seconds=0),
            _valid_policy(),
        )


def test_boundary_confidence_floor_routes_ambiguous_to_human_review() -> None:
    ambiguous = InboundMessage("m5", "user@example.com", "Hello", "Please check miscellaneous update", "grant_ops", "triage", "upsert_item")
    strict_policy = BoardWritePolicy(allowed_boards=("grant_ops",), allowed_columns=("triage", "review"), min_confidence=0.95)
    res = classify_and_route_intake(ambiguous, _valid_auth(), strict_policy)
    assert res.needs_human_review is True
    assert res.write_committed is False
    assert "low_confidence_review" in res.guardrail_reasons


def test_dependency_failure_wrapped_in_clear_error() -> None:
    msg = InboundMessage("m6", "ops@example.com", "Patent filing", "Provisional patent application disclosure", "ip_filings", "urgent", "upsert_item")

    def failing_sink(_payload: dict[str, object]) -> dict[str, object]:
        raise TimeoutError("GraphQL board mutation timed out")

    with pytest.raises(IntakeDependencyError, match="GraphQL board mutation timed out"):
        classify_and_route_intake(msg, _valid_auth(), _valid_policy(), board_writer=failing_sink)


def test_invariant_determinism_and_12_case_eval() -> None:
    msg = InboundMessage("m7", "ops@example.com", "License agreement signoff", "Industry commercialization license terms", "ip_filings", "review", "upsert_item")
    r1 = classify_and_route_intake(msg, _valid_auth(), _valid_policy())
    r2 = classify_and_route_intake(msg, _valid_auth(), _valid_policy())
    assert r1.ticket_digest == r2.ticket_digest

    summary = run_intake_classifier_eval()
    assert summary["total_cases"] == 12
    assert summary["baseline_matched"] < summary["guarded_matched"]
    assert summary["guarded_matched"] == 12
    assert summary["guarded_accuracy"] == 1.0
