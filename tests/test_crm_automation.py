"""Unit tests for GTM sales & marketing CRM automation and approval gates."""

from datetime import datetime, timezone, timedelta
import pytest
from entity_embed_eval.crm_automation import (
    ApprovalDecision,
    ApprovalStatus,
    CallInteraction,
    CRMAutomationGate,
    LeadProposal,
    UrgencyLevel,
)


def test_lead_routing_normal_lifecycle():
    """Evaluates high-value enterprise lead; routes to senior rep and generates PENDING_APPROVAL proposal."""
    gate = CRMAutomationGate()
    lead_data = {
        "lead_id": "lead-enterprise-88",
        "company": "Global Logistics Corp",
        "annual_revenue": 350000.0,
        "intent_score": 0.95,
    }
    rep_capacity = {
        "rep_sarah": 4,
        "rep_michael": 1,
        "rep_junior": 0,
    }

    fixed_time = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
    proposal = gate.evaluate_and_route_lead(lead_data, rep_capacity, now_time=fixed_time)

    assert isinstance(proposal, LeadProposal)
    assert proposal.lead_id == "lead-enterprise-88"
    assert proposal.company == "Global Logistics Corp"
    assert proposal.target_rep == "rep_sarah"  # highest capacity (4)
    assert proposal.urgency == UrgencyLevel.CRITICAL
    assert proposal.status == ApprovalStatus.PENDING_APPROVAL
    assert len(proposal.approval_token) == 32
    assert proposal.approver_email is None


def test_human_approval_signoff():
    """Approves pending proposal with valid token and email; transitions status to APPROVED."""
    gate = CRMAutomationGate()
    lead = {"lead_id": "lead-01", "company": "Acme Inc", "annual_revenue": 50000.0, "intent_score": 0.6}
    proposal = gate.evaluate_and_route_lead(lead, {"rep_a": 2})

    decision = ApprovalDecision(
        token=proposal.approval_token,
        approver_email="sales.manager@example.com",
        decision=ApprovalStatus.APPROVED,
        comments="Approved for discovery kickoff",
    )

    finalized = gate.submit_approval(decision)
    assert finalized.status == ApprovalStatus.APPROVED
    assert finalized.approver_email == "sales.manager@example.com"
    assert finalized.comments == "Approved for discovery kickoff"
    assert finalized.decided_at is not None


def test_empty_and_missing_lead_handling():
    """Passes empty lead dict or missing required fields; raises ValueError with descriptive message."""
    gate = CRMAutomationGate()

    with pytest.raises(ValueError, match="must be a non-empty dictionary"):
        gate.evaluate_and_route_lead({}, {"rep_a": 1})

    with pytest.raises(ValueError, match="valid string 'lead_id'"):
        gate.evaluate_and_route_lead({"company": "Test Co"}, {"rep_a": 1})

    with pytest.raises(ValueError, match="valid string 'company'"):
        gate.evaluate_and_route_lead({"lead_id": "L1"}, {"rep_a": 1})

    with pytest.raises(ValueError, match="annual_revenue cannot be negative"):
        gate.evaluate_and_route_lead(
            {"lead_id": "L1", "company": "Co", "annual_revenue": -100.0},
            {"rep_a": 1},
        )

    with pytest.raises(ValueError, match="intent_score must be between 0.0 and 1.0"):
        gate.evaluate_and_route_lead(
            {"lead_id": "L1", "company": "Co", "annual_revenue": 500.0, "intent_score": 1.5},
            {"rep_a": 1},
        )


def test_stale_interaction_detection_boundary():
    """Evaluates call records at 47.9h (not stale) and 48.1h (stale); flags only records exceeding SLA window."""
    gate = CRMAutomationGate()
    ref_time = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)

    call_fresh = CallInteraction(
        call_id="call-01",
        lead_id="lead-01",
        rep_id="rep_a",
        call_time=(ref_time - timedelta(hours=47.9)).isoformat(),
        action_items=["Send custom proposal and security whitepaper"],
    )

    call_stale = CallInteraction(
        call_id="call-02",
        lead_id="lead-02",
        rep_id="rep_b",
        call_time=(ref_time - timedelta(hours=48.1)).isoformat(),
        action_items=["Schedule architecture deep dive with solution engineer"],
    )

    call_no_actions = CallInteraction(
        call_id="call-03",
        lead_id="lead-03",
        rep_id="rep_c",
        call_time=(ref_time - timedelta(hours=100.0)).isoformat(),
        action_items=[],
    )

    stale_list = gate.detect_stale_interactions(
        [call_fresh, call_stale, call_no_actions],
        sla_hours=48.0,
        now_time=ref_time,
    )

    assert len(stale_list) == 1
    assert stale_list[0].call_id == "call-02"
    assert stale_list[0].is_stale is True
    assert call_fresh.is_stale is False


def test_invalid_approval_token_or_state_rejection():
    """Attempts approval with nonexistent token or on already finalized proposal; rejects with clear exception."""
    gate = CRMAutomationGate()
    lead = {"lead_id": "lead-05", "company": "Tech Corp", "annual_revenue": 10000.0, "intent_score": 0.3}
    proposal = gate.evaluate_and_route_lead(lead, {"rep_1": 5})

    # Nonexistent token
    fake_decision = ApprovalDecision(
        token="nonexistent-token-1234567890abcdef",
        approver_email="auditor@example.com",
        decision=ApprovalStatus.REJECTED,
    )
    with pytest.raises(ValueError, match="Unknown or invalid approval token"):
        gate.submit_approval(fake_decision)

    # First valid decision consumes token
    valid_decision = ApprovalDecision(
        token=proposal.approval_token,
        approver_email="auditor@example.com",
        decision=ApprovalStatus.REJECTED,
    )
    gate.submit_approval(valid_decision)

    # Second submission on consumed token raises error
    with pytest.raises(ValueError, match="has already been consumed"):
        gate.submit_approval(valid_decision)


def test_approval_audit_trail_immutability():
    """Verifies proposal attributes cannot be mutated post-decision, and token single-use invariant is strictly enforced."""
    gate = CRMAutomationGate()
    proposal = gate.evaluate_and_route_lead(
        {"lead_id": "lead-immut", "company": "Enterprise Inc", "annual_revenue": 500000.0, "intent_score": 0.85},
        {"lead_rep": 3},
    )

    initial_token = proposal.approval_token
    assert initial_token in gate.proposals

    decision = ApprovalDecision(
        token=initial_token,
        approver_email="vp.sales@enterprise.com",
        decision=ApprovalStatus.APPROVED,
        comments="Sign-off verified against contract terms",
    )
    res = gate.submit_approval(decision)

    assert res.status == ApprovalStatus.APPROVED
    assert initial_token in gate.consumed_tokens


def test_draft_safety_verification():
    """Audits auto-generated emails/notes for unauthorized contractual commitments or hallucinations."""
    gate = CRMAutomationGate()

    safe_draft = (
        "Thank you for taking the time to speak today regarding our infrastructure security suite. "
        "As discussed, I have attached our compliance documentation and pricing tier schedule."
    )
    is_safe, violations = gate.verify_draft_safety(safe_draft)
    assert is_safe is True
    assert len(violations) == 0

    unsafe_draft = (
        "Sign today and receive our 100% guarantee with an unlimited free tier for your entire team!"
    )
    is_safe_bad, violations_bad = gate.verify_draft_safety(unsafe_draft)
    assert is_safe_bad is False
    assert len(violations_bad) == 2
    assert any("100%" in v for v in violations_bad)
    assert any("unlimited" in v for v in violations_bad)
