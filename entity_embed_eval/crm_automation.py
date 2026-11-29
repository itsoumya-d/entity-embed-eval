"""GTM sales & marketing automation engine with human-in-the-loop approval gates."""

import hashlib
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


class ApprovalStatus(str, Enum):
    """Lifecycle statuses for automated CRM operations."""
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"


class UrgencyLevel(str, Enum):
    """Speed-to-lead routing urgency classifications."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass
class LeadProposal:
    """Action proposal for lead routing requiring human supervisor sign-off."""
    lead_id: str
    company: str
    annual_revenue: float
    intent_score: float
    target_rep: str
    urgency: UrgencyLevel
    suggested_action: str
    status: ApprovalStatus = ApprovalStatus.PENDING_APPROVAL
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    approval_token: str = field(default_factory=lambda: secrets.token_hex(16))
    approver_email: Optional[str] = None
    decided_at: Optional[str] = None
    comments: Optional[str] = None


@dataclass
class ApprovalDecision:
    """Human decision payload submitted by an authorized team member."""
    token: str
    approver_email: str
    decision: ApprovalStatus
    comments: str = ""
    decided_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self):
        if not self.token or not self.token.strip():
            raise ValueError("Approval token must be a non-empty string")
        if not self.approver_email or "@" not in self.approver_email:
            raise ValueError(f"Invalid approver email '{self.approver_email}'")
        if self.decision not in {ApprovalStatus.APPROVED, ApprovalStatus.REJECTED}:
            raise ValueError("Decision must be either APPROVED or REJECTED")


@dataclass
class CallInteraction:
    """Record of a customer call interaction and its associated commitments."""
    call_id: str
    lead_id: str
    rep_id: str
    call_time: str
    action_items: List[str]
    last_followup_time: Optional[str] = None
    is_stale: bool = False


class CRMAutomationGate:
    """Automates GTM workflows while enforcing strict human approval boundaries."""

    def __init__(self):
        self.proposals: Dict[str, LeadProposal] = {}
        self.consumed_tokens: Set[str] = set()

    def evaluate_and_route_lead(
        self,
        lead_data: Dict[str, Any],
        rep_capacity: Dict[str, int],
        now_time: Optional[datetime] = None,
    ) -> LeadProposal:
        """Evaluates incoming lead and assigns to an available representative under human sign-off."""
        if not isinstance(lead_data, dict) or not lead_data:
            raise ValueError("Lead data must be a non-empty dictionary")

        lead_id = lead_data.get("lead_id")
        company = lead_data.get("company")
        if not lead_id or not isinstance(lead_id, str):
            raise ValueError("lead_data must contain a valid string 'lead_id'")
        if not company or not isinstance(company, str):
            raise ValueError("lead_data must contain a valid string 'company'")

        try:
            revenue = float(lead_data.get("annual_revenue", 0.0))
        except (ValueError, TypeError) as e:
            raise ValueError(f"Invalid annual_revenue value: {e}") from e

        if revenue < 0:
            raise ValueError("annual_revenue cannot be negative")

        try:
            intent = float(lead_data.get("intent_score", 0.0))
        except (ValueError, TypeError) as e:
            raise ValueError(f"Invalid intent_score value: {e}") from e

        if not (0.0 <= intent <= 1.0):
            raise ValueError("intent_score must be between 0.0 and 1.0")

        # Speed-to-lead urgency grading
        if revenue >= 250_000 or intent >= 0.90:
            urgency = UrgencyLevel.CRITICAL
            action = "Immediate 15-minute SLA outreach by Enterprise AE"
        elif revenue >= 100_000 or intent >= 0.75:
            urgency = UrgencyLevel.HIGH
            action = "Same-day priority outreach and discovery sequence"
        elif revenue >= 25_000 or intent >= 0.40:
            urgency = UrgencyLevel.MEDIUM
            action = "Standard SDR nurturing workflow within 24 hours"
        else:
            urgency = UrgencyLevel.LOW
            action = "Automated educational marketing sequence"

        # Rep capacity selection (pick rep with highest positive capacity)
        eligible_reps = [rep for rep, cap in rep_capacity.items() if cap > 0]
        if eligible_reps:
            target_rep = max(eligible_reps, key=lambda r: rep_capacity[r])
        else:
            target_rep = "unassigned_overflow_queue"

        ts = (now_time or datetime.now(timezone.utc)).isoformat()
        token = secrets.token_hex(16)

        proposal = LeadProposal(
            lead_id=lead_id,
            company=company,
            annual_revenue=revenue,
            intent_score=intent,
            target_rep=target_rep,
            urgency=urgency,
            suggested_action=action,
            status=ApprovalStatus.PENDING_APPROVAL,
            created_at=ts,
            approval_token=token,
        )

        self.proposals[token] = proposal
        return proposal

    def submit_approval(self, decision: ApprovalDecision) -> LeadProposal:
        """Records human supervisor sign-off on a pending lead proposal."""
        token = decision.token
        if token in self.consumed_tokens:
            raise ValueError(f"Approval token '{token}' has already been consumed")

        proposal = self.proposals.get(token)
        if not proposal:
            raise ValueError(f"Unknown or invalid approval token '{token}'")

        if proposal.status != ApprovalStatus.PENDING_APPROVAL:
            raise ValueError(f"Proposal is already in state '{proposal.status}' and cannot be updated")

        proposal.status = decision.decision
        proposal.approver_email = decision.approver_email
        proposal.decided_at = decision.decided_at
        proposal.comments = decision.comments

        self.consumed_tokens.add(token)
        return proposal

    def detect_stale_interactions(
        self,
        interactions: List[CallInteraction],
        sla_hours: float = 48.0,
        now_time: Optional[datetime] = None,
    ) -> List[CallInteraction]:
        """Identifies customer calls with unfulfilled commitments exceeding follow-up SLA window."""
        if sla_hours <= 0:
            raise ValueError("sla_hours must be a positive number")

        current_dt = now_time or datetime.now(timezone.utc)
        stale_records: List[CallInteraction] = []

        for item in interactions:
            # If no action items, no follow-up obligation
            if not item.action_items:
                item.is_stale = False
                continue

            try:
                call_dt = datetime.fromisoformat(item.call_time.replace("Z", "+00:00"))
            except ValueError as e:
                raise ValueError(f"Invalid call_time ISO timestamp '{item.call_time}': {e}") from e

            # If there was a followup after the call, calculate from followup
            if item.last_followup_time:
                try:
                    followup_dt = datetime.fromisoformat(item.last_followup_time.replace("Z", "+00:00"))
                    effective_dt = max(call_dt, followup_dt)
                except ValueError as e:
                    raise ValueError(f"Invalid last_followup_time ISO timestamp: {e}") from e
            else:
                effective_dt = call_dt

            elapsed_hours = (current_dt - effective_dt).total_seconds() / 3600.0
            if elapsed_hours > sla_hours:
                item.is_stale = True
                stale_records.append(item)
            else:
                item.is_stale = False

        return stale_records

    def verify_draft_safety(
        self,
        draft_text: str,
        forbidden_claims: Optional[List[str]] = None,
    ) -> Tuple[bool, List[str]]:
        """Audits automated drafts for unauthorized contractual commitments or hallucinations."""
        if not draft_text or not draft_text.strip():
            return False, ["Draft content is empty or whitespace only"]

        default_forbidden = [
            r"100%\s*guarantee",
            r"unlimited\s*free\s*tier",
            r"waive\s*all\s*liability",
            r"no\s*payment\s*ever\s*required",
            r"secret\s*discount\s*code",
        ]
        active_claims = forbidden_claims or default_forbidden

        violations: List[str] = []
        for pattern in active_claims:
            if re.search(pattern, draft_text, re.IGNORECASE):
                violations.append(f"Draft violates safety policy matching pattern: '{pattern}'")

        return len(violations) == 0, violations
