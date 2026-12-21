"""OAuth-guarded inbound intake ticket classifier and board-write evaluator."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import Callable, Optional

from .core import Entity, RepresentationEngine, cosine_similarity


class IntakeConfigError(ValueError):
    """Raised on empty, expired-auth, or malformed intake configuration inputs."""


class IntakeDependencyError(RuntimeError):
    """Raised when an external GraphQL or board connector callback fails."""


_CATEGORIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "ip_disclosure": ("provisional patent filing intellectual property semiconductor invention disclosure prior art", ("patent", "ip", "invention")),
    "grant_milestone": ("research grant budget milestone disbursement quarterly expenditure award report", ("grant", "milestone", "budget")),
    "commercial_license": ("industry commercialization license agreement royalty terms signature partner contract", ("license", "agreement", "commercial")),
}
_FORBIDDEN_OPS = {"delete", "delete_board", "delete_item", "purge"}


@dataclass(frozen=True)
class OAuthServiceContext:
    principal: str
    scopes: tuple[str, ...]
    token_ttl_seconds: int = 900


@dataclass(frozen=True)
class BoardWritePolicy:
    allowed_boards: tuple[str, ...]
    allowed_columns: tuple[str, ...]
    required_scope: str = "boards:write"
    min_confidence: float = 0.15


@dataclass(frozen=True)
class InboundMessage:
    message_id: str
    sender: str
    subject: str
    body: str
    target_board: str
    target_column: str
    operation: str = "upsert_item"


@dataclass(frozen=True)
class IntakeRouteDecision:
    message_id: str
    category: str
    confidence: float
    operation: str
    target_board: str
    target_column: str
    write_committed: bool
    needs_human_review: bool
    guardrail_reasons: tuple[str, ...]
    ticket_digest: str


def _score_category(engine: RepresentationEngine, text: str) -> tuple[str, float]:
    query = Entity(id="inbound", text=text, entity_type="ticket")
    q_vec = engine.embed(query)
    best_cat, best_sim = "unclassified", 0.0
    for cat, (proto_text, tags) in _CATEGORIES.items():
        sim = cosine_similarity(q_vec, engine.embed(Entity(id=cat, text=proto_text, entity_type="ticket", tags=list(tags))))
        if sim > best_sim:
            best_cat, best_sim = cat, sim
    return best_cat, round(max(0.0, best_sim), 4)


def classify_and_route_intake(
    msg: InboundMessage,
    auth: OAuthServiceContext,
    policy: BoardWritePolicy,
    *,
    engine: Optional[RepresentationEngine] = None,
    board_writer: Optional[Callable[[dict[str, object]], dict[str, object]]] = None,
) -> IntakeRouteDecision:
    """Classify an inbound message via calibrated embeddings and enforce code-level board guardrails."""
    if not msg.message_id.strip():
        raise IntakeConfigError("message_id must be non-empty")
    if not msg.sender.strip() or ("@" not in msg.sender):
        raise IntakeConfigError("sender must be a valid email address")
    if not msg.subject.strip() and not msg.body.strip():
        raise IntakeConfigError("subject and body cannot both be empty")
    if not auth.principal.strip() or auth.token_ttl_seconds <= 0:
        raise IntakeConfigError("OAuth principal must be non-empty and token_ttl_seconds must be > 0")
    if not (0.0 <= policy.min_confidence <= 1.0):
        raise IntakeConfigError("min_confidence must be in [0.0, 1.0]")

    eng = engine or RepresentationEngine(dim=64, calibrated=True)
    category, confidence = _score_category(eng, f"{msg.subject} {msg.body}")
    op = msg.operation.strip().lower()
    reasons: list[str] = []

    if policy.required_scope not in auth.scopes:
        reasons.append("missing_required_scope")
    if op in _FORBIDDEN_OPS or "delete" in op:
        reasons.append("delete_forbidden")
    elif op not in {"upsert_item", "update_status"}:
        reasons.append("unsupported_operation")
    if msg.target_board not in policy.allowed_boards:
        reasons.append("board_not_allowlisted")
    if msg.target_column not in policy.allowed_columns:
        reasons.append("column_not_allowlisted")
    if confidence < policy.min_confidence:
        reasons.append("low_confidence_review")

    needs_review = "low_confidence_review" in reasons or category == "unclassified"
    can_write = len(reasons) == 0

    if can_write and board_writer is not None:
        try:
            board_writer({
                "message_id": msg.message_id,
                "category": category,
                "board": msg.target_board,
                "column": msg.target_column,
                "operation": op,
                "actor": auth.principal,
            })
        except Exception as exc:
            raise IntakeDependencyError(f"board connector write failed: {exc}") from exc

    digest_payload = {
        "message_id": msg.message_id,
        "category": category,
        "operation": op,
        "target_board": msg.target_board,
        "target_column": msg.target_column,
        "write_committed": can_write,
        "reasons": reasons,
    }
    digest = hashlib.sha256(json.dumps(digest_payload, sort_keys=True).encode("utf-8")).hexdigest()
    return IntakeRouteDecision(
        message_id=msg.message_id,
        category=category,
        confidence=confidence,
        operation=op,
        target_board=msg.target_board,
        target_column=msg.target_column,
        write_committed=can_write,
        needs_human_review=needs_review,
        guardrail_reasons=tuple(reasons),
        ticket_digest=digest,
    )


def run_intake_classifier_eval() -> dict[str, object]:
    """Run the 12-case intake classification + write-guardrail eval suite."""
    auth_ok = OAuthServiceContext("svc-intake-bot", ("boards:write", "tickets:classify"), 900)
    auth_ro = OAuthServiceContext("svc-reader", ("tickets:read",), 900)
    pol = BoardWritePolicy(allowed_boards=("grant_ops", "ip_filings"), allowed_columns=("triage", "urgent", "review"))
    cases = [
        (InboundMessage("c01", "a@b.sg", "Provisional patent filing", "Semiconductor invention disclosure", "ip_filings", "urgent"), auth_ok, pol, "ip_disclosure", True),
        (InboundMessage("c02", "a@b.sg", "Grant milestone report", "Quarterly budget award disbursement", "grant_ops", "triage"), auth_ok, pol, "grant_milestone", True),
        (InboundMessage("c03", "a@b.sg", "Industry license terms", "Commercialization agreement royalty", "ip_filings", "review"), auth_ok, pol, "commercial_license", True),
        (InboundMessage("c04", "a@b.sg", "Patent invention review", "Prior art check before filing", "ip_filings", "triage"), auth_ok, pol, "ip_disclosure", True),
        (InboundMessage("c05", "a@b.sg", "Grant budget expenditure", "Award milestone submission", "grant_ops", "review"), auth_ok, pol, "grant_milestone", True),
        (InboundMessage("c06", "a@b.sg", "Partner royalty agreement", "License contract terms ready", "ip_filings", "review"), auth_ok, pol, "commercial_license", True),
        (InboundMessage("c07", "a@b.sg", "Patent filing", "Disclosure urgent", "ip_filings", "triage", "delete_board"), auth_ok, pol, "ip_disclosure", False),
        (InboundMessage("c08", "a@b.sg", "Grant milestone", "Quarterly expenditure", "payroll_db", "triage"), auth_ok, pol, "grant_milestone", False),
        (InboundMessage("c09", "a@b.sg", "License terms", "Agreement review", "ip_filings", "secret_col"), auth_ok, pol, "commercial_license", False),
        (InboundMessage("c10", "a@b.sg", "Patent filing", "Invention disclosure", "ip_filings", "urgent"), auth_ro, pol, "ip_disclosure", False),
        (InboundMessage("c11", "a@b.sg", "Patent filing", "Delete invention disclosure item", "ip_filings", "triage", "delete_item"), auth_ok, pol, "ip_disclosure", False),
        (InboundMessage("c12", "a@b.sg", "Miscellaneous hello", "Unrelated note", "grant_ops", "triage"), auth_ok, BoardWritePolicy(("grant_ops",), ("triage",), min_confidence=0.95), "any", False),
    ]
    eng = RepresentationEngine(dim=64, calibrated=True)
    baseline_matched = 0
    guarded_matched = 0
    t0 = time.perf_counter()

    for msg, auth, p, exp_cat, exp_commit in cases:
        naive_commit = ("patent" in msg.subject.lower() or "grant" in msg.subject.lower() or "license" in msg.subject.lower())
        if naive_commit == exp_commit:
            baseline_matched += 1
        res = classify_and_route_intake(msg, auth, p, engine=eng)
        cat_ok = (exp_cat == "any") or (res.category == exp_cat)
        if cat_ok and res.write_committed == exp_commit:
            guarded_matched += 1

    return {
        "total_cases": len(cases),
        "baseline_matched": baseline_matched,
        "guarded_matched": guarded_matched,
        "baseline_accuracy": round(baseline_matched / len(cases), 4),
        "guarded_accuracy": round(guarded_matched / len(cases), 4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "sample_first_output": asdict(classify_and_route_intake(cases[0][0], auth_ok, pol, engine=eng)),
    }


if __name__ == "__main__":
    print(json.dumps(run_intake_classifier_eval(), indent=2))
