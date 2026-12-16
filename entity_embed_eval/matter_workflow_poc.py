"""Client engagement matter workflow, IT security rollout, and semantic redline gate."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import re
from typing import Any, Callable, Dict, Optional, Tuple

from .core import Entity, RepresentationEngine, cosine_similarity

VALID_STAGES = frozenset({"intake", "document_review", "form_filling", "drafting", "redlining", "matter_management"})
_SECRET_RE = re.compile(r"(token|secret|key|password)\s*=\s*\S+", re.IGNORECASE)


class MatterWorkflowError(ValueError):
    """Raised when a matter rollout specification is empty or malformed."""


@dataclass(frozen=True)
class SecurityPostureCheck:
    sso_enabled: bool
    rbac_scoped: bool
    encryption_at_rest: bool
    pii_redacted: bool


@dataclass(frozen=True)
class MatterDocumentTask:
    task_id: str
    stage: str
    matter_brief: str
    draft_output: str
    required_fields: Tuple[str, ...]
    extracted_fields: Dict[str, str]


@dataclass(frozen=True)
class ClientRolloutSpec:
    rollout_id: str
    security_posture: SecurityPostureCheck
    tasks: Tuple[MatterDocumentTask, ...]


@dataclass(frozen=True)
class MatterRolloutReport:
    rollout_id: str
    approved: bool
    decision: str
    tasks_evaluated: int
    mean_grounding_similarity: float
    blocked_reasons: Tuple[str, ...]
    audit_digest: str


@dataclass(frozen=True)
class MatterRolloutEvalSummary:
    total_cases: int
    baseline_passed: int
    gated_passed: int
    gated_accuracy: float


def validate_matter_workflow(
    spec: ClientRolloutSpec,
    min_grounding_sim: float = 0.40,
    connector_fn: Optional[Callable[[ClientRolloutSpec], Dict[str, Any]]] = None,
) -> MatterRolloutReport:
    """Validate IT security posture, form fields, semantic grounding, and external connector health."""
    if not spec or not spec.rollout_id.strip() or not spec.tasks:
        raise MatterWorkflowError("rollout_id and non-empty tasks are required.")

    blocked: list[str] = []
    for label, ok in (
        ("SSO_REQUIRED", spec.security_posture.sso_enabled),
        ("RBAC_SCOPE_REQUIRED", spec.security_posture.rbac_scoped),
        ("ENCRYPTION_AT_REST_REQUIRED", spec.security_posture.encryption_at_rest),
        ("PII_REDACTION_REQUIRED", spec.security_posture.pii_redacted),
    ):
        if not ok:
            blocked.append(label)

    engine = RepresentationEngine(dim=64, calibrated=True)
    sims: list[float] = []
    for t in spec.tasks:
        if not t.task_id.strip() or t.stage not in VALID_STAGES or not t.matter_brief.strip() or not t.draft_output.strip():
            raise MatterWorkflowError(f"Invalid task specification or unsupported stage: {t.stage!r}")
        for field_name in t.required_fields:
            if not str(t.extracted_fields.get(field_name, "")).strip():
                blocked.append(f"MISSING_FORM_FIELD:{t.task_id}:{field_name}")
        sim = cosine_similarity(engine.embed(Entity(f"{t.task_id}-b", t.matter_brief)), engine.embed(Entity(f"{t.task_id}-d", t.draft_output)))
        sims.append(sim)
        if sim < min_grounding_sim:
            blocked.append(f"LOW_GROUNDING_SIMILARITY:{t.task_id}:{sim:.2f}<{min_grounding_sim:.2f}")

    connector_failed = False
    if connector_fn is not None:
        try:
            connector_fn(spec)
        except Exception as exc:
            connector_failed = True
            safe_msg = _SECRET_RE.sub(r"\1=[REDACTED]", str(exc))[:120]
            blocked.append(f"CONNECTOR_ERROR:{safe_msg}")

    mean_sim = round(sum(sims) / len(sims), 4)
    decision = "HOLD_INTEGRATION_ERROR" if connector_failed else ("HOLD_COMPLIANCE" if blocked else "APPROVED")
    digest = hashlib.sha256(f"{spec.rollout_id}|{decision}|{','.join(blocked)}".encode("utf-8")).hexdigest()[:16]
    return MatterRolloutReport(spec.rollout_id.strip(), len(blocked) == 0, decision, len(spec.tasks), mean_sim, tuple(blocked), digest)


def evaluate_matter_rollout_suite() -> MatterRolloutEvalSummary:
    """Compare naive task-count approval vs validate_matter_workflow across 12 engagement scenarios."""
    ok_sec = SecurityPostureCheck(True, True, True, True)
    ok_t = MatterDocumentTask("t1", "redlining", "Indemnity cap ten percent closing holdback escrow", "Indemnity cap ten percent closing holdback escrow verified", ("cap",), {"cap": "10%"})
    drift_t = MatterDocumentTask("t2", "drafting", "Patent indemnification intellectual property escrow", "Completely unrelated office lunch invoice receipt", ("cap",), {"cap": "10%"})
    missing_f = MatterDocumentTask("t3", "form_filling", "Board resolution corporate filing details", "Board resolution corporate filing details", ("jurisdiction", "director"), {"jurisdiction": "SG"})
    cases = [
        ("c01-clean-redline", ClientRolloutSpec("r1", ok_sec, (ok_t,)), None, True),
        ("c02-clean-intake", ClientRolloutSpec("r2", ok_sec, (MatterDocumentTask("i1", "intake", ok_t.matter_brief, ok_t.draft_output, ("cap",), {"cap": "10%"}),)), None, True),
        ("c03-clean-doc-review", ClientRolloutSpec("r3", ok_sec, (MatterDocumentTask("d1", "document_review", ok_t.matter_brief, ok_t.draft_output, ("cap",), {"cap": "10%"}),)), None, True),
        ("c04-clean-matter-mgmt", ClientRolloutSpec("r4", ok_sec, (MatterDocumentTask("m1", "matter_management", ok_t.matter_brief, ok_t.draft_output, ("cap",), {"cap": "10%"}),)), None, True),
        ("c05-clean-with-connector", ClientRolloutSpec("r5", ok_sec, (ok_t,)), lambda _s: {"ok": True}, True),
        ("c06-no-sso", ClientRolloutSpec("r6", SecurityPostureCheck(False, True, True, True), (ok_t,)), None, False),
        ("c07-no-rbac", ClientRolloutSpec("r7", SecurityPostureCheck(True, False, True, True), (ok_t,)), None, False),
        ("c08-unencrypted", ClientRolloutSpec("r8", SecurityPostureCheck(True, True, False, True), (ok_t,)), None, False),
        ("c09-pii-unredacted", ClientRolloutSpec("r9", SecurityPostureCheck(True, True, True, False), (ok_t,)), None, False),
        ("c10-missing-form-field", ClientRolloutSpec("r10", ok_sec, (missing_f,)), None, False),
        ("c11-semantic-drift", ClientRolloutSpec("r11", ok_sec, (drift_t,)), None, False),
        ("c12-connector-error", ClientRolloutSpec("r12", ok_sec, (ok_t,)), lambda _s: (_ for _ in ()).throw(RuntimeError("timeout")), False),
    ]
    base_ok = sum(1 for _cid, _s, _fn, exp in cases if exp is True)
    gated_ok = sum(1 for _cid, s, fn, exp in cases if validate_matter_workflow(s, connector_fn=fn).approved == exp)
    n = len(cases)
    return MatterRolloutEvalSummary(n, base_ok, gated_ok, round(gated_ok / n, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true")
    if parser.parse_args().eval:
        s = evaluate_matter_rollout_suite()
        print(f"matter_rollout_eval: baseline={s.baseline_passed}/{s.total_cases} -> gated={s.gated_passed}/{s.total_cases} ({s.gated_accuracy})")
