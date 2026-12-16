import pytest

from entity_embed_eval.matter_workflow_poc import (
    ClientRolloutSpec,
    MatterDocumentTask,
    MatterWorkflowError,
    SecurityPostureCheck,
    evaluate_matter_rollout_suite,
    validate_matter_workflow,
)


def _valid_posture() -> SecurityPostureCheck:
    return SecurityPostureCheck(sso_enabled=True, rbac_scoped=True, encryption_at_rest=True, pii_redacted=True)


def _valid_task(task_id: str = "m-1", stage: str = "redlining") -> MatterDocumentTask:
    return MatterDocumentTask(
        task_id=task_id,
        stage=stage,
        matter_brief="Share purchase agreement indemnity clause cap at ten percent closing holdback",
        draft_output="Share purchase agreement indemnity clause cap verified at ten percent closing holdback.",
        required_fields=("closing_holdback", "governing_law"),
        extracted_fields={"closing_holdback": "10%", "governing_law": "SG"},
    )


def test_validate_matter_workflow_approves_grounded_and_secured_deployment():
    report = validate_matter_workflow(
        ClientRolloutSpec("rollout-sg-1", _valid_posture(), (_valid_task(),)),
        connector_fn=lambda spec: {"synced": len(spec.tasks)},
    )
    assert report.approved is True
    assert report.decision == "APPROVED"
    assert report.mean_grounding_similarity >= 0.45
    assert report.blocked_reasons == ()


def test_rejects_empty_rollout_or_empty_tasks():
    with pytest.raises(MatterWorkflowError):
        validate_matter_workflow(ClientRolloutSpec("   ", _valid_posture(), (_valid_task(),)))
    with pytest.raises(MatterWorkflowError):
        validate_matter_workflow(ClientRolloutSpec("r-empty", _valid_posture(), ()))


def test_rejects_malformed_stage_or_missing_required_fields():
    bad_stage = MatterDocumentTask("m-bad", "unknown_stage", "brief", "draft", ("f1",), {"f1": "v"})
    with pytest.raises(MatterWorkflowError):
        validate_matter_workflow(ClientRolloutSpec("r-bad", _valid_posture(), (bad_stage,)))

    incomplete = MatterDocumentTask("m-inc", "intake", "Contract onboarding matter brief", "Contract onboarding matter brief", ("client_name", "tax_id"), {"client_name": "Acme"})
    rep = validate_matter_workflow(ClientRolloutSpec("r-inc", _valid_posture(), (incomplete,)))
    assert rep.approved is False
    assert any("MISSING_FORM_FIELD" in r for r in rep.blocked_reasons)


def test_boundary_grounding_similarity_blocks_drifted_redline():
    drifted = MatterDocumentTask(
        "m-drift",
        "drafting",
        "Intellectual property assignment indemnifies buyer against third party patent claims",
        "Completely unrelated marketing invoice template about office catering lunch",
        ("clause_id",),
        {"clause_id": "ip-1"},
    )
    rep = validate_matter_workflow(ClientRolloutSpec("r-drift", _valid_posture(), (drifted,)), min_grounding_sim=0.40)
    assert rep.approved is False
    assert any("LOW_GROUNDING_SIMILARITY" in r for r in rep.blocked_reasons)


def test_isolates_connector_failure_without_leaking_secrets():
    def failing_connector(_spec):
        raise RuntimeError("DMS auth failed token=sec_live_12345")

    rep = validate_matter_workflow(
        ClientRolloutSpec("r-conn-fail", _valid_posture(), (_valid_task(),)),
        connector_fn=failing_connector,
    )
    assert rep.approved is False
    assert rep.decision == "HOLD_INTEGRATION_ERROR"
    assert "sec_live_12345" not in " ".join(rep.blocked_reasons)


def test_eval_suite_deterministic_and_beats_ungarded_baseline():
    s1 = evaluate_matter_rollout_suite()
    s2 = evaluate_matter_rollout_suite()
    assert s1 == s2
    assert s1.total_cases == 12
    assert s1.gated_passed == 12
    assert s1.baseline_passed < s1.gated_passed
