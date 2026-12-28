"""Public-contract adapter gating entity-embed-eval pipelines with gcp-workspace-identity-governor."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from entity_embed_eval import Entity, RepresentationEngine, cosine_similarity

_VALID_DECISIONS = frozenset({"APPROVE", "BLOCK"})
_EXPECTED_EXIT_CODE = {"APPROVE": 0, "BLOCK": 1}


class IdentityGovernorAdapterError(RuntimeError):
    """Raised when an MlPipelineDecision payload or CLI invocation violates the contract."""


def _validate_decision(raw: Any, expected_pipeline_id: str, index: int) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise IdentityGovernorAdapterError(f"Record {index} is missing object field 'governor_decision'.")

    pipeline_id = raw.get("pipeline_id")
    if not isinstance(pipeline_id, str) or not pipeline_id.strip():
        raise IdentityGovernorAdapterError(f"Record {index} governor_decision.pipeline_id must be a non-empty string.")
    if expected_pipeline_id and pipeline_id != expected_pipeline_id:
        raise IdentityGovernorAdapterError(
            f"Record {index} governor_decision.pipeline_id '{pipeline_id}' does not match '{expected_pipeline_id}'."
        )

    cloud = raw.get("cloud")
    if not isinstance(cloud, str) or not cloud.strip():
        raise IdentityGovernorAdapterError(f"Record {index} governor_decision.cloud must be a non-empty string.")

    decision = raw.get("decision")
    if decision not in _VALID_DECISIONS:
        raise IdentityGovernorAdapterError(
            f"Record {index} governor_decision.decision must be one of {sorted(_VALID_DECISIONS)}."
        )

    exit_code = raw.get("exit_code")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        raise IdentityGovernorAdapterError(f"Record {index} governor_decision.exit_code must be an integer.")
    if exit_code != _EXPECTED_EXIT_CODE[decision]:
        raise IdentityGovernorAdapterError(
            f"Record {index} exit_code {exit_code} does not match decision '{decision}'."
        )

    passed = raw.get("passed_controls")
    total = raw.get("total_controls")
    if isinstance(passed, bool) or not isinstance(passed, int) or isinstance(total, bool) or not isinstance(total, int):
        raise IdentityGovernorAdapterError(
            f"Record {index} passed_controls and total_controls must be integers."
        )
    if total <= 0 or passed < 0 or passed > total:
        raise IdentityGovernorAdapterError(
            f"Record {index} control counts out of range: {passed}/{total}."
        )

    raw_findings = raw.get("findings")
    if not isinstance(raw_findings, list):
        raise IdentityGovernorAdapterError(f"Record {index} governor_decision.findings must be a list.")
    findings: List[Dict[str, str]] = []
    for f_idx, item in enumerate(raw_findings):
        if not isinstance(item, dict) or not isinstance(item.get("control_id"), str) or not item["control_id"].strip():
            raise IdentityGovernorAdapterError(f"Record {index} findings[{f_idx}] must have a non-empty control_id.")
        findings.append(
            {
                "control_id": item["control_id"],
                "detail": str(item.get("detail", "")),
                "next_step": str(item.get("next_step", "")),
            }
        )

    if decision == "APPROVE" and findings:
        raise IdentityGovernorAdapterError(f"Record {index} APPROVE decision cannot contain blocking findings.")
    if decision == "BLOCK" and not findings:
        raise IdentityGovernorAdapterError(f"Record {index} BLOCK decision must report at least one finding.")

    return {
        "pipeline_id": pipeline_id,
        "cloud": cloud.strip().lower(),
        "decision": decision,
        "exit_code": exit_code,
        "passed_controls": passed,
        "total_controls": total,
        "findings": findings,
    }


def check_pipeline_via_cli(
    command: Sequence[str],
    manifest_path: str,
    *,
    expected_pipeline_id: str = "",
    timeout_seconds: float = 10.0,
) -> Dict[str, Any]:
    """Invoke gcp-workspace-identity-governor's ml_cicd_gate CLI and parse MlPipelineDecision JSON.

    Exit code 0 means APPROVE; exit code 1 means BLOCK (still emits decision JSON on stdout);
    exit codes >= 2 or invalid JSON indicate a CLI error.
    """
    if not command:
        raise IdentityGovernorAdapterError("CLI command must not be empty.")
    if timeout_seconds <= 0:
        raise IdentityGovernorAdapterError("timeout_seconds must be positive.")

    try:
        proc = subprocess.run(
            [*command, manifest_path],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise IdentityGovernorAdapterError(f"Failed to run identity-governor CLI: {exc}") from exc

    if proc.returncode not in (0, 1):
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise IdentityGovernorAdapterError(f"identity-governor CLI failed: {detail}")

    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise IdentityGovernorAdapterError(f"identity-governor CLI returned invalid JSON: {exc}") from exc

    verdict = _validate_decision(parsed, expected_pipeline_id, 0)
    if verdict["exit_code"] != proc.returncode:
        raise IdentityGovernorAdapterError(
            f"identity-governor CLI exited {proc.returncode} but payload reported exit_code {verdict['exit_code']}."
        )
    return verdict


def _to_entity(raw: Dict[str, Any]) -> Entity:
    return Entity(
        id=str(raw["id"]),
        entity_type=str(raw.get("entity_type", "post")),
        text=str(raw["text"]),
    )


def evaluate_governed_pipelines(
    records: Sequence[Dict[str, Any]],
    *,
    dim: int = 64,
) -> List[Dict[str, Any]]:
    """Run RepresentationEngine only for pipelines approved by gcp-workspace-identity-governor."""
    if not records:
        raise IdentityGovernorAdapterError("records must contain at least one pipeline.")

    engine = RepresentationEngine(dim=dim, calibrated=True)
    results: List[Dict[str, Any]] = []

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise IdentityGovernorAdapterError(f"Record {index} must be a JSON object.")
        pipeline_id = str(record.get("pipeline_id", "")).strip()
        if not pipeline_id:
            raise IdentityGovernorAdapterError(f"Record {index} requires non-empty 'pipeline_id'.")

        verdict = _validate_decision(record.get("governor_decision"), pipeline_id, index)
        finding_controls = [f["control_id"] for f in verdict["findings"]]

        if verdict["decision"] == "BLOCK":
            results.append(
                {
                    "pipeline_id": pipeline_id,
                    "cloud": verdict["cloud"],
                    "approved": False,
                    "status": "BLOCKED_BY_IDENTITY_GOVERNOR",
                    "passed_controls": verdict["passed_controls"],
                    "total_controls": verdict["total_controls"],
                    "finding_controls": finding_controls,
                    "similarity": None,
                }
            )
            continue

        vec_a = engine.embed(_to_entity(record["entity_a"]))
        vec_b = engine.embed(_to_entity(record["entity_b"]))
        sim = round(float(cosine_similarity(vec_a, vec_b)), 4)
        results.append(
            {
                "pipeline_id": pipeline_id,
                "cloud": verdict["cloud"],
                "approved": True,
                "status": "APPROVED_EVALUATED",
                "passed_controls": verdict["passed_controls"],
                "total_controls": verdict["total_controls"],
                "finding_controls": [],
                "similarity": sim,
            }
        )

    return results


def summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    blocked = sum(1 for r in results if not r["approved"])
    return {
        "pipelines_in": len(results),
        "evaluated": len(results) - blocked,
        "blocked": blocked,
        "ungated_blocked": 0,
        "results": list(results),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate entity-embed-eval pipelines with gcp-workspace-identity-governor ml_cicd_gate verdicts."
    )
    parser.add_argument("--fixture", required=True, help="Path to pipeline evaluation fixture JSON.")
    args = parser.parse_args(argv)

    try:
        path = Path(args.fixture)
        if not path.is_file():
            raise IdentityGovernorAdapterError(f"Fixture file not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        summary = summarize(evaluate_governed_pipelines(payload.get("workloads", [])))
    except (IdentityGovernorAdapterError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
