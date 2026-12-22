"""Public-contract adapter gating entity-embed-eval workloads with k8s-runtime-admission-guard decisions."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from entity_embed_eval import Entity, RepresentationEngine, cosine_similarity


class AdmissionGuardAdapterError(RuntimeError):
    """Raised when an AdmissionReviewResponse payload or CLI call violates the contract."""


def _validate_admission(raw: Any, expected_uid: str, index: int) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise AdmissionGuardAdapterError(f"Record {index} is missing object field 'admission'.")
    uid = raw.get("uid")
    if not isinstance(uid, str) or not uid.strip():
        raise AdmissionGuardAdapterError(f"Record {index} admission.uid must be a non-empty string.")
    if expected_uid and uid != expected_uid:
        raise AdmissionGuardAdapterError(
            f"Record {index} admission.uid '{uid}' does not match workload uid '{expected_uid}'."
        )
    allowed = raw.get("allowed")
    if not isinstance(allowed, bool):
        raise AdmissionGuardAdapterError(f"Record {index} admission.allowed must be a boolean.")
    status_code = raw.get("status_code", 200)
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        raise AdmissionGuardAdapterError(f"Record {index} admission.status_code must be an integer.")
    message = raw.get("message")
    if message is not None and not isinstance(message, str):
        raise AdmissionGuardAdapterError(f"Record {index} admission.message must be a string or null.")
    return {"uid": uid, "allowed": allowed, "status_code": status_code, "message": message}


def check_admission_via_cli(
    command: Sequence[str],
    input_file: str,
    *,
    expected_uid: str = "",
    timeout_seconds: float = 10.0,
) -> Dict[str, Any]:
    """Call an external k8s-runtime-admission-guard CLI and parse its AdmissionReviewResponse JSON."""
    if not command:
        raise AdmissionGuardAdapterError("CLI command must not be empty.")
    if timeout_seconds <= 0:
        raise AdmissionGuardAdapterError("timeout_seconds must be positive.")

    try:
        proc = subprocess.run(
            [*command, input_file],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdmissionGuardAdapterError(f"Failed to run admission-guard CLI: {exc}") from exc

    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise AdmissionGuardAdapterError(f"admission-guard CLI failed: {detail}")

    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AdmissionGuardAdapterError(f"admission-guard CLI returned invalid JSON: {exc}") from exc
    return _validate_admission(parsed, expected_uid, 0)


def _to_entity(raw: Dict[str, Any]) -> Entity:
    return Entity(
        id=str(raw["id"]),
        entity_type=str(raw.get("entity_type", "post")),
        text=str(raw["text"]),
    )


def evaluate_admitted_workloads(
    records: Sequence[Dict[str, Any]],
    *,
    dim: int = 64,
) -> List[Dict[str, Any]]:
    """Run RepresentationEngine only on workloads allowed by k8s-runtime-admission-guard."""
    if not records:
        raise AdmissionGuardAdapterError("records must contain at least one workload.")

    engine = RepresentationEngine(dim=dim, calibrated=True)
    results: List[Dict[str, Any]] = []

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise AdmissionGuardAdapterError(f"Record {index} must be a JSON object.")
        uid = str(record.get("uid", "")).strip()
        if not uid:
            raise AdmissionGuardAdapterError(f"Record {index} requires non-empty 'uid'.")

        admission = _validate_admission(record.get("admission"), uid, index)
        if not admission["allowed"]:
            results.append({
                "uid": uid,
                "admitted": False,
                "decision": "BLOCKED_BY_ADMISSION_GUARD",
                "similarity": None,
                "message": admission["message"],
            })
            continue

        vec_a = engine.embed(_to_entity(record["entity_a"]))
        vec_b = engine.embed(_to_entity(record["entity_b"]))
        sim = round(float(cosine_similarity(vec_a, vec_b)), 4)
        results.append({
            "uid": uid,
            "admitted": True,
            "decision": "ADMITTED_EVALUATED",
            "similarity": sim,
            "message": admission["message"],
        })

    return results


def summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    blocked = sum(1 for r in results if not r["admitted"])
    return {
        "workloads_in": len(results),
        "evaluated": len(results) - blocked,
        "blocked": blocked,
        "results": list(results),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate entity-embed-eval workloads with k8s-runtime-admission-guard responses."
    )
    parser.add_argument("--fixture", required=True, help="Path to admission workload fixture JSON.")
    args = parser.parse_args(argv)

    try:
        path = Path(args.fixture)
        if not path.is_file():
            raise AdmissionGuardAdapterError(f"Fixture file not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        summary = summarize(evaluate_admitted_workloads(payload.get("workloads", [])))
    except (AdmissionGuardAdapterError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
