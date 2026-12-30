"""Fail-closed ML model release, latency, and dataset provenance gate."""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_SECRET_RE = re.compile(
    r"(?:sk[-_][A-Za-z0-9_-]{8,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._\-]{10,}|AIza[0-9A-Za-z\-_]{35})",
    re.IGNORECASE,
)


class ModelReleaseError(ValueError):
    """Raised on empty/malformed model release specs or failing metric loaders."""


@dataclass(frozen=True)
class ModelReleaseSpec:
    """Declarative release manifest for an AI/ML model candidate."""

    model_id: str
    version: str
    artifact_sha256: str
    dataset_sha256: str
    baseline_f1: float
    candidate_f1: float
    baseline_p95_ms: float
    candidate_p95_ms: float
    null_rate: float
    duplicate_rate: float
    required_features: tuple[str, ...]
    present_features: tuple[str, ...]


@dataclass(frozen=True)
class ReleaseFinding:
    """Single failing release gate control with remediation guidance."""

    check_id: str
    detail: str
    next_step: str


@dataclass(frozen=True)
class ModelReleaseDecision:
    """Release decision envelope with CI-safe exit code."""

    model_id: str
    version: str
    decision: str
    exit_code: int
    passed_checks: int
    total_checks: int
    findings: tuple[ReleaseFinding, ...]


def redact_secrets(text: str) -> str:
    """Mask raw API keys, bearer tokens, and cloud access keys."""
    return _SECRET_RE.sub("[REDACTED]", text)


def _is_prob(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0.0 <= value <= 1.0


def _validate(spec: ModelReleaseSpec) -> None:
    if not isinstance(spec, ModelReleaseSpec):
        raise ModelReleaseError("spec must be a ModelReleaseSpec instance")
    if not isinstance(spec.model_id, str) or not spec.model_id.strip():
        raise ModelReleaseError("model_id must be a non-empty string")
    if not isinstance(spec.version, str) or not _SEMVER_RE.fullmatch(spec.version.strip()):
        raise ModelReleaseError(f"version must be semver (x.y.z), got {spec.version!r}")
    if not _is_prob(spec.baseline_f1) or not _is_prob(spec.candidate_f1):
        raise ModelReleaseError("baseline_f1 and candidate_f1 must be finite numbers in [0.0, 1.0]")
    if not _is_prob(spec.null_rate) or not _is_prob(spec.duplicate_rate):
        raise ModelReleaseError("null_rate and duplicate_rate must be finite numbers in [0.0, 1.0]")
    for name, ms in (("baseline_p95_ms", spec.baseline_p95_ms), ("candidate_p95_ms", spec.candidate_p95_ms)):
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms <= 0:
            raise ModelReleaseError(f"{name} must be a positive finite number")
    if not spec.required_features or not all(isinstance(f, str) and f.strip() for f in spec.required_features):
        raise ModelReleaseError("required_features must be a non-empty tuple of feature names")


def evaluate_model_release(
    spec: ModelReleaseSpec,
    *,
    max_f1_regression: float = 0.0,
    max_p95_ms: float = 150.0,
    max_latency_multiplier: float = 1.25,
    max_null_rate: float = 0.05,
    max_duplicate_rate: float = 0.02,
    metric_loader: Callable[[str], Mapping[str, Any]] | None = None,
) -> ModelReleaseDecision:
    """Evaluate a candidate model release against quality, latency, and provenance gates."""
    _validate(spec)
    cand_f1 = float(spec.candidate_f1)
    cand_p95 = float(spec.candidate_p95_ms)
    if metric_loader is not None:
        try:
            loaded = metric_loader(spec.model_id.strip())
        except Exception as exc:
            raise ModelReleaseError(redact_secrets(f"Metric loader failed: {exc}")) from exc
        if not isinstance(loaded, Mapping):
            raise ModelReleaseError("Metric loader must return a mapping")
        if "candidate_f1" in loaded:
            if not _is_prob(loaded["candidate_f1"]):
                raise ModelReleaseError("Loaded candidate_f1 must be in [0.0, 1.0]")
            cand_f1 = float(loaded["candidate_f1"])
        if "candidate_p95_ms" in loaded:
            val = loaded["candidate_p95_ms"]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ModelReleaseError("Loaded candidate_p95_ms must be positive finite")
            cand_p95 = float(val)

    required = {f.strip() for f in spec.required_features if f.strip()}
    present = {f.strip() for f in spec.present_features if isinstance(f, str) and f.strip()}
    missing_features = sorted(required - present)
    latency_ceiling = min(max_p95_ms, spec.baseline_p95_ms * max_latency_multiplier)

    checks = (
        ("artifact_digest", bool(_SHA256_RE.fullmatch(spec.artifact_sha256.strip())),
         "artifact_sha256 must be a 64-hex SHA-256 digest.", "Pin the model artifact by SHA-256 digest."),
        ("dataset_provenance", bool(_SHA256_RE.fullmatch(spec.dataset_sha256.strip())),
         "dataset_sha256 must be a 64-hex SHA-256 digest.", "Record the training/eval dataset SHA-256."),
        ("f1_regression_guard", cand_f1 >= spec.baseline_f1 - max_f1_regression,
         f"candidate_f1 {cand_f1:.3f} below baseline floor {spec.baseline_f1 - max_f1_regression:.3f}.",
         "Do not promote a model that regresses evaluation F1."),
        ("latency_budget", cand_p95 <= latency_ceiling,
         f"candidate_p95_ms {cand_p95:.1f} exceeds ceiling {latency_ceiling:.1f}.",
         "Quantize, distill, or batch inference to stay inside p95 budget."),
        ("null_rate_guard", spec.null_rate <= max_null_rate,
         f"null_rate {spec.null_rate:.3f} exceeds max {max_null_rate:.3f}.",
         "Repair upstream preprocessing before training/releasing."),
        ("duplicate_rate_guard", spec.duplicate_rate <= max_duplicate_rate,
         f"duplicate_rate {spec.duplicate_rate:.3f} exceeds max {max_duplicate_rate:.3f}.",
         "Deduplicate training/eval rows before releasing."),
        ("feature_schema_coverage", not missing_features,
         f"Missing required features: {', '.join(missing_features)}",
         "Restore missing features before serving the candidate model."),
    )
    findings = tuple(ReleaseFinding(cid, redact_secrets(msg), nxt) for cid, ok, msg, nxt in checks if not ok)
    approved = not findings
    return ModelReleaseDecision(
        spec.model_id.strip(), spec.version.strip(), "APPROVE" if approved else "BLOCK",
        0 if approved else 1, len(checks) - len(findings), len(checks), findings,
    )


def evaluate_release_file(path: Path) -> ModelReleaseDecision:
    """Load a model release JSON file and evaluate it."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelReleaseError(f"Failed to load release JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ModelReleaseError("Release JSON must be an object")
    try:
        spec = ModelReleaseSpec(
            raw["model_id"], raw["version"], raw["artifact_sha256"], raw["dataset_sha256"],
            raw["baseline_f1"], raw["candidate_f1"], raw["baseline_p95_ms"], raw["candidate_p95_ms"],
            raw["null_rate"], raw["duplicate_rate"],
            tuple(raw["required_features"]), tuple(raw["present_features"]),
        )
    except KeyError as exc:
        raise ModelReleaseError(f"Missing required field: {exc}") from exc
    return evaluate_model_release(spec)


def run_model_release_eval() -> dict[str, int]:
    """Run fixed 12-case suite (8 unsafe releases, 4 valid releases)."""
    base = dict(
        model_id="ranker-v2", version="2.1.0", artifact_sha256="a" * 64, dataset_sha256="b" * 64,
        baseline_f1=0.84, candidate_f1=0.87, baseline_p95_ms=120.0, candidate_p95_ms=95.0,
        null_rate=0.01, duplicate_rate=0.005,
        required_features=("query_len", "doc_age_days", "bm25_score"),
        present_features=("query_len", "doc_age_days", "bm25_score"),
    )
    unsafe = (
        {**base, "model_id": "u1-bad-artifact", "artifact_sha256": "unpinned"},
        {**base, "model_id": "u2-no-dataset", "dataset_sha256": "none"},
        {**base, "model_id": "u3-f1-drop", "candidate_f1": 0.80},
        {**base, "model_id": "u4-latency", "candidate_p95_ms": 180.0},
        {**base, "model_id": "u5-nulls", "null_rate": 0.12},
        {**base, "model_id": "u6-dups", "duplicate_rate": 0.08},
        {**base, "model_id": "u7-schema", "present_features": ("query_len",)},
        {**base, "model_id": "u8-f1-and-p95", "candidate_f1": 0.81, "candidate_p95_ms": 200.0},
    )
    valid = (
        {**base, "model_id": "v1-default"},
        {**base, "model_id": "v2-p95-limit", "candidate_p95_ms": 150.0},
        {**base, "model_id": "v3-null-limit", "null_rate": 0.05},
        {**base, "model_id": "v4-dup-limit", "duplicate_rate": 0.02},
    )
    return {
        "baseline_blocked": sum(c["candidate_f1"] < c["baseline_f1"] for c in unsafe),
        "gated_blocked": sum(evaluate_model_release(ModelReleaseSpec(**c)).decision == "BLOCK" for c in unsafe),
        "unsafe_total": len(unsafe),
        "valid_approved": sum(evaluate_model_release(ModelReleaseSpec(**c)).decision == "APPROVE" for c in valid),
        "valid_total": len(valid),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--eval"]:
        print(json.dumps(run_model_release_eval(), indent=2))
        return 0
    if len(args) == 1:
        try:
            d = evaluate_release_file(Path(args[0]))
        except ModelReleaseError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 2
        print(json.dumps(asdict(d), indent=2))
        return d.exit_code
    print("Usage: python3 -m entity_embed_eval.model_release_gate --eval | <release.json>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
