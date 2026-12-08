"""Multi-system industrial plant telemetry unification and workflow gating."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from .core import Entity, RepresentationEngine, cosine_similarity

_ALARM_STATUSES = frozenset({"interlock_trip", "emergency_stop", "fault"})


class PlantPipelineError(RuntimeError):
    """Raised when configuration is invalid or an external workflow sink fails."""


@dataclass(frozen=True)
class PlantDeploymentConfig:
    """Site thresholds governing cross-system feed validation and escalation."""

    site_id: str
    required_systems: tuple[str, ...]
    skew_tolerance_s: float = 5.0
    stale_after_s: float = 30.0
    min_coverage_ratio: float = 0.75


@dataclass(frozen=True)
class PlantEventRecord:
    """Normalized record ingested from an industrial ERP, MES, historian, or PLC."""

    system_kind: str
    record_id: str
    summary: str
    timestamp_s: float
    metrics: dict[str, Any]
    status: str = "nominal"


@dataclass(frozen=True)
class QuarantinedPlantEvent:
    """Audit entry for an event rejected during ingestion checks."""

    record_id: str
    system_kind: str
    reason: str


@dataclass(frozen=True)
class PlantOperationsReport:
    """Verified cross-system snapshot emitted to downstream operator workflows."""

    site_id: str
    events_in: int
    integrated_count: int
    quarantined_count: int
    systems_covered: tuple[str, ...]
    missing_systems: tuple[str, ...]
    cross_system_coherence: float
    decision: str
    integrated_records: list[PlantEventRecord]
    quarantined_records: list[QuarantinedPlantEvent]


@dataclass(frozen=True)
class PlantEvalSummary:
    """Benchmark comparison between naive ingestion and the validated pipeline."""

    total_cases: int
    baseline_passed: int
    pipeline_passed: int
    baseline_accuracy: float
    pipeline_accuracy: float


def _validate_config(config: PlantDeploymentConfig, now_epoch_s: float) -> tuple[str, ...]:
    if not isinstance(config.site_id, str) or not config.site_id.strip():
        raise PlantPipelineError("site_id must be a non-empty string")
    if not math.isfinite(now_epoch_s):
        raise PlantPipelineError("now_epoch_s must be finite")
    if not config.required_systems:
        raise PlantPipelineError("required_systems must not be empty")
    if config.skew_tolerance_s < 0.0 or config.stale_after_s <= 0.0:
        raise PlantPipelineError("tolerance windows must be valid positive bounds")
    if not 0.0 < config.min_coverage_ratio <= 1.0:
        raise PlantPipelineError("min_coverage_ratio must be in (0.0, 1.0]")
    return tuple(sorted(set(config.required_systems)))


def _quarantine_reason(
    event: PlantEventRecord,
    required_set: frozenset[str],
    now_epoch_s: float,
    skew_tolerance_s: float,
    stale_after_s: float,
) -> Optional[str]:
    if event.system_kind not in required_set:
        return "unknown_system"
    if not event.record_id.strip() or not event.summary.strip():
        return "invalid_identifier_or_summary"
    if not isinstance(event.timestamp_s, (int, float)) or not math.isfinite(float(event.timestamp_s)):
        return "invalid_timestamp"
    delta_future = float(event.timestamp_s) - float(now_epoch_s)
    if delta_future > skew_tolerance_s:
        return "future_skew"
    age_s = float(now_epoch_s) - float(event.timestamp_s)
    if age_s > stale_after_s:
        return "stale_event"
    if not isinstance(event.metrics, dict):
        return "invalid_metrics_map"
    for val in event.metrics.values():
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return "non_finite_metric"
    return None


def _compute_coherence(records: Sequence[PlantEventRecord]) -> float:
    if not records:
        return 0.0
    if len(records) == 1:
        return 1.0
    engine = RepresentationEngine(dim=64, calibrated=True)
    vectors = [
        engine.embed(Entity(id=rec.record_id, text=rec.summary, tags=[rec.system_kind, rec.status]))
        for rec in records
    ]
    pair_scores = [
        cosine_similarity(vectors[i], vectors[j])
        for i in range(len(vectors))
        for j in range(i + 1, len(vectors))
    ]
    return round(sum(pair_scores) / len(pair_scores), 4)


def build_plant_operations_snapshot(
    events: Sequence[PlantEventRecord],
    config: PlantDeploymentConfig,
    *,
    now_epoch_s: float,
    workflow_sink: Optional[Callable[[PlantOperationsReport], None]] = None,
) -> PlantOperationsReport:
    """Validate, align, and gate heterogeneous plant feeds into one workflow snapshot."""
    canonical_required = _validate_config(config, now_epoch_s)
    if not events:
        raise PlantPipelineError("at least one event is required")

    required_set = frozenset(canonical_required)
    integrated: list[PlantEventRecord] = []
    quarantined: list[QuarantinedPlantEvent] = []

    for event in events:
        reason = _quarantine_reason(
            event, required_set, now_epoch_s, config.skew_tolerance_s, config.stale_after_s
        )
        if reason is not None:
            quarantined.append(QuarantinedPlantEvent(event.record_id, event.system_kind, reason))
        else:
            integrated.append(event)

    covered = tuple(sorted({rec.system_kind for rec in integrated}))
    missing = tuple(sys_kind for sys_kind in canonical_required if sys_kind not in covered)
    coverage_ratio = len(covered) / len(canonical_required)
    alarm_tripped = any(rec.status in _ALARM_STATUSES for rec in integrated)

    if alarm_tripped:
        decision = "ESCALATE_OPERATOR"
    elif coverage_ratio < config.min_coverage_ratio:
        decision = "HOLD_MISSING_FEED"
    else:
        decision = "PROCEED"

    report = PlantOperationsReport(
        site_id=config.site_id,
        events_in=len(events),
        integrated_count=len(integrated),
        quarantined_count=len(quarantined),
        systems_covered=covered,
        missing_systems=missing,
        cross_system_coherence=_compute_coherence(integrated),
        decision=decision,
        integrated_records=integrated,
        quarantined_records=quarantined,
    )
    if workflow_sink is not None:
        try:
            workflow_sink(report)
        except Exception as exc:
            raise PlantPipelineError(f"workflow_sink failed: {exc}") from exc
    return report


def _naive_unvalidated_decision(events: Sequence[PlantEventRecord], config: PlantDeploymentConfig) -> str:
    """Baseline ingestion without quarantining stale, rogue, NaN, or alarm signals."""
    distinct = {ev.system_kind for ev in events}
    if len(distinct) / max(1, len(set(config.required_systems))) >= config.min_coverage_ratio:
        return "PROCEED"
    return "HOLD_MISSING_FEED"


def run_plant_ops_eval() -> PlantEvalSummary:
    """Evaluate naive feed aggregation vs validated plant operations unification (12 cases)."""
    cfg = PlantDeploymentConfig("eval-site", ("erp", "mes", "historian", "control_system"))
    now = 1000.0
    base = [
        PlantEventRecord("erp", "WO-1", "line-A mixer batch target", 998.0, {"qty": 100}),
        PlantEventRecord("mes", "MES-1", "line-A mixer stage running", 999.0, {"yield": 98.5}),
        PlantEventRecord("historian", "TAG-1", "line-A mixer sensor bar", 999.5, {"bar": 4.1}),
        PlantEventRecord("control_system", "PLC-1", "line-A mixer loop rpm", 999.8, {"rpm": 140}),
    ]
    cases: list[tuple[list[PlantEventRecord], str]] = [
        (base, "PROCEED"),
        (base[:3], "PROCEED"),
        ([PlantEventRecord("erp", "WO-B", "line-A", 970.0, {"q": 1})] + base[1:3], "PROCEED"),
        (base[:2], "HOLD_MISSING_FEED"),
        ([PlantEventRecord("erp", "WO-S", "line-A", 969.5, {"q": 1})] + base[1:3], "HOLD_MISSING_FEED"),
        ([PlantEventRecord("rogue", "R-1", "rogue", 999.0, {})] + base[:2], "HOLD_MISSING_FEED"),
        ([PlantEventRecord("historian", "H-N", "nan", 999.0, {"bar": math.nan})] + base[:2], "HOLD_MISSING_FEED"),
        ([PlantEventRecord("mes", "M-F", "future", 1012.0, {"q": 1})] + base[:2], "HOLD_MISSING_FEED"),
        (base + [PlantEventRecord("control_system", "PLC-A", "trip", 999.9, {"t": 1}, "interlock_trip")], "ESCALATE_OPERATOR"),
        (base[:3] + [PlantEventRecord("mes", "M-E", "e-stop", 999.9, {"s": 1}, "emergency_stop")], "ESCALATE_OPERATOR"),
        (base[:3] + [PlantEventRecord("erp", "E-F", "fault", 999.9, {"f": 1}, "fault")], "ESCALATE_OPERATOR"),
        ([PlantEventRecord("historian", "H-I", "inf", 999.0, {"bar": math.inf})] + base[1:3], "HOLD_MISSING_FEED"),
    ]
    base_ok = sum(1 for evs, want in cases if _naive_unvalidated_decision(evs, cfg) == want)
    pipe_ok = sum(
        1 for evs, want in cases if build_plant_operations_snapshot(evs, cfg, now_epoch_s=now).decision == want
    )
    total = len(cases)
    return PlantEvalSummary(
        total_cases=total,
        baseline_passed=base_ok,
        pipeline_passed=pipe_ok,
        baseline_accuracy=round(base_ok / total, 4),
        pipeline_accuracy=round(pipe_ok / total, 4),
    )
