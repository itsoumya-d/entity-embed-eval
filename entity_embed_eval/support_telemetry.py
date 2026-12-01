"""Follow-the-sun enterprise support routing and agent log/telemetry monitoring."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Dict, List, Optional


class SupportRegion(str, Enum):
    """Regional hubs providing 24/7 follow-the-sun enterprise coverage."""

    APAC = "APAC"
    EMEA = "EMEA"
    AMER = "AMER"


class IncidentSeverity(str, Enum):
    """Incident priority tier based on agent reliability and error metrics."""

    SEV1 = "SEV1"
    SEV2 = "SEV2"
    SEV3 = "SEV3"
    INFO = "INFO"


class TelemetryMonitoringError(ValueError):
    """Base error for invalid telemetry records, log payloads, or routing failures."""


@dataclass(frozen=True)
class AgentLogEvent:
    """Structured execution log and metric sample emitted by a production agent."""

    event_id: str
    deployment_id: str
    timestamp_utc: str
    latency_ms: float
    status: str  # "ok", "degraded", "error"
    error_code: Optional[str] = None
    message: str = ""

    def __post_init__(self) -> None:
        if not self.event_id or not self.event_id.strip():
            raise TelemetryMonitoringError("event_id must be a non-empty string")
        if not self.deployment_id or not self.deployment_id.strip():
            raise TelemetryMonitoringError("deployment_id must be a non-empty string")
        if self.latency_ms < 0:
            raise TelemetryMonitoringError("latency_ms cannot be negative")
        if self.status not in ("ok", "degraded", "error"):
            raise TelemetryMonitoringError(f"Unsupported log status: {self.status}")
        parse_utc_timestamp(self.timestamp_utc)


@dataclass(frozen=True)
class DeploymentHealthReport:
    """Aggregated error, latency, and severity assessment for an agent deployment."""

    deployment_id: str
    total_events: int
    error_count: int
    error_rate: float
    p95_latency_ms: float
    severity: IncidentSeverity
    top_error_codes: List[str]
    diagnostic_hash: str


@dataclass(frozen=True)
class FollowTheSunHandoff:
    """Regional support assignment and engineering escalation bundle."""

    ticket_id: str
    deployment_id: str
    primary_region: SupportRegion
    handoff_target_region: SupportRegion
    severity: IncidentSeverity
    escalate_to_engineering: bool
    summary: str
    audit_hash: str


def parse_utc_timestamp(ts: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string strictly."""
    if not ts or not isinstance(ts, str):
        raise TelemetryMonitoringError("timestamp_utc must be a non-empty ISO-8601 string")
    normalized = ts.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise TelemetryMonitoringError(f"Malformed ISO-8601 timestamp: {ts}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def resolve_active_region(timestamp_utc: str) -> SupportRegion:
    """Map UTC hour to active follow-the-sun regional hub (APAC, EMEA, AMER)."""
    hour = parse_utc_timestamp(timestamp_utc).hour
    if 0 <= hour < 8:
        return SupportRegion.APAC
    if 8 <= hour < 16:
        return SupportRegion.EMEA
    return SupportRegion.AMER


def next_handoff_region(region: SupportRegion) -> SupportRegion:
    """Determine the succeeding follow-the-sun shift region."""
    order = {
        SupportRegion.APAC: SupportRegion.EMEA,
        SupportRegion.EMEA: SupportRegion.AMER,
        SupportRegion.AMER: SupportRegion.APAC,
    }
    return order[region]


class SupportTelemetryMonitor:
    """Monitors production agent logs/metrics and orchestrates regional support handoffs."""

    def __init__(
        self,
        p95_slo_ms: float = 2000.0,
        sev1_error_rate: float = 0.25,
        sev2_error_rate: float = 0.10,
        notifier: Optional[Callable[[FollowTheSunHandoff], None]] = None,
    ) -> None:
        if p95_slo_ms <= 0:
            raise TelemetryMonitoringError("p95_slo_ms must be positive")
        if not (0.0 < sev2_error_rate <= sev1_error_rate <= 1.0):
            raise TelemetryMonitoringError("Error thresholds must satisfy 0 < sev2 <= sev1 <= 1.0")
        self.p95_slo_ms = p95_slo_ms
        self.sev1_error_rate = sev1_error_rate
        self.sev2_error_rate = sev2_error_rate
        self._notifier = notifier

    def analyze_deployment_logs(
        self, deployment_id: str, events: List[AgentLogEvent]
    ) -> DeploymentHealthReport:
        """Analyze execution logs and performance latency to classify incident severity."""
        if not deployment_id or not deployment_id.strip():
            raise TelemetryMonitoringError("deployment_id cannot be empty")
        if not events:
            raise TelemetryMonitoringError("Cannot evaluate empty event log list")

        matching = [e for e in events if e.deployment_id == deployment_id]
        if not matching:
            raise TelemetryMonitoringError(f"No log events found for deployment {deployment_id}")

        total = len(matching)
        errors = [e for e in matching if e.status == "error"]
        error_rate = round(len(errors) / total, 4)

        latencies = sorted(e.latency_ms for e in matching)
        p95_idx = min(total - 1, max(0, int(0.95 * (total - 1) + 0.9999)))
        p95_latency = round(latencies[p95_idx], 2)

        error_counts: Dict[str, int] = {}
        for err in errors:
            code = err.error_code or "UNKNOWN_ERROR"
            error_counts[code] = error_counts.get(code, 0) + 1
        top_codes = [c for c, _ in sorted(error_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]

        if error_rate >= self.sev1_error_rate:
            severity = IncidentSeverity.SEV1
        elif error_rate >= self.sev2_error_rate or p95_latency > self.p95_slo_ms:
            severity = IncidentSeverity.SEV2
        elif errors or any(e.status == "degraded" for e in matching):
            severity = IncidentSeverity.SEV3
        else:
            severity = IncidentSeverity.INFO

        payload = {
            "deployment_id": deployment_id,
            "total": total,
            "error_rate": error_rate,
            "p95": p95_latency,
            "severity": severity.value,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return DeploymentHealthReport(
            deployment_id=deployment_id,
            total_events=total,
            error_count=len(errors),
            error_rate=error_rate,
            p95_latency_ms=p95_latency,
            severity=severity,
            top_error_codes=top_codes,
            diagnostic_hash=digest,
        )

    def create_follow_the_sun_handoff(
        self,
        ticket_id: str,
        report: DeploymentHealthReport,
        reported_at_utc: str,
    ) -> FollowTheSunHandoff:
        """Route incident to active regional hub and notify escalation sink if configured."""
        if not ticket_id or not ticket_id.strip():
            raise TelemetryMonitoringError("ticket_id cannot be empty")
        primary = resolve_active_region(reported_at_utc)
        next_region = next_handoff_region(primary)
        escalate = report.severity in (IncidentSeverity.SEV1, IncidentSeverity.SEV2)
        summary = (
            f"[{report.severity.value}] {report.deployment_id}: error_rate={report.error_rate:.1%}, "
            f"p95={report.p95_latency_ms}ms, top_errors={','.join(report.top_error_codes) or 'none'}"
        )
        audit_hash = hashlib.sha256(
            f"{ticket_id}:{primary.value}:{next_region.value}:{report.diagnostic_hash}".encode("utf-8")
        ).hexdigest()
        handoff = FollowTheSunHandoff(
            ticket_id=ticket_id,
            deployment_id=report.deployment_id,
            primary_region=primary,
            handoff_target_region=next_region,
            severity=report.severity,
            escalate_to_engineering=escalate,
            summary=summary,
            audit_hash=audit_hash,
        )
        if self._notifier is not None:
            try:
                self._notifier(handoff)
            except Exception as exc:
                raise TelemetryMonitoringError(f"Escalation notifier failed: {exc}") from exc
        return handoff
