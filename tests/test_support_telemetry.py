"""Tests for SupportTelemetryMonitor and follow-the-sun regional handoff routing."""

import pytest
from entity_embed_eval.support_telemetry import (
    AgentLogEvent,
    IncidentSeverity,
    SupportRegion,
    SupportTelemetryMonitor,
    TelemetryMonitoringError,
    resolve_active_region,
)


def test_normal_log_analysis_and_apac_handoff():
    """1. Normal case: analyzes agent logs, computes p95/error rate, and routes APAC -> EMEA."""
    monitor = SupportTelemetryMonitor(p95_slo_ms=1500.0)
    events = [
        AgentLogEvent("e1", "dep-alpha", "2026-12-01T04:00:00Z", 120.0, "ok"),
        AgentLogEvent("e2", "dep-alpha", "2026-12-01T04:01:00Z", 280.0, "ok"),
        AgentLogEvent("e3", "dep-alpha", "2026-12-01T04:02:00Z", 450.0, "degraded"),
    ]
    report = monitor.analyze_deployment_logs("dep-alpha", events)
    assert report.total_events == 3
    assert report.error_count == 0
    assert report.severity == IncidentSeverity.SEV3

    handoff = monitor.create_follow_the_sun_handoff("TKT-101", report, "2026-12-01T04:05:00Z")
    assert handoff.primary_region == SupportRegion.APAC
    assert handoff.handoff_target_region == SupportRegion.EMEA
    assert handoff.escalate_to_engineering is False
    assert len(handoff.audit_hash) == 64


def test_empty_log_events_raises_error():
    """2. Empty input: empty event logs or empty identifiers raise TelemetryMonitoringError."""
    monitor = SupportTelemetryMonitor()
    with pytest.raises(TelemetryMonitoringError, match="empty event log list"):
        monitor.analyze_deployment_logs("dep-alpha", [])
    with pytest.raises(TelemetryMonitoringError, match="deployment_id cannot be empty"):
        monitor.analyze_deployment_logs("  ", [])
    with pytest.raises(TelemetryMonitoringError, match="event_id must be a non-empty string"):
        AgentLogEvent("", "dep-alpha", "2026-12-01T04:00:00Z", 10.0, "ok")


def test_invalid_malformed_timestamp_or_status_fails():
    """3. Malformed input: invalid timestamp, negative latency, or unknown status rejected."""
    with pytest.raises(TelemetryMonitoringError, match="Malformed ISO-8601 timestamp"):
        AgentLogEvent("e1", "dep-alpha", "not-a-timestamp", 50.0, "ok")
    with pytest.raises(TelemetryMonitoringError, match="latency_ms cannot be negative"):
        AgentLogEvent("e1", "dep-alpha", "2026-12-01T04:00:00Z", -1.0, "ok")
    with pytest.raises(TelemetryMonitoringError, match="Unsupported log status"):
        AgentLogEvent("e1", "dep-alpha", "2026-12-01T04:00:00Z", 50.0, "crashed")


def test_boundary_sev1_and_utc_region_transitions():
    """4. Boundary value: exact SEV1 threshold (0.25) and UTC region boundaries (00, 08, 16)."""
    monitor = SupportTelemetryMonitor(sev1_error_rate=0.25, sev2_error_rate=0.10)
    events = [
        AgentLogEvent("e1", "dep-b", "2026-12-01T07:59:59Z", 100.0, "error", "TIMEOUT"),
        AgentLogEvent("e2", "dep-b", "2026-12-01T08:00:00Z", 110.0, "ok"),
        AgentLogEvent("e3", "dep-b", "2026-12-01T08:01:00Z", 120.0, "ok"),
        AgentLogEvent("e4", "dep-b", "2026-12-01T08:02:00Z", 130.0, "ok"),
    ]
    report = monitor.analyze_deployment_logs("dep-b", events)
    assert report.error_rate == 0.25
    assert report.severity == IncidentSeverity.SEV1

    assert resolve_active_region("2026-12-01T07:59:59Z") == SupportRegion.APAC
    assert resolve_active_region("2026-12-01T08:00:00Z") == SupportRegion.EMEA
    assert resolve_active_region("2026-12-01T16:00:00Z") == SupportRegion.AMER


def test_timeout_notifier_dependency_failure():
    """5. Failing dependency: webhook/escalation sink timeout raises TelemetryMonitoringError."""
    def failing_notifier(_handoff):
        raise TimeoutError("Pager endpoint timed out after 5000ms")

    monitor = SupportTelemetryMonitor(notifier=failing_notifier)
    events = [AgentLogEvent("e1", "dep-c", "2026-12-01T10:00:00Z", 500.0, "error", "E504")]
    report = monitor.analyze_deployment_logs("dep-c", events)

    with pytest.raises(TelemetryMonitoringError, match="Escalation notifier failed: .*timed out"):
        monitor.create_follow_the_sun_handoff("TKT-504", report, "2026-12-01T10:05:00Z")


def test_invariant_handoff_never_routes_to_same_region():
    """6. Property invariant: primary support region NEVER hands off to itself across 24 UTC hours."""
    monitor = SupportTelemetryMonitor()
    events = [AgentLogEvent("e1", "dep-inv", "2026-12-01T00:00:00Z", 50.0, "ok")]
    report = monitor.analyze_deployment_logs("dep-inv", events)

    for hour in range(24):
        ts = f"2026-12-01T{hour:02d}:30:00Z"
        handoff = monitor.create_follow_the_sun_handoff(f"TKT-{hour}", report, ts)
        assert handoff.primary_region != handoff.handoff_target_region
