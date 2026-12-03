"""Idempotent event queue processing, retry/DLQ isolation, canary SLO gates, and Prometheus metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Callable, Mapping, Sequence


class QueueProcessingError(ValueError):
    """Raised when queue inputs, event schemas, or SLO parameters are invalid."""


@dataclass(frozen=True)
class IngestionEvent:
    """Single tenant-partitioned ingestion event with idempotency key."""

    event_id: str
    tenant_id: str
    idempotency_key: str
    payload: Mapping[str, Any]


@dataclass(frozen=True)
class DeadLetterRecord:
    """Failed event routed to DLQ after exhausting configured retries."""

    event_id: str
    tenant_id: str
    idempotency_key: str
    attempts: int
    error: str


@dataclass(frozen=True)
class BatchProcessResult:
    """Deterministic accounting of processed, deduplicated, and dead-lettered events."""

    submitted: int
    processed: int
    duplicate_skipped: int
    dlq_count: int
    dlq_events: tuple[DeadLetterRecord, ...] = ()
    audit_digest: str = ""


@dataclass(frozen=True)
class CanaryVerdict:
    """Release promotion/rollback verdict from latency p95 and availability SLOs."""

    decision: str
    p95_ms: float
    uptime_percent: float
    reasons: tuple[str, ...] = field(default_factory=tuple)


class PartitionedEventQueue:
    """In-memory idempotent queue with retry limits, DLQ routing, and Prometheus counters."""

    def __init__(self, max_retries: int = 2) -> None:
        if max_retries < 0 or max_retries > 10:
            raise QueueProcessingError("max_retries must be in [0, 10]")
        self.max_retries = max_retries
        self._seen_keys: set[str] = set()
        self.total_processed = 0
        self.total_deduplicated = 0
        self.total_dlq = 0

    def ingest_and_process(
        self,
        events: Sequence[IngestionEvent],
        handler: Callable[[IngestionEvent], Any],
    ) -> BatchProcessResult:
        if not events:
            raise QueueProcessingError("events batch must be non-empty")
        if not callable(handler):
            raise QueueProcessingError("handler must be callable")

        processed = 0
        skipped = 0
        dlq: list[DeadLetterRecord] = []

        for ev in events:
            if not ev.event_id.strip() or not ev.tenant_id.strip() or not ev.idempotency_key.strip():
                raise QueueProcessingError("event_id, tenant_id, and idempotency_key must be non-empty")
            if not isinstance(ev.payload, Mapping) or not ev.payload:
                raise QueueProcessingError(f"event '{ev.event_id}' payload must be a non-empty mapping")

            dedup_id = f"{ev.tenant_id}:{ev.idempotency_key}"
            if dedup_id in self._seen_keys:
                skipped += 1
                self.total_deduplicated += 1
                continue

            self._seen_keys.add(dedup_id)
            last_err = ""
            attempts = 0
            ok = False
            while attempts <= self.max_retries:
                attempts += 1
                try:
                    handler(ev)
                    ok = True
                    break
                except Exception as exc:
                    last_err = str(exc)

            if ok:
                processed += 1
                self.total_processed += 1
            else:
                self.total_dlq += 1
                dlq.append(DeadLetterRecord(ev.event_id, ev.tenant_id, ev.idempotency_key, attempts, last_err))

        digest = hashlib.sha256(
            json.dumps(
                {"submitted": len(events), "processed": processed, "skipped": skipped, "dlq": len(dlq)},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        return BatchProcessResult(len(events), processed, skipped, len(dlq), tuple(dlq), digest)

    def render_prometheus_metrics(self) -> str:
        """Render current counters in Prometheus text exposition format."""
        return (
            "# TYPE entity_eval_events_processed_total counter\n"
            f"entity_eval_events_processed_total {self.total_processed}\n"
            "# TYPE entity_eval_events_deduplicated_total counter\n"
            f"entity_eval_events_deduplicated_total {self.total_deduplicated}\n"
            "# TYPE entity_eval_events_dlq_total counter\n"
            f"entity_eval_events_dlq_total {self.total_dlq}\n"
        )


def evaluate_canary_slo(
    latencies_ms: Sequence[float],
    error_count: int,
    total_requests: int,
    min_uptime_percent: float = 99.9,
    max_p95_ms: float = 200.0,
) -> CanaryVerdict:
    """Evaluate blue-green/canary rollout health against availability and p95 latency SLOs."""
    if not latencies_ms or any(x < 0 for x in latencies_ms):
        raise QueueProcessingError("latencies_ms must be non-empty and non-negative")
    if total_requests <= 0 or error_count < 0 or error_count > total_requests:
        raise QueueProcessingError("invalid request or error counts for SLO calculation")

    ordered = sorted(float(x) for x in latencies_ms)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    p95 = round(ordered[idx], 2)
    uptime = round(100.0 * (total_requests - error_count) / total_requests, 4)

    reasons: list[str] = []
    if p95 > max_p95_ms:
        reasons.append("p95_exceeded")
    if uptime < min_uptime_percent:
        reasons.append("uptime_below_slo")

    return CanaryVerdict("ROLLBACK" if reasons else "PROMOTE", p95, uptime, tuple(reasons))
