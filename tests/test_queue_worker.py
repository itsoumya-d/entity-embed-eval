"""Tests for idempotent event queue ingestion, DLQ retry bounds, canary SLO gate, and Prometheus metrics."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from entity_embed_eval.queue_worker import (
    BatchProcessResult,
    CanaryVerdict,
    IngestionEvent,
    PartitionedEventQueue,
    QueueProcessingError,
    evaluate_canary_slo,
)
from entity_embed_eval.service import app


def test_1_normal_ingestion_idempotent_dedup_and_fastapi_metrics():
    """1. Normal case: ingests unique events once, skips duplicates, and serves /events/ingest + /metrics."""
    client = TestClient(app)
    r = client.post(
        "/events/ingest",
        json={
            "events": [
                {"event_id": "e1", "tenant_id": "t1", "idempotency_key": "k-1", "payload": {"score": 90}},
                {"event_id": "e2", "tenant_id": "t1", "idempotency_key": "k-1", "payload": {"score": 90}},
                {"event_id": "e3", "tenant_id": "t2", "idempotency_key": "k-2", "payload": {"score": 75}},
            ]
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["processed"] == 2
    assert body["duplicate_skipped"] == 1
    assert body["dlq_count"] == 0

    m = client.get("/metrics")
    assert m.status_code == 200
    assert "entity_eval_events_processed_total" in m.text
    assert "entity_eval_events_deduplicated_total" in m.text


def test_2_empty_batch_or_blank_fields_rejected():
    """2. Empty input: empty batch or blank idempotency_key raises QueueProcessingError / 422."""
    q = PartitionedEventQueue()
    with pytest.raises(QueueProcessingError, match="non-empty"):
        q.ingest_and_process([], lambda _e: None)
    bad = IngestionEvent("e1", "t1", "   ", {"x": 1})
    with pytest.raises(QueueProcessingError, match="idempotency_key"):
        q.ingest_and_process([bad], lambda _e: None)


def test_3_malformed_input_and_negative_slo_rejected():
    """3. Malformed input: negative latencies or out-of-range error budgets fail validation clearly."""
    q = PartitionedEventQueue()
    bad_ev = IngestionEvent("e1", "t1", "k1", {})
    with pytest.raises(QueueProcessingError, match="payload"):
        q.ingest_and_process([bad_ev], lambda _e: None)
    with pytest.raises(QueueProcessingError, match="latencies_ms"):
        evaluate_canary_slo([-5.0], error_count=0, total_requests=10)


def test_4_boundary_99_9_uptime_and_200ms_p95_canary_gate():
    """4. Boundary value: exact 99.9% success and 200.0ms p95 promotes; 201ms or 99.8% rolls back."""
    promote = evaluate_canary_slo([100.0] * 18 + [200.0, 200.0], error_count=1, total_requests=1000)
    assert promote.decision == "PROMOTE"
    assert promote.uptime_percent == 99.9
    assert promote.p95_ms == 200.0

    rollback_lat = evaluate_canary_slo([100.0] * 18 + [201.0, 201.0], error_count=0, total_requests=1000)
    assert rollback_lat.decision == "ROLLBACK"
    assert "p95_exceeded" in rollback_lat.reasons

    rollback_err = evaluate_canary_slo([50.0] * 20, error_count=2, total_requests=1000)
    assert rollback_err.decision == "ROLLBACK"
    assert "uptime_below_slo" in rollback_err.reasons


def test_5_dependency_timeout_retries_then_dlq():
    """5. Dependency failure: transient failure recovers within max_retries; persistent timeout enters DLQ."""
    attempts = {"e-flaky": 0, "e-dead": 0}

    def worker(ev: IngestionEvent) -> None:
        attempts[ev.event_id] += 1
        if ev.event_id == "e-flaky" and attempts[ev.event_id] < 2:
            raise TimeoutError("redis transient timeout")
        if ev.event_id == "e-dead":
            raise TimeoutError("downstream sqs timeout")

    q = PartitionedEventQueue(max_retries=2)
    res = q.ingest_and_process(
        [
            IngestionEvent("e-flaky", "t1", "k-flaky", {"ok": True}),
            IngestionEvent("e-dead", "t1", "k-dead", {"ok": False}),
        ],
        worker,
    )
    assert attempts["e-flaky"] == 2
    assert attempts["e-dead"] == 3  # initial try + 2 retries
    assert res.processed == 1
    assert res.dlq_count == 1
    assert res.dlq_events[0].event_id == "e-dead"


def test_6_property_events_conserved_and_never_double_processed():
    """6. Property: submitted == processed + duplicate_skipped + dlq_count and processed (tenant,key) unique."""
    q = PartitionedEventQueue(max_retries=1)
    seen: list[tuple[str, str]] = []
    batch = [
        IngestionEvent(f"ev-{i}", f"tenant-{i % 3}", f"key-{i % 7}", {"v": i})
        for i in range(25)
    ]

    def worker(ev: IngestionEvent) -> None:
        if ev.payload["v"] % 10 == 9:
            raise RuntimeError("poison event")
        seen.append((ev.tenant_id, ev.idempotency_key))

    res = q.ingest_and_process(batch, worker)
    assert isinstance(res, BatchProcessResult)
    assert res.submitted == res.processed + res.duplicate_skipped + res.dlq_count
    assert len(seen) == len(set(seen))
    assert res.processed == len(seen)
