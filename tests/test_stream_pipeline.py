"""Tests for bounded multi-stream inference scheduler and back-pressure control."""

from __future__ import annotations

import pytest

from entity_embed_eval import (
    BoundedInferencePipeline,
    Entity,
    PipelineBudget,
    PipelineError,
    StreamFrame,
    run_stream_benchmark,
)


def _frame(stream_id: str, seq: int, arrival_ms: float = 0.0, text: str = "worker helmet check") -> StreamFrame:
    return StreamFrame(
        stream_id=stream_id,
        sequence=seq,
        entity=Entity(id=f"{stream_id}-{seq}", text=text, entity_type="frame", tags=["safety"]),
        arrival_ms=arrival_ms,
    )


def test_normal_case_processes_multi_stream_microbatches() -> None:
    pipe = BoundedInferencePipeline(PipelineBudget(max_queue_depth=8, batch_size=4, latency_budget_ms=50.0))
    for i in range(6):
        assert pipe.submit(_frame(f"cam-{i % 2}", i, arrival_ms=float(i))) is True

    outputs, metrics = pipe.drain_batches(now_ms=10.0)
    assert len(outputs) == 6
    assert metrics.submitted == 6
    assert metrics.processed == 6
    assert metrics.dropped == 0
    assert metrics.batch_runs == 2
    assert metrics.degraded is False
    assert metrics.p95_latency_ms <= 50.0


def test_empty_input_rejects_blank_stream_or_text_and_handles_empty_drain() -> None:
    pipe = BoundedInferencePipeline(PipelineBudget(max_queue_depth=4, batch_size=2, latency_budget_ms=20.0))
    with pytest.raises(PipelineError, match="stream_id"):
        pipe.submit(_frame("  ", 0))
    with pytest.raises(PipelineError, match="non-empty text"):
        pipe.submit(_frame("cam-1", 0, text="   "))

    outputs, metrics = pipe.drain_batches(now_ms=5.0)
    assert outputs == []
    assert metrics.processed == 0
    assert metrics.p95_latency_ms == 0.0


def test_malformed_input_rejects_invalid_budget_or_negative_sequence() -> None:
    with pytest.raises(PipelineError, match="max_queue_depth"):
        BoundedInferencePipeline(PipelineBudget(max_queue_depth=0, batch_size=2, latency_budget_ms=10.0))
    with pytest.raises(PipelineError, match="drop_policy"):
        BoundedInferencePipeline(PipelineBudget(max_queue_depth=2, batch_size=2, latency_budget_ms=10.0, drop_policy="bad"))

    pipe = BoundedInferencePipeline(PipelineBudget(max_queue_depth=4, batch_size=2, latency_budget_ms=20.0))
    with pytest.raises(PipelineError, match="sequence"):
        pipe.submit(_frame("cam-1", -1))


def test_boundary_backpressure_drop_oldest_vs_reject_newest() -> None:
    pipe_drop = BoundedInferencePipeline(
        PipelineBudget(max_queue_depth=3, batch_size=3, latency_budget_ms=50.0, drop_policy="drop_oldest")
    )
    for seq in range(5):
        assert pipe_drop.submit(_frame("cam-1", seq, arrival_ms=float(seq))) is True

    outputs, m_drop = pipe_drop.drain_batches(now_ms=10.0)
    assert [seq for _, seq, _ in outputs] == [2, 3, 4]
    assert m_drop.dropped == 2
    assert m_drop.max_observed_depth == 3
    assert m_drop.degraded is True

    pipe_reject = BoundedInferencePipeline(
        PipelineBudget(max_queue_depth=3, batch_size=3, latency_budget_ms=50.0, drop_policy="reject_newest")
    )
    results = [pipe_reject.submit(_frame("cam-2", seq, arrival_ms=float(seq))) for seq in range(5)]
    assert results == [True, True, True, False, False]
    out_rej, m_rej = pipe_reject.drain_batches(now_ms=10.0)
    assert [seq for _, seq, _ in out_rej] == [0, 1, 2]
    assert m_rej.dropped == 2


def test_dependency_failure_surfaces_clear_error_on_timeout_or_bad_shape() -> None:
    def failing_worker(_batch: list[Entity]) -> list[list[float]]:
        raise TimeoutError("GPU inference worker timed out")

    pipe = BoundedInferencePipeline(
        PipelineBudget(max_queue_depth=4, batch_size=2, latency_budget_ms=20.0),
        infer_batch_fn=failing_worker,
    )
    pipe.submit(_frame("cam-1", 0))
    with pytest.raises(PipelineError, match="GPU inference worker timed out"):
        pipe.drain_batches(now_ms=5.0)

    bad_shape_pipe = BoundedInferencePipeline(
        PipelineBudget(max_queue_depth=4, batch_size=2, latency_budget_ms=20.0),
        infer_batch_fn=lambda _b: [],
    )
    bad_shape_pipe.submit(_frame("cam-1", 0))
    with pytest.raises(PipelineError, match="vector count mismatch"):
        bad_shape_pipe.drain_batches(now_ms=5.0)


def test_invariant_conservation_and_batched_p95_beats_unbatched_under_load() -> None:
    burst = [_frame(f"cam-{i % 4}", i, arrival_ms=float(i) * 0.2) for i in range(64)]
    unbatched = run_stream_benchmark(
        burst,
        PipelineBudget(max_queue_depth=64, batch_size=1, latency_budget_ms=50.0),
        worker_batch_overhead_ms=1.2,
        per_item_ms=0.1,
    )
    batched = run_stream_benchmark(
        burst,
        PipelineBudget(max_queue_depth=64, batch_size=8, latency_budget_ms=50.0),
        worker_batch_overhead_ms=1.2,
        per_item_ms=0.1,
    )
    assert unbatched.processed + unbatched.dropped == unbatched.submitted == 64
    assert batched.processed + batched.dropped == batched.submitted == 64
    assert batched.p95_latency_ms < unbatched.p95_latency_ms
    assert batched.max_observed_depth <= 64
