"""Bounded multi-stream inference scheduler with micro-batching and back-pressure."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable, Deque, Sequence

from .core import Entity, RepresentationEngine


class PipelineError(ValueError):
    """Raised on invalid stream budgets, frame inputs, or inference worker failures."""


@dataclass(frozen=True)
class StreamFrame:
    """Single incoming unit from a concurrent stream or camera feed."""

    stream_id: str
    sequence: int
    entity: Entity
    arrival_ms: float


@dataclass(frozen=True)
class PipelineBudget:
    """Concurrency, micro-batching, and back-pressure contract for stream execution."""

    max_queue_depth: int
    batch_size: int
    latency_budget_ms: float
    drop_policy: str = "drop_oldest"


@dataclass(frozen=True)
class PipelineMetrics:
    """Aggregated throughput, back-pressure drops, and p95 latency telemetry."""

    submitted: int
    processed: int
    dropped: int
    p95_latency_ms: float
    max_observed_depth: int
    degraded: bool
    throughput_fps: float
    batch_runs: int


BatchInferFn = Callable[[Sequence[Entity]], list[list[float]]]


def _percentile_95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 4)


class BoundedInferencePipeline:
    """Bounded queue + micro-batch inference runner with graceful degradation."""

    def __init__(
        self,
        budget: PipelineBudget,
        engine: RepresentationEngine | None = None,
        infer_batch_fn: BatchInferFn | None = None,
    ) -> None:
        if budget.max_queue_depth < 1 or budget.batch_size < 1:
            raise PipelineError("max_queue_depth and batch_size must be >= 1")
        if budget.latency_budget_ms <= 0 or not math.isfinite(budget.latency_budget_ms):
            raise PipelineError("latency_budget_ms must be > 0")
        if budget.drop_policy not in ("drop_oldest", "reject_newest"):
            raise PipelineError(f"Unsupported drop_policy '{budget.drop_policy}'")
        self.budget = budget
        self._engine = engine or RepresentationEngine(dim=64, calibrated=True)
        self._infer_batch = infer_batch_fn or (lambda items: [self._engine.embed(e) for e in items])
        self._queue: Deque[StreamFrame] = deque()
        self._submitted = 0
        self._dropped = 0
        self._max_depth = 0

    def submit(self, frame: StreamFrame) -> bool:
        if not isinstance(frame.stream_id, str) or not frame.stream_id.strip():
            raise PipelineError("stream_id must be a non-empty string")
        if frame.sequence < 0:
            raise PipelineError("sequence must be >= 0")
        if not math.isfinite(frame.arrival_ms) or frame.arrival_ms < 0:
            raise PipelineError("arrival_ms must be finite and >= 0")
        if not isinstance(frame.entity, Entity) or not frame.entity.text.strip():
            raise PipelineError("entity must have non-empty text")

        self._submitted += 1
        if len(self._queue) >= self.budget.max_queue_depth:
            self._dropped += 1
            if self.budget.drop_policy == "reject_newest":
                return False
            self._queue.popleft()
        self._queue.append(frame)
        self._max_depth = max(self._max_depth, len(self._queue))
        return True

    def drain_batches(
        self,
        now_ms: float,
        worker_batch_overhead_ms: float = 0.4,
        per_item_ms: float = 0.08,
    ) -> tuple[list[tuple[str, int, list[float]]], PipelineMetrics]:
        if not math.isfinite(now_ms) or now_ms < 0:
            raise PipelineError("now_ms must be finite and >= 0")

        outputs: list[tuple[str, int, list[float]]] = []
        latencies: list[float] = []
        clock_ms = now_ms
        batch_runs = 0

        while self._queue:
            batch: list[StreamFrame] = []
            while self._queue and len(batch) < self.budget.batch_size:
                batch.append(self._queue.popleft())
            batch_runs += 1
            try:
                vectors = self._infer_batch([f.entity for f in batch])
            except Exception as exc:
                raise PipelineError(f"Inference worker failed: {exc}") from exc
            if len(vectors) != len(batch):
                raise PipelineError(f"Inference vector count mismatch: expected {len(batch)}, got {len(vectors)}")

            clock_ms += worker_batch_overhead_ms + per_item_ms * len(batch)
            for frame, vec in zip(batch, vectors):
                outputs.append((frame.stream_id, frame.sequence, vec))
                latencies.append(max(0.0, clock_ms - frame.arrival_ms))

        p95 = _percentile_95(latencies)
        elapsed_ms = max(1e-6, clock_ms - now_ms) if outputs else 0.0
        fps = round((len(outputs) / (elapsed_ms / 1000.0)), 2) if elapsed_ms > 0 else 0.0
        metrics = PipelineMetrics(
            submitted=self._submitted,
            processed=len(outputs),
            dropped=self._dropped,
            p95_latency_ms=p95,
            max_observed_depth=self._max_depth,
            degraded=self._dropped > 0 or p95 > self.budget.latency_budget_ms,
            throughput_fps=fps,
            batch_runs=batch_runs,
        )
        return outputs, metrics


def run_stream_benchmark(
    frames: Sequence[StreamFrame],
    budget: PipelineBudget,
    worker_batch_overhead_ms: float = 1.2,
    per_item_ms: float = 0.1,
    infer_batch_fn: BatchInferFn | None = None,
) -> PipelineMetrics:
    """Submit a stream burst into BoundedInferencePipeline and return measured telemetry."""
    if not frames:
        raise PipelineError("frames must contain at least one StreamFrame")
    pipe = BoundedInferencePipeline(budget, infer_batch_fn=infer_batch_fn)
    start_ms = max(f.arrival_ms for f in frames)
    for frame in frames:
        pipe.submit(frame)
    _, metrics = pipe.drain_batches(
        now_ms=start_ms,
        worker_batch_overhead_ms=worker_batch_overhead_ms,
        per_item_ms=per_item_ms,
    )
    return metrics
