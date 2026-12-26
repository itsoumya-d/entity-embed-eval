"""Production chatbot health, drift, and training-dataset hygiene monitor."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

VALID_SPLITS = ("train", "val", "test")


class ChatbotDriftError(ValueError):
    """Raised when monitor policy, clock, or alert-sink calls fail validation."""


@dataclass(frozen=True)
class ChatMetricEvent:
    event_id: str
    timestamp_epoch_s: float
    latency_ms: float
    quality_score: float
    error_code: str = ""
    model_version: str = "v1"


@dataclass(frozen=True)
class DatasetRow:
    row_id: str
    prompt: str
    expected_response: str
    split: str
    label_verified: bool = True


@dataclass(frozen=True)
class MonitorPolicy:
    max_stale_s: float = 300.0
    max_p95_latency_ms: float = 1500.0
    max_error_rate: float = 0.05
    min_quality_score: float = 0.75
    max_queue_size: int = 1000


@dataclass(frozen=True)
class MonitorReport:
    status: str  # OK | WARN | ALERT
    ingested_count: int
    valid_count: int
    garbage_count: int
    dropped_count: int
    stale: bool
    p95_latency_ms: Optional[float]
    error_rate: Optional[float]
    avg_quality: Optional[float]
    dataset_issues: Tuple[str, ...]
    alerts: Tuple[str, ...]
    recommended_actions: Tuple[str, ...]


AlertSink = Callable[[MonitorReport], None]


def _is_finite_num(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _validate_policy(policy: MonitorPolicy, now_epoch_s: float) -> None:
    if not isinstance(policy, MonitorPolicy):
        raise ChatbotDriftError("policy must be a MonitorPolicy.")
    if not _is_finite_num(now_epoch_s) or now_epoch_s < 0:
        raise ChatbotDriftError("now_epoch_s must be a finite non-negative number.")
    if not _is_finite_num(policy.max_stale_s) or policy.max_stale_s <= 0:
        raise ChatbotDriftError("max_stale_s must be a finite positive number.")
    if not _is_finite_num(policy.max_p95_latency_ms) or policy.max_p95_latency_ms <= 0:
        raise ChatbotDriftError("max_p95_latency_ms must be a finite positive number.")
    if not _is_finite_num(policy.max_error_rate) or not (0.0 <= policy.max_error_rate <= 1.0):
        raise ChatbotDriftError("max_error_rate must be between 0.0 and 1.0.")
    if not _is_finite_num(policy.min_quality_score) or not (0.0 <= policy.min_quality_score <= 1.0):
        raise ChatbotDriftError("min_quality_score must be between 0.0 and 1.0.")
    if isinstance(policy.max_queue_size, bool) or not isinstance(policy.max_queue_size, int) or policy.max_queue_size < 1:
        raise ChatbotDriftError("max_queue_size must be a positive int.")


def _nearest_rank_p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[idx])


def _audit_dataset(rows: Iterable[DatasetRow]) -> List[str]:
    issues: List[str] = []
    seen_prompts: Dict[str, str] = {}
    for row in rows:
        if not isinstance(row, DatasetRow) or not row.row_id.strip():
            issues.append("malformed_row:missing_id")
            continue
        if not row.prompt.strip() or not row.expected_response.strip():
            issues.append(f"empty_text:{row.row_id}")
        if row.split not in VALID_SPLITS:
            issues.append(f"invalid_split:{row.row_id}")
        if not row.label_verified:
            issues.append(f"unverified_label:{row.row_id}")
        norm = " ".join(row.prompt.lower().split())
        if norm:
            prev_split = seen_prompts.get(norm)
            if prev_split is not None:
                kind = "split_leakage" if prev_split != row.split else "duplicate_prompt"
                issues.append(f"{kind}:{row.row_id}")
            else:
                seen_prompts[norm] = row.split
    return issues


def monitor_chatbot_health(
    events: Iterable[ChatMetricEvent],
    *,
    now_epoch_s: float,
    policy: Optional[MonitorPolicy] = None,
    dataset_rows: Optional[Iterable[DatasetRow]] = None,
    alert_sink: Optional[AlertSink] = None,
) -> MonitorReport:
    """Evaluate chatbot telemetry freshness, data quality, SLOs, and dataset hygiene."""
    pol = policy or MonitorPolicy()
    _validate_policy(pol, now_epoch_s)
    if events is None:
        raise ChatbotDriftError("events cannot be None.")

    raw_list = list(events)
    dropped_count = max(0, len(raw_list) - pol.max_queue_size)
    bounded = raw_list[-pol.max_queue_size :] if dropped_count else raw_list

    valid: List[ChatMetricEvent] = []
    garbage_count = 0
    for ev in bounded:
        if (
            not isinstance(ev, ChatMetricEvent)
            or not isinstance(ev.event_id, str)
            or not ev.event_id.strip()
            or not _is_finite_num(ev.timestamp_epoch_s)
            or ev.timestamp_epoch_s < 0
            or ev.timestamp_epoch_s > now_epoch_s + 5.0
            or not _is_finite_num(ev.latency_ms)
            or ev.latency_ms < 0
            or not _is_finite_num(ev.quality_score)
            or not (0.0 <= float(ev.quality_score) <= 1.0)
        ):
            garbage_count += 1
        else:
            valid.append(ev)

    alerts: List[str] = []
    actions: List[str] = []
    if dropped_count:
        alerts.append("queue_capped")
        actions.append(f"Dropped {dropped_count} oldest events at max_queue_size={pol.max_queue_size}; raise flush cadence.")
    if garbage_count:
        alerts.append("garbage_readings")
        actions.append(f"Quarantined {garbage_count} malformed/future/out-of-range events; inspect producer schema.")

    if not valid:
        stale = True
        alerts.append("silent_emitter")
        actions.append("No valid chatbot events received; check telemetry emitter and ingestion pipeline.")
        p95_lat = err_rate = avg_q = None
    else:
        latest_ts = max(ev.timestamp_epoch_s for ev in valid)
        stale = (now_epoch_s - latest_ts) > pol.max_stale_s
        if stale:
            alerts.append("stale_telemetry")
            actions.append(f"Latest event is {now_epoch_s - latest_ts:.1f}s old (> {pol.max_stale_s:.1f}s); restart stalled collector.")
        p95_lat = round(_nearest_rank_p95([ev.latency_ms for ev in valid]), 3)
        err_rate = round(sum(1 for ev in valid if ev.error_code.strip()) / len(valid), 4)
        avg_q = round(sum(ev.quality_score for ev in valid) / len(valid), 4)
        if p95_lat > pol.max_p95_latency_ms:
            alerts.append("high_p95_latency")
            actions.append(f"p95 latency {p95_lat}ms > {pol.max_p95_latency_ms}ms; check model serving load or context length.")
        if err_rate > pol.max_error_rate:
            alerts.append("high_error_rate")
            actions.append(f"Error rate {err_rate:.2%} > {pol.max_error_rate:.2%}; inspect error codes and roll back if recent deploy.")
        if avg_q < pol.min_quality_score:
            alerts.append("quality_drift")
            actions.append(f"Mean quality {avg_q:.3f} < {pol.min_quality_score:.3f}; trigger evaluation and re-tuning workflow.")

    ds_issues = tuple(_audit_dataset(dataset_rows) if dataset_rows is not None else ())
    if ds_issues:
        alerts.append("dataset_hygiene")
        actions.append(f"Found {len(ds_issues)} dataset issue(s); clean duplicates/splits/unverified labels before retraining.")

    severe = {"silent_emitter", "stale_telemetry", "high_p95_latency", "high_error_rate", "quality_drift"}
    if any(a in severe for a in alerts):
        status = "ALERT"
    elif alerts:
        status = "WARN"
    else:
        status = "OK"

    report = MonitorReport(
        status=status, ingested_count=len(bounded), valid_count=len(valid),
        garbage_count=garbage_count, dropped_count=dropped_count, stale=stale,
        p95_latency_ms=p95_lat, error_rate=err_rate, avg_quality=avg_q,
        dataset_issues=ds_issues, alerts=tuple(alerts), recommended_actions=tuple(actions),
    )
    if alert_sink is not None and status != "OK":
        try:
            alert_sink(report)
        except Exception as exc:
            raise ChatbotDriftError(f"alert sink delivery failed: {exc}") from exc
    return report


def run_chatbot_monitor_eval() -> Dict[str, int]:
    """Compare a naive non-empty-events check against monitor_chatbot_health across 12 cases."""
    now = 1000.0
    ok_ev = ChatMetricEvent("e1", 950.0, 220.0, 0.90)
    ok_ds = [DatasetRow("r1", "Check order status", "Provide order ID", "train", True)]
    cases: List[Tuple[List[ChatMetricEvent], Optional[List[DatasetRow]], MonitorPolicy, str]] = [
        ([ok_ev], ok_ds, MonitorPolicy(), "OK"),
        ([ChatMetricEvent("e1", 700.0, 1500.0, 0.75)], ok_ds, MonitorPolicy(), "OK"),
        ([], ok_ds, MonitorPolicy(), "ALERT"),
        ([ChatMetricEvent("e1", 699.0, 220.0, 0.90)], ok_ds, MonitorPolicy(), "ALERT"),
        ([ChatMetricEvent("e1", 950.0, float("nan"), 0.90)], ok_ds, MonitorPolicy(), "ALERT"),
        ([ok_ev, ChatMetricEvent("bad", 960.0, -5.0, 0.90)], ok_ds, MonitorPolicy(), "WARN"),
        ([ok_ev, ChatMetricEvent("fut", 1200.0, 100.0, 0.90)], ok_ds, MonitorPolicy(), "WARN"),
        ([ChatMetricEvent("e1", 950.0, 1501.0, 0.90)], ok_ds, MonitorPolicy(), "ALERT"),
        ([ChatMetricEvent("e1", 950.0, 220.0, 0.90, error_code="TIMEOUT")], ok_ds, MonitorPolicy(), "ALERT"),
        ([ChatMetricEvent("e1", 950.0, 220.0, 0.60)], ok_ds, MonitorPolicy(), "ALERT"),
        ([ok_ev], [DatasetRow("r1", "Hi", "Hello", "train"), DatasetRow("r2", "hi", "Hey", "test")], MonitorPolicy(), "WARN"),
        ([ok_ev, ChatMetricEvent("e2", 951.0, 200.0, 0.91)], ok_ds, MonitorPolicy(max_queue_size=1), "WARN"),
    ]
    baseline_ok = sum(1 for evs, _ds, _p, exp in cases if ("OK" if evs else "ALERT") == exp)
    guard_ok = sum(1 for evs, ds, p, exp in cases if monitor_chatbot_health(evs, now_epoch_s=now, policy=p, dataset_rows=ds).status == exp)
    return {"total": len(cases), "baseline_correct": baseline_ok, "guard_correct": guard_ok}


if __name__ == "__main__":
    print(json.dumps(run_chatbot_monitor_eval(), indent=2))
