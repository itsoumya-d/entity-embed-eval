"""Diagnostic device telemetry ingestion, calibration checks, and fault quarantine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple


class CalibrationError(ValueError):
    """Raised when telemetry inputs, queue bounds, or baseline definitions are invalid."""


@dataclass(frozen=True)
class DeviceReading:
    """Single reading emitted by a diagnostic instrument, camera, or sensor channel."""

    device_id: str
    channel: str
    sequence: int
    value: float
    unit: str
    timestamp_epoch_s: float
    status: str = "ok"
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CalibrationBaseline:
    """Nominal calibration target and transport timing SLA for one telemetry channel."""

    channel: str
    nominal_value: float
    tolerance: float
    min_valid: float
    max_valid: float
    max_age_s: float
    max_silence_s: float
    unit: str


@dataclass(frozen=True)
class DeviceAlert:
    """Actionable fault alert generated when a device is silent, late, drifting, or corrupt."""

    device_id: str
    channel: str
    fault_kind: str
    severity: str
    message: str
    recommended_action: str


@dataclass(frozen=True)
class CalibrationReport:
    """Aggregated batch telemetry validation, drift summary, and bounded buffer accounting."""

    readings_in: int
    accepted_count: int
    quarantined_count: int
    silent_count: int
    late_count: int
    garbage_count: int
    drift_count: int
    buffered_count: int
    dropped_oldest_count: int
    buffer_limit: int
    device_states: Dict[str, str]
    channel_means: Dict[str, float]
    calibrated_ok: bool
    alerts: Tuple[DeviceAlert, ...]


def load_calibration_baseline(path: str | Path) -> Dict[str, CalibrationBaseline]:
    """Load and validate per-channel calibration baselines from a JSON mapping."""
    p = Path(path)
    if not p.is_file():
        raise CalibrationError(f"Calibration baseline file not found: {path}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"Invalid calibration baseline JSON: {exc}") from exc
    if not isinstance(raw, dict) or not raw:
        raise CalibrationError("Calibration baseline JSON must be a non-empty object")

    baselines: Dict[str, CalibrationBaseline] = {}
    required = ("nominal_value", "tolerance", "min_valid", "max_valid", "max_age_s", "max_silence_s", "unit")
    for ch, spec in raw.items():
        if not isinstance(ch, str) or not ch.strip() or not isinstance(spec, dict):
            raise CalibrationError(f"Malformed baseline entry for channel {ch!r}")
        for key in required:
            if key not in spec:
                raise CalibrationError(f"Baseline for '{ch}' missing required field '{key}'")
        try:
            nom = float(spec["nominal_value"])
            tol = float(spec["tolerance"])
            vmin = float(spec["min_valid"])
            vmax = float(spec["max_valid"])
            max_age = float(spec["max_age_s"])
            max_sil = float(spec["max_silence_s"])
        except (TypeError, ValueError) as exc:
            raise CalibrationError(f"Invalid calibration baseline numeric field in '{ch}': {exc}") from exc
        if not all(math.isfinite(x) for x in (nom, tol, vmin, vmax, max_age, max_sil)):
            raise CalibrationError(f"Baseline values for '{ch}' must be finite numbers")
        if tol < 0 or max_age < 0 or max_sil < 0 or vmin >= vmax:
            raise CalibrationError(f"Invalid calibration baseline bounds for '{ch}'")
        unit = str(spec["unit"]).strip()
        if not unit:
            raise CalibrationError(f"Baseline unit for '{ch}' cannot be blank")
        baselines[ch] = CalibrationBaseline(ch, nom, tol, vmin, vmax, max_age, max_sil, unit)
    return baselines


def _garbage_reason(reading: DeviceReading, baseline: Optional[CalibrationBaseline]) -> Optional[str]:
    if not reading.device_id.strip():
        return "blank device_id"
    if baseline is None:
        return f"unknown channel '{reading.channel}'"
    if reading.sequence < 0:
        return f"negative sequence {reading.sequence}"
    if reading.status.strip().lower() != "ok":
        return f"device reported non-ok status '{reading.status}'"
    if not math.isfinite(reading.value) or not math.isfinite(reading.timestamp_epoch_s):
        return "non-finite value or timestamp"
    if reading.unit != baseline.unit:
        return f"unit mismatch '{reading.unit}' (expected '{baseline.unit}')"
    if reading.value < baseline.min_valid or reading.value > baseline.max_valid:
        return f"value {reading.value} outside physical bounds [{baseline.min_valid}, {baseline.max_valid}]"
    return None


def evaluate_device_calibration(
    readings: Sequence[DeviceReading],
    baselines: Mapping[str, CalibrationBaseline],
    *,
    expected_devices: Optional[Mapping[str, str]] = None,
    now_epoch_s: Optional[float] = None,
    max_queue_size: int = 256,
) -> CalibrationReport:
    """Validate diagnostic readings, quarantine faulty frames, detect silent/late devices, and compute drift."""
    if not readings:
        raise CalibrationError("readings cannot be empty")
    if not baselines:
        raise CalibrationError("baselines cannot be empty")
    if max_queue_size < 1:
        raise CalibrationError("max_queue_size must be >= 1")

    finite_ts = [r.timestamp_epoch_s for r in readings if isinstance(r.timestamp_epoch_s, (int, float)) and math.isfinite(r.timestamp_epoch_s)]
    ref_now = float(now_epoch_s) if now_epoch_s is not None else (max(finite_ts) if finite_ts else 0.0)
    if not math.isfinite(ref_now):
        raise CalibrationError("now_epoch_s must be finite")

    buffer: Deque[DeviceReading] = deque(maxlen=max_queue_size)
    dropped_oldest = 0
    accepted_count = 0
    late_count = 0
    garbage_count = 0
    drift_count = 0
    alerts: List[DeviceAlert] = []
    channel_values: Dict[str, List[float]] = {}
    latest_ts: Dict[str, Tuple[str, float]] = {}
    device_states: Dict[str, str] = {}

    for r in readings:
        baseline = baselines.get(r.channel)
        dev_label = r.device_id.strip() or "<unknown>"
        if math.isfinite(r.timestamp_epoch_s):
            prev = latest_ts.get(dev_label)
            if prev is None or r.timestamp_epoch_s >= prev[1]:
                latest_ts[dev_label] = (r.channel, r.timestamp_epoch_s)

        reason = _garbage_reason(r, baseline)
        if reason is not None:
            garbage_count += 1
            device_states[dev_label] = "garbage"
            alerts.append(DeviceAlert(dev_label, r.channel, "garbage", "critical", f"Rejected corrupt reading: {reason}.", f"Quarantine {dev_label} ({r.channel}) and inspect sensor/ADC saturation before next shot."))
            continue

        assert baseline is not None
        age_s = ref_now - r.timestamp_epoch_s
        if age_s > baseline.max_age_s or age_s < -baseline.max_age_s:
            late_count += 1
            device_states[dev_label] = "late"
            alerts.append(DeviceAlert(dev_label, r.channel, "late", "warning", f"Late/skewed frame age {age_s:.3f}s exceeds SLA {baseline.max_age_s:.3f}s.", f"Check clock sync and telemetry transport queue on {dev_label}; discard stale sample."))
            continue

        if len(buffer) == max_queue_size:
            dropped_oldest += 1
        buffer.append(r)
        accepted_count += 1
        channel_values.setdefault(r.channel, []).append(r.value)
        drift = abs(r.value - baseline.nominal_value)
        if drift > baseline.tolerance:
            drift_count += 1
            device_states[dev_label] = "drift"
            alerts.append(DeviceAlert(dev_label, r.channel, "drift", "warning", f"Drift {drift:.4f} {baseline.unit} exceeds tolerance {baseline.tolerance:.4f}.", f"Re-run zero/gain calibration on {dev_label} ({r.channel}) prior to armed operation."))
        else:
            device_states.setdefault(dev_label, "ok")

    silent_count = 0
    for dev_id, ch in (expected_devices or {}).items():
        baseline = baselines.get(ch)
        if baseline is None:
            raise CalibrationError(f"Expected device '{dev_id}' references unknown channel '{ch}'")
        seen = latest_ts.get(dev_id)
        silence_s = (ref_now - seen[1]) if seen is not None else float("inf")
        if seen is None or silence_s > baseline.max_silence_s:
            silent_count += 1
            device_states[dev_id] = "silent"
            msg = f"No reading received from '{dev_id}'." if seen is None else f"Device '{dev_id}' silent for {silence_s:.2f}s (SLA {baseline.max_silence_s:.2f}s)."
            alerts.append(DeviceAlert(dev_id, ch, "silent", "critical", msg, f"Inspect power, interlock, and telemetry link on {dev_id} ({ch}) and hold calibration run."))

    means = {ch: round(sum(vals) / len(vals), 6) for ch, vals in channel_values.items()}
    ok = (late_count == 0 and garbage_count == 0 and silent_count == 0 and drift_count == 0)
    return CalibrationReport(
        readings_in=len(readings),
        accepted_count=accepted_count,
        quarantined_count=late_count + garbage_count,
        silent_count=silent_count,
        late_count=late_count,
        garbage_count=garbage_count,
        drift_count=drift_count,
        buffered_count=len(buffer),
        dropped_oldest_count=dropped_oldest,
        buffer_limit=max_queue_size,
        device_states=device_states,
        channel_means=means,
        calibrated_ok=ok,
        alerts=tuple(alerts),
    )


def serialize_calibration_report(report: CalibrationReport) -> Dict[str, Any]:
    """Convert a CalibrationReport into a JSON-serializable dictionary."""
    return {
        "calibrated_ok": report.calibrated_ok,
        "readings_in": report.readings_in,
        "accepted_count": report.accepted_count,
        "quarantined_count": report.quarantined_count,
        "silent_count": report.silent_count,
        "late_count": report.late_count,
        "garbage_count": report.garbage_count,
        "drift_count": report.drift_count,
        "buffered_count": report.buffered_count,
        "dropped_oldest_count": report.dropped_oldest_count,
        "buffer_limit": report.buffer_limit,
        "device_states": report.device_states,
        "channel_means": report.channel_means,
        "alerts": [
            {"device_id": a.device_id, "channel": a.channel, "fault_kind": a.fault_kind, "severity": a.severity, "message": a.message, "recommended_action": a.recommended_action}
            for a in report.alerts
        ],
    }
