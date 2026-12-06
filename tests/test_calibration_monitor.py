"""Tests for diagnostic device calibration monitoring and fault quarantine."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from entity_embed_eval.calibration_monitor import (
    CalibrationBaseline,
    CalibrationError,
    DeviceReading,
    evaluate_device_calibration,
    load_calibration_baseline,
)
from entity_embed_eval.cli import main as cli_main


BASELINES = {
    "pulse_power_mj": CalibrationBaseline(
        channel="pulse_power_mj",
        nominal_value=120.0,
        tolerance=5.0,
        min_valid=10.0,
        max_valid=250.0,
        max_age_s=2.0,
        max_silence_s=5.0,
        unit="mJ",
    ),
    "beam_centroid_mm": CalibrationBaseline(
        channel="beam_centroid_mm",
        nominal_value=0.0,
        tolerance=0.25,
        min_valid=-2.0,
        max_valid=2.0,
        max_age_s=1.0,
        max_silence_s=3.0,
        unit="mm",
    ),
}


def test_calibration_normal_case() -> None:
    readings = [
        DeviceReading("laser-1", "pulse_power_mj", 1, 119.5, "mJ", 1000.0),
        DeviceReading("cam-1", "beam_centroid_mm", 1, 0.05, "mm", 1000.5),
        DeviceReading("laser-1", "pulse_power_mj", 2, 121.0, "mJ", 1001.0),
    ]
    report = evaluate_device_calibration(
        readings,
        BASELINES,
        expected_devices={"laser-1": "pulse_power_mj", "cam-1": "beam_centroid_mm"},
        now_epoch_s=1001.0,
        max_queue_size=16,
    )
    assert report.calibrated_ok is True
    assert report.readings_in == 3
    assert report.accepted_count == 3
    assert report.quarantined_count == 0
    assert report.silent_count == 0
    assert report.late_count == 0
    assert report.garbage_count == 0
    assert report.drift_count == 0
    assert report.alerts == ()
    assert math.isclose(report.channel_means["pulse_power_mj"], 120.25, rel_tol=1e-6)


def test_calibration_empty_input_raises() -> None:
    with pytest.raises(CalibrationError, match="readings"):
        evaluate_device_calibration([], BASELINES, now_epoch_s=1000.0)
    with pytest.raises(CalibrationError, match="baselines"):
        evaluate_device_calibration(
            [DeviceReading("laser-1", "pulse_power_mj", 1, 120.0, "mJ", 1000.0)],
            {},
            now_epoch_s=1000.0,
        )


def test_calibration_malformed_and_garbage_inputs() -> None:
    readings = [
        DeviceReading("laser-1", "pulse_power_mj", 1, 120.0, "mJ", 1000.0),
        DeviceReading("laser-1", "pulse_power_mj", -1, 120.0, "mJ", 1000.1),  # negative seq
        DeviceReading("laser-1", "pulse_power_mj", 2, float("nan"), "mJ", 1000.2),  # NaN
        DeviceReading("cam-1", "beam_centroid_mm", 3, float("inf"), "mm", 1000.3),  # Inf
        DeviceReading("laser-1", "pulse_power_mj", 4, 999.0, "mJ", 1000.4),  # out of range
        DeviceReading("laser-1", "pulse_power_mj", 5, 120.0, "kJ", 1000.5),  # wrong unit
        DeviceReading("cam-1", "beam_centroid_mm", 6, 0.1, "mm", 1000.6, status="fault"),  # fault status
    ]
    report = evaluate_device_calibration(readings, BASELINES, now_epoch_s=1001.0)
    assert report.calibrated_ok is False
    assert report.accepted_count == 1
    assert report.garbage_count == 6
    assert report.quarantined_count == 6
    assert all(a.recommended_action for a in report.alerts)


def test_calibration_boundary_values_and_bounded_queue() -> None:
    # age == max_age_s (2.0s) is accepted; 2.001s is late; drift == tolerance (5.0) accepted
    readings = [
        DeviceReading("laser-1", "pulse_power_mj", 1, 125.0, "mJ", 998.0),  # age=2.0s, drift=5.0 -> ok
        DeviceReading("laser-1", "pulse_power_mj", 2, 120.0, "mJ", 997.999),  # age=2.001s -> late
        DeviceReading("laser-1", "pulse_power_mj", 3, 120.1, "mJ", 999.0),
        DeviceReading("laser-1", "pulse_power_mj", 4, 120.2, "mJ", 999.5),
        DeviceReading("laser-1", "pulse_power_mj", 5, 120.3, "mJ", 1000.0),
    ]
    report = evaluate_device_calibration(readings, BASELINES, now_epoch_s=1000.0, max_queue_size=3)
    assert report.accepted_count == 4
    assert report.late_count == 1
    assert report.buffered_count == 3
    assert report.buffer_limit == 3
    assert report.dropped_oldest_count == 1
    with pytest.raises(CalibrationError, match="max_queue_size"):
        evaluate_device_calibration(readings[:1], BASELINES, now_epoch_s=1000.0, max_queue_size=0)


def test_calibration_silent_late_drift_and_missing_baseline(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(CalibrationError, match="not found"):
        load_calibration_baseline(missing)

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not-json", encoding="utf-8")
    with pytest.raises(CalibrationError, match="Invalid calibration baseline"):
        load_calibration_baseline(bad_file)

    readings = [
        DeviceReading("laser-1", "pulse_power_mj", 1, 132.0, "mJ", 1000.0),  # drift > 5.0
        DeviceReading("cam-1", "beam_centroid_mm", 1, 0.02, "mm", 995.0),  # late (> 1s) & exceeds max_silence_s (3s)
    ]
    report = evaluate_device_calibration(
        readings,
        BASELINES,
        expected_devices={"laser-1": "pulse_power_mj", "cam-1": "beam_centroid_mm", "spectrometer-2": "pulse_power_mj"},
        now_epoch_s=1001.0,
    )
    assert report.calibrated_ok is False
    kinds = {a.fault_kind for a in report.alerts}
    assert {"drift", "late", "silent"}.issubset(kinds)
    assert report.silent_count == 2  # spectrometer-2 never seen + cam-1 silent > 3s
    silent_msgs = [a for a in report.alerts if a.fault_kind == "silent"]
    assert all("Inspect" in a.recommended_action or "Check" in a.recommended_action for a in silent_msgs)


def test_calibration_conservation_and_bounded_queue_property() -> None:
    readings = [
        DeviceReading("laser-1", "pulse_power_mj", i, 120.0 + (0.2 if i % 2 == 0 else 250.0), "mJ", 1000.0 - (5.0 if i % 5 == 0 else 0.1))
        for i in range(1, 21)
    ]
    report = evaluate_device_calibration(readings, BASELINES, now_epoch_s=1000.0, max_queue_size=6)
    assert report.readings_in == len(readings)
    assert report.readings_in == report.accepted_count + report.quarantined_count
    assert report.quarantined_count == report.late_count + report.garbage_count
    assert report.buffered_count <= report.buffer_limit == 6


def test_calibration_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bpath = tmp_path / "baselines.json"
    bpath.write_text(
        json.dumps(
            {
                "pulse_power_mj": {
                    "nominal_value": 120.0,
                    "tolerance": 5.0,
                    "min_valid": 10.0,
                    "max_valid": 250.0,
                    "max_age_s": 2.0,
                    "max_silence_s": 5.0,
                    "unit": "mJ",
                }
            }
        ),
        encoding="utf-8",
    )
    rpath = tmp_path / "readings.json"
    rpath.write_text(
        json.dumps(
            [
                {"device_id": "laser-1", "channel": "pulse_power_mj", "sequence": 1, "value": 120.5, "unit": "mJ", "timestamp_epoch_s": 1000.0}
            ]
        ),
        encoding="utf-8",
    )
    rc = cli_main(["calibration-check", "--input", str(rpath), "--baseline", str(bpath), "--now", "1001.0"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["calibrated_ok"] is True
    assert payload["accepted_count"] == 1
