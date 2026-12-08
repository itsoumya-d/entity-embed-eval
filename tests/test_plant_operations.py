import math
import pytest

from entity_embed_eval import (
    PlantDeploymentConfig,
    PlantEventRecord,
    PlantPipelineError,
    build_plant_operations_snapshot,
    run_plant_ops_eval,
)


def _cfg(**overrides) -> PlantDeploymentConfig:
    base = dict(
        site_id="plant-uk-01",
        required_systems=("erp", "mes", "historian", "control_system"),
        skew_tolerance_s=5.0,
        stale_after_s=30.0,
        min_coverage_ratio=0.75,
    )
    base.update(overrides)
    return PlantDeploymentConfig(**base)


def _sample_events(now_s: float = 1000.0) -> list[PlantEventRecord]:
    return [
        PlantEventRecord("erp", "WO-401", "line-A mixer batch 401 target pressure", now_s - 2.0, {"order_qty": 500}, "nominal"),
        PlantEventRecord("mes", "BATCH-401", "line-A mixer step mixing active", now_s - 1.0, {"yield_pct": 98.4}, "nominal"),
        PlantEventRecord("historian", "TAG-401", "line-A mixer pressure sensor telemetry", now_s - 0.5, {"bar": 4.2}, "nominal"),
        PlantEventRecord("control_system", "PLC-401", "line-A mixer interlock loop telemetry", now_s - 0.2, {"rpm": 140}, "nominal"),
    ]


def test_plant_ops_normal_multi_system_unification() -> None:
    emitted = []
    report = build_plant_operations_snapshot(
        _sample_events(1000.0),
        _cfg(),
        now_epoch_s=1000.0,
        workflow_sink=emitted.append,
    )
    assert report.decision == "PROCEED"
    assert report.events_in == 4
    assert report.integrated_count == 4
    assert report.quarantined_count == 0
    assert report.systems_covered == ("control_system", "erp", "historian", "mes")
    assert report.cross_system_coherence > 0.0
    assert len(emitted) == 1


def test_plant_ops_empty_input_rejected() -> None:
    with pytest.raises(PlantPipelineError, match="site_id"):
        build_plant_operations_snapshot(_sample_events(), _cfg(site_id=" "), now_epoch_s=1000.0)
    with pytest.raises(PlantPipelineError, match="at least one event"):
        build_plant_operations_snapshot([], _cfg(), now_epoch_s=1000.0)


def test_plant_ops_malformed_and_stale_quarantined() -> None:
    events = [
        PlantEventRecord("unknown_plc", "U-1", "rogue feed", 999.0, {}, "nominal"),
        PlantEventRecord("historian", "H-NAN", "nan metric", 999.0, {"bar": math.nan}, "nominal"),
        PlantEventRecord("mes", "M-OLD", "stale batch", 900.0, {"yield_pct": 95.0}, "nominal"),
        PlantEventRecord("erp", "E-OK", "valid order", 998.0, {"qty": 10}, "nominal"),
    ]
    report = build_plant_operations_snapshot(events, _cfg(), now_epoch_s=1000.0)
    assert report.events_in == 4
    assert report.integrated_count == 1
    assert report.quarantined_count == 3
    assert report.decision == "HOLD_MISSING_FEED"


def test_plant_ops_boundary_staleness_and_coverage() -> None:
    # Exactly at stale_after_s (30.0s old -> accepted) and exact 3/4 = 0.75 coverage -> PROCEED
    events_eq = [
        PlantEventRecord("erp", "1", "line-A", 970.0, {"q": 1}, "nominal"),
        PlantEventRecord("mes", "2", "line-A", 999.0, {"q": 1}, "nominal"),
        PlantEventRecord("historian", "3", "line-A", 999.0, {"q": 1}, "nominal"),
    ]
    ok_rep = build_plant_operations_snapshot(events_eq, _cfg(min_coverage_ratio=0.75), now_epoch_s=1000.0)
    assert ok_rep.integrated_count == 3
    assert ok_rep.decision == "PROCEED"

    # Slightly stale (30.001s old -> quarantined) -> drops to 2/4 = 0.50 < 0.75 -> HOLD_MISSING_FEED
    events_over = [PlantEventRecord("erp", "1", "line-A", 969.999, {"q": 1}, "nominal")] + events_eq[1:]
    hold_rep = build_plant_operations_snapshot(events_over, _cfg(min_coverage_ratio=0.75), now_epoch_s=1000.0)
    assert hold_rep.quarantined_count == 1
    assert hold_rep.decision == "HOLD_MISSING_FEED"


def test_plant_ops_dependency_failure_raises_clear_error() -> None:
    def failing_sink(_rep):
        raise TimeoutError("dispatch webhook timed out")

    with pytest.raises(PlantPipelineError, match="workflow_sink failed: dispatch webhook timed out"):
        build_plant_operations_snapshot(_sample_events(1000.0), _cfg(), now_epoch_s=1000.0, workflow_sink=failing_sink)


def test_plant_ops_property_conservation_and_eval_lift() -> None:
    events = _sample_events(1000.0) + [
        PlantEventRecord("control_system", "PLC-ALARM", "line-A mixer interlock tripped", 999.9, {"trip": 1}, "interlock_trip")
    ]
    rep = build_plant_operations_snapshot(events, _cfg(), now_epoch_s=1000.0)
    assert rep.events_in == rep.integrated_count + rep.quarantined_count
    assert rep.decision == "ESCALATE_OPERATOR"

    bench = run_plant_ops_eval()
    assert bench.total_cases == 12
    assert bench.pipeline_passed > bench.baseline_passed
