"""Unit tests for cross-source entity reconciliation & transform pipeline."""

import pytest

from entity_embed_eval import (
    ReconciliationError,
    SourceMappingRule,
    SourceRecord,
    TargetSinkError,
    reconcile_enterprise_sources,
)


def _mappings() -> list[SourceMappingRule]:
    return [
        SourceMappingRule(
            source_system="erp_billing",
            field_renames={"KUNNR": "account_code", "NAME1": "account_name"},
            required_fields=("account_code", "account_name"),
        ),
        SourceMappingRule(
            source_system="crm_accounts",
            field_renames={"AccountNumber": "account_code", "Name": "account_name"},
            required_fields=("account_code", "account_name"),
        ),
    ]


def test_normal_cross_source_links_and_conserves_rows() -> None:
    records = [
        SourceRecord(
            source_system="erp_billing",
            external_id="ERP-1001",
            text="South Island Dairy Equipment Supply Hamilton",
            attributes={"KUNNR": "ACC-901", "NAME1": "South Island Dairy"},
            tags=["agriculture", "hamilton"],
        ),
        SourceRecord(
            source_system="crm_accounts",
            external_id="CRM-8821",
            text="South Island Dairy Equipment Supply Hamilton NZ",
            attributes={"AccountNumber": "ACC-901", "Name": "South Island Dairy"},
            tags=["agriculture", "hamilton"],
        ),
    ]

    report = reconcile_enterprise_sources(records, mappings=_mappings(), similarity_threshold=0.55)

    assert report.rows_in == 2
    assert report.rows_out == 2
    assert report.rows_rejected == 0
    assert report.rows_in == report.rows_out + report.rows_rejected
    assert report.cluster_count == 1
    assert report.unified_records[0]["cluster_id"] == report.unified_records[1]["cluster_id"]
    assert report.unified_records[0]["attributes"]["account_code"] == "ACC-901"


def test_empty_records_rejected() -> None:
    with pytest.raises(ReconciliationError, match="at least one record"):
        reconcile_enterprise_sources([], mappings=_mappings())


def test_malformed_record_and_duplicate_source_key_quarantined() -> None:
    records = [
        SourceRecord(
            source_system="erp_billing",
            external_id="ERP-1",
            text="Waikato Agri Telemetry Unit",
            attributes={"KUNNR": "A1", "NAME1": "Waikato Agri"},
        ),
        SourceRecord(
            source_system="erp_billing",
            external_id="ERP-1",
            text="Duplicate export row",
            attributes={"KUNNR": "A1", "NAME1": "Waikato Agri"},
        ),
        SourceRecord(
            source_system="erp_billing",
            external_id="ERP-2",
            text="Missing required field row",
            attributes={"KUNNR": "A2"},
        ),
        SourceRecord(
            source_system="unknown_feed",
            external_id="X-1",
            text="Unmapped source feed",
            attributes={"foo": "bar"},
        ),
        SourceRecord(
            source_system="crm_accounts",
            external_id="",
            text="Blank external id",
            attributes={"AccountNumber": "A3", "Name": "Blank"},
        ),
    ]

    report = reconcile_enterprise_sources(records, mappings=_mappings())

    assert report.rows_in == 5
    assert report.rows_out == 1
    assert report.rows_rejected == 4
    assert report.rows_in == report.rows_out + report.rows_rejected
    reasons = [r["reason"] for r in report.rejected_records]
    assert any("duplicate source key" in msg for msg in reasons)
    assert any("missing required field" in msg for msg in reasons)
    assert any("unregistered source_system" in msg for msg in reasons)
    assert any("external_id" in msg for msg in reasons)


def test_boundary_similarity_threshold_and_weights() -> None:
    records = [
        SourceRecord(
            source_system="erp_billing",
            external_id="E-1",
            text="Auckland Marine Security Gateway",
            attributes={"KUNNR": "K1", "NAME1": "Auckland Marine"},
        ),
        SourceRecord(
            source_system="crm_accounts",
            external_id="C-1",
            text="Wellington Telemetry Gate Systems",
            attributes={"AccountNumber": "K2", "Name": "Wellington Telemetry"},
        ),
    ]

    with pytest.raises(ReconciliationError, match="similarity_threshold"):
        reconcile_enterprise_sources(records, mappings=_mappings(), similarity_threshold=0.0)
    with pytest.raises(ReconciliationError, match="similarity_threshold"):
        reconcile_enterprise_sources(records, mappings=_mappings(), similarity_threshold=1.2)

    strict_report = reconcile_enterprise_sources(records, mappings=_mappings(), similarity_threshold=1.0)
    assert strict_report.cluster_count == 2


def test_sink_failure_raises_target_sink_error() -> None:
    records = [
        SourceRecord(
            source_system="erp_billing",
            external_id="ERP-10",
            text="Cloud Metering Billing Node",
            attributes={"KUNNR": "C10", "NAME1": "Cloud Metering"},
        )
    ]

    class FailingTargetSink:
        def write_unified_records(self, rows: list[dict]) -> int:
            raise TimeoutError("destination API timeout after 10s")

    with pytest.raises(TargetSinkError, match="destination API timeout"):
        reconcile_enterprise_sources(records, mappings=_mappings(), sink=FailingTargetSink())


def test_property_row_conservation_and_idempotency() -> None:
    mixed: list[SourceRecord] = []
    for idx in range(150):
        if idx % 4 == 0:
            mixed.append(
                SourceRecord(
                    source_system="erp_billing",
                    external_id=f"E-{idx}",
                    text=f"Entity {idx} Broken",
                    attributes={"KUNNR": f"K-{idx}"},
                )
            )
        else:
            mixed.append(
                SourceRecord(
                    source_system="crm_accounts",
                    external_id=f"C-{idx}",
                    text=f"Enterprise Site Telemetry Node {idx % 12}",
                    attributes={"AccountNumber": f"K-{idx}", "Name": f"Site {idx % 12}"},
                )
            )

    r1 = reconcile_enterprise_sources(mixed, mappings=_mappings(), similarity_threshold=0.7)
    r2 = reconcile_enterprise_sources(mixed, mappings=_mappings(), similarity_threshold=0.7)

    assert r1.rows_in == 150
    assert r1.rows_in == r1.rows_out + r1.rows_rejected
    assert r1.rows_out > 0 and r1.rows_rejected > 0
    assert [row["cluster_id"] for row in r1.unified_records] == [
        row["cluster_id"] for row in r2.unified_records
    ]


def test_benchmark_500_rows_runtime() -> None:
    records = [
        SourceRecord(
            source_system="crm_accounts",
            external_id=f"C-{i}",
            text=f"Telemetry Site Pipeline Record {i % 25}",
            attributes={"AccountNumber": f"K-{i}", "Name": f"Site {i % 25}"},
        )
        for i in range(500)
    ]

    report = reconcile_enterprise_sources(records, mappings=_mappings(), similarity_threshold=0.8)

    assert report.rows_in == 500
    assert report.rows_out == 500
    assert report.rows_rejected == 0
    assert report.elapsed_ms < 2000.0
