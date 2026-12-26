"""Tests for GA4/GTM ecommerce dataLayer validation and evaluation gate."""
from __future__ import annotations

import pytest

from entity_embed_eval import (
    AnalyticsGateError,
    AnalyticsValidationReport,
    DataLayerPolicy,
    MAX_ITEMS_PER_EVENT,
    run_analytics_datalayer_eval,
    validate_datalayer_batch,
    validate_datalayer_event,
)


def _valid_purchase(**overrides):
    event = {
        "event": "purchase",
        "event_id": "evt-1001",
        "consent_granted": True,
        "ecommerce": {
            "transaction_id": "txn-9001",
            "currency": "NZD",
            "value_cents": 12990,
            "items": [
                {"item_id": "sku-01", "item_name": "Merino Jumper", "price_cents": 6495, "quantity": 2},
            ],
        },
    }
    event.update(overrides)
    return event


def test_normal_purchase_event_passes():
    report = validate_datalayer_event(_valid_purchase())
    assert isinstance(report, AnalyticsValidationReport)
    assert report.approved is True
    assert report.blockers == ()
    assert report.computed_total_cents == 12990
    assert report.item_count == 2


def test_empty_input_raises_coded_error():
    with pytest.raises(AnalyticsGateError) as exc1:
        validate_datalayer_event({})
    assert exc1.value.code == "EMPTY_INPUT"

    with pytest.raises(AnalyticsGateError) as exc2:
        validate_datalayer_event(None)  # type: ignore[arg-type]
    assert exc2.value.code == "EMPTY_INPUT"

    with pytest.raises(AnalyticsGateError) as exc3:
        validate_datalayer_batch([])
    assert exc3.value.code == "EMPTY_INPUT"


def test_malformed_input_raises_coded_error():
    bad_cases = [
        _valid_purchase(event="   "),
        _valid_purchase(consent_granted="yes"),
        {**_valid_purchase(), "ecommerce": "not-a-dict"},
        {**_valid_purchase(), "ecommerce": {"transaction_id": "t1", "currency": "NZD", "value_cents": 10.5, "items": [{"item_id": "s", "item_name": "n", "price_cents": 10, "quantity": 1}]}},
        {**_valid_purchase(), "ecommerce": {"transaction_id": "t1", "currency": "NZD", "value_cents": 100, "items": [{"item_id": "s", "item_name": "n", "price_cents": True, "quantity": 1}]}},
    ]
    for sample in bad_cases:
        with pytest.raises(AnalyticsGateError) as exc:
            validate_datalayer_event(sample)
        assert exc.value.code == "MALFORMED_SPEC"


def test_boundary_item_count_and_zero_discount():
    items_at_limit = [
        {"item_id": f"sku-{i}", "item_name": f"Item {i}", "price_cents": 100, "quantity": 1}
        for i in range(MAX_ITEMS_PER_EVENT)
    ]
    ok_event = _valid_purchase(
        ecommerce={"transaction_id": "txn-lim", "currency": "NZD", "value_cents": MAX_ITEMS_PER_EVENT * 100, "items": items_at_limit}
    )
    assert validate_datalayer_event(ok_event).approved is True

    over_event = _valid_purchase(
        ecommerce={"transaction_id": "txn-over", "currency": "NZD", "value_cents": (MAX_ITEMS_PER_EVENT + 1) * 100, "items": items_at_limit + [{"item_id": "extra", "item_name": "Extra", "price_cents": 100, "quantity": 1}]}
    )
    res_over = validate_datalayer_event(over_event)
    assert res_over.approved is False
    assert any("MAX_ITEMS_EXCEEDED" in b for b in res_over.blockers)

    zero_price = _valid_purchase(
        ecommerce={"transaction_id": "txn-zero", "currency": "NZD", "value_cents": 0, "items": [{"item_id": "gift", "item_name": "Gift", "price_cents": 0, "quantity": 1}]}
    )
    assert validate_datalayer_event(zero_price).approved is True


def test_dependency_failure_wraps_schema_loader_error():
    def broken_loader(event_name: str):
        raise TimeoutError(f"timed out loading schema for {event_name}")

    with pytest.raises(AnalyticsGateError) as exc:
        validate_datalayer_event(_valid_purchase(), schema_loader=broken_loader)
    assert exc.value.code == "SCHEMA_LOADER_FAILED"
    assert "timed out" in str(exc.value)

    with pytest.raises(AnalyticsGateError) as exc_bad:
        validate_datalayer_event(_valid_purchase(), schema_loader=lambda _: "bad-schema")  # type: ignore[arg-type,return-value]
    assert exc_bad.value.code == "SCHEMA_LOADER_FAILED"


def test_property_idempotency_pii_consent_and_csp_hygiene():
    # Duplicate transaction_id is deduplicated deterministically
    batch = validate_datalayer_batch([_valid_purchase(), _valid_purchase(event_id="evt-1002")])
    assert batch.accepted_count == 1
    assert batch.duplicate_count == 1
    assert batch.rejected_count == 0
    assert batch.total_revenue_cents == 12990

    # PII email/phone, missing consent, total mismatch, and javascript: URLs always block
    pii = _valid_purchase(page_location="https://shop.example/checkout?email=user@example.com")
    assert any("PII_LEAK" in b for b in validate_datalayer_event(pii).blockers)

    no_consent = _valid_purchase(consent_granted=False)
    assert any("CONSENT_MISSING" in b for b in validate_datalayer_event(no_consent).blockers)

    mismatch = _valid_purchase(
        ecommerce={"transaction_id": "txn-bad", "currency": "NZD", "value_cents": 9999, "items": [{"item_id": "a", "item_name": "A", "price_cents": 5000, "quantity": 1}]}
    )
    assert any("TOTAL_MISMATCH" in b for b in validate_datalayer_event(mismatch).blockers)

    unsafe_url = _valid_purchase(page_location="javascript:alert(1)")
    assert any("UNSAFE_URL" in b for b in validate_datalayer_event(unsafe_url).blockers)

    # Custom policy allows checking currency allowlist
    res_cur = validate_datalayer_event(_valid_purchase(), policy=DataLayerPolicy(allowed_currencies=("AUD",)))
    assert any("INVALID_CURRENCY" in b for b in res_cur.blockers)


def test_eval_suite_lifts_accuracy_over_event_name_baseline():
    summary = run_analytics_datalayer_eval()
    assert summary["total_cases"] == 12
    assert summary["baseline_passed"] == 5
    assert summary["gated_passed"] == 12
    assert summary["gated_accuracy"] == 1.0
