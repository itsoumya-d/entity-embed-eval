"""GA4/GTM ecommerce dataLayer event validator, deduplicator, and eval suite."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import re
from typing import Any, Callable, Mapping, Sequence

MAX_ITEMS_PER_EVENT = 100
_SUPPORTED_EVENTS = frozenset({"view_item", "add_to_cart", "begin_checkout", "purchase"})
_PII_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\+?\d[\d\s\-()]{8,}\d")
_UNSAFE_URL_PATTERN = re.compile(r"^\s*(?:javascript|data|vbscript)\s*:|<script\b", re.IGNORECASE)


class AnalyticsGateError(ValueError):
    """Coded validation or schema-loader error for ecommerce dataLayer events."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class DataLayerPolicy:
    """Validation rules enforced across ecommerce dataLayer events."""

    allowed_currencies: tuple[str, ...] = ("NZD", "AUD", "USD", "GBP", "EUR")
    max_items: int = MAX_ITEMS_PER_EVENT
    require_consent: bool = True


@dataclass(frozen=True)
class AnalyticsValidationReport:
    """Validation result for a single ecommerce dataLayer event."""

    event: str
    transaction_id: str | None
    approved: bool
    item_count: int
    computed_total_cents: int
    blockers: tuple[str, ...]


@dataclass(frozen=True)
class BatchValidationSummary:
    """Aggregated outcome for a batch of events with transaction deduplication."""

    accepted_count: int
    duplicate_count: int
    rejected_count: int
    total_revenue_cents: int
    reports: tuple[AnalyticsValidationReport, ...]


def _require_non_neg_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise AnalyticsGateError("MALFORMED_SPEC", f"{label} must be a non-negative integer")
    return val


def _load_required_keys(event_name: str, schema_loader: Callable[[str], Sequence[str]] | None) -> tuple[str, ...]:
    if schema_loader is None:
        return ("currency", "value_cents", "items")
    try:
        loaded = schema_loader(event_name)
    except Exception as exc:
        raise AnalyticsGateError("SCHEMA_LOADER_FAILED", f"schema loader failed for '{event_name}': {exc}") from exc
    if not isinstance(loaded, (list, tuple)) or not all(isinstance(k, str) and k.strip() for k in loaded):
        raise AnalyticsGateError("SCHEMA_LOADER_FAILED", "schema loader must return a list or tuple of field names")
    return tuple(k.strip() for k in loaded)


def validate_datalayer_event(
    event: Mapping[str, Any],
    *,
    policy: DataLayerPolicy | None = None,
    schema_loader: Callable[[str], Sequence[str]] | None = None,
) -> AnalyticsValidationReport:
    """Validate one GA4/GTM ecommerce dataLayer payload with integer minor-unit totals."""
    if not isinstance(event, Mapping) or not event:
        raise AnalyticsGateError("EMPTY_INPUT", "dataLayer event must be a non-empty mapping")
    active_policy = policy or DataLayerPolicy()
    event_name = event.get("event")
    if not isinstance(event_name, str) or not event_name.strip():
        raise AnalyticsGateError("MALFORMED_SPEC", "event must be a non-empty string")
    event_name = event_name.strip()
    consent = event.get("consent_granted")
    if not isinstance(consent, bool):
        raise AnalyticsGateError("MALFORMED_SPEC", "consent_granted must be a boolean")
    ecom = event.get("ecommerce")
    if not isinstance(ecom, Mapping):
        raise AnalyticsGateError("MALFORMED_SPEC", "ecommerce must be a mapping")
    value_cents = _require_non_neg_int(ecom.get("value_cents"), "ecommerce.value_cents")
    items = ecom.get("items")
    if not isinstance(items, list):
        raise AnalyticsGateError("MALFORMED_SPEC", "ecommerce.items must be a list")

    blockers: list[str] = []
    if event_name not in _SUPPORTED_EVENTS:
        blockers.append(f"UNSUPPORTED_EVENT: '{event_name}'")
    if active_policy.require_consent and not consent:
        blockers.append("CONSENT_MISSING: consent_granted must be true")
    for req_key in _load_required_keys(event_name, schema_loader):
        if req_key not in ecom or ecom[req_key] is None:
            blockers.append(f"MISSING_FIELD: ecommerce.{req_key}")

    currency = ecom.get("currency")
    if not isinstance(currency, str) or currency not in active_policy.allowed_currencies:
        blockers.append(f"INVALID_CURRENCY: '{currency}'")
    tx_raw = ecom.get("transaction_id")
    tx_id = tx_raw.strip() if isinstance(tx_raw, str) and tx_raw.strip() else None
    if event_name == "purchase" and not tx_id:
        blockers.append("MISSING_TRANSACTION_ID: purchase requires transaction_id")

    if len(items) == 0:
        blockers.append("EMPTY_ITEMS: ecommerce.items cannot be empty")
    if len(items) > active_policy.max_items:
        blockers.append(f"MAX_ITEMS_EXCEEDED: {len(items)} > {active_policy.max_items}")

    computed_total = 0
    item_count = 0
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise AnalyticsGateError("MALFORMED_SPEC", f"ecommerce.items[{idx}] must be a mapping")
        if not isinstance(item.get("item_id"), str) or not item["item_id"].strip():
            blockers.append(f"MISSING_ITEM_ID: items[{idx}]")
        price_cents = _require_non_neg_int(item.get("price_cents"), f"items[{idx}].price_cents")
        qty = _require_non_neg_int(item.get("quantity"), f"items[{idx}].quantity")
        if qty < 1:
            blockers.append(f"INVALID_QUANTITY: items[{idx}].quantity must be >= 1")
        computed_total += price_cents * qty
        item_count += qty

    if computed_total != value_cents:
        blockers.append(f"TOTAL_MISMATCH: value_cents={value_cents} != computed={computed_total}")
    page_loc = event.get("page_location")
    if page_loc is not None:
        if not isinstance(page_loc, str):
            raise AnalyticsGateError("MALFORMED_SPEC", "page_location must be a string")
        if _UNSAFE_URL_PATTERN.search(page_loc):
            blockers.append("UNSAFE_URL: page_location contains disallowed scheme or script")
    if _PII_PATTERN.search(json.dumps(dict(event), ensure_ascii=False)):
        blockers.append("PII_LEAK: payload contains email or phone pattern")

    return AnalyticsValidationReport(
        event=event_name,
        transaction_id=tx_id,
        approved=len(blockers) == 0,
        item_count=item_count,
        computed_total_cents=computed_total,
        blockers=tuple(blockers),
    )


def validate_datalayer_batch(
    events: Sequence[Mapping[str, Any]],
    *,
    policy: DataLayerPolicy | None = None,
) -> BatchValidationSummary:
    """Validate a sequence of events and deduplicate repeated purchase transaction IDs."""
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)) or len(events) == 0:
        raise AnalyticsGateError("EMPTY_INPUT", "events must be a non-empty sequence")
    seen_tx: set[str] = set()
    accepted = duplicate = rejected = revenue = 0
    reports: list[AnalyticsValidationReport] = []
    for event in events:
        report = validate_datalayer_event(event, policy=policy)
        reports.append(report)
        if not report.approved:
            rejected += 1
        elif report.event == "purchase" and report.transaction_id in seen_tx:
            duplicate += 1
        else:
            accepted += 1
            if report.event == "purchase" and report.transaction_id:
                seen_tx.add(report.transaction_id)
                revenue += report.computed_total_cents
    return BatchValidationSummary(accepted, duplicate, rejected, revenue, tuple(reports))


def run_analytics_datalayer_eval() -> dict[str, Any]:
    """Compare event-name-only baseline against full validate_datalayer_event on 12 cases."""
    ok_item = {"item_id": "sku-1", "item_name": "Jacket", "price_cents": 5000, "quantity": 1}
    base = lambda **kw: {
        "event": kw.get("event", "purchase"),
        "consent_granted": kw.get("consent_granted", True),
        "page_location": kw.get("page_location", "https://shop.example/checkout"),
        "ecommerce": kw.get("ecommerce", {"transaction_id": "tx-1", "currency": "NZD", "value_cents": 5000, "items": [ok_item]}),
    }
    cases = [
        (base(), True),
        (base(event="add_to_cart", ecommerce={"currency": "NZD", "value_cents": 5000, "items": [ok_item]}), True),
        (base(event="view_item", ecommerce={"currency": "AUD", "value_cents": 5000, "items": [ok_item]}), True),
        (base(event="begin_checkout", ecommerce={"currency": "NZD", "value_cents": 0, "items": [{**ok_item, "price_cents": 0}]}), True),
        (base(event="legacy_click"), False),
        (base(consent_granted=False), False),
        (base(ecommerce={"currency": "NZD", "value_cents": 5000, "items": [ok_item]}), False),
        (base(ecommerce={"transaction_id": "tx-2", "currency": "JPY", "value_cents": 5000, "items": [ok_item]}), False),
        (base(ecommerce={"transaction_id": "tx-3", "currency": "NZD", "value_cents": 4900, "items": [ok_item]}), False),
        (base(ecommerce={"transaction_id": "tx-4", "currency": "NZD", "value_cents": 0, "items": []}), False),
        (base(page_location="https://shop.example/?email=a@b.co"), False),
        (base(page_location="javascript:alert(1)"), False),
    ]
    baseline_passed = sum(1 for ev, want in cases if (ev["event"] in _SUPPORTED_EVENTS) == want)
    gated_passed = sum(1 for ev, want in cases if validate_datalayer_event(ev).approved == want)
    return {
        "total_cases": len(cases),
        "baseline_passed": baseline_passed,
        "gated_passed": gated_passed,
        "gated_accuracy": round(gated_passed / len(cases), 4),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate GA4/GTM ecommerce dataLayer events")
    parser.add_argument("--eval", action="store_true", help="Run the 12-case evaluation suite")
    args = parser.parse_args(argv)
    if args.eval:
        print(json.dumps(run_analytics_datalayer_eval(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
