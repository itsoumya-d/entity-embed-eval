"""Runnable end-to-end example combining pulsenet telemetry fixtures with entity-embed-eval."""

from __future__ import annotations

import json
from pathlib import Path

from .adapter import load_fixture_payloads, run_pulsenet_pipeline


def main() -> int:
    fixture = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "pulsenet_payloads.json"
    payloads = load_fixture_payloads(fixture)
    report = run_pulsenet_pipeline(payloads)
    assert report.rows_in == report.rows_out + report.rows_rejected
    print(
        f"rows_in={report.rows_in} rows_out={report.rows_out} "
        f"rows_rejected={report.rows_rejected} duplicate_skipped={report.duplicate_skipped} "
        f"elapsed_ms={report.elapsed_ms}"
    )
    print(json.dumps({"drift": report.drift, "rejected": report.rejected}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
