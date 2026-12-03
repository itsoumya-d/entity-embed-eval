"""Runnable end-to-end example combining survey-analytics-privacy-runtime outputs with entity-embed-eval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adapter import load_fixture_cohorts, run_privacy_embedding_pipeline  # noqa: E402


def main() -> int:
    fixture = _HERE.parents[1] / "tests" / "fixtures" / "survey_cohorts.json"
    cohorts = load_fixture_cohorts(fixture)
    report = run_privacy_embedding_pipeline(cohorts)
    assert report.rows_in == report.rows_embedded + report.rows_redacted + report.rows_rejected
    print(
        f"rows_in={report.rows_in} rows_embedded={report.rows_embedded} "
        f"rows_redacted={report.rows_redacted} rows_rejected={report.rows_rejected} "
        f"elapsed_ms={report.elapsed_ms}"
    )
    print(json.dumps({"drift": report.drift, "rejected": report.rejected}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
