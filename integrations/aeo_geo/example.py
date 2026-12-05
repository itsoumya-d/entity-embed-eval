"""Runnable end-to-end example combining aeo_geo crawl/rewrite fixtures with entity-embed-eval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adapter import load_fixture_batch, run_aeo_geo_embedding_pipeline  # noqa: E402


def main() -> int:
    fixture = _ROOT / "tests" / "fixtures" / "aeo_geo_audit_batch.json"
    batch = load_fixture_batch(fixture)
    report = run_aeo_geo_embedding_pipeline(batch)
    assert report.rows_in == report.rows_indexed + report.duplicates_skipped + report.rows_rejected
    print(
        f"rows_in={report.rows_in} rows_indexed={report.rows_indexed} "
        f"duplicates_skipped={report.duplicates_skipped} rows_rejected={report.rows_rejected} "
        f"rewrite_cosine_lift={report.rewrite_cosine_lift} elapsed_ms={report.elapsed_ms}"
    )
    print(json.dumps({"ranked_pages": report.ranked_pages}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
