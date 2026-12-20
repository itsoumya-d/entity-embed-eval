"""End-to-end example combining entity-embed-eval with hiring-ops-sentinel CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from importlib import import_module

adapter = import_module("integrations.hiring-ops-sentinel.adapter")
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cases.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Score entity pairs and gate via hiring-ops-sentinel.")
    parser.add_argument("--country", default="sg", help="Sentinel country pack code (default: sg).")
    parser.add_argument("--sentinel-dir", default=None, help="Path to hiring-ops-sentinel checkout.")
    parser.add_argument("--threshold", type=float, default=0.40, help="Minimum calibrated similarity.")
    args = parser.parse_args()

    cases = json.loads(FIXTURES.read_text(encoding="utf-8"))
    summary = adapter.evaluate_pipeline_batch(
        cases,
        country=args.country,
        similarity_threshold=args.threshold,
        sentinel_dir=args.sentinel_dir,
    )
    print(
        f"pipeline_eval country={summary['country']} "
        f"before={summary['naive_matched']}/{summary['total']} "
        f"after={summary['matched_expected']}/{summary['total']} "
        f"accepted={summary['accepted']} quarantined={summary['quarantined']} "
        f"alerts={len(summary['alerts'])}"
    )
    for item in summary["results"]:
        reason_text = ",".join(item["reasons"]) if item["reasons"] else "ok"
        print(
            f"  {item['id']}: sim={item['similarity']:.3f} kind={item['sentinel_kind']:7s} "
            f"decision={item['decision']:11s} reasons={reason_text}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
