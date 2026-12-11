"""End-to-end runner combining entity-embed-eval retrieval scoring with endpoint-failover-guard Go CLI."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_SPEC = importlib.util.spec_from_file_location("efg_adapter", Path(__file__).with_name("adapter.py"))
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["efg_adapter"] = _MOD
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(_MOD)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard-dir", default=str(ROOT.parent / "endpoint-failover-guard"))
    args = ap.parse_args()
    data = json.loads((ROOT / "tests" / "fixtures" / "failover_guard_cases.json").read_text(encoding="utf-8"))
    pairs = data["pairs"]
    base = _MOD.evaluate_and_route_rag_queries(pairs, guard_runner=None, calibrated=False)
    gated = _MOD.evaluate_and_route_rag_queries(
        pairs,
        guard_runner=lambda: _MOD.run_failover_guard_cli(Path(args.guard_dir)),
    )
    print(
        f"baseline={base.baseline_matched}/{base.rows_in} -> gated={gated.matched_expected}/{gated.rows_in} "
        f"rows_in={gated.rows_in} rows_out={gated.rows_out} rows_rejected={gated.rows_rejected} "
        f"elapsed_ms={gated.elapsed_ms}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
