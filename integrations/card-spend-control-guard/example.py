"""End-to-end runner combining entity-embed-eval fixtures with card-spend-control-guard Java CLI."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_SPEC = importlib.util.spec_from_file_location("spend_guard_adapter", Path(__file__).with_name("adapter.py"))
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["spend_guard_adapter"] = _MOD
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(_MOD)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard-dir", default=str(ROOT.parent / "card-spend-control-guard"))
    args = ap.parse_args()
    rows = json.loads((ROOT / "tests" / "fixtures" / "spend_guard_cases.json").read_text(encoding="utf-8"))
    base = _MOD.score_and_guard_batch(rows, guard_runner=None, calibrated=False)
    gated = _MOD.score_and_guard_batch(rows, guard_runner=lambda: _MOD.run_spend_guard_cli(Path(args.guard_dir)))
    print(f"baseline={base.matched_expected}/{base.rows_in} -> gated={gated.matched_expected}/{gated.rows_in} rows_in={gated.rows_in} rows_out={gated.rows_out} rows_rejected={gated.rows_rejected} guard_passed={gated.guard_passed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
