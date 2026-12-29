"""Runnable end-to-end example combining industrial-telemetry-sentinel CLI with entity-embed-eval."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import List

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adapter import load_telemetry_fixture, run_telemetry_embedding_pipeline  # noqa: E402


def _fixture_cli_runner(cmd: List[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    """Fallback rubric runner when industrial-telemetry-sentinel is not installed locally."""
    del timeout_s
    input_path = Path(cmd[cmd.index("--input") + 1])
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    score = float(payload.get("quality_score", 0.0))
    frozen = bool(payload.get("frozen", False))
    passed = score >= 80.0 and not frozen
    body = json.dumps({"score": score, "threshold": 80.0, "passed": passed, "checks": []})
    return subprocess.CompletedProcess(args=cmd, returncode=0 if passed else 2, stdout=body, stderr="")


def main() -> int:
    fixture = load_telemetry_fixture(_ROOT / "tests" / "fixtures" / "industrial_telemetry_sentinel_batch.json")
    report = run_telemetry_embedding_pipeline(fixture, runner=_fixture_cli_runner, k=1)
    assert report.rows_in == report.rows_indexed + report.rows_gated + report.rows_rejected
    print(
        json.dumps(
            {
                "rows_in": report.rows_in,
                "rows_indexed": report.rows_indexed,
                "rows_gated": report.rows_gated,
                "rows_rejected": report.rows_rejected,
                "k": report.k,
                "recall_baseline": report.recall_baseline,
                "recall_gated": report.recall_gated,
                "elapsed_ms": report.elapsed_ms,
                "gated_ids": report.gated_ids,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
