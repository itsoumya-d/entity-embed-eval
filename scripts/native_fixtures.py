"""Runs the original `evaluate_canary_slo` of this repo and writes fixtures/evaluate_canary_slo.json.

The Rust core in rust/evaluate_canary_slo must give the same answer for every case.
"""

import dataclasses
import enum
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from entity_embed_eval.queue_worker import evaluate_canary_slo  # noqa: E402

# Each case: ("short_name", [first argument, second argument, ...]).
CASES = [
    ("promote_healthy_service", [[40, 55, 62, 71, 80, 95, 110, 120, 140, 180], 1, 10000, 99.9, 200.0]),
    ("rollback_p95_only", [[50, 60, 70, 80, 90, 100, 110, 120, 130, 250], 0, 5000, 99.9, 200.0]),
    ("rollback_uptime_only", [[20, 30, 40, 50, 60], 2, 1000, 99.9, 200.0]),
    ("rollback_both_slos", [[100, 150, 210, 300, 450], 5, 1000, 99.9, 200.0]),
    ("promote_custom_relaxed_slo", [[180.5, 220.25, 240.125, 290.75], 10, 1000, 98.5, 300.0]),
    ("promote_single_sample", [[12.345], 0, 100, 99.0, 50.0]),
    ("empty_latencies_rejected", [[], 0, 100, 99.9, 200.0]),
    ("zero_total_requests_rejected", [[10, 20], 0, 0, 99.9, 200.0]),
    ("limit_exact_slo_boundaries", [[200.0, 199.99, 100.0, 50.0], 1, 1000, 99.9, 200.0]),
    ("negative_latency_rejected", [[10.0, -0.1, 30.0], 0, 100, 99.9, 200.0]),
    ("duplicate_latencies_unsorted", [[150.0, 150.0, 10.0, 10.0, 150.0, 10.0], 0, 400, 99.9, 150.0]),
    ("invalid_errors_exceed_requests", [[50.0, 60.0], 101, 100, 99.9, 200.0]),
]


def call(args):
    """Calls the original function with the arguments of one case."""
    return evaluate_canary_slo(*args)


def plain(value):
    """Turns a result into plain JSON data."""
    if dataclasses.is_dataclass(value):
        return plain(dataclasses.asdict(value))
    if isinstance(value, enum.Enum):
        return plain(value.value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(plain(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def main():
    cases = []
    for name, args in CASES:
        case = {"name": name, "args": plain(args)}
        try:
            case["expected"] = plain(call(args))
        except Exception as error:
            case["error"] = type(error).__name__
        cases.append(case)
    data = {"unit": "evaluate_canary_slo", "source": "entity_embed_eval/queue_worker.py:evaluate_canary_slo", "cases": cases}
    out = ROOT / "fixtures" / "evaluate_canary_slo.json"
    out.parent.mkdir(exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"{len(cases)} cases written to fixtures/evaluate_canary_slo.json")


if __name__ == "__main__":
    main()
