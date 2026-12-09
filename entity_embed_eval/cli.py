"""Command-line interface for entity-embed-eval workflows and agent automation."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, List, Optional

from .core import Entity, RepresentationEngine, cosine_similarity
from .evaluation import RelevancePair, evaluate_embeddings
from .calibration_monitor import (
    DeviceReading,
    evaluate_device_calibration,
    load_calibration_baseline,
    serialize_calibration_report,
)
from .verify_repair import repair_output, verify_output
from .durable_workflow import benchmark_durable_workflow


def _load_json(path_str: str) -> Any:
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {path_str}")
    return json.loads(p.read_text(encoding="utf-8"))


def run_embed(args: argparse.Namespace) -> int:
    try:
        data = _load_json(args.input) if args.input else {}
        text = data.get("text", args.text or "")
        if not text:
            sys.stderr.write("Error: --text or --input is required\n")
            return 1
        tags = data.get("tags") or [t.strip() for t in (args.tags or "").split(",") if t.strip()]
        ent_id = data.get("id", args.id or "ent_1")
        ent_type = data.get("entity_type", args.type or "post")

        engine = RepresentationEngine(dim=args.dim, calibrated=not args.uncalibrated)
        vec = engine.embed(Entity(id=ent_id, text=text, entity_type=ent_type, tags=tags))
        norm = math.sqrt(sum(v * v for v in vec))
        out = {"id": ent_id, "entity_type": ent_type, "dim": len(vec), "l2_norm": round(norm, 4), "tags": tags, "vector": [round(v, 6) for v in vec]}
        print(json.dumps(out, indent=2))
        return 0
    except Exception as e:
        sys.stderr.write(f"Error during embed: {e}\n")
        return 1


def run_compare(args: argparse.Namespace) -> int:
    try:
        data = _load_json(args.input) if args.input else {}
        ea, eb = data.get("entity_a", {}), data.get("entity_b", {})
        ta = ea.get("text", args.text_a or "")
        tb = eb.get("text", args.text_b or "")
        if not ta or not tb:
            sys.stderr.write("Error: --text-a and --text-b (or --input) are required\n")
            return 1
        tags_a = ea.get("tags") or [t.strip() for t in (args.tags_a or "").split(",") if t.strip()]
        tags_b = eb.get("tags") or [t.strip() for t in (args.tags_b or "").split(",") if t.strip()]

        engine = RepresentationEngine(dim=args.dim, calibrated=True)
        va, vb = engine.embed(Entity(id="a", text=ta, tags=tags_a)), engine.embed(Entity(id="b", text=tb, tags=tags_b))
        sim = cosine_similarity(va, vb)
        print(json.dumps({"similarity": round(sim, 4), "threshold": args.threshold, "is_match": sim >= args.threshold}, indent=2))
        return 0
    except Exception as e:
        sys.stderr.write(f"Error during compare: {e}\n")
        return 1


def run_benchmark(args: argparse.Namespace) -> int:
    try:
        if not args.input:
            sys.stderr.write("Error: --input dataset path is required\n")
            return 1
        raw = _load_json(args.input)
        if not isinstance(raw, list):
            sys.stderr.write("Error: benchmark input must be a JSON array\n")
            return 1
        pairs = [
            RelevancePair(
                entity_a=Entity(id=p.get("entity_a", {}).get("id", "a"), text=p.get("entity_a", {}).get("text", ""), tags=p.get("entity_a", {}).get("tags", [])),
                entity_b=Entity(id=p.get("entity_b", {}).get("id", "b"), text=p.get("entity_b", {}).get("text", ""), tags=p.get("entity_b", {}).get("tags", [])),
                is_relevant=bool(p.get("is_relevant", True)),
                category=p.get("category", "general"),
            )
            for p in raw
        ]
        res = evaluate_embeddings(RepresentationEngine(dim=args.dim, calibrated=True), pairs, similarity_threshold=args.threshold)
        out = {k: round(v, 4) if isinstance(v, float) else v for k, v in res.__dict__.items()}
        print(json.dumps(out, indent=2))
        return 0
    except Exception as e:
        sys.stderr.write(f"Error during benchmark: {e}\n")
        return 1


def run_verify(args: argparse.Namespace) -> int:
    try:
        if not args.input:
            sys.stderr.write("Error: --input entity payload is required\n")
            return 1
        score = verify_output(_load_json(args.input), rubric_path=args.rubric)
        checks = [{"name": c.name, "weight": c.weight, "passed": c.passed, "details": c.details, "mechanical": c.mechanical} for c in score.checks]
        print(json.dumps({"score": score.score, "threshold": score.threshold, "passed": score.passed, "checks": checks}, indent=2))
        return 0
    except Exception as e:
        sys.stderr.write(f"Error during verify: {e}\n")
        return 1


def run_repair(args: argparse.Namespace) -> int:
    try:
        if not args.input:
            sys.stderr.write("Error: --input entity payload is required\n")
            return 1
        res = repair_output(_load_json(args.input), rubric_path=args.rubric, max_rounds=args.max_rounds)
        out = {"final_score": res.final_score, "passed": res.passed, "rounds": res.rounds, "repaired_fields": res.repaired_fields, "unresolved_issues": res.unresolved_issues, "repaired_output": res.repaired_output}
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res.repaired_output, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0
    except Exception as e:
        sys.stderr.write(f"Error during repair: {e}\n")
        return 1


def run_calibration_check(args: argparse.Namespace) -> int:
    try:
        raw_readings = _load_json(args.input)
        if not isinstance(raw_readings, list):
            sys.stderr.write("Error: --input readings must be a JSON array\n")
            return 1
        baselines = load_calibration_baseline(args.baseline)
        readings = [
            DeviceReading(
                device_id=str(r.get("device_id", "")),
                channel=str(r.get("channel", "")),
                sequence=int(r.get("sequence", -1)),
                value=float(r.get("value", float("nan"))),
                unit=str(r.get("unit", "")),
                timestamp_epoch_s=float(r.get("timestamp_epoch_s", float("nan"))),
                status=str(r.get("status", "ok")),
            )
            for r in raw_readings
        ]
        report = evaluate_device_calibration(readings, baselines, now_epoch_s=args.now, max_queue_size=args.max_queue_size)
        print(json.dumps(serialize_calibration_report(report), indent=2))
        return 0 if report.calibrated_ok else 2
    except Exception as e:
        sys.stderr.write(f"Error during calibration-check: {e}\n")
        return 1


def run_durable_eval(_args: argparse.Namespace) -> int:
    base, dur = benchmark_durable_workflow()
    print(json.dumps({"total_cases": dur.total_cases, "baseline_passed": base.passed_cases, "baseline_accuracy": base.accuracy, "durable_passed": dur.passed_cases, "durable_accuracy": dur.accuracy}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="entity-embed-eval", description="Multimodal entity representation and offline evaluation CLI.")
    sub = p.add_subparsers(dest="command")

    pe = sub.add_parser("embed")
    pe.add_argument("--text", type=str)
    pe.add_argument("--id", type=str, default="ent_1")
    pe.add_argument("--type", type=str, default="post")
    pe.add_argument("--tags", type=str, default="")
    pe.add_argument("--input", type=str)
    pe.add_argument("--dim", type=int, default=64)
    pe.add_argument("--uncalibrated", action="store_true")

    pc = sub.add_parser("compare")
    pc.add_argument("--text-a", type=str)
    pc.add_argument("--tags-a", type=str, default="")
    pc.add_argument("--text-b", type=str)
    pc.add_argument("--tags-b", type=str, default="")
    pc.add_argument("--input", type=str)
    pc.add_argument("--threshold", type=float, default=0.35)
    pc.add_argument("--dim", type=int, default=64)

    pb = sub.add_parser("benchmark")
    pb.add_argument("--input", type=str, required=True)
    pb.add_argument("--threshold", type=float, default=0.35)
    pb.add_argument("--dim", type=int, default=64)

    pv = sub.add_parser("verify")
    pv.add_argument("--input", type=str, required=True)
    pv.add_argument("--rubric", type=str)

    pr = sub.add_parser("repair")
    pr.add_argument("--input", type=str, required=True)
    pr.add_argument("--out", type=str)
    pr.add_argument("--rubric", type=str)
    pr.add_argument("--max-rounds", type=int, default=3)

    pcal = sub.add_parser("calibration-check")
    pcal.add_argument("--input", type=str, required=True)
    pcal.add_argument("--baseline", type=str, required=True)
    pcal.add_argument("--now", type=float, default=None)
    pcal.add_argument("--max-queue-size", type=int, default=256)
    sub.add_parser("durable-eval")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {"embed": run_embed, "compare": run_compare, "benchmark": run_benchmark, "verify": run_verify, "repair": run_repair, "calibration-check": run_calibration_check, "durable-eval": run_durable_eval}
    h = handlers.get(args.command)
    if not h:
        parser.print_help(sys.stderr)
        return 1
    return h(args)


if __name__ == "__main__":
    sys.exit(main())
