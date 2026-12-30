"""Cross-domain slice generalization audit for embedding retrieval."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .core import Entity, RepresentationEngine, cosine_similarity

VALID_SPLITS = {"in_domain", "ood"}


@dataclass(frozen=True)
class RetrievalQuery:
    """Single judged retrieval query tagged with a domain slice and split."""

    id: str
    text: str
    tags: List[str]
    slice_name: str
    split: str
    relevant_ids: List[str]


@dataclass(frozen=True)
class SliceMetrics:
    """Aggregated retrieval metrics for one domain slice."""

    slice_name: str
    split: str
    query_count: int
    recall_at_k: float
    mrr: float
    failure_ids: List[str]


@dataclass(frozen=True)
class GeneralizationReport:
    """In-domain vs out-of-domain retrieval generalization summary."""

    engine_calibrated: bool
    dim: int
    k: int
    total_queries: int
    in_domain_recall: float
    ood_recall: float
    in_domain_mrr: float
    ood_mrr: float
    recall_gap: float
    mrr_gap: float
    worst_slice: str
    worst_slice_recall: float
    passed_gate: bool
    slices: List[SliceMetrics]


def get_default_slice_dataset() -> Tuple[List[Entity], List[RetrievalQuery]]:
    """Return a deterministic 12-document, 16-query judged cross-domain set."""
    corpus = [
        # In-domain: gaming
        Entity(id="g1", text="High refresh 144Hz FPS gaming monitor with low response latency", entity_type="ad", tags=["gaming", "monitor"]),
        Entity(id="g2", text="Silent tactile mechanical keyboard switches for competitive play", entity_type="ad", tags=["keyboard", "switches"]),
        Entity(id="g3", text="Ergonomic gaming headset and low latency wireless audio controller", entity_type="ad", tags=["gaming", "hardware"]),
        # In-domain: cloud
        Entity(id="c1", text="Managed Kubernetes cluster with automated canary deployments and monitoring", entity_type="ad", tags=["cloud", "k8s"]),
        Entity(id="c2", text="Serverless Kafka event streaming pipeline for distributed microservices", entity_type="ad", tags=["kafka", "streaming"]),
        Entity(id="c3", text="Multi-region cloud observability and container deployment automation", entity_type="ad", tags=["devops", "cloud"]),
        # Out-of-domain: robotics (absent from TOPIC_KEYWORDS)
        Entity(id="r1", text="Six-axis articulated manipulator inverse kinematics solver and servo control", entity_type="ad", tags=["kinematics", "servo"]),
        Entity(id="r2", text="Autonomous mobile lidar odometry slam localization for warehouse rovers", entity_type="ad", tags=["lidar", "slam"]),
        Entity(id="r3", text="Compliant gripper force feedback actuator calibration for assembly arms", entity_type="ad", tags=["actuator", "gripper"]),
        # Out-of-domain: astronomy (absent from TOPIC_KEYWORDS)
        Entity(id="a1", text="Adaptive optics infrared telescope spectroscopy for exoplanet atmospheres", entity_type="ad", tags=["optics", "exoplanet"]),
        Entity(id="a2", text="Radio interferometer aperture synthesis imaging of distant quasars", entity_type="ad", tags=["interferometer", "quasar"]),
        Entity(id="a3", text="Orbital ephemeris astrometry calibration for wide-field transient surveys", entity_type="ad", tags=["astrometry", "orbital"]),
    ]

    queries = [
        # In-domain: gaming (4 queries)
        RetrievalQuery("qg1", "Best high performance 144Hz screen setup for fast FPS games", ["gaming"], "gaming", "in_domain", ["g1"]),
        RetrievalQuery("qg2", "Looking for silent tactile switches on a mechanical typing board", ["switches"], "gaming", "in_domain", ["g2"]),
        RetrievalQuery("qg3", "Wireless low latency audio setup for competitive gaming sessions", ["gaming"], "gaming", "in_domain", ["g3"]),
        RetrievalQuery("qg4", "Fast response monitor upgrade for tournament gaming performance", ["hardware"], "gaming", "in_domain", ["g1"]),
        # In-domain: cloud (4 queries)
        RetrievalQuery("qc1", "Automated Kubernetes deployment workflow with canary monitoring checks", ["kubernetes"], "cloud", "in_domain", ["c1"]),
        RetrievalQuery("qc2", "High throughput Kafka streaming ingestion pipeline for microservices", ["streaming"], "cloud", "in_domain", ["c2"]),
        RetrievalQuery("qc3", "Cloud platform observability for automated container deployment pipelines", ["devops"], "cloud", "in_domain", ["c3"]),
        RetrievalQuery("qc4", "Cluster scaling and canary rollback automation for production k8s", ["cloud"], "cloud", "in_domain", ["c1"]),
        # Out-of-domain: robotics (4 queries, shared generic words like 'high', 'fast', 'calibration', 'control')
        RetrievalQuery("qr1", "Fast inverse kinematics solver for six-axis servo manipulator arms", ["kinematics"], "robotics", "ood", ["r1"]),
        RetrievalQuery("qr2", "Reliable lidar odometry slam mapping pipeline for mobile rovers", ["slam"], "robotics", "ood", ["r2"]),
        RetrievalQuery("qr3", "Force feedback calibration system for compliant gripper actuators", ["gripper"], "robotics", "ood", ["r3"]),
        RetrievalQuery("qr4", "High precision articulated arm servo control trajectory planner", ["servo"], "robotics", "ood", ["r1"]),
        # Out-of-domain: astronomy (4 queries)
        RetrievalQuery("qa1", "Infrared spectroscopy pipeline for exoplanet atmospheric analysis", ["exoplanet"], "astronomy", "ood", ["a1"]),
        RetrievalQuery("qa2", "High resolution aperture synthesis imaging using radio interferometer arrays", ["quasar"], "astronomy", "ood", ["a2"]),
        RetrievalQuery("qa3", "Automated astrometry calibration workflow for orbital transient surveys", ["orbital"], "astronomy", "ood", ["a3"]),
        RetrievalQuery("qa4", "Adaptive optics telescope tracking for faint exoplanet spectra", ["optics"], "astronomy", "ood", ["a1"]),
    ]
    return corpus, queries


def load_slice_dataset(path: str | Path) -> Tuple[List[Entity], List[RetrievalQuery]]:
    """Load and validate a JSON slice-generalization dataset from disk."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Slice dataset file not found: {dataset_path}")

    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in slice dataset {dataset_path}: {exc}") from exc

    if not isinstance(raw, dict) or not isinstance(raw.get("corpus"), list) or not isinstance(raw.get("queries"), list):
        raise ValueError("Dataset must be a JSON object with 'corpus' and 'queries' lists")

    corpus: List[Entity] = []
    corpus_ids: set[str] = set()
    for idx, item in enumerate(raw["corpus"]):
        if not isinstance(item, dict) or not item.get("id") or not isinstance(item.get("text"), str):
            raise ValueError(f"Malformed corpus entry at index {idx}")
        eid = str(item["id"])
        if eid in corpus_ids:
            raise ValueError(f"Duplicate corpus id: {eid}")
        corpus_ids.add(eid)
        corpus.append(
            Entity(
                id=eid,
                text=item["text"],
                entity_type=str(item.get("entity_type", "ad")),
                tags=[str(t) for t in item.get("tags", [])],
            )
        )

    queries: List[RetrievalQuery] = []
    for idx, item in enumerate(raw["queries"]):
        if not isinstance(item, dict) or not item.get("id") or not isinstance(item.get("text"), str):
            raise ValueError(f"Malformed query entry at index {idx}")
        split = str(item.get("split", ""))
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split '{split}' at query index {idx}; expected one of {sorted(VALID_SPLITS)}")
        slice_name = str(item.get("slice", "")).strip()
        if not slice_name:
            raise ValueError(f"Missing slice name at query index {idx}")
        rel_ids = [str(r) for r in item.get("relevant_ids", [])]
        if not rel_ids:
            raise ValueError(f"Query {item['id']} must define at least one relevant_id")
        for rid in rel_ids:
            if rid not in corpus_ids:
                raise ValueError(f"Query {item['id']} references unknown relevant_id '{rid}'")
        queries.append(
            RetrievalQuery(
                id=str(item["id"]),
                text=item["text"],
                tags=[str(t) for t in item.get("tags", [])],
                slice_name=slice_name,
                split=split,
                relevant_ids=rel_ids,
            )
        )

    return corpus, queries


def evaluate_slice_generalization(
    corpus: Sequence[Entity],
    queries: Sequence[RetrievalQuery],
    *,
    engine: RepresentationEngine,
    k: int = 3,
    max_recall_gap: float = 0.25,
    min_ood_recall: float = 0.5,
) -> GeneralizationReport:
    """Evaluate Recall@k and MRR per slice and compute in-domain vs OOD gaps."""
    if not corpus:
        raise ValueError("corpus must not be empty")
    if not queries:
        raise ValueError("queries must not be empty")
    if k < 1:
        raise ValueError("k must be >= 1")

    effective_k = min(k, len(corpus))
    doc_vecs = [(doc.id, engine.embed(doc)) for doc in corpus]

    grouped_recalls: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    grouped_rrs: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    grouped_failures: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    in_recalls: List[float] = []
    ood_recalls: List[float] = []
    in_rrs: List[float] = []
    ood_rrs: List[float] = []

    for q in queries:
        if q.split not in VALID_SPLITS:
            raise ValueError(f"Invalid split '{q.split}' for query {q.id}")
        q_vec = engine.embed(Entity(id=q.id, text=q.text, entity_type="post", tags=q.tags))
        ranked = sorted(
            ((doc_id, cosine_similarity(q_vec, d_vec)) for doc_id, d_vec in doc_vecs),
            key=lambda pair: (-pair[1], pair[0]),
        )
        rel_set = set(q.relevant_ids)
        top_k_ids = [doc_id for doc_id, _ in ranked[:effective_k]]
        hit = 1.0 if any(doc_id in rel_set for doc_id in top_k_ids) else 0.0
        rr = 0.0
        for rank_idx, (doc_id, _) in enumerate(ranked, start=1):
            if doc_id in rel_set:
                rr = 1.0 / rank_idx
                break

        key = (q.slice_name, q.split)
        grouped_recalls[key].append(hit)
        grouped_rrs[key].append(rr)
        if hit == 0.0:
            grouped_failures[key].append(q.id)

        if q.split == "in_domain":
            in_recalls.append(hit)
            in_rrs.append(rr)
        else:
            ood_recalls.append(hit)
            ood_rrs.append(rr)

    if not in_recalls or not ood_recalls:
        raise ValueError("queries must include at least one 'in_domain' and one 'ood' query")

    slices = [
        SliceMetrics(
            slice_name=slice_name,
            split=split,
            query_count=len(recalls),
            recall_at_k=sum(recalls) / len(recalls),
            mrr=sum(grouped_rrs[(slice_name, split)]) / len(recalls),
            failure_ids=grouped_failures[(slice_name, split)],
        )
        for (slice_name, split), recalls in sorted(grouped_recalls.items())
    ]

    in_recall = sum(in_recalls) / len(in_recalls)
    ood_recall = sum(ood_recalls) / len(ood_recalls)
    in_mrr = sum(in_rrs) / len(in_rrs)
    ood_mrr = sum(ood_rrs) / len(ood_rrs)
    worst = min(slices, key=lambda s: (s.recall_at_k, s.mrr, s.slice_name))
    recall_gap = in_recall - ood_recall
    mrr_gap = in_mrr - ood_mrr
    passed_gate = (ood_recall >= min_ood_recall) and (recall_gap <= max_recall_gap)

    return GeneralizationReport(
        engine_calibrated=engine.calibrated,
        dim=engine.dim,
        k=effective_k,
        total_queries=len(queries),
        in_domain_recall=in_recall,
        ood_recall=ood_recall,
        in_domain_mrr=in_mrr,
        ood_mrr=ood_mrr,
        recall_gap=recall_gap,
        mrr_gap=mrr_gap,
        worst_slice=worst.slice_name,
        worst_slice_recall=worst.recall_at_k,
        passed_gate=passed_gate,
        slices=slices,
    )


def compare_engines(
    corpus: Sequence[Entity],
    queries: Sequence[RetrievalQuery],
    *,
    dim: int = 64,
    k: int = 3,
    max_recall_gap: float = 0.25,
    min_ood_recall: float = 0.5,
) -> Dict[str, dict]:
    """Compare uncalibrated baseline against calibrated representation engine."""
    base = evaluate_slice_generalization(
        corpus,
        queries,
        engine=RepresentationEngine(dim=dim, calibrated=False),
        k=k,
        max_recall_gap=max_recall_gap,
        min_ood_recall=min_ood_recall,
    )
    cal = evaluate_slice_generalization(
        corpus,
        queries,
        engine=RepresentationEngine(dim=dim, calibrated=True),
        k=k,
        max_recall_gap=max_recall_gap,
        min_ood_recall=min_ood_recall,
    )
    return {
        "baseline": asdict(base),
        "calibrated": asdict(cal),
        "delta": {
            "in_domain_recall": round(cal.in_domain_recall - base.in_domain_recall, 6),
            "ood_recall": round(cal.ood_recall - base.ood_recall, 6),
            "in_domain_mrr": round(cal.in_domain_mrr - base.in_domain_mrr, 6),
            "ood_mrr": round(cal.ood_mrr - base.ood_mrr, 6),
            "recall_gap": round(cal.recall_gap - base.recall_gap, 6),
            "mrr_gap": round(cal.mrr_gap - base.mrr_gap, 6),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for slice generalization auditing."""
    parser = argparse.ArgumentParser(description="Audit embedding retrieval generalization across in-domain and OOD slices.")
    parser.add_argument("--dataset", type=str, default=None, help="Path to JSON dataset with corpus and queries.")
    parser.add_argument("--k", type=int, default=3, help="Cutoff k for Recall@k.")
    parser.add_argument("--dim", type=int, default=64, help="Embedding dimension.")
    parser.add_argument("--max-gap", type=float, default=0.25, help="Maximum allowed in_domain - ood Recall@k gap.")
    parser.add_argument("--min-ood", type=float, default=0.5, help="Minimum required OOD Recall@k.")
    parser.add_argument("--compare", action="store_true", help="Compare uncalibrated baseline vs calibrated engine.")
    args = parser.parse_args(argv)

    try:
        corpus, queries = load_slice_dataset(args.dataset) if args.dataset else get_default_slice_dataset()
        if args.compare:
            out = compare_engines(corpus, queries, dim=args.dim, k=args.k, max_recall_gap=args.max_gap, min_ood_recall=args.min_ood)
            print(json.dumps(out, indent=2))
            return 0
        report = evaluate_slice_generalization(
            corpus,
            queries,
            engine=RepresentationEngine(dim=args.dim, calibrated=True),
            k=args.k,
            max_recall_gap=args.max_gap,
            min_ood_recall=args.min_ood,
        )
        print(json.dumps(asdict(report), indent=2))
        return 0 if report.passed_gate else 1
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
