"""Cross-source enterprise entity reconciliation and field transform pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Mapping, Protocol, Sequence

from .core import Entity, RepresentationEngine, cosine_similarity


class ReconciliationError(ValueError):
    """Raised on invalid reconciliation configuration, mappings, or empty feeds."""


class TargetSinkError(RuntimeError):
    """Raised when writing reconciled records to a target sink fails."""


@dataclass(frozen=True)
class SourceMappingRule:
    """Field rename and required-attribute contract for a source feed."""

    source_system: str
    field_renames: Mapping[str, str] = field(default_factory=dict)
    required_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.source_system.strip():
            raise ReconciliationError("source_system must be a non-empty string")


@dataclass(frozen=True)
class SourceRecord:
    """Single incoming record extracted from a heterogeneous upstream system."""

    source_system: str
    external_id: str
    text: str
    attributes: Mapping[str, Any] = field(default_factory=dict)
    tags: Sequence[str] = ()


@dataclass(frozen=True)
class ReconciliationReport:
    """Conserved batch counts and deterministic cluster assignments."""

    rows_in: int
    rows_out: int
    rows_rejected: int
    cluster_count: int
    unified_records: list[dict[str, Any]] = field(default_factory=list)
    rejected_records: list[dict[str, Any]] = field(default_factory=list)
    elapsed_ms: float = 0.0


class TargetSinkProtocol(Protocol):
    def write_unified_records(self, rows: list[dict[str, Any]]) -> int: ...


def _validate_threshold(similarity_threshold: float) -> None:
    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not math.isfinite(similarity_threshold)
        or not (0.0 < similarity_threshold <= 1.0)
    ):
        raise ReconciliationError(
            f"similarity_threshold must be in (0.0, 1.0], got {similarity_threshold!r}"
        )


def _normalize_record(
    rec: SourceRecord,
    mapping_index: dict[str, SourceMappingRule],
    seen_keys: set[tuple[str, str]],
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(rec, SourceRecord):
        return None, "record must be a SourceRecord instance"
    if not isinstance(rec.source_system, str) or not rec.source_system.strip():
        return None, "source_system must be non-empty"
    if not isinstance(rec.external_id, str) or not rec.external_id.strip():
        return None, "external_id must be a non-empty string"
    if not isinstance(rec.text, str) or not rec.text.strip():
        return None, "text must be a non-empty string"

    rule = mapping_index.get(rec.source_system)
    if rule is None:
        return None, f"unregistered source_system '{rec.source_system}'"

    key = (rec.source_system, rec.external_id.strip())
    if key in seen_keys:
        return None, f"duplicate source key {key}"
    seen_keys.add(key)

    transformed: dict[str, Any] = {}
    for k, v in rec.attributes.items():
        target_name = rule.field_renames.get(k, k)
        transformed[target_name] = v

    missing = [
        req
        for req in rule.required_fields
        if req not in transformed or transformed[req] is None or str(transformed[req]).strip() == ""
    ]
    if missing:
        return None, f"missing required field(s): {', '.join(missing)}"

    return {
        "source_system": rec.source_system,
        "external_id": rec.external_id.strip(),
        "text": rec.text.strip(),
        "attributes": transformed,
        "tags": list(rec.tags),
    }, None


def reconcile_enterprise_sources(
    records: Sequence[SourceRecord],
    *,
    mappings: Sequence[SourceMappingRule],
    similarity_threshold: float = 0.55,
    engine: RepresentationEngine | None = None,
    sink: TargetSinkProtocol | None = None,
) -> ReconciliationReport:
    """Normalize, link, and promote cross-source records with strict row conservation."""
    if not records:
        raise ReconciliationError("records must contain at least one record")
    if not mappings:
        raise ReconciliationError("mappings must contain at least one SourceMappingRule")
    _validate_threshold(similarity_threshold)

    mapping_index = {m.source_system: m for m in mappings}
    embedder = engine or RepresentationEngine(dim=64, calibrated=True)
    t0 = time.perf_counter()

    seen_keys: set[tuple[str, str]] = set()
    normalized: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        clean, reason = _normalize_record(rec, mapping_index, seen_keys)
        if clean is None:
            rejected.append({"row_index": idx, "reason": reason})
        else:
            normalized.append(clean)

    clusters: list[tuple[str, list[float]]] = []
    unified: list[dict[str, Any]] = []
    for item in normalized:
        entity = Entity(
            id=f"{item['source_system']}:{item['external_id']}",
            text=item["text"],
            tags=item["tags"],
        )
        vec = embedder.embed(entity)
        best_cluster = ""
        best_sim = -1.0
        for cid, rep_vec in clusters:
            sim = cosine_similarity(vec, rep_vec)
            if sim >= similarity_threshold and sim > best_sim:
                best_sim = sim
                best_cluster = cid
        if not best_cluster:
            best_cluster = f"cluster-{len(clusters) + 1:04d}"
            clusters.append((best_cluster, vec))
        unified.append({**item, "cluster_id": best_cluster})

    if sink is not None and unified:
        try:
            sink.write_unified_records(list(unified))
        except Exception as exc:
            raise TargetSinkError(f"target sink failed during batch write: {exc}") from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return ReconciliationReport(
        rows_in=len(records),
        rows_out=len(unified),
        rows_rejected=len(rejected),
        cluster_count=len(clusters),
        unified_records=unified,
        rejected_records=rejected,
        elapsed_ms=elapsed_ms,
    )
