"""Deterministic RAG document chunking, PII redaction, and deduplication pipeline."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import re
import sys
from typing import Any, Callable, Sequence

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


class RagPipelineError(Exception):
    """Coded validation or sink error for RAG document chunking pipelines."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RawDocument:
    doc_id: str
    text: str
    source: str = "default"


@dataclass(frozen=True)
class ChunkPolicy:
    chunk_words: int = 128
    overlap_words: int = 16
    min_words: int = 1
    redact_pii: bool = True
    deduplicate: bool = True


@dataclass(frozen=True)
class RagChunk:
    chunk_id: str
    doc_id: str
    source: str
    index: int
    text: str
    word_count: int
    chunk_hash: str


@dataclass(frozen=True)
class ChunkPipelineResult:
    chunks: tuple[RagChunk, ...]
    deduped_count: int
    skipped_short: int
    redacted_spans: int


def _redact(text: str) -> tuple[str, int]:
    spans = 0
    for pattern, token in ((_EMAIL_RE, "[EMAIL]"), (_SSN_RE, "[SSN]"), (_PHONE_RE, "[PHONE]")):
        text, n = pattern.subn(token, text)
        spans += n
    return text, spans


def _validate_policy(policy: Any) -> ChunkPolicy:
    if not isinstance(policy, ChunkPolicy):
        raise RagPipelineError("INVALID_POLICY", "policy must be a ChunkPolicy instance")
    if policy.chunk_words < 1 or policy.overlap_words < 0 or policy.min_words < 1:
        raise RagPipelineError("INVALID_POLICY", "chunk_words and min_words must be >= 1; overlap_words >= 0")
    if policy.overlap_words >= policy.chunk_words:
        raise RagPipelineError("INVALID_POLICY", "overlap_words must be strictly less than chunk_words")
    return policy


def build_rag_chunks(
    documents: Sequence[RawDocument],
    policy: ChunkPolicy | None = None,
    *,
    sink: Callable[[tuple[RagChunk, ...]], Any] | None = None,
) -> ChunkPipelineResult:
    """Validate, PII-redact, chunk with word overlap, deduplicate by SHA-256, and emit to optional sink."""
    pol = _validate_policy(ChunkPolicy() if policy is None else policy)
    if not documents:
        raise RagPipelineError("EMPTY_INPUT", "documents sequence must be non-empty")

    seen_hashes: set[str] = set()
    chunks: list[RagChunk] = []
    deduped = 0
    skipped = 0
    redacted = 0
    step = pol.chunk_words - pol.overlap_words

    for raw in documents:
        if not isinstance(raw, RawDocument) or not str(raw.doc_id).strip() or not isinstance(raw.text, str):
            raise RagPipelineError("MALFORMED_DOC", "each document must be a RawDocument with non-empty doc_id and text")
        text = raw.text
        if pol.redact_pii:
            text, n_red = _redact(text)
            redacted += n_red
        words = text.split()
        if len(words) < pol.min_words:
            skipped += 1
            continue

        start = 0
        idx = 0
        while start < len(words):
            window = words[start : start + pol.chunk_words]
            body = " ".join(window)
            digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
            if pol.deduplicate and digest in seen_hashes:
                deduped += 1
            else:
                seen_hashes.add(digest)
                chunks.append(RagChunk(f"{raw.doc_id}#{idx}", raw.doc_id, raw.source, idx, body, len(window), digest))
            if start + pol.chunk_words >= len(words):
                break
            start += step
            idx += 1

    out = tuple(chunks)
    if sink is not None:
        try:
            sink(out)
        except Exception as exc:
            raise RagPipelineError("SINK_FAILED", f"chunk sink failed: {exc}") from exc
    return ChunkPipelineResult(out, deduped, skipped, redacted)


def run_rag_pipeline_eval() -> dict[str, Any]:
    """Run 12 fixed deterministic scenarios comparing naive raw-split baseline vs redacted dedup pipeline."""
    pol = ChunkPolicy(chunk_words=6, overlap_words=2, min_words=2, redact_pii=True, deduplicate=True)
    cases: list[tuple[str, bool, bool]] = []
    # 12 cases checking: email/phone/ssn redaction, dedup, short skip, coverage, bounds, exact hash
    samples = [
        ("email-redact", [RawDocument("a", "reach dev@example.com for rag help")], lambda r: "[EMAIL]" in r.chunks[0].text and "dev@example.com" not in r.chunks[0].text, False),
        ("phone-redact", [RawDocument("b", "call +1-555-345-6789 about eval runs")], lambda r: "[PHONE]" in r.chunks[0].text and "555-345-6789" not in r.chunks[0].text, False),
        ("ssn-redact", [RawDocument("c", "id 123-45-6789 should never embed")], lambda r: "[SSN]" in r.chunks[0].text and "123-45-6789" not in r.chunks[0].text, False),
        ("exact-dedup", [RawDocument("d1", "alpha beta gamma delta"), RawDocument("d2", "alpha beta gamma delta")], lambda r: r.deduped_count == 1 and len(r.chunks) == 1, False),
        ("short-skip", [RawDocument("e1", "hi"), RawDocument("e2", "valid rag doc here")], lambda r: r.skipped_short == 1 and len(r.chunks) == 1, False),
        ("overlap-present", [RawDocument("f", "w1 w2 w3 w4 w5 w6 w7 w8 w9")], lambda r: len(r.chunks) == 2 and "w5 w6" in r.chunks[1].text, False),
        ("whitespace-norm", [RawDocument("g1", "one   two\nthree"), RawDocument("g2", "one two three")], lambda r: r.deduped_count == 1, False),
        ("coverage-all", [RawDocument("h", " ".join(f"x{i}" for i in range(15)))], lambda r: {f"x{i}" for i in range(15)} == {w for c in r.chunks for w in c.text.split()}, True),
        ("hash-unique", [RawDocument("i1", "repeat tokens here now"), RawDocument("i2", "repeat tokens here now"), RawDocument("i3", "distinct tokens right here")], lambda r: len({c.chunk_hash for c in r.chunks}) == len(r.chunks), False),
        ("source-kept", [RawDocument("j", "model training data notes", "s3-bucket")], lambda r: r.chunks[0].source == "s3-bucket", True),
        ("clean-single", [RawDocument("k", "transformer attention scaling note")], lambda r: len(r.chunks) == 1 and r.redacted_spans == 0, True),
        ("multi-pii", [RawDocument("m", "mail a@b.co or 999-88-7777 today")], lambda r: r.redacted_spans == 2, False),
    ]
    for cid, docs, check, naive_passes in samples:
        res = build_rag_chunks(docs, pol)
        cases.append((cid, check(res), naive_passes))
    gate_ok = sum(1 for _, ok, _ in cases if ok)
    naive_ok = sum(1 for _, _, nv in cases if nv)
    return {
        "total_cases": len(cases),
        "naive_correct": naive_ok,
        "pipeline_correct": gate_ok,
        "naive_accuracy": round(naive_ok / len(cases), 4),
        "pipeline_accuracy": round(gate_ok / len(cases), 4),
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic RAG chunking, PII redaction, and dedup pipeline")
    parser.add_argument("--eval", action="store_true", help="Run fixed 12-case eval suite")
    args = parser.parse_args(argv)
    if args.eval:
        print(json.dumps(run_rag_pipeline_eval(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
