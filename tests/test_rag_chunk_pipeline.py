"""Tests for deterministic RAG document chunking, PII redaction, and dedup pipeline."""
import pytest

from entity_embed_eval.rag_chunk_pipeline import (
    ChunkPolicy,
    RawDocument,
    RagPipelineError,
    build_rag_chunks,
    run_rag_pipeline_eval,
)


def test_normal_chunking_redacts_pii_and_deduplicates() -> None:
    docs = [
        RawDocument("d1", "Contact ops@example.com or +1-555-234-5678 for model latency tuning guide details.", "wiki"),
        RawDocument("d2", "Contact ops@example.com or +1-555-234-5678 for model latency tuning guide details.", "wiki"),
    ]
    res = build_rag_chunks(docs, ChunkPolicy(chunk_words=8, overlap_words=2))
    assert res.deduped_count == 2
    assert res.redacted_spans == 4
    assert len(res.chunks) == 2
    joined = " ".join(c.text for c in res.chunks)
    assert "ops@example.com" not in joined
    assert "555-234-5678" not in joined
    assert "[EMAIL]" in joined and "[PHONE]" in joined


def test_empty_and_malformed_inputs_raise_coded_errors() -> None:
    with pytest.raises(RagPipelineError) as e1:
        build_rag_chunks([], ChunkPolicy())
    assert e1.value.code == "EMPTY_INPUT"
    with pytest.raises(RagPipelineError) as e2:
        build_rag_chunks([{"doc_id": "x"}], ChunkPolicy())  # type: ignore[list-item]
    assert e2.value.code == "MALFORMED_DOC"
    with pytest.raises(RagPipelineError) as e3:
        build_rag_chunks([RawDocument("  ", "text", "s")], ChunkPolicy())
    assert e3.value.code == "MALFORMED_DOC"


def test_boundary_values_and_invalid_policy() -> None:
    doc = RawDocument("d1", "one two three four", "src")
    res = build_rag_chunks([doc], ChunkPolicy(chunk_words=4, overlap_words=3))
    assert len(res.chunks) == 1
    assert res.chunks[0].word_count == 4
    with pytest.raises(RagPipelineError) as e1:
        build_rag_chunks([doc], ChunkPolicy(chunk_words=4, overlap_words=4))
    assert e1.value.code == "INVALID_POLICY"
    with pytest.raises(RagPipelineError) as e2:
        build_rag_chunks([doc], ChunkPolicy(chunk_words=0, overlap_words=0))
    assert e2.value.code == "INVALID_POLICY"


def test_sink_failure_wrapped_clearly() -> None:
    doc = RawDocument("d1", "alpha beta gamma delta", "src")

    def failing_sink(_chunks: object) -> None:
        raise TimeoutError("vector store timeout")

    with pytest.raises(RagPipelineError) as exc:
        build_rag_chunks([doc], ChunkPolicy(chunk_words=3, overlap_words=1), sink=failing_sink)
    assert exc.value.code == "SINK_FAILED"
    assert "vector store timeout" in str(exc.value)


def test_coverage_invariant_no_source_word_dropped() -> None:
    words = [f"tok{i}" for i in range(23)]
    doc = RawDocument("inv", " ".join(words), "corpus")
    res = build_rag_chunks([doc], ChunkPolicy(chunk_words=6, overlap_words=2))
    seen = {w for c in res.chunks for w in c.text.split()}
    assert set(words) == seen
    assert len({c.chunk_hash for c in res.chunks}) == len(res.chunks)


def test_blank_document_rejected_by_min_words() -> None:
    res = build_rag_chunks([RawDocument("empty", "   ", "src"), RawDocument("ok", "hello world ai", "src")], ChunkPolicy(chunk_words=5, overlap_words=1, min_words=2))
    assert res.skipped_short == 1
    assert len(res.chunks) == 1


def test_fixed_12_case_eval_beats_naive_baseline() -> None:
    summary = run_rag_pipeline_eval()
    assert summary["total_cases"] == 12
    assert summary["pipeline_correct"] == 12
    assert summary["naive_correct"] < summary["pipeline_correct"]
