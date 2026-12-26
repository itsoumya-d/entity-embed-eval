"""Tests for hybrid dense + lexical retrieval, RRF fusion, and Recall@k / MRR eval."""

from __future__ import annotations

import pytest

from entity_embed_eval.core import Entity
from entity_embed_eval.hybrid_rerank_eval import (
    HybridRetrievalError,
    default_eval_corpus_and_queries,
    evaluate_retrieval_suite,
    hybrid_retrieve_and_rerank,
)


def test_normal_hybrid_retrieval_ranks_exact_match_first() -> None:
    corpus, _ = default_eval_corpus_and_queries()
    results = hybrid_retrieve_and_rerank("webhook HMAC signature rotation", corpus, top_k=3)
    assert len(results) == 3
    assert results[0].doc_id == "d01"
    assert results[0].fused_score >= results[1].fused_score >= results[2].fused_score


def test_empty_corpus_returns_empty_list() -> None:
    assert hybrid_retrieve_and_rerank("ledger rounding", [], top_k=3) == []


def test_malformed_query_or_top_k_raises_error() -> None:
    corpus, _ = default_eval_corpus_and_queries()
    with pytest.raises(HybridRetrievalError, match="non-empty string"):
        hybrid_retrieve_and_rerank("   ", corpus, top_k=3)
    with pytest.raises(HybridRetrievalError, match="positive integer"):
        hybrid_retrieve_and_rerank("ledger", corpus, top_k=0)
    with pytest.raises(HybridRetrievalError, match="Entity objects"):
        hybrid_retrieve_and_rerank("ledger", ["not-an-entity"], top_k=2)  # type: ignore[list-item]


def test_boundary_top_k_exceeds_corpus_size() -> None:
    small = [Entity("a", "alpha beta"), Entity("b", "gamma delta")]
    results = hybrid_retrieve_and_rerank("alpha", small, top_k=10)
    assert len(results) == 2
    assert results[0].doc_id == "a"


def test_rerank_loader_failure_raises_clear_error() -> None:
    corpus, _ = default_eval_corpus_and_queries()

    def boom(_query: str, _cands: list) -> dict[str, float]:
        raise TimeoutError("reranker endpoint timed out")

    with pytest.raises(HybridRetrievalError, match="rerank loader failed"):
        hybrid_retrieve_and_rerank("RAG eval", corpus, top_k=3, rerank_loader=boom)


def test_eval_suite_improves_over_dense_baseline_and_is_deterministic() -> None:
    first = evaluate_retrieval_suite(top_k=3)
    second = evaluate_retrieval_suite(top_k=3)
    assert first.queries == 12
    assert first.hybrid_mrr >= first.dense_mrr
    assert first.hybrid_recall_at_k >= first.dense_recall_at_k
    assert first.hybrid_recall_at_k == 1.0
    assert (first.dense_mrr, first.hybrid_mrr) == (second.dense_mrr, second.hybrid_mrr)
