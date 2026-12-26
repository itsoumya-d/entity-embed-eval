"""Hybrid dense + lexical retrieval, RRF fusion, reranking, and Recall@k / MRR evaluation."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Callable

from .core import Entity, RepresentationEngine, cosine_similarity

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset({"the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "with", "is", "how", "what", "when"})


class HybridRetrievalError(RuntimeError):
    """Raised on invalid retrieval inputs, bad specs, or failing reranker hooks."""


@dataclass(frozen=True)
class RankedDocument:
    """One retrieved document with dense, lexical, and fused rerank scores."""

    doc_id: str
    dense_score: float
    lexical_score: float
    fused_score: float


@dataclass(frozen=True)
class JudgedQuery:
    """Evaluation query with expected relevant document IDs."""

    query_id: str
    text: str
    relevant_ids: frozenset[str]


@dataclass(frozen=True)
class RetrievalEvalReport:
    """Before/after Recall@k and MRR summary comparing dense vs hybrid reranking."""

    queries: int
    top_k: int
    dense_recall_at_k: float
    dense_mrr: float
    hybrid_recall_at_k: float
    hybrid_mrr: float
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1]


def _validate_query_and_corpus(query: str, corpus: list[Entity], top_k: int) -> None:
    if not isinstance(query, str) or not query.strip():
        raise HybridRetrievalError("query must be a non-empty string")
    if not isinstance(corpus, list) or not all(isinstance(doc, Entity) for doc in corpus):
        raise HybridRetrievalError("corpus must be a list of Entity objects")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise HybridRetrievalError("top_k must be a positive integer")


def _bm25_scores(query_tokens: list[str], corpus: list[Entity], k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
    n_docs = len(corpus)
    if n_docs == 0 or not query_tokens:
        return {}
    doc_tokens = {doc.id: _tokenize(f"{doc.text} {' '.join(doc.tags)}") for doc in corpus}
    avg_len = max(sum(len(t) for t in doc_tokens.values()) / n_docs, 1.0)
    df: Counter[str] = Counter()
    for tokens in doc_tokens.values():
        for tok in set(tokens):
            df[tok] += 1

    scores: dict[str, float] = {}
    for doc in corpus:
        tokens = doc_tokens[doc.id]
        tf = Counter(tokens)
        dl = len(tokens)
        total = 0.0
        for q_tok in query_tokens:
            freq = tf.get(q_tok, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[q_tok] + 0.5) / (df[q_tok] + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / avg_len)
            total += idf * (freq * (k1 + 1.0) / denom)
        scores[doc.id] = total
    return scores


def retrieve_dense(
    query: str,
    corpus: list[Entity],
    *,
    engine: RepresentationEngine | None = None,
    top_k: int = 3,
) -> list[RankedDocument]:
    """Retrieve top_k documents using RepresentationEngine cosine similarity."""
    _validate_query_and_corpus(query, corpus, top_k)
    if not corpus:
        return []
    eng = engine or RepresentationEngine(dim=64, calibrated=True)
    q_vec = eng.embed(Entity(id="__query__", text=query, tags=[]))
    scored = [
        RankedDocument(doc.id, round(float(cosine_similarity(q_vec, eng.embed(doc))), 6), 0.0, round(float(cosine_similarity(q_vec, eng.embed(doc))), 6))
        for doc in corpus
    ]
    scored.sort(key=lambda r: (-r.dense_score, r.doc_id))
    return scored[: min(top_k, len(scored))]


def hybrid_retrieve_and_rerank(
    query: str,
    corpus: list[Entity],
    *,
    engine: RepresentationEngine | None = None,
    top_k: int = 3,
    rrf_k: int = 60,
    rerank_weight: float = 0.35,
    rerank_loader: Callable[[str, list[RankedDocument]], dict[str, float]] | None = None,
) -> list[RankedDocument]:
    """Fuse dense + BM25 lexical rankings with RRF and optional reranker hook."""
    _validate_query_and_corpus(query, corpus, top_k)
    if rrf_k <= 0:
        raise HybridRetrievalError("rrf_k must be positive")
    if not corpus:
        return []

    eng = engine or RepresentationEngine(dim=64, calibrated=True)
    q_tokens = _tokenize(query)
    q_vec = eng.embed(Entity(id="__query__", text=query, tags=[]))
    dense_map = {doc.id: float(cosine_similarity(q_vec, eng.embed(doc))) for doc in corpus}
    lex_map = _bm25_scores(q_tokens, corpus)

    dense_order = sorted(corpus, key=lambda d: (-dense_map[d.id], d.id))
    lex_order = sorted(corpus, key=lambda d: (-lex_map[d.id], d.id))
    dense_rank = {d.id: idx + 1 for idx, d in enumerate(dense_order)}
    lex_rank = {d.id: idx + 1 for idx, d in enumerate(lex_order)}

    candidates: list[RankedDocument] = []
    q_set = set(q_tokens)
    for doc in corpus:
        rrf = (1.0 / (rrf_k + dense_rank[doc.id])) + (1.0 / (rrf_k + lex_rank[doc.id]))
        d_tokens = set(_tokenize(f"{doc.text} {' '.join(doc.tags)}"))
        overlap = (len(q_set & d_tokens) / len(q_set)) if q_set else 0.0
        fused = (1.0 - rerank_weight) * rrf + rerank_weight * (overlap * 0.05)
        candidates.append(
            RankedDocument(
                doc.id,
                round(dense_map[doc.id], 6),
                round(lex_map.get(doc.id, 0.0), 6),
                round(fused, 6),
            )
        )

    if rerank_loader is not None:
        try:
            overrides = rerank_loader(query, candidates)
        except Exception as exc:
            raise HybridRetrievalError(f"rerank loader failed: {exc}") from exc
        if not isinstance(overrides, dict):
            raise HybridRetrievalError("rerank loader must return a dict of doc_id -> score")
        candidates = [
            RankedDocument(c.doc_id, c.dense_score, c.lexical_score, round(c.fused_score + float(overrides.get(c.doc_id, 0.0)), 6))
            for c in candidates
        ]

    candidates.sort(key=lambda r: (-r.fused_score, r.doc_id))
    return candidates[: min(top_k, len(candidates))]


def _score_rankings(ranked_ids: list[str], relevant_ids: frozenset[str]) -> tuple[float, float]:
    if not relevant_ids:
        return 0.0, 0.0
    hits = sum(1 for doc_id in ranked_ids if doc_id in relevant_ids)
    recall = hits / len(relevant_ids)
    rr = 0.0
    for idx, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            rr = 1.0 / idx
            break
    return recall, rr


def default_eval_corpus_and_queries() -> tuple[list[Entity], list[JudgedQuery]]:
    """Return a fixed 12-document corpus and 12-query judged evaluation set."""
    corpus = [
        Entity("d01", "Rotating API keys and enforcing HMAC signatures for webhook endpoints", tags=["security", "webhook"]),
        Entity("d02", "Handling chargeback disputes and partial refunds in Stripe subscriptions", tags=["billing", "refund"]),
        Entity("d03", "PostgreSQL zero-downtime column rename with expand and contract phases", tags=["postgres", "migration"]),
        Entity("d04", "Tuning Kubernetes horizontal pod autoscaler CPU targets under burst load", tags=["kubernetes", "scaling"]),
        Entity("d05", "Offline Recall@k and MRR evaluation harness for hybrid BM25 vector search", tags=["rag", "eval"]),
        Entity("d06", "Preventing prompt injection when LLM agents invoke external SQL tools", tags=["agent", "guardrail"]),
        Entity("d07", "PDPA 72-hour data breach notification workflow for Singapore deployments", tags=["pdpa", "compliance"]),
        Entity("d08", "Double-entry ledger rounding using integer minor units to prevent drift", tags=["ledger", "payments"]),
        Entity("d09", "WebRTC SFU jitter buffer tuning for low-latency live video players", tags=["webrtc", "video"]),
        Entity("d10", "LoRA fine-tuning open 20B models on private on-premise GPU servers", tags=["finetune", "llm"]),
        Entity("d11", "Idempotency keys prevent duplicate withdrawals during network retries", tags=["idempotency", "api"]),
        Entity("d12", "Structured JSON output validation with bounded retry repair loops", tags=["json", "repair"]),
    ]
    queries = [
        JudgedQuery("q01", "webhook HMAC signature key rotation", frozenset({"d01"})),
        JudgedQuery("q02", "Stripe refund dispute handling", frozenset({"d02"})),
        JudgedQuery("q03", "zero downtime postgres rename column", frozenset({"d03"})),
        JudgedQuery("q04", "k8s HPA burst CPU scaling", frozenset({"d04"})),
        JudgedQuery("q05", "BM25 hybrid RAG MRR benchmark", frozenset({"d05"})),
        JudgedQuery("q06", "SQL tool prompt injection guardrail", frozenset({"d06"})),
        JudgedQuery("q07", "Singapore breach notification 72 hours", frozenset({"d07"})),
        JudgedQuery("q08", "minor unit integer ledger rounding", frozenset({"d08"})),
        JudgedQuery("q09", "live video jitter buffer WebRTC", frozenset({"d09"})),
        JudgedQuery("q10", "private server LoRA 20B fine tuning", frozenset({"d10"})),
        JudgedQuery("q11", "duplicate withdrawal retry idempotency key", frozenset({"d11"})),
        JudgedQuery("q12", "repair loop JSON schema validation", frozenset({"d12"})),
    ]
    return corpus, queries


def evaluate_retrieval_suite(
    corpus: list[Entity] | None = None,
    queries: list[JudgedQuery] | None = None,
    *,
    engine: RepresentationEngine | None = None,
    top_k: int = 3,
) -> RetrievalEvalReport:
    """Measure Recall@k and MRR for dense-only baseline vs hybrid RRF + rerank."""
    if corpus is None or queries is None:
        corpus, queries = default_eval_corpus_and_queries()
    if not queries:
        raise HybridRetrievalError("queries must be non-empty")
    eng = engine or RepresentationEngine(dim=64, calibrated=True)
    t0 = time.perf_counter()
    d_rec, d_rr, h_rec, h_rr = 0.0, 0.0, 0.0, 0.0
    for q in queries:
        dense_ids = [r.doc_id for r in retrieve_dense(q.text, corpus, engine=eng, top_k=top_k)]
        hybrid_ids = [r.doc_id for r in hybrid_retrieve_and_rerank(q.text, corpus, engine=eng, top_k=top_k)]
        dr, dm = _score_rankings(dense_ids, q.relevant_ids)
        hr, hm = _score_rankings(hybrid_ids, q.relevant_ids)
        d_rec, d_rr, h_rec, h_rr = d_rec + dr, d_rr + dm, h_rec + hr, h_rr + hm
    n = len(queries)
    return RetrievalEvalReport(
        queries=n,
        top_k=top_k,
        dense_recall_at_k=round(d_rec / n, 4),
        dense_mrr=round(d_rr / n, 4),
        hybrid_recall_at_k=round(h_rec / n, 4),
        hybrid_mrr=round(h_rr / n, 4),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


if __name__ == "__main__":
    print(json.dumps(evaluate_retrieval_suite().to_dict(), indent=2))
