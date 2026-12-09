import pytest

from entity_embed_eval import (
    ContextEdge,
    ContextGraphStore,
    ContextNode,
    ContextStoreError,
    VerificationCheckSpec,
    run_context_verification_benchmark,
)


def _sample_store() -> ContextGraphStore:
    store = ContextGraphStore()
    store.ingest(
        [
            ContextNode("gateway", "api", "src/gateway.py", "rate limiter request router", 180, "sha-a1", ("api",)),
            ContextNode("limiter", "core", "src/limiter.py", "token bucket limiter core", 150, "sha-a1", ("core",)),
            ContextNode("gateway-test", "api", "tests/test_gateway.py", "router limiter tests", 120, "sha-a1", ("test",), test_node=True),
            ContextNode("billing", "pay", "src/billing.py", "monthly subscription ledger", 200, "sha-a1", ("billing",)),
        ],
        [ContextEdge("gateway", "limiter", "depends_on"), ContextEdge("gateway-test", "gateway", "tests")],
    )
    return store


def test_context_graph_normal_retrieval_and_verification():
    report = _sample_store().verify_change_context("chg-101", "request router token limiter", ("gateway",), "sha-a1", 600)
    selected_ids = {n.node_id for n in report.window.selected_nodes}
    assert report.passed is True
    assert report.findings == ()
    assert {"gateway", "limiter", "gateway-test"}.issubset(selected_ids)
    assert report.coverage_ratio == 1.0


def test_context_graph_empty_and_missing_inputs():
    store = _sample_store()
    with pytest.raises(ValueError, match="query"):
        store.retrieve_context("   ", ("gateway",), token_budget=500)
    with pytest.raises(ValueError, match="target_ids"):
        store.retrieve_context("router", (), token_budget=500)
    with pytest.raises(ContextStoreError, match="Unknown target"):
        store.retrieve_context("router", ("missing-node",), token_budget=500)


def test_context_graph_malformed_and_cyclic_inputs():
    store = ContextGraphStore()
    with pytest.raises(ValueError, match="token_count"):
        store.ingest([ContextNode("n1", "core", "src/a.py", "desc", 0, "sha-1")])
    with pytest.raises(ValueError, match="relation"):
        store.ingest(
            [ContextNode("n1", "core", "src/a.py", "d", 50, "sha-1"), ContextNode("n2", "core", "src/b.py", "d", 50, "sha-1")],
            [ContextEdge("n1", "n2", "invalid_rel")],
        )
    with pytest.raises(ContextStoreError, match="Cyclic dependency"):
        store.ingest(
            [ContextNode("a", "core", "src/a.py", "a", 50, "sha-1"), ContextNode("b", "core", "src/b.py", "b", 50, "sha-1")],
            [ContextEdge("a", "b", "depends_on"), ContextEdge("b", "a", "depends_on")],
        )


def test_context_graph_boundary_token_budget_and_stale_commit():
    store = _sample_store()
    exact = store.verify_change_context("chg-fit", "request router limiter", ("gateway",), "sha-a1", 330)
    assert exact.passed is True and exact.window.total_tokens == 330

    short = store.verify_change_context("chg-short", "request router limiter", ("gateway",), "sha-a1", 329)
    assert short.passed is False and "missing_dependency:limiter" in short.findings

    stale = store.verify_change_context("chg-stale", "request router limiter", ("gateway",), "sha-new", 600)
    assert stale.passed is False and "stale_commit:gateway" in stale.findings


def test_context_graph_dependency_verifier_failure():
    def broken(_nodes):
        raise RuntimeError("graph indexer offline")

    report = _sample_store().verify_change_context(
        "chg-fail", "request router", ("gateway",), "sha-a1", 600, checks=[VerificationCheckSpec("indexer-health", broken)]
    )
    assert report.passed is False
    assert report.failed_checks == ("indexer-health",)
    assert "check_error:indexer-health" in report.findings


def test_context_graph_invariants_and_benchmark():
    store = _sample_store()
    w1 = store.retrieve_context("router limiter", ("gateway",), token_budget=500)
    assert w1 == store.retrieve_context("router limiter", ("gateway",), token_budget=500)
    assert w1.total_tokens <= w1.budget_tokens

    summary = run_context_verification_benchmark()
    assert summary.total_cases == 12
    assert summary.graph_passed > summary.naive_passed
    assert summary.graph_accuracy == 1.0
