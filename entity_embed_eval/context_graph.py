"""Token-budgeted cross-repo context graph store and change verification engine."""
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from .core import Entity, RepresentationEngine, cosine_similarity

VALID_RELATIONS = frozenset({"depends_on", "implements", "tests"})
DEP_RELATIONS = frozenset({"depends_on", "implements"})


class ContextStoreError(RuntimeError):
    """Raised on broken graph structure, missing nodes, or budget overflow."""


@dataclass(frozen=True)
class ContextNode:
    node_id: str
    repo: str
    path: str
    summary: str
    token_count: int
    commit_sha: str
    tags: Tuple[str, ...] = ()
    test_node: bool = False


@dataclass(frozen=True)
class ContextEdge:
    source_id: str
    target_id: str
    relation: str = "depends_on"


@dataclass(frozen=True)
class VerificationCheckSpec:
    check_id: str
    validator: Callable[[Tuple[ContextNode, ...]], Optional[str]]


@dataclass(frozen=True)
class RetrievedContextWindow:
    query: str
    selected_nodes: Tuple[ContextNode, ...]
    total_tokens: int
    budget_tokens: int
    missing_dependencies: Tuple[str, ...]
    relevance_scores: Dict[str, float]


@dataclass(frozen=True)
class ChangeVerificationReport:
    change_id: str
    passed: bool
    window: RetrievedContextWindow
    findings: Tuple[str, ...]
    failed_checks: Tuple[str, ...]
    coverage_ratio: float


@dataclass(frozen=True)
class ContextVerificationBenchmarkSummary:
    total_cases: int
    naive_passed: int
    graph_passed: int
    naive_accuracy: float
    graph_accuracy: float


def _node_to_entity(node: ContextNode) -> Entity:
    return Entity(node.node_id, f"{node.repo} {node.path} {node.summary}", "post", list(node.tags), {"repo": node.repo})


class ContextGraphStore:
    """In-memory cross-repo context graph with dependency-aware window packing."""

    def __init__(self, engine: Optional[RepresentationEngine] = None):
        self.engine = engine or RepresentationEngine(dim=64, calibrated=True)
        self._nodes: Dict[str, ContextNode] = {}
        self._edges: List[ContextEdge] = []
        self._outgoing: Dict[str, List[ContextEdge]] = {}
        self._incoming: Dict[str, List[ContextEdge]] = {}

    def ingest(self, nodes: Iterable[ContextNode], edges: Iterable[ContextEdge] = ()) -> None:
        node_map = dict(self._nodes)
        for node in nodes:
            if not node.node_id.strip() or not node.repo.strip() or not node.path.strip() or not node.commit_sha.strip():
                raise ValueError("ContextNode requires non-empty node_id, repo, path, and commit_sha")
            if node.token_count <= 0:
                raise ValueError(f"ContextNode {node.node_id} must have positive token_count")
            node_map[node.node_id] = node

        new_edges = list(edges)
        for edge in new_edges:
            if edge.relation not in VALID_RELATIONS:
                raise ValueError(f"Unsupported edge relation: {edge.relation}")
            if edge.source_id == edge.target_id:
                raise ContextStoreError(f"Self-loop detected on node: {edge.source_id}")
            if edge.source_id not in node_map or edge.target_id not in node_map:
                raise ContextStoreError(f"Missing edge endpoint: {edge.source_id} -> {edge.target_id}")

        outgoing: Dict[str, List[ContextEdge]] = {nid: [] for nid in node_map}
        incoming: Dict[str, List[ContextEdge]] = {nid: [] for nid in node_map}
        for edge in self._edges + new_edges:
            outgoing[edge.source_id].append(edge)
            incoming[edge.target_id].append(edge)

        self._assert_acyclic(node_map.keys(), outgoing)
        self._nodes, self._outgoing, self._incoming = node_map, outgoing, incoming
        self._edges.extend(new_edges)

    @staticmethod
    def _assert_acyclic(node_ids: Iterable[str], outgoing: Dict[str, List[ContextEdge]]) -> None:
        state: Dict[str, int] = {}
        for start in sorted(node_ids):
            if state.get(start, 0):
                continue
            stack: List[Tuple[str, int]] = [(start, 0)]
            while stack:
                nid, idx = stack.pop()
                if idx == 0:
                    state[nid] = 1
                dep_edges = [e for e in outgoing.get(nid, ()) if e.relation in DEP_RELATIONS]
                if idx < len(dep_edges):
                    stack.append((nid, idx + 1))
                    nxt = dep_edges[idx].target_id
                    if state.get(nxt, 0) == 1:
                        raise ContextStoreError(f"Cyclic dependency detected via {nid} -> {nxt}")
                    if state.get(nxt, 0) == 0:
                        stack.append((nxt, 0))
                else:
                    state[nid] = 2

    def retrieve_context(self, query: str, target_ids: Iterable[str], token_budget: int, min_similarity: float = 0.0) -> RetrievedContextWindow:
        if not query or not query.strip():
            raise ValueError("query must be non-empty")
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        if not -1.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be between -1.0 and 1.0")
        targets = tuple(dict.fromkeys(t.strip() for t in target_ids if t and t.strip()))
        if not targets:
            raise ValueError("target_ids must contain at least one node id")
        for tid in targets:
            if tid not in self._nodes:
                raise ContextStoreError(f"Unknown target node: {tid}")

        q_vec = self.engine.embed(Entity("query", query, "post"))
        scores = {nid: round(cosine_similarity(q_vec, self.engine.embed(_node_to_entity(n))), 4) for nid, n in self._nodes.items()}
        required_deps: Set[str] = set()
        distances: Dict[str, int] = {}
        queue = deque((tid, 0) for tid in targets)
        while queue:
            nid, dist = queue.popleft()
            if nid in distances and distances[nid] <= dist:
                continue
            distances[nid] = dist
            for e in self._outgoing.get(nid, ()):
                if e.relation in DEP_RELATIONS:
                    required_deps.add(e.target_id)
                    queue.append((e.target_id, dist + 1))
            for e in self._incoming.get(nid, ()):
                if e.relation == "tests":
                    queue.append((e.source_id, dist + 1))

        selected: List[ContextNode] = []
        used = 0
        for tid in targets:
            node = self._nodes[tid]
            if used + node.token_count > token_budget:
                raise ContextStoreError(f"Direct target {tid} exceeds token_budget={token_budget}")
            selected.append(node)
            used += node.token_count

        selected_ids = {n.node_id for n in selected}
        candidates = sorted(
            (nid for nid in self._nodes if nid not in selected_ids and (nid in distances or scores[nid] >= min_similarity)),
            key=lambda nid: (0 if nid in required_deps else (1 if nid in distances else 2), distances.get(nid, 999), -scores[nid], nid),
        )
        for nid in candidates:
            node = self._nodes[nid]
            if used + node.token_count <= token_budget:
                selected.append(node)
                selected_ids.add(nid)
                used += node.token_count
        missing = tuple(sorted(dep for dep in required_deps if dep not in selected_ids))
        return RetrievedContextWindow(query, tuple(selected), used, token_budget, missing, {n.node_id: scores[n.node_id] for n in selected})

    def verify_change_context(
        self, change_id: str, query: str, changed_ids: Iterable[str], expected_commit_sha: Optional[str] = None,
        token_budget: int = 2000, require_tests: bool = True, checks: Iterable[VerificationCheckSpec] = (),
    ) -> ChangeVerificationReport:
        if not change_id or not change_id.strip():
            raise ValueError("change_id must be non-empty")
        changed = tuple(dict.fromkeys(c.strip() for c in changed_ids if c and c.strip()))
        window = self.retrieve_context(query, changed, token_budget=token_budget)
        findings: List[str] = [f"missing_dependency:{dep}" for dep in window.missing_dependencies]
        for cid in changed:
            node = self._nodes[cid]
            if expected_commit_sha and node.commit_sha != expected_commit_sha:
                findings.append(f"stale_commit:{cid}")
            if require_tests and not node.test_node and not any(e.relation == "tests" for e in self._incoming.get(cid, ())):
                findings.append(f"untested_change:{cid}")
        failed_checks: List[str] = []
        for spec in checks:
            try:
                issue = spec.validator(window.selected_nodes)
            except Exception:
                failed_checks.append(spec.check_id)
                findings.append(f"check_error:{spec.check_id}")
                continue
            if issue:
                failed_checks.append(spec.check_id)
                findings.append(f"check_failed:{spec.check_id}:{issue}")
        expected_set = {*changed, *(e.target_id for cid in changed for e in self._outgoing.get(cid, ()) if e.relation in DEP_RELATIONS)}
        covered = sum(1 for n in window.selected_nodes if n.node_id in expected_set)
        return ChangeVerificationReport(change_id, not findings, window, tuple(dict.fromkeys(findings)), tuple(failed_checks), round(min(1.0, covered / max(1, len(expected_set))), 4))


def _naive_flat_verify(nodes: Dict[str, ContextNode], query: str, changed_id: str, budget: int) -> bool:
    node = nodes.get(changed_id)
    return bool(node and node.token_count <= budget and any(tok in f"{node.path} {node.summary}".lower() for tok in query.lower().split()))


def run_context_verification_benchmark() -> ContextVerificationBenchmarkSummary:
    """Benchmarks naive flat retrieval vs graph-aware verification across 12 change scenarios."""
    store = ContextGraphStore()
    nodes = [
        ContextNode("auth-core", "core", "src/auth.py", "token issuer session verification", 220, "sha-10", ("auth",)),
        ContextNode("auth-test", "core", "tests/test_auth.py", "unit tests token issuer verification", 120, "sha-10", ("auth",), test_node=True),
        ContextNode("billing-api", "billing", "src/charge.py", "invoice settlement ledger verification", 240, "sha-10", ("billing",)),
        ContextNode("billing-stale", "billing", "src/refund.py", "refund settlement verification", 200, "sha-01", ("billing",)),
        ContextNode("refund-test", "billing", "tests/test_refund.py", "refund verification test suite", 110, "sha-10", ("billing",), test_node=True),
    ]
    store.ingest(nodes, [ContextEdge("billing-api", "auth-core", "depends_on"), ContextEdge("auth-test", "auth-core", "tests"), ContextEdge("refund-test", "billing-stale", "tests")])
    node_map = {n.node_id: n for n in nodes}
    scenarios = [
        ("c1", "token issuer verification", "auth-core", "sha-10", 500, True), ("c2", "invoice settlement verification", "billing-api", "sha-10", 600, False),
        ("c3", "refund settlement verification", "billing-stale", "sha-10", 500, False), ("c4", "token issuer verification", "auth-core", "sha-10", 250, True),
        ("c5", "invoice settlement verification", "billing-api", "sha-10", 300, False), ("c6", "refund settlement verification", "billing-stale", "sha-01", 500, True),
        ("c7", "token issuer verification", "auth-core", "sha-10", 400, True), ("c8", "invoice settlement verification", "billing-api", "sha-10", 240, False),
        ("c9", "refund settlement verification", "billing-stale", "sha-99", 500, False), ("c10", "token issuer verification", "auth-core", "sha-10", 360, True),
        ("c11", "invoice settlement verification", "billing-api", "sha-10", 460, False), ("c12", "refund settlement verification", "billing-stale", "sha-01", 400, True),
    ]
    naive_ok = sum(1 for _, q, cid, _, bud, exp in scenarios if _naive_flat_verify(node_map, q, cid, bud) == exp)
    graph_ok = sum(1 for chg, q, cid, sha, bud, exp in scenarios if store.verify_change_context(chg, q, (cid,), expected_commit_sha=sha, token_budget=bud).passed == exp)
    return ContextVerificationBenchmarkSummary(len(scenarios), naive_ok, graph_ok, round(naive_ok / len(scenarios), 4), round(graph_ok / len(scenarios), 4))
