"""Bridge connecting entity-embed-eval semantic scoring with card-spend-control-guard CLI checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence

from entity_embed_eval.core import Entity, RepresentationEngine, cosine_similarity

_BENCH_RE = re.compile(r"ops=(\d+)\s+elapsed_ms=(\d+)\s+ledger_residual=(-?\d+)\s+guarded=(\d+)/(\d+)")


class SpendGuardIntegrationError(ValueError):
    """Raised when inputs are malformed or card-spend-control-guard CLI fails."""


@dataclass(frozen=True)
class SpendGuardCliResult:
    ops: int
    elapsed_ms: int
    ledger_residual: int
    guarded_passed: int
    guarded_total: int


@dataclass(frozen=True)
class SpendGuardBatchReport:
    rows_in: int
    rows_out: int
    rows_rejected: int
    matched_expected: int
    guard_passed: bool
    accepted_ids: tuple[str, ...]
    rejected_ids: tuple[str, ...]
    elapsed_ms: float


def run_spend_guard_cli(
    repo_dir: Path,
    packs_subdir: str = "packs",
    timeout_sec: float = 30.0,
) -> SpendGuardCliResult:
    """Invoke compiled BenchmarkRunner from card-spend-control-guard via Java CLI."""
    root = Path(repo_dir)
    classes_dir = root / "target" / "classes"
    packs_dir = root / packs_subdir
    if not classes_dir.is_dir() or not packs_dir.is_dir():
        raise SpendGuardIntegrationError(f"Missing compiled classes or packs directory under {root}")

    cmd = ["java", "-cp", str(classes_dir), "io.spendguard.BenchmarkRunner", str(packs_dir)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired as exc:
        raise SpendGuardIntegrationError(f"BenchmarkRunner timed out after {timeout_sec}s") from exc
    except OSError as exc:
        raise SpendGuardIntegrationError(f"Failed to invoke Java BenchmarkRunner: {exc}") from exc

    if proc.returncode != 0:
        raise SpendGuardIntegrationError(f"BenchmarkRunner failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")

    m = _BENCH_RE.search(proc.stdout)
    if not m:
        raise SpendGuardIntegrationError(f"Unparseable BenchmarkRunner output: {proc.stdout.strip()!r}")
    return SpendGuardCliResult(
        ops=int(m.group(1)),
        elapsed_ms=int(m.group(2)),
        ledger_residual=int(m.group(3)),
        guarded_passed=int(m.group(4)),
        guarded_total=int(m.group(5)),
    )


def score_and_guard_batch(
    rows: Sequence[Mapping[str, Any]],
    guard_runner: Callable[[], SpendGuardCliResult] | None = None,
    min_finance_similarity: float = 0.25,
    calibrated: bool = True,
) -> SpendGuardBatchReport:
    """Score finance-entity rows via RepresentationEngine and gate release on card ledger invariants."""
    t0 = time.perf_counter()
    if not rows:
        return SpendGuardBatchReport(0, 0, 0, 0, True, (), (), 0.0)

    engine = RepresentationEngine(dim=64, calibrated=calibrated)
    anchor_vec = engine.embed(
        Entity("anchor-fin", "etf investing finance portfolio bond yield liquidity savings commission", "topic", ["finance"])
    )

    parsed: list[tuple[str, str, str, list[str], bool]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise SpendGuardIntegrationError("Each row must be a mapping")
        eid = row.get("entity_id")
        txt = row.get("text")
        amt = row.get("amount_minor")
        if not isinstance(eid, str) or not eid.strip() or not isinstance(txt, str) or not txt.strip():
            raise SpendGuardIntegrationError("Row requires non-empty entity_id and text")
        if isinstance(amt, bool) or not isinstance(amt, int) or amt < 0:
            raise SpendGuardIntegrationError(f"Row '{eid}' amount_minor must be a non-negative integer")
        tags = [str(t) for t in row.get("tags", [])]
        parsed.append((eid.strip(), txt.strip(), str(row.get("entity_type", "post")), tags, bool(row.get("expected_pass", True))))

    guard_passed = False
    if guard_runner is not None:
        cli = guard_runner()
        guard_passed = cli.ledger_residual == 0 and cli.guarded_passed == cli.guarded_total and cli.guarded_total > 0

    accepted: list[str] = []
    rejected: list[str] = []
    seen_texts: set[str] = set()
    matched = 0

    for eid, txt, etype, tags, expected_pass in parsed:
        vec = engine.embed(Entity(eid, txt, etype, tags))
        sim = cosine_similarity(vec, anchor_vec)
        key = txt.lower()
        is_dup = key in seen_texts
        seen_texts.add(key)

        sem_ok = (sim >= min_finance_similarity) and not is_dup
        allow = sem_ok and guard_passed
        if allow:
            accepted.append(eid)
        else:
            rejected.append(eid)
        if allow == expected_pass:
            matched += 1

    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
    return SpendGuardBatchReport(
        rows_in=len(parsed),
        rows_out=len(accepted),
        rows_rejected=len(rejected),
        matched_expected=matched,
        guard_passed=guard_passed,
        accepted_ids=tuple(accepted),
        rejected_ids=tuple(rejected),
        elapsed_ms=elapsed,
    )
