"""Entity-resolution and governance adapter for intercoll-repayment-ops.

Calls only the public HTTP interface exposed by intercoll-repayment-ops:
  - GET /health
  - GET /api/accounts
  - GET /api/audit
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
from urllib import error, request


class RepaymentOpsIntegrationError(RuntimeError):
    """Raised when input validation fails or the upstream API fails."""


@dataclass(frozen=True)
class EntityMatchResult:
    case_id: str
    matched_account_id: str | None
    similarity: float
    governance_hold: bool
    reason: str


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _trigrams(text: str) -> Counter[str]:
    norm = _normalize(text)
    if not norm:
        return Counter()
    padded = f"  {norm} "
    return Counter(padded[i : i + 3] for i in range(max(1, len(padded) - 2)))


def trigram_cosine(a: str, b: str) -> float:
    va, vb = _trigrams(a), _trigrams(b)
    if not va or not vb:
        return 0.0
    common = set(va) & set(vb)
    dot = sum(va[k] * vb[k] for k in common)
    mag_a = math.sqrt(sum(v * v for v in va.values()))
    mag_b = math.sqrt(sum(v * v for v in vb.values()))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return round(dot / (mag_a * mag_b), 4)


class RepaymentOpsEntityClient:
    """Stdlib HTTP client fetching accounts and audit records from intercoll-repayment-ops."""

    def __init__(self, base_url: str, timeout_s: float = 5.0) -> None:
        cleaned = (base_url or "").strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise RepaymentOpsIntegrationError("base_url must start with http:// or https://")
        self.base_url = cleaned
        self.timeout_s = timeout_s

    def _get_json(self, path: str) -> Any:
        url = f"{self.base_url}{path}"
        req = request.Request(url, headers={"Accept": "application/json"}, method="GET")
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (error.URLError, error.HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise RepaymentOpsIntegrationError(f"upstream GET {path} failed: {exc}") from exc

    def fetch_accounts(self) -> List[Dict[str, Any]]:
        payload = self._get_json("/api/accounts")
        if not isinstance(payload, list):
            raise RepaymentOpsIntegrationError("expected list from /api/accounts")
        return payload

    def fetch_audit(self) -> List[Dict[str, Any]]:
        payload = self._get_json("/api/audit")
        if not isinstance(payload, list):
            raise RepaymentOpsIntegrationError("expected list from /api/audit")
        return payload

    def health(self) -> Dict[str, Any]:
        payload = self._get_json("/health")
        if not isinstance(payload, dict):
            raise RepaymentOpsIntegrationError("expected object from /health")
        return payload


def resolve_against_accounts(
    case_id: str,
    query_name: str,
    accounts: List[Dict[str, Any]],
    threshold: float = 0.45,
) -> EntityMatchResult:
    if not _normalize(query_name):
        return EntityMatchResult(case_id, None, 0.0, False, "empty_query")
    if not accounts:
        return EntityMatchResult(case_id, None, 0.0, False, "empty_accounts")
    best_acct: Dict[str, Any] | None = None
    best_score = 0.0
    for acct in accounts:
        score = trigram_cosine(query_name, str(acct.get("name", "")))
        if score > best_score:
            best_score = score
            best_acct = acct
    if best_acct is None or best_score < threshold:
        return EntityMatchResult(case_id, None, best_score, False, "no_match")
    hardship = str(best_acct.get("hardship", "None"))
    hold = hardship in {"BreathingSpace", "FinancialHardship"}
    reason = f"matched_hold:{hardship}" if hold else "matched_clear"
    return EntityMatchResult(case_id, str(best_acct.get("id", "")), best_score, hold, reason)


def evaluate_entity_fixtures(
    fixture_path: Path,
    accounts: List[Dict[str, Any]],
    threshold: float = 0.45,
) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = json.loads(fixture_path.read_text(encoding="utf-8"))
    if not cases:
        raise RepaymentOpsIntegrationError("fixture file must not be empty")
    baseline_matched = 0
    adapter_matched = 0
    details: List[Dict[str, Any]] = []
    for case in cases:
        expected_id = case["expected_account_id"]
        expected_hold = bool(case["expected_hold"])
        # Naive exact-lowercase match baseline (misses initials/typos/punctuation)
        exact_hit = next(
            (a for a in accounts if str(a.get("name", "")).strip().lower() == str(case["query_name"]).strip().lower()),
            None,
        )
        base_id = str(exact_hit.get("id")) if exact_hit else None
        base_hold = bool(exact_hit and str(exact_hit.get("hardship", "None")) in {"BreathingSpace", "FinancialHardship"})
        if base_id == expected_id and base_hold == expected_hold:
            baseline_matched += 1

        res = resolve_against_accounts(case["id"], case["query_name"], accounts, threshold=threshold)
        ok = res.matched_account_id == expected_id and res.governance_hold == expected_hold
        if ok:
            adapter_matched += 1
        details.append(
            {
                "id": case["id"],
                "expected_account_id": expected_id,
                "actual_account_id": res.matched_account_id,
                "similarity": res.similarity,
                "governance_hold": res.governance_hold,
                "reason": res.reason,
                "matched": ok,
            }
        )
    return {
        "total": len(cases),
        "baseline_matched": baseline_matched,
        "adapter_matched": adapter_matched,
        "cases": details,
    }
