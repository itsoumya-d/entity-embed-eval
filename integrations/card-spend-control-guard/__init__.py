"""Public adapter integrating entity-embed-eval with card-spend-control-guard."""

from .adapter import (
    SpendGuardBatchReport,
    SpendGuardCliResult,
    SpendGuardIntegrationError,
    run_spend_guard_cli,
    score_and_guard_batch,
)

__all__ = [
    "SpendGuardBatchReport",
    "SpendGuardCliResult",
    "SpendGuardIntegrationError",
    "run_spend_guard_cli",
    "score_and_guard_batch",
]
