"""Public integration bridge combining entity-embed-eval with hiring-ops-sentinel."""

from .adapter import (
    SentinelBridgeError,
    evaluate_pipeline_batch,
    run_sentinel_cli,
)

__all__ = [
    "SentinelBridgeError",
    "evaluate_pipeline_batch",
    "run_sentinel_cli",
]
