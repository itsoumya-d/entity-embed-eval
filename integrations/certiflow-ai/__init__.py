"""Integration bridge between entity-embed-eval and certiflow-ai."""

from .adapter import GovernanceBridgeError, evaluate_governed_batch, run_certiflow_verify

__all__ = ["GovernanceBridgeError", "evaluate_governed_batch", "run_certiflow_verify"]
