"""Adapter joining entity-embed-eval with industrial-telemetry-sentinel public CLI."""

from .adapter import (
    TelemetryEmbedReport,
    TelemetrySentinelBridgeError,
    evaluate_recall_at_k,
    load_telemetry_fixture,
    run_telemetry_embedding_pipeline,
    run_telemetry_verify_cli,
)

__all__ = [
    "TelemetryEmbedReport",
    "TelemetrySentinelBridgeError",
    "evaluate_recall_at_k",
    "load_telemetry_fixture",
    "run_telemetry_embedding_pipeline",
    "run_telemetry_verify_cli",
]
