"""Unit tests for entity_embed_eval.chatbot_drift_monitor."""

from __future__ import annotations

import unittest

from entity_embed_eval import (
    ChatMetricEvent,
    ChatbotDriftError,
    DatasetRow,
    MonitorPolicy,
    monitor_chatbot_health,
    run_chatbot_monitor_eval,
)


class ChatbotDriftMonitorTests(unittest.TestCase):
    def test_normal_case_healthy_chatbot_and_clean_dataset(self) -> None:
        events = [ChatMetricEvent("e1", 950.0, 210.0, 0.91), ChatMetricEvent("e2", 980.0, 320.0, 0.88)]
        rows = [
            DatasetRow("r1", "How to reset?", "Use settings.", "train", True),
            DatasetRow("r2", "Track lot status?", "Query MES.", "val", True),
        ]
        rep = monitor_chatbot_health(events, now_epoch_s=1000.0, dataset_rows=rows)
        self.assertEqual(rep.status, "OK")
        self.assertEqual(rep.alerts, ())
        self.assertEqual(rep.valid_count, 2)
        self.assertEqual(rep.garbage_count, 0)
        self.assertFalse(rep.stale)

    def test_empty_input_reports_silent_emitter_alert(self) -> None:
        rep = monitor_chatbot_health([], now_epoch_s=1000.0)
        self.assertEqual(rep.status, "ALERT")
        self.assertTrue(rep.stale)
        self.assertIn("silent_emitter", rep.alerts)
        self.assertTrue(rep.recommended_actions)

    def test_malformed_and_garbage_readings_quarantined(self) -> None:
        bad = [
            ChatMetricEvent("ok", 990.0, 120.0, 0.90),
            ChatMetricEvent("nan", 991.0, float("nan"), 0.90),
            ChatMetricEvent("neg", 992.0, -10.0, 0.90),
            ChatMetricEvent("bad_q", 993.0, 100.0, 1.5),
            ChatMetricEvent("future", 1200.0, 100.0, 0.90),
        ]
        rep = monitor_chatbot_health(bad, now_epoch_s=1000.0)
        self.assertEqual(rep.status, "WARN")
        self.assertEqual(rep.valid_count, 1)
        self.assertEqual(rep.garbage_count, 4)
        self.assertIn("garbage_readings", rep.alerts)
        with self.assertRaises(ChatbotDriftError):
            monitor_chatbot_health([], now_epoch_s=-1.0)
        with self.assertRaises(ChatbotDriftError):
            monitor_chatbot_health([], now_epoch_s=100.0, policy=MonitorPolicy(max_queue_size=0))

    def test_boundary_values_exact_stale_latency_and_queue_cap(self) -> None:
        pol = MonitorPolicy(max_stale_s=300.0, max_p95_latency_ms=1500.0, min_quality_score=0.75, max_queue_size=2)
        at_edge = monitor_chatbot_health([ChatMetricEvent("e1", 700.0, 1500.0, 0.75)], now_epoch_s=1000.0, policy=pol)
        self.assertEqual(at_edge.status, "OK")
        past_edge = monitor_chatbot_health([ChatMetricEvent("e1", 699.9, 1500.1, 0.749)], now_epoch_s=1000.0, policy=pol)
        self.assertEqual(past_edge.status, "ALERT")
        self.assertEqual(set(past_edge.alerts), {"stale_telemetry", "high_p95_latency", "quality_drift"})
        capped = monitor_chatbot_health(
            [ChatMetricEvent(f"e{i}", 990.0 + i, 100.0, 0.90) for i in range(5)],
            now_epoch_s=1000.0,
            policy=pol,
        )
        self.assertEqual(capped.ingested_count, 2)
        self.assertEqual(capped.dropped_count, 3)
        self.assertIn("queue_capped", capped.alerts)

    def test_dependency_failure_alert_sink_wrapped_cleanly(self) -> None:
        def failing_sink(_rep) -> None:
            raise TimeoutError("pager webhook timed out")

        with self.assertRaisesRegex(ChatbotDriftError, "timed out"):
            monitor_chatbot_health([], now_epoch_s=1000.0, alert_sink=failing_sink)

    def test_invariant_valid_plus_garbage_equals_ingested_bounded(self) -> None:
        pol = MonitorPolicy(max_queue_size=4)
        events = [
            ChatMetricEvent("e0", 990.0, 100.0, 0.9),
            ChatMetricEvent("e1", 991.0, 200.0, 0.8),
            ChatMetricEvent("e2", 992.0, -1.0, 0.8),
            ChatMetricEvent("e3", 993.0, 300.0, float("inf")),
            ChatMetricEvent("e4", 994.0, 400.0, 0.85),
            ChatMetricEvent("e5", 995.0, 150.0, 0.95),
        ]
        rep = monitor_chatbot_health(events, now_epoch_s=1000.0, policy=pol)
        self.assertLessEqual(rep.ingested_count, pol.max_queue_size)
        self.assertEqual(rep.valid_count + rep.garbage_count, rep.ingested_count)
        self.assertEqual(rep.ingested_count + rep.dropped_count, len(events))

    def test_fixed_eval_suite_improves_accuracy(self) -> None:
        report = run_chatbot_monitor_eval()
        self.assertEqual(report["total"], 12)
        self.assertLess(report["baseline_correct"], report["guard_correct"])
        self.assertEqual(report["guard_correct"], 12)


if __name__ == "__main__":
    unittest.main()
