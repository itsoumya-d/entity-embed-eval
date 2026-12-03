import json
import math
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from integrations.pulsenet import (
    PulseNetClientError,
    build_eval_telemetry,
    fetch_pulsenet_stats,
    load_fixture_payloads,
    payload_to_entity,
    push_eval_payload,
    run_pulsenet_pipeline,
    validate_pulsenet_payload,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "pulsenet_payloads.json"


def test_normal_fixture_batch_accounting():
    payloads = load_fixture_payloads(FIXTURE_PATH)
    report = run_pulsenet_pipeline(payloads)

    assert report.rows_in == 10
    assert report.rows_out == 6
    assert report.rows_rejected == 4
    assert report.duplicate_skipped == 1
    assert report.rows_in == report.rows_out + report.rows_rejected
    assert report.elapsed_ms >= 0.0
    assert len(report.records) == 6
    assert "shop-web" in report.drift
    assert "cloud-console" in report.drift
    assert 0.0 <= report.drift["shop-web"] <= 1.0
    assert report.drift["cloud-console"] >= 0.0


def test_idempotent_rerun_and_state():
    payloads = load_fixture_payloads(FIXTURE_PATH)
    seen = set()
    first = run_pulsenet_pipeline(payloads, seen_keys=seen)
    second = run_pulsenet_pipeline(payloads, seen_keys=seen)

    assert first.rows_out == 6
    assert second.rows_in == 10
    assert second.rows_out == 0
    assert second.rows_rejected == 10
    assert second.duplicate_skipped == 7

    fresh_a = run_pulsenet_pipeline(payloads)
    fresh_b = run_pulsenet_pipeline(payloads)
    assert [r["vector"] for r in fresh_a.records] == [r["vector"] for r in fresh_b.records]
    assert fresh_a.drift == fresh_b.drift


def test_empty_and_malformed_inputs():
    empty = run_pulsenet_pipeline([])
    assert empty.rows_in == 0
    assert empty.rows_out == 0
    assert empty.rows_rejected == 0

    bad_cases = [
        "not-a-dict",
        {"period": {"start": 1, "end": 2}, "pageViews": {}, "events": {}, "sessions": {}},
        {"appId": "x", "period": {"start": 10, "end": 5}, "pageViews": {}, "events": {}, "sessions": {"count": 1}},
        {"appId": "x", "period": {"start": 1, "end": 2}, "pageViews": {"/": -1}, "events": {}, "sessions": {"count": 1}},
    ]
    for item in bad_cases:
        ok, reason = validate_pulsenet_payload(item)
        assert not ok
        assert len(reason) > 0


def test_boundary_zero_views_single_period():
    edge = {
        "appId": "edge-zero",
        "period": {"start": 1700000000, "end": 1700000000},
        "pageViews": {},
        "events": {},
        "sessions": {"count": 0.0, "avgDurationSec": 0.0, "bounceRate": 0.0},
        "noiseLevel": 0.0,
    }
    ok, reason = validate_pulsenet_payload(edge)
    assert ok and reason == ""
    ent = payload_to_entity(edge)
    assert ent.id == "edge-zero:1700000000:1700000000"
    report = run_pulsenet_pipeline([edge])
    assert report.rows_out == 1
    assert all(math.isfinite(x) for x in report.records[0]["vector"])


def test_http_client_public_api_roundtrip_and_failure():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/api/stats?appId=shop-web":
                body = json.dumps({
                    "appId": "shop-web",
                    "pageViews": {"/": 100.0},
                    "events": {"signup_click": 12.0},
                    "totalSessions": 80.0,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/stats?appId=slow":
                time.sleep(0.3)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")
            elif self.path == "/api/stats?appId=badjson":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{not-json")
            else:
                self.send_response(500)
                self.end_headers()

        def do_POST(self):
            if self.path == "/api/collect":
                length = int(self.headers.get("Content-Length", "0"))
                received.append(json.loads(self.rfile.read(length).decode("utf-8")))
                self.send_response(202)
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        stats = fetch_pulsenet_stats(base, "shop-web")
        assert stats["appId"] == "shop-web"
        report = run_pulsenet_pipeline(load_fixture_payloads(FIXTURE_PATH))
        telemetry = build_eval_telemetry("shop-web", report, period_start=1700000000, period_end=1700007200)
        status = push_eval_payload(base, telemetry)
        assert status == 202
        assert len(received) == 1 and received[0]["appId"] == "shop-web"

        with pytest.raises(PulseNetClientError):
            fetch_pulsenet_stats(base, "")
        with pytest.raises(PulseNetClientError):
            fetch_pulsenet_stats(base, "slow", timeout=0.05)
        with pytest.raises(PulseNetClientError):
            fetch_pulsenet_stats(base, "badjson")
        with pytest.raises(PulseNetClientError):
            fetch_pulsenet_stats(base, "boom")
    finally:
        server.shutdown()
        server.server_close()


def test_invariant_rows_in_equals_out_plus_rejected():
    mixed = load_fixture_payloads(FIXTURE_PATH) + [None, {}, {"appId": "extra", "period": {"start": 1, "end": 2}, "pageViews": {"/a": 1}, "events": {}, "sessions": {"count": 1}}]
    report = run_pulsenet_pipeline(mixed)
    assert report.rows_in == len(mixed)
    assert report.rows_in == report.rows_out + report.rows_rejected


def test_runnable_example_cli():
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "-m", "integrations.pulsenet.example"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "rows_in=10 rows_out=6 rows_rejected=4" in proc.stdout
