import importlib.util
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

_ADAPTER_PATH = (
    Path(__file__).resolve().parent.parent / "integrations" / "aeo_geo" / "adapter.py"
)
_SPEC = importlib.util.spec_from_file_location("aeo_geo_adapter", _ADAPTER_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["aeo_geo_adapter"] = _MOD
_SPEC.loader.exec_module(_MOD)

AeoGeoClientError = _MOD.AeoGeoClientError
AeoGeoBridgeReport = _MOD.AeoGeoBridgeReport
fetch_aeo_crawl = _MOD.fetch_aeo_crawl
run_aeo_geo_embedding_pipeline = _MOD.run_aeo_geo_embedding_pipeline
validate_crawl_record = _MOD.validate_crawl_record

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "aeo_geo_audit_batch.json"


def test_aeo_geo_http_bridge_and_pipeline():
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/api/crawl-site":
                payload = {
                    "url": body["url"],
                    "pageType": "documentation",
                    "markdown": "Calibrated Python RAG evaluation and document retrieval API benchmarks.",
                    "metadata": {"statusCode": 200},
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        crawled = fetch_aeo_crawl(
            f"http://127.0.0.1:{server.server_port}",
            "https://example-agtech.test/docs/rag-eval",
        )
        ok, err = validate_crawl_record(crawled)
        assert ok is True and err == ""
        fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        fixture["pages"][0] = crawled
        report = run_aeo_geo_embedding_pipeline(fixture)
        assert isinstance(report, AeoGeoBridgeReport)
        assert report.rows_in == 4
        assert report.rows_indexed == 4
        assert report.rows_rejected == 0
        assert report.rewrite_cosine_lift > 0.0
    finally:
        server.shutdown()
        server.server_close()


def test_aeo_geo_empty_input_rejected():
    with pytest.raises(AeoGeoClientError):
        run_aeo_geo_embedding_pipeline({"websiteUrl": "https://a.test", "targetQuery": "  ", "pages": []})
    with pytest.raises(AeoGeoClientError):
        fetch_aeo_crawl("", "https://a.test")


def test_aeo_geo_malformed_and_duplicate_records():
    batch = {
        "websiteUrl": "https://a.test",
        "targetQuery": "python rag evaluation",
        "pages": [
            {"url": "https://a.test/1", "markdown": "Python RAG pipeline guide", "metadata": {"statusCode": 200}},
            {"url": "https://a.test/1", "markdown": "Duplicate URL page", "metadata": {"statusCode": 200}},
            {"url": "https://a.test/bad", "markdown": "", "metadata": "not-a-dict"},
        ],
        "rewrites": [],
    }
    report = run_aeo_geo_embedding_pipeline(batch)
    assert report.rows_in == 3
    assert report.rows_indexed == 1
    assert report.duplicates_skipped == 1
    assert report.rows_rejected == 1
    assert report.rows_in == report.rows_indexed + report.duplicates_skipped + report.rows_rejected


def test_aeo_geo_boundary_max_chars():
    exact = "x" * 200
    too_long = "x" * 201
    batch = {
        "websiteUrl": "https://a.test",
        "targetQuery": "x",
        "pages": [
            {"url": "https://a.test/exact", "markdown": exact, "metadata": {}},
            {"url": "https://a.test/over", "markdown": too_long, "metadata": {}},
        ],
        "rewrites": [],
    }
    report = run_aeo_geo_embedding_pipeline(batch, max_markdown_chars=200)
    assert report.rows_indexed == 1
    assert report.rows_rejected == 1


def test_aeo_geo_dependency_failure_http_502():
    class _FailHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            self.send_response(502)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FailHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(AeoGeoClientError):
            fetch_aeo_crawl(f"http://127.0.0.1:{server.server_port}", "https://a.test/page")
    finally:
        server.shutdown()
        server.server_close()


def test_aeo_geo_example_cli_runs_end_to_end():
    example = Path(__file__).resolve().parent.parent / "integrations" / "aeo_geo" / "example.py"
    proc = subprocess.run([sys.executable, str(example)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "rows_in=4 rows_indexed=4" in proc.stdout
