"""End-to-end runnable example combining entity-embed-eval and commerce-erp-sync."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import threading
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_SPEC = importlib.util.spec_from_file_location(
    "commerce_erp_sync_adapter", Path(__file__).with_name("adapter.py")
)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["commerce_erp_sync_adapter"] = _MOD
_SPEC.loader.exec_module(_MOD)


def start_local_commerce_stub() -> tuple[ThreadingHTTPServer, str]:
    """Start an in-process HTTP server matching commerce-erp-sync REST routes."""
    ledger: Dict[str, Dict[str, Any]] = {}

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            prefix = "/api/v1/affiliate/creators/"
            if self.path.startswith(prefix) and self.path.endswith("/summary"):
                cid = self.path[len(prefix) : -len("/summary")]
                info = ledger.get(cid, {"total_gmv": 0.0, "total_commission": 0.0, "events": 0})
                self._send_json(200, {"creator_id": cid, **info})
                return
            self._send_json(404, {"detail": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/v1/affiliate/sales":
                self._send_json(404, {"detail": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            cid = payload["creator_id"]
            gmv = float(payload["gross_merchandise_value"])
            rate = float(payload["base_commission_rate"])
            cur = ledger.setdefault(cid, {"total_gmv": 0.0, "total_commission": 0.0, "events": 0})
            cur["total_gmv"] = round(cur["total_gmv"] + gmv, 2)
            cur["total_commission"] = round(cur["total_commission"] + gmv * rate, 2)
            cur["events"] += 1
            self._send_json(200, {"settlement_id": f"settle-{payload['event_id']}", "creator_id": cid})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://{host}:{port}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commerce-url", default="", help="Optional running commerce-erp-sync URL")
    args = parser.parse_args()

    rows = json.loads((ROOT / "tests" / "fixtures" / "commerce_erp_sync_cases.json").read_text(encoding="utf-8"))
    server = None
    url = args.commerce_url.strip()
    if not url:
        server, url = start_local_commerce_stub()

    try:
        baseline = _MOD.sync_qualified_creator_sales(rows, base_url=url, min_similarity=0.0, calibrated=False)
        gated = _MOD.sync_qualified_creator_sales(rows, base_url=url, min_similarity=0.50, calibrated=True)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

    print(
        f"baseline={baseline.matched_expected}/{baseline.rows_in} -> "
        f"gated={gated.matched_expected}/{gated.rows_in} "
        f"qualified={gated.rows_qualified} rejected={gated.rows_rejected} "
        f"settled_minor_total={gated.settled_minor_total} elapsed_ms={gated.elapsed_ms}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
