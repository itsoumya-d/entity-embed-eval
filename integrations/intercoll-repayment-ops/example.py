"""Runnable end-to-end fixture example combining entity-embed-eval and intercoll-repayment-ops."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("ee_repayment_ops_adapter", HERE / "adapter.py")
assert SPEC and SPEC.loader
_mod = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = _mod
SPEC.loader.exec_module(_mod)

SAMPLE_ACCOUNTS: List[Dict[str, Any]] = [
    {"id": "DM-1042", "name": "A. Taylor", "hardship": "None"},
    {"id": "DM-2087", "name": "M. Singh", "hardship": "FinancialHardship"},
    {"id": "DM-3311", "name": "J. Walker", "hardship": "BreathingSpace"},
]


def make_handler(accounts: List[Dict[str, Any]] | None = None):
    data = SAMPLE_ACCOUNTS if accounts is None else accounts

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, body: Any) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path == "/api/accounts":
                self._send(200, data)
            elif self.path == "/api/audit":
                self._send(200, [{"accountId": "DM-2087", "event": "hardship.flagged"}])
            else:
                self._send(404, {"error": "not found"})

    return Handler


def main() -> None:
    server = HTTPServer(("127.0.0.1", 0), make_handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = _mod.RepaymentOpsEntityClient(f"http://127.0.0.1:{server.server_port}")
        accounts = client.fetch_accounts()
        report = _mod.evaluate_entity_fixtures(HERE / "fixtures" / "eval_cases.json", accounts)
        print(json.dumps(report, indent=2))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
