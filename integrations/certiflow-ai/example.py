"""End-to-end runnable example combining entity-embed-eval with certiflow-ai HTTP interface."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_SPEC = importlib.util.spec_from_file_location("certiflow_ai_adapter", Path(__file__).with_name("adapter.py"))
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["certiflow_ai_adapter"] = _MOD
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(_MOD)


class _LocalVerifyHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        reasons = []
        if body.get("contains_pii"):
            reasons.append("PII_EXPOSURE_BLOCKED")
        if body.get("jurisdiction") == "RESTRICTED":
            reasons.append("JURISDICTION_RESTRICTED")
        if not body.get("controls"):
            reasons.append("MISSING_CONTROLS")
        reply = json.dumps({"compliant": len(reasons) == 0, "reasons": reasons}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-url", default="", help="Optional running certiflow-ai /api/verify/compliance endpoint")
    args = ap.parse_args()

    rows = json.loads((Path(__file__).with_name("fixtures") / "cases.json").read_text(encoding="utf-8"))
    baseline = _MOD.evaluate_governed_batch(rows, threshold=0.0, calibrated=False, enforce_governance=False)

    server = None
    verify_url = args.verify_url
    if not verify_url:
        server = HTTPServer(("127.0.0.1", 0), _LocalVerifyHandler)
        port = server.server_address[1]
        verify_url = f"http://127.0.0.1:{port}/api/verify/compliance"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
    try:
        governed = _MOD.evaluate_governed_batch(
            rows,
            threshold=0.55,
            calibrated=True,
            enforce_governance=True,
            verify_url=verify_url,
        )
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

    print(
        f"baseline={baseline['matched_expected']}/{baseline['total']} -> "
        f"governed={governed['matched_expected']}/{governed['total']} "
        f"approved={governed['approved']} rejected={governed['rejected']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
