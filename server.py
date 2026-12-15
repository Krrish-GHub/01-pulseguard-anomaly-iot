"""HTTP server for PulseGuard IoT Anomaly Detection."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ml_engine import SensorStreamDetector, generate_reading

ROOT = Path(__file__).resolve().parent
DETECTOR = SensorStreamDetector()
HISTORY = []


class PulseGuardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html = (ROOT / "web" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if parsed.path == "/api/history":
            self._send_json({"history": HISTORY[-40:]})
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw.decode("utf-8"))

        if parsed.path == "/api/tick":
            fault_mode = data.get("fault_mode", "normal")
            reading = data.get("reading") or generate_reading(fault_mode)
            result = DETECTOR.score_reading(reading)
            HISTORY.append(result)
            self._send_json(result)
            return

        if parsed.path == "/api/reset":
            DETECTOR.__init__()
            HISTORY.clear()
            self._send_json({"status": "reset"})
            return

        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    port = int(os.environ.get("PORT", "8001"))
    server = ThreadingHTTPServer(("127.0.0.1", port), PulseGuardHandler)
    print(f"PulseGuard running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
