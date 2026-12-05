"""Standard-library HTTP server for the Valuation Studio (no framework, no extra dependency)."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from illiquidiq.ui.page import PAGE
from illiquidiq.ui.service import Studio, UserError

MAX_BODY = 64 * 1024


def make_handler(studio: Studio) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # keep the console clean
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj, separators=(",", ":")).encode(), "application/json")

        def _handle(self, fn: Any) -> None:
            try:
                self._json(200, fn())
            except UserError as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:  # never leak a stack trace to the browser
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self) -> None:
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif u.path == "/report" and studio.out_dir and (studio.out_dir / "report.html").exists():
                self._send(200, (studio.out_dir / "report.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/meta":
                self._handle(studio.meta)
            elif u.path == "/api/value":
                self._handle(lambda: studio.value(q.get("isin", ""), q.get("as_of", "")))
            elif u.path == "/api/history":
                self._handle(lambda: studio.history(q.get("isin", "")))
            elif u.path == "/api/whatif":
                self._handle(
                    lambda: studio.whatif(
                        q.get("isin", ""),
                        q.get("as_of", ""),
                        _num(q.get("base")),
                        _num(q.get("shock")),
                        q.get("settle", ""),
                    )
                )
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/new_bond":
                self._json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                self._json(413, {"error": "request too large"})
                return
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                self._json(400, {"error": "body is not valid JSON"})
                return
            self._handle(lambda: studio.new_bond(body))

    return Handler


def _num(v: str | None) -> float:
    try:
        return float(v if v is not None else "")
    except ValueError as exc:
        raise UserError("base and shock must be numbers") from exc


def serve(studio: Studio, host: str, port: int) -> None:  # pragma: no cover - blocking loop
    httpd = ThreadingHTTPServer((host, port), make_handler(studio))
    print(
        f"Valuation Studio running at http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}  (Ctrl+C to stop)"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
