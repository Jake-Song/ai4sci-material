"""Local AI Scientist dashboard and stateless lab simulations. No remote inference endpoints."""

import argparse
import hashlib
import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from common.artifacts import OUTPUTS, ROOT
from common.navigation import with_navigation
from common.sdl import TASKS
from common.sdl import simulate as simulate_task

LIVE = {
    "/scientist": ROOT / "scientist/dashboard.html",
    "/scientist/lab": ROOT / "scientist/labs.html",
    "/design": ROOT / "scientist/design.html",
    "/causal": ROOT / "scientist/causal.html",
}


def create_server(host="127.0.0.1", port=8765, scientist_root=OUTPUTS / "scientist"):
    class Handler(BaseHTTPRequestHandler):
        def send(self, data, status=HTTPStatus.OK):
            html = isinstance(data, str)
            body = (data if html else json.dumps(data, ensure_ascii=False)).encode("utf-8")
            self.send_response(status)
            self.send_header(
                "Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8"
            )
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            if path not in {f"/api/{name}" for name in TASKS}:
                return self.send({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 32768 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected a short JSON request")
                payload = json.loads(self.rfile.read(length))
                result = simulate_task(path.split("/")[-1], payload)
            except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
                return self.send({"error": "예산, 실험 조건과 선택한 행동을 확인하세요."},
                                 HTTPStatus.BAD_REQUEST)
            return self.send(result)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.removesuffix("/")
            if path in ("", "/index.html"):
                path = "/scientist"
            if path in LIVE:
                return self.send(with_navigation(LIVE[path].read_text(encoding="utf-8"), path))
            if path in {f"/api/{task}/summary" for task in (*TASKS, "scientist")}:
                try:
                    raw = (scientist_root / "summary.json").read_bytes()
                    summary = json.loads(raw)
                    task = path.split("/")[2]
                    if task == "scientist" and summary.get("blind"):
                        comparison_path = scientist_root / "comparison.json"
                        if comparison_path.is_file():
                            paired = json.loads(comparison_path.read_text(encoding="utf-8"))
                            if paired["summary_sha256"] == hashlib.sha256(raw).hexdigest():
                                summary["comparison"] = paired
                    return self.send(summary if task == "scientist" else summary["tasks"][task])
                except (FileNotFoundError, KeyError):
                    return self.send({"error": "해당 벤치마크 결과가 없습니다."}, HTTPStatus.NOT_FOUND)
                except (TypeError, ValueError):
                    return self.send({"error": "결과 파일을 확인하세요."}, HTTPStatus.CONFLICT)
            self.send({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scientist-root", type=Path, default=OUTPUTS / "scientist")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with create_server(args.host, args.port, args.scientist_root) as server:
        print(f"AI Scientist Dashboard http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
