"""Local reports and stateless lab simulations. No remote inference endpoints."""

import argparse
import hashlib
import json
import sys
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from common.artifacts import OUTPUTS, ROOT
from common.navigation import refresh_navigation, with_navigation
from common.sdl import TASKS
from common.sdl import simulate as simulate_task

REAL_DIR = ROOT / "labs" / "01_real_sdl"
sys.path.insert(0, str(REAL_DIR))
from compare import dashboard_data
from process_lab import MODEL_VERSION, STAGES, Process, simulate
from replay import load

sys.path.pop(0)

LIVE = {"/real": REAL_DIR / "dashboard.html", "/real/lab": REAL_DIR / "lab.html"}
LIVE.update({
    "/design": ROOT / "labs/05_design/dashboard.html",
    "/causal": ROOT / "labs/06_causal/dashboard.html",
    "/scientist": ROOT / "labs/07_scientist/dashboard.html",
    "/scientist/lab": ROOT / "labs/07_scientist/labs.html",
})
REPORTS = {
    "/property": OUTPUTS / "property/pilot/report.html",
    "/property/spatial": OUTPUTS / "property/spatial/report.html",
    "/hypothesis": OUTPUTS / "hypothesis/report.html",
    "/hypothesis-v2": OUTPUTS / "hypothesis_v2/report.html",
}


def lab_state(query):
    params = dict(urllib.parse.parse_qsl(query, strict_parsing=True))
    method = params.pop("method")
    sample_id = int(params.pop("id"))
    stage = params.pop("stage")
    version = params.pop("version", MODEL_VERSION)
    process = Process(method, **{key: int(value) for key, value in params.items()})
    if not 1 <= sample_id <= 64 or stage not in STAGES:
        raise ValueError("Invalid experiment")
    pool, target = load(method)
    return simulate(
        pool.recipe[sample_id - 1], target[sample_id - 1], sample_id, process, stage, version=version
    )


def comparison(root, mode):
    directories = {"joint": root / "joint", "fixed": root / "simulated"}
    available = [
        k
        for k, folder in directories.items()
        if all((folder / f"{name}_bo.jsonl").is_file() for name in ("spin", "drop"))
    ]
    directory = directories[mode or next(iter(available), "joint")]
    try:
        results = dashboard_data(directory)
    except FileNotFoundError:
        results = dashboard_data(directory, providers=())
    return dict(results, availableModes=available)


def create_server(host="127.0.0.1", port=8765, real_root=OUTPUTS / "real_sdl",
                  scientist_root=OUTPUTS / "scientist"):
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
                path = "/real"
            if path in LIVE:
                return self.send(with_navigation(LIVE[path].read_text(encoding="utf-8"), path))
            if path in REPORTS:
                try:
                    return self.send(refresh_navigation(REPORTS[path].read_text(encoding="utf-8"), path))
                except FileNotFoundError:
                    return self.send(
                        {"error": "보고서가 없습니다. README.md의 재생 명령을 확인하세요."},
                        HTTPStatus.NOT_FOUND,
                    )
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
            if path == "/api/real/lab":
                try:
                    return self.send(lab_state(parsed.query))
                except (TypeError, KeyError, ValueError):
                    return self.send(
                        {"error": "공정 조건이나 조성 번호를 확인하세요."}, HTTPStatus.BAD_REQUEST
                    )
            if path == "/api/real":
                mode = urllib.parse.parse_qs(parsed.query).get("mode", [None])[0]
                if mode not in (None, "fixed", "joint"):
                    return self.send({"error": "알 수 없는 공정 모드입니다."}, HTTPStatus.BAD_REQUEST)
                try:
                    return self.send(comparison(real_root, mode))
                except FileNotFoundError:
                    return self.send(
                        {"error": "비교에 필요한 실험 결과가 아직 없습니다."}, HTTPStatus.NOT_FOUND
                    )
                except (ValueError, KeyError, IndexError, TypeError):
                    return self.send(
                        {"error": "결과 형식이나 실험 조건이 일치하지 않습니다."}, HTTPStatus.CONFLICT
                    )
            self.send({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-root", type=Path, default=OUTPUTS / "real_sdl")
    parser.add_argument("--scientist-root", type=Path, default=OUTPUTS / "scientist")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with create_server(args.host, args.port, args.real_root, args.scientist_root) as server:
        print(f"SDL Dashboard http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
