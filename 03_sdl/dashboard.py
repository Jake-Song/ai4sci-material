"""Zero-dependency local web dashboard for monitoring 03_sdl campaigns in real time.

Displays campaign progress, reagent inventory, ternary exploration plot, drift/calibration
timeline, and per-step hypotheses, rationales, risks, safety verdicts, and LLM trace metadata.

Usage:
    .venv/bin/python 03_sdl/dashboard.py --root outputs/sdl --port 8765
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from benchmark import _build_ternary_field
from lab import SYSTEMS, estimate_system_optimum
from orchestrator import summarize_campaign
from schema import Observation

ROOT_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = ROOT_DIR / "dashboard.html"

_SYSTEM_FIELD_CACHE: dict[str, dict[str, Any]] = {}


def _get_system_field(system_key: str) -> dict[str, Any]:
    if system_key not in _SYSTEM_FIELD_CACHE:
        system = SYSTEMS[system_key]
        opt_val, opt_rec = estimate_system_optimum(system, grid_n=31)
        _SYSTEM_FIELD_CACHE[system_key] = {
            "system_name": system.name,
            "system_optimum": round(opt_val, 6),
            "system_optimum_recipe": opt_rec.to_dict(),
            "ternary_field": _build_ternary_field(system_key, opt_rec, resolution=38),
        }
    return _SYSTEM_FIELD_CACHE[system_key]


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # Tolerate a partially flushed line while a campaign is actively writing.
            continue
    return rows


def discover_campaigns(root: Path) -> list[dict[str, Any]]:
    """Find all SDL campaign folders (containing state.json + ledger.jsonl) under root."""
    root = root.resolve()
    if not root.exists():
        return []

    candidates: list[Path] = []
    if (root / "state.json").exists() and (root / "ledger.jsonl").exists():
        candidates.append(root)
    else:
        for state_file in root.rglob("state.json"):
            cand = state_file.parent
            if (cand / "ledger.jsonl").exists():
                candidates.append(cand)

    items: list[dict[str, Any]] = []
    for cand in candidates:
        try:
            meta = json.loads((cand / "state.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        lab_state = meta.get("lab", {})
        ledger_rows = _read_jsonl_safe(cand / "ledger.jsonl")
        ok_vals = [
            float(r["measured_value"])
            for r in ledger_rows
            if r.get("action_kind") == "experiment" and r.get("status") == "OK" and r.get("measured_value") is not None
        ]
        failed_count = sum(
            1
            for r in ledger_rows
            if r.get("action_kind") == "experiment" and r.get("status") not in ("OK", "SAFETY_REJECTED")
        )
        budget_total = float(lab_state.get("budget_total", 0.0))
        budget_spent = float(lab_state.get("budget_spent", 0.0))
        budget_rem = max(0.0, budget_total - budget_spent)
        summary_path = cand / "summary.json"
        finished = summary_path.exists() or budget_rem < 1.0 - 1e-9
        rec_true = None
        if summary_path.exists():
            try:
                rec_true = json.loads(summary_path.read_text(encoding="utf-8")).get("recommended_true_value")
            except (OSError, json.JSONDecodeError):
                rec_true = None

        rel_id = "." if cand == root else str(cand.relative_to(root))
        mtime = max(
            (cand / "ledger.jsonl").stat().st_mtime,
            (cand / "state.json").stat().st_mtime,
        )
        items.append({
            "id": rel_id,
            "planner": meta.get("planner", "unknown"),
            "system": lab_state.get("system_key", "search"),
            "seed": lab_state.get("seed"),
            "steps": len(ledger_rows),
            "ok_count": len(ok_vals),
            "failed_count": failed_count,
            "budget_spent": round(budget_spent, 2),
            "budget_total": round(budget_total, 2),
            "best_measured": round(max(ok_vals), 4) if ok_vals else None,
            "recommended_true_value": rec_true,
            "finished": finished,
            "has_llm_trace": (cand / "llm_trace.jsonl").exists(),
            "mtime": mtime,
        })

    items.sort(key=lambda item: item["mtime"], reverse=True)
    return items


def _attach_llm_traces(
    ledger_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pair accepted llm_trace.jsonl entries (plus preceding retries) with ledger steps."""
    grouped: list[list[dict[str, Any]]] = []
    bucket: list[dict[str, Any]] = []
    for tr in trace_rows:
        bucket.append(tr)
        if tr.get("safety_ok") is True:
            grouped.append(bucket)
            bucket = []
    if bucket:
        grouped.append(bucket)

    enriched: list[dict[str, Any]] = []
    trace_idx = 0
    for row in ledger_rows:
        item = dict(row)
        if trace_idx < len(grouped):
            attempts = grouped[trace_idx]
            accepted = attempts[-1]
            item["llm_trace"] = {
                "provider": accepted.get("provider"),
                "attempts": len(attempts),
                "retries": max(0, len(attempts) - 1),
                "choice_mode": (accepted.get("decision") or {}).get("choice_mode"),
                "candidate_rank": (accepted.get("decision") or {}).get("candidate_rank"),
                "backend_meta": accepted.get("backend_meta"),
                "prior_violations": [
                    v for a in attempts[:-1] for v in (a.get("violations") or [])
                ],
            }
            trace_idx += 1
        else:
            item["llm_trace"] = None
        enriched.append(item)
    return enriched


def load_campaign_payload(root: Path, campaign_id: str, reveal_oracle: bool = False) -> dict[str, Any]:
    """Load complete dashboard payload for one campaign directory (with path traversal guard)."""
    root_resolved = root.resolve()
    target = (root_resolved if campaign_id == "." else (root_resolved / campaign_id)).resolve()
    if not (target == root_resolved or target.is_relative_to(root_resolved)):
        raise ValueError("Invalid campaign path outside root")
    if not (target / "state.json").exists():
        raise FileNotFoundError(f"Campaign not found: {campaign_id}")

    meta = json.loads((target / "state.json").read_text(encoding="utf-8"))
    lab_state = meta.get("lab", {})
    system_key = str(lab_state.get("system_key", "search"))
    planner_name = str(meta.get("planner", "unknown"))

    raw_rows = _read_jsonl_safe(target / "ledger.jsonl")
    trace_rows = _read_jsonl_safe(target / "llm_trace.jsonl")
    observations = [Observation.from_dict(r) for r in raw_rows]

    budget_total = float(lab_state.get("budget_total", 0.0))
    budget_spent = float(lab_state.get("budget_spent", 0.0))
    budget_rem = max(0.0, round(budget_total - budget_spent, 6))
    summary_path = target / "summary.json"
    finished = summary_path.exists() or budget_rem < 1.0 - 1e-9

    field_info = _get_system_field(system_key) if system_key in SYSTEMS else None
    summary: dict[str, Any] | None = None
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            summary = None
    if summary is None and observations and system_key in SYSTEMS and (reveal_oracle or finished):
        summary = summarize_campaign(
            observations,
            system_key=system_key,
            planner_name=planner_name,
            system_optimum=field_info["system_optimum"] if field_info else None,
        )

    # Strip oracle fields unless user explicitly enables oracle view
    visible_rows = [o.full_dict() if reveal_oracle else o.public_dict() for o in observations]
    enriched = _attach_llm_traces(visible_rows, trace_rows)

    public_summary = None
    if summary is not None:
        if reveal_oracle:
            public_summary = summary
        else:
            public_summary = {
                k: v
                for k, v in summary.items()
                if k not in ("system_optimum", "recommended_true_value", "true_best_visited",
                             "simple_regret", "false_optimum_gap", "max_true_drift", "cost_curve")
            }

    return {
        "id": campaign_id,
        "planner": planner_name,
        "system": system_key,
        "system_name": SYSTEMS[system_key].name if system_key in SYSTEMS else system_key,
        "seed": lab_state.get("seed"),
        "finished": finished,
        "reveal_oracle": reveal_oracle,
        "status": {
            "budget_total": budget_total,
            "budget_spent": round(budget_spent, 3),
            "budget_remaining": budget_rem,
            "inventory": lab_state.get("inventory", {}),
            "runs_since_calibration": lab_state.get("runs_since_calibration", 0),
            "total_experiments": lab_state.get("total_experiments", 0),
            "total_calibrations": lab_state.get("total_calibrations", 0),
            "last_calibration_offset": lab_state.get("last_calibration_offset"),
            "state": "DONE" if finished else "RUNNING",
        },
        "summary": public_summary,
        "observations": enriched,
        "oracle_field": field_info if reveal_oracle else None,
    }


def make_handler(root: Path) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_html(TEMPLATE_PATH.read_text(encoding="utf-8"))
                return
            if parsed.path == "/api/campaigns":
                self._send_json({"root": str(root.resolve()), "campaigns": discover_campaigns(root)})
                return
            if parsed.path == "/api/campaign":
                params = urllib.parse.parse_qs(parsed.query)
                cid = (params.get("id") or [""])[0]
                reveal = (params.get("reveal_oracle") or ["0"])[0] in ("1", "true", "yes")
                try:
                    payload = load_campaign_payload(root, cid, reveal_oracle=reveal)
                except ValueError as err:
                    self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
                    return
                except FileNotFoundError as err:
                    self._send_json({"error": str(err)}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(payload)
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def create_server(root: Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(root))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Local real-time web dashboard for 03_sdl campaigns")
    parser.add_argument("--root", type=Path, default=Path("outputs/sdl"), help="Directory containing SDL campaigns")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    server = create_server(args.root, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"SDL Dashboard running at {url} (watching {args.root.resolve()})", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
