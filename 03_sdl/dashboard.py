"""Zero-dependency local web dashboard for monitoring 03_sdl campaigns in real time.

Displays campaign progress, reagent inventory, ternary exploration plot, drift/calibration
timeline, and per-step hypotheses, rationales, risks, safety verdicts, and LLM trace metadata.

Usage:
    .venv/bin/python 03_sdl/dashboard.py --root outputs/sdl --port 8765
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from benchmark import _build_ternary_field
from lab import SYSTEMS, estimate_system_optimum
from llm_agent import CLI_MODEL_PRESETS
from orchestrator import summarize_campaign
from schema import Observation

ROOT_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = ROOT_DIR / "dashboard.html"
REAL_DIR = ROOT_DIR.parent / "04_real_sdl"
PROPERTY_REPORT = ROOT_DIR.parent / "outputs" / "property" / "pilot" / "report.html"
SPATIAL_REPORT = ROOT_DIR.parent / "outputs" / "property" / "spatial" / "report.html"
HYPOTHESIS_REPORT = ROOT_DIR.parent / "outputs" / "hypothesis" / "report.html"
sys.path.insert(0, str(REAL_DIR))
from compare import dashboard_data
from process_lab import MODEL_VERSION, Process, STAGES, simulate
from replay import load as load_real_pool
sys.path.pop(0)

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
        executed_count = len(ok_vals) + failed_count
        valid_yield = (len(ok_vals) / executed_count) if executed_count else 0.0
        items.append({
            "id": rel_id,
            "planner": meta.get("planner", "unknown"),
            "system": lab_state.get("system_key", "search"),
            "seed": lab_state.get("seed"),
            "steps": len(ledger_rows),
            "ok_count": len(ok_vals),
            "failed_count": failed_count,
            "valid_yield": round(valid_yield, 6),
            "budget_spent": round(budget_spent, 2),
            "budget_total": round(budget_total, 2),
            "best_measured": round(max(ok_vals), 4) if ok_vals else None,
            "recommended_true_value": rec_true,
            "finished": finished,
            "has_llm_trace": (cand / "llm_trace.jsonl").exists(),
            "mtime": mtime,
        })

    items.sort(
        key=lambda item: (
            item["valid_yield"],
            item["recommended_true_value"] if item["recommended_true_value"] is not None else -1.0,
            item["best_measured"] if item["best_measured"] is not None else -1.0,
            item["mtime"],
        ),
        reverse=True,
    )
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


def launch_campaign_process(root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Spawn a new SDL campaign subprocess in the background under `root`."""
    provider = str(payload.get("provider", "agy"))
    if provider not in CLI_MODEL_PRESETS:
        raise ValueError(f"Unsupported provider {provider!r}. Choose from {list(CLI_MODEL_PRESETS)}")
    mode = str(payload.get("mode", "gnn_bo"))
    if mode not in ("gnn_bo", "hybrid"):
        raise ValueError("mode must be 'gnn_bo' (BO decision + LLM hypothesis) or 'hybrid' (LLM decision)")
    effort = str(payload.get("effort", CLI_MODEL_PRESETS[provider]["effort"]))
    if effort not in ("none", "low", "medium", "high", "xhigh", "max"):
        raise ValueError(f"Unsupported effort: {effort!r}")
    system_key = str(payload.get("system", "search"))
    if system_key not in SYSTEMS:
        raise ValueError(f"Unsupported system: {system_key!r}")
    budget = float(payload.get("budget", 25.0))
    if not (4.0 <= budget <= 120.0):
        raise ValueError("budget must be between 4 and 120")
    seed = int(payload.get("seed", 42))
    if payload.get("model"):
        model = str(payload["model"])
    elif provider == "agy" and effort in ("low", "medium", "high", "xhigh"):
        model = f"gemini-4-neon-{effort}"
    else:
        model = CLI_MODEL_PRESETS[provider]["model"]

    stamp = time.strftime("%H%M%S")
    prefix = "gnn_bo" if mode == "gnn_bo" else "hybrid"
    sweep_id = f"effort_{effort}"
    cid = f"{sweep_id}/{prefix}_{provider}_{effort}_s{seed}_{stamp}"
    out_dir = (root.resolve() / cid).resolve()
    if not out_dir.is_relative_to(root.resolve()):
        raise ValueError("Invalid output path")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    names = _load_sweep_names(root)
    if sweep_id not in names:
        names[sweep_id] = f"effort {effort}"
        _save_sweep_names(root, names)

    if mode == "gnn_bo":
        cmd = [
            sys.executable,
            str(ROOT_DIR / "orchestrator.py"),
            "run",
            str(out_dir),
            "--planner",
            "gnn_bo",
            "--hypothesis-provider",
            provider,
            "--model",
            model,
            "--effort",
            effort,
            "--system",
            system_key,
            "--seed",
            str(seed),
            "--budget",
            str(budget),
        ]
    else:
        cmd = [
            sys.executable,
            str(ROOT_DIR / "llm_agent.py"),
            str(out_dir),
            "--provider",
            provider,
            "--model",
            model,
            "--effort",
            effort,
            "--system",
            system_key,
            "--seed",
            str(seed),
            "--budget",
            str(budget),
        ]

    root.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / f".{out_dir.name}.log"
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    return {
        "id": cid,
        "pid": proc.pid,
        "provider": provider,
        "model": model,
        "effort": effort,
        "mode": mode,
        "system": system_key,
        "budget": budget,
        "seed": seed,
    }


def _load_sweep_names(root: Path) -> dict[str, str]:
    meta_path = root.resolve() / "sweeps.json"
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_sweep_names(root: Path, names: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root.resolve() / "sweeps.json").write_text(
        json.dumps(names, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def discover_sweeps(root: Path, campaigns: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Group campaigns by their top-level sweep directory under `root`."""
    items = discover_campaigns(root) if campaigns is None else campaigns
    custom_names = _load_sweep_names(root)
    groups: dict[str, list[dict[str, Any]]] = {}

    for item in items:
        cid = str(item["id"])
        parts = Path(cid).parts
        sweep_id = parts[0] if len(parts) > 1 else "_default"
        groups.setdefault(sweep_id, []).append(item)

    sweeps: list[dict[str, Any]] = []
    for sweep_id, members in groups.items():
        default_name = "기타 실험" if sweep_id == "_default" else sweep_id.replace("_", " ")
        name = custom_names.get(sweep_id, default_name)
        done_count = sum(1 for m in members if m["finished"])
        best_true_vals = [float(m["recommended_true_value"]) for m in members if m["recommended_true_value"] is not None]
        best_yield = max((float(m["valid_yield"]) for m in members), default=0.0)
        sweeps.append({
            "sweep_id": sweep_id,
            "name": name,
            "count": len(members),
            "done_count": done_count,
            "running_count": len(members) - done_count,
            "best_true": round(max(best_true_vals), 4) if best_true_vals else None,
            "best_yield": round(best_yield, 6),
            "deletable": sweep_id != "_default",
            "campaigns": members,
        })

    sweeps.sort(key=lambda s: (s["sweep_id"] == "_default", s["name"].lower()))
    return sweeps


def rename_sweep(root: Path, sweep_id: str, new_name: str) -> dict[str, str]:
    """Update the display name of a sweep in `sweeps.json`."""
    cleaned = new_name.strip()
    if not sweep_id or not cleaned:
        raise ValueError("sweep_id and non-empty name are required")
    if len(cleaned) > 80:
        raise ValueError("Sweep name must be <= 80 characters")
    if sweep_id != "_default":
        root_resolved = root.resolve()
        target = (root_resolved / sweep_id).resolve()
        if target == root_resolved or not target.is_relative_to(root_resolved) or not target.is_dir():
            raise FileNotFoundError(f"Sweep not found: {sweep_id}")
    names = _load_sweep_names(root)
    names[sweep_id] = cleaned
    _save_sweep_names(root, names)
    return {"sweep_id": sweep_id, "name": cleaned}


def delete_sweep_dir(root: Path, sweep_id: str) -> str:
    """Safely delete an entire sweep directory (and its metadata entry) inside `root`."""
    if not sweep_id or sweep_id in (".", "_default"):
        raise ValueError("Cannot delete default or root directory")
    root_resolved = root.resolve()
    target = (root_resolved / sweep_id).resolve()
    if target == root_resolved or not target.is_relative_to(root_resolved):
        raise ValueError("Invalid sweep path outside root")
    if not target.is_dir():
        raise FileNotFoundError(f"Sweep not found: {sweep_id}")
    shutil.rmtree(target)
    names = _load_sweep_names(root)
    if sweep_id in names:
        names.pop(sweep_id, None)
        _save_sweep_names(root, names)
    return sweep_id


def delete_campaign_dir(root: Path, campaign_id: str) -> str:
    """Safely delete one SDL campaign directory inside `root`."""
    if not campaign_id or campaign_id == ".":
        raise ValueError("Cannot delete root directory")
    root_resolved = root.resolve()
    target = (root_resolved / campaign_id).resolve()
    if target == root_resolved or not target.is_relative_to(root_resolved):
        raise ValueError("Invalid campaign path outside root")
    if not (target / "state.json").exists():
        raise FileNotFoundError(f"Campaign not found: {campaign_id}")
    shutil.rmtree(target)
    log_path = root_resolved / f".{target.name}.log"
    if log_path.exists():
        log_path.unlink(missing_ok=True)
    return campaign_id


def make_handler(root: Path, real_root: Path) -> type[BaseHTTPRequestHandler]:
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
            reports = {"/property": PROPERTY_REPORT, "/property/spatial": SPATIAL_REPORT,
                       "/hypothesis": HYPOTHESIS_REPORT}
            report = reports.get(parsed.path.removesuffix("/"))
            if report is not None:
                if report.is_file():
                    self._send_html(report.read_text(encoding="utf-8"))
                else:
                    section = "06_hypothesis" if report == HYPOTHESIS_REPORT else "05_property"
                    self._send_json({"error": f"보고서가 없습니다. {section}/README.md의 실행 방법을 확인하세요."},
                                    HTTPStatus.NOT_FOUND)
                return
            if parsed.path in ("/real", "/real/"):
                self._send_html((REAL_DIR / "dashboard.html").read_text(encoding="utf-8"))
                return
            if parsed.path == "/real/lab":
                self._send_html((REAL_DIR / "lab.html").read_text(encoding="utf-8"))
                return
            if parsed.path == "/api/real/lab":
                try:
                    params = dict(urllib.parse.parse_qsl(parsed.query, strict_parsing=True))
                    method = params.pop("method")
                    sample_id = int(params.pop("id"))
                    stage = params.pop("stage")
                    version = params.pop("version", MODEL_VERSION)
                    process = Process(method, **{key: int(value) for key, value in params.items()})
                    if not 1 <= sample_id <= 64 or stage not in STAGES:
                        raise ValueError("Invalid experiment")
                    pool, target = load_real_pool(method)
                    state = simulate(pool.recipe[sample_id-1], target[sample_id-1], sample_id, process,
                                     stage, version=version)
                except (TypeError, KeyError, ValueError):
                    self._send_json({"error": "공정 조건이나 조성 번호를 확인하세요."}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(state)
                return
            if parsed.path == "/api/real":
                try:
                    directories = {"joint": real_root / "joint", "fixed": real_root / "simulated"}
                    available = [mode for mode, folder in directories.items()
                                 if all((folder / f"{name}_bo.jsonl").is_file() for name in ("spin", "drop"))]
                    requested = urllib.parse.parse_qs(parsed.query).get("mode")
                    mode = requested[0] if requested else next(iter(available), "joint")
                    if mode not in directories:
                        self._send_json({"error": "알 수 없는 공정 모드입니다."}, HTTPStatus.BAD_REQUEST)
                        return
                    directory = directories[mode]
                    try:
                        results = dashboard_data(directory)
                    except FileNotFoundError:
                        results = dashboard_data(directory, providers=())
                    results["availableModes"] = available
                    self._send_json(results)
                except FileNotFoundError:
                    self._send_json({"error": "비교에 필요한 실험 결과가 아직 없습니다."}, HTTPStatus.NOT_FOUND)
                except (ValueError, KeyError, IndexError, TypeError):
                    self._send_json({"error": "결과 형식이나 실험 조건이 일치하지 않습니다."}, HTTPStatus.CONFLICT)
                return
            if parsed.path == "/api/presets":
                self._send_json({"presets": CLI_MODEL_PRESETS, "systems": list(SYSTEMS)})
                return
            if parsed.path == "/api/campaigns":
                campaigns = discover_campaigns(root)
                self._send_json({
                    "root": str(root.resolve()),
                    "campaigns": campaigns,
                    "sweeps": discover_sweeps(root, campaigns),
                })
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

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/launch":
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(raw)
                launched = launch_campaign_process(root, payload)
            except (ValueError, json.JSONDecodeError) as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(launched, status=HTTPStatus.ACCEPTED)

        def do_PATCH(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/sweep":
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(raw)
                updated = rename_sweep(root, str(payload.get("sweep_id", "")), str(payload.get("name", "")))
            except (ValueError, json.JSONDecodeError) as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
                return
            except FileNotFoundError as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(updated)

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            params = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/api/sweep":
                sid = (params.get("id") or [""])[0]
                try:
                    deleted = delete_sweep_dir(root, sid)
                except ValueError as err:
                    self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
                    return
                except FileNotFoundError as err:
                    self._send_json({"error": str(err)}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"deleted": deleted})
                return
            if parsed.path != "/api/campaign":
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            cid = (params.get("id") or [""])[0]
            try:
                deleted = delete_campaign_dir(root, cid)
            except ValueError as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
                return
            except FileNotFoundError as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({"deleted": deleted})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def create_server(root: Path, host: str = "127.0.0.1", port: int = 8765,
                  real_root: Path = Path("outputs/real_sdl")) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(root, real_root))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Local real-time web dashboard for 03_sdl campaigns")
    parser.add_argument("--root", type=Path, default=Path("outputs/sdl"), help="Directory containing SDL campaigns")
    parser.add_argument("--real-root", type=Path, default=Path("outputs/real_sdl"), help="04_real_sdl results")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    server = create_server(args.root, host=args.host, port=args.port, real_root=args.real_root)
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
