"""Deterministic result files and offline reports shared by the experiments."""

import json
from pathlib import Path

from .navigation import with_navigation

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_json(path: Path, data: object) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def write_report(output: Path, html: str, data: dict, route: str) -> None:
    """Embed a single JSON payload without allowing it to terminate the script tag."""
    if html.count("__STUDY__") != 1:
        raise ValueError("Expected a single report payload")
    html = with_navigation(html, route)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    write_text(output / "report.html", html.replace("__STUDY__", payload.replace("<", "\\u003c")))
