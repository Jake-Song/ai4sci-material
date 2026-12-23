"""Standalone HTML report generator for 03_sdl benchmark outputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_report(benchmark_data: dict[str, Any], out_path: Path) -> None:
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(benchmark_data, separators=(",", ":"), ensure_ascii=False)
    html = template.replace("__SDL_DATA__", payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
