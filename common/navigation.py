"""Shared layout for the live dashboard and standalone reports."""

from pathlib import Path

TABS = {
    "/real": "01 박막",
    "/property": "02 물성",
    "/hypothesis": "03 가설",
    "/hypothesis-v2": "04 가설 2.0",
    "/design": "05 실험 설계",
    "/causal": "06 인과 발견",
    "/scientist": "07 AI Scientist",
}
PARENTS = {"/real/lab": "/real", "/property/spatial": "/property",
           "/scientist/lab": "/scientist"}
LAYOUT = Path(__file__).with_name("dashboard.css")
BRAND = """<div class="brand">
<svg width="29" height="32" viewBox="0 0 32 36" fill="none" stroke="#7de2c4" stroke-width="1.8" aria-hidden="true">
<path d="M16 2 30 10v16l-14 8-14-8V10zM2 10l14 8 14-8M16 18v16M16 2v8l7 4M2 26l7-4v-8"/>
<circle cx="16" cy="18" r="3" fill="#7de2c4"/></svg><span>SDL Lab</span></div>"""


def with_navigation(html: str, current: str) -> str:
    parent = PARENTS.get(current, current)
    if parent not in TABS or html.count("__NAV__") != 1 or html.count("__LAYOUT__") != 1:
        raise ValueError(f"Invalid dashboard template for {current}")
    links = []
    for route, label in TABS.items():
        state = "page" if current == route else "location"
        active = f' aria-current="{state}"' if parent == route else ""
        links.append(f'<a href="{route}"{active}>{label}</a>')
    header = f'<header><nav aria-label="실험">{BRAND}{"".join(links)}</nav></header>'
    return html.replace("__LAYOUT__", LAYOUT.read_text(encoding="utf-8")).replace("__NAV__", header)


def refresh_navigation(html: str, current: str) -> str:
    """Serve archived reports with the current navigation without changing files on disk."""
    start = html.find('<header><nav aria-label="실험">')
    end = html.find("</nav></header>", start)
    if start < 0 or end < 0:
        return html
    header = with_navigation("<style>__LAYOUT__</style>__NAV__", current)
    return html[:start] + header + html[end + len("</nav></header>"):]
