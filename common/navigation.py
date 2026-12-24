"""One navigation menu for the live lab and archived reports."""

PAGES = {
    "/real": "04 박막",
    "/real/lab": "가상 실험실",
    "/property": "05 물성",
    "/property/spatial": "공간 구조",
    "/hypothesis": "06 가설",
}


def with_navigation(html: str, current: str) -> str:
    if current not in PAGES or html.count("__NAV__") != 1:
        raise ValueError(f"Invalid dashboard template for {current}")
    links = []
    for route, label in PAGES.items():
        active = ' aria-current="page"' if current == route else ""
        links.append(f'<a href="{route}"{active}>{label}</a>')
    return html.replace("__NAV__", "".join(links))
