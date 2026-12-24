"""Exercise the dashboard on a temporary loopback port."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import dashboard
from common.navigation import PAGES


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        server = dashboard.create_server(port=0, real_root=self.root)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"

    def get(self, route):
        with urllib.request.urlopen(self.base + route, timeout=5) as resp:
            return resp.read().decode("utf-8")

    def check_status(self, route, code):
        with self.assertRaises(urllib.error.HTTPError) as err:
            self.get(route)
        self.assertEqual(err.exception.code, code)

    def test_navigation_and_static_reports(self):
        self.assertEqual(self.get("/"), self.get("/real"))
        self.assertEqual(set(PAGES), set(dashboard.LIVE) | set(dashboard.REPORTS))
        for page in dashboard.LIVE:
            html = self.get(page)
            self.assertIn(f'href="{page}" aria-current="page"', html)
            for url in PAGES:
                self.assertIn(f'href="{url}"', html)
        for page in dashboard.REPORTS.copy():
            path = self.root / (page.replace("/", "-") + ".html")
            with patch.dict(dashboard.REPORTS, {page: path}):
                self.check_status(page, 404)
                path.write_text("보고서")
                self.assertEqual(self.get(page + "/"), "보고서")
        self.check_status("/api/campaigns", 404)

    def test_real_lab_and_comparison(self):
        url = "/api/real/lab?method=spin&id=46&stage="
        self.assertEqual(list(json.loads(self.get(url + "mix"))), ["mix"])
        self.assertGreater(json.loads(self.get(url + "age"))["age"]["hours"], 0)
        self.check_status(url + "coat&rpm=0", 400)
        self.check_status("/api/real?mode=unknown", 400)
        self.check_status("/api/real", 404)
        joint = self.root / "joint"
        joint.mkdir()
        for name in ("drop", "spin"):
            (joint / f"{name}_bo.jsonl").touch()
        with patch.object(dashboard, "dashboard_data", return_value={}) as read:
            self.assertEqual(json.loads(self.get("/api/real"))["availableModes"], ["joint"])
            read.assert_called_once_with(joint)
