"""Exercise the dashboard on a temporary loopback port."""

import hashlib
import json
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import dashboard
from common.navigation import PARENTS, TABS, with_navigation


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        server = dashboard.create_server(port=0, real_root=self.root, scientist_root=self.root)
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
        self.assertEqual(list(TABS), ["/real", "/property", "/hypothesis", "/hypothesis-v2",
                                     "/design", "/causal", "/scientist"])
        self.assertEqual(set(TABS) | set(PARENTS), set(dashboard.LIVE) | set(dashboard.REPORTS))
        for page in dashboard.LIVE:
            self.check_layout(page, self.get(page))
        for page in dashboard.REPORTS.copy():
            path = self.root / (page.replace("/", "-") + ".html")
            with patch.dict(dashboard.REPORTS, {page: path}):
                self.check_status(page, 404)
                path.write_text("보고서")
                self.assertEqual(self.get(page + "/"), "보고서")
                path.write_text('<header><nav aria-label="실험">이전 메뉴</nav></header><p>본문</p>')
                refreshed = self.get(page)
                self.assertIn('href="/scientist"', refreshed)
                self.assertNotIn('이전 메뉴', refreshed)
                self.assertIn('<p>본문</p>', refreshed)
        self.check_status("/api/campaigns", 404)

    def post(self, route, data):
        request = urllib.request.Request(
            self.base + route, data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as resp:
            return json.load(resp)

    def test_science_action_replay(self):
        for task in dashboard.TASKS:
            with self.subTest(task=task):
                path = "/api/" + task
                view = self.post(path, {})
                self.assertFalse(view["finished"])
                self.assertIsNone(view["score"])
                self.assertNotIn("truth", view["state"])
                policy = "cost_bo" if task == "design" else "info"
                first = self.post(path, {"command": "step", "policy": policy})
                self.assertEqual(len(first["actions"]), 1)
                manual = self.post(path, {"command": "step", "action": first["actions"][0]})
                self.assertEqual(first, manual)
                finish = self.post(path, {"command": "finish", "actions": first["actions"]})
                self.assertTrue(finish["finished"])
                self.assertIsNotNone(finish["score"])
                full = self.post(path, {"command": "run", "policy": policy})
                self.assertTrue(full["finished"])
                self.assertEqual(full, self.post(path, {"actions": full["actions"]}))
                self.assertEqual(view, self.post(path, {}))

    def test_film_recovery(self):
        path = "/api/recovery"
        cfg = {"film": {"id": 46, "method": "spin", "temperature": 115}, "seed": 0}
        view = self.post(path, cfg)
        self.assertIn("hours", view["state"]["history"][0]["samples"][0])
        self.assertNotIn("truth", view["state"])
        run = self.post(path, dict(cfg, command="run", policy="info"))
        self.assertEqual(run, self.post(path, dict(cfg, actions=run["actions"])))
        self.assertTrue(run["finished"])
        with self.assertRaises(urllib.error.HTTPError) as err:
            self.post(path, {"film": {"cause": "reagent"}})
        self.assertEqual(err.exception.code, 400)

    def test_comparison_matches_current_blind_summary(self):
        summary = self.root / "summary.json"
        summary.write_text(json.dumps({"blind": True}))
        digest = hashlib.sha256(summary.read_bytes()).hexdigest()
        paired = {"summary_sha256": digest, "rows": []}
        (self.root / "comparison.json").write_text(json.dumps(paired))
        url = "/api/scientist/summary"
        self.assertEqual(json.loads(self.get(url))["comparison"], paired)
        summary.write_text(json.dumps({"blind": True, "seeds": 3}))
        self.assertNotIn("comparison", json.loads(self.get(url)))

    def test_science_validation_and_summary(self):
        invalid = [
            {"actions": [None]}, {"command": "step", "action": {"id": 1, "temp": 500}},
            {"command": "finish", "action": {}}, {"budget": 10}, {"seed": False},
            {"policy": "codex"}, {"method": "spin", "actions": [{"id": 7, "temp": 100}]},
            {"actions": [{"id": 2, "temp": 140}] * 2}, {"score": {"hit": True}},
            {"history": []}, {"actions": [{}]*189}, [],
        ]
        for body in invalid:
            with self.subTest(body=body), self.assertRaises(urllib.error.HTTPError) as err:
                self.post("/api/design", body)
            self.assertEqual(err.exception.code, 400)
        self.check_status("/api/design/summary", 404)
        data = {"tasks": {"design": {"budget": 120, "rows": []}}}
        (self.root / "summary.json").write_text(json.dumps(data))
        self.assertEqual(json.loads(self.get("/api/scientist/summary")), data)
        self.assertEqual(json.loads(self.get("/api/design/summary")), data["tasks"]["design"])
        self.check_status("/api/causal/summary", 404)

    def check_layout(self, page, html):
        nav = html.split("<nav ", 1)[1].split("</nav>", 1)[0]
        self.assertEqual(re.findall(r'<a href="([^"]+)"', nav), list(TABS))
        self.assertEqual(nav.count("aria-current="), 1)
        parent = PARENTS.get(page, page)
        state = "location" if page in PARENTS else "page"
        self.assertIn(f'href="{parent}" aria-current="{state}"', nav)
        self.assertNotIn("__LAYOUT__", html)
        body = html.split("<main>", 1)[1].split("</main>", 1)[0]
        for child, owner in PARENTS.items():
            if page == owner:
                self.assertIn(f'href="{child}"', body)
            elif page == child:
                self.assertIn(f'href="{owner}"', body)
            else:
                self.assertNotIn(f'href="{child}"', body)

    def test_report_templates(self):
        labs = dashboard.ROOT / "labs"
        for page, template in {
            "/property": "02_property/report.html",
            "/property/spatial": "02_property/spatial.html",
            "/hypothesis": "03_hypothesis/report.html",
            "/hypothesis-v2": "04_hypothesis_v2/report.html",
        }.items():
            with self.subTest(page=page):
                self.check_layout(page, with_navigation((labs / template).read_text(), page))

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
