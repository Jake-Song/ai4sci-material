import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

import benchmark
import dashboard
import gnn_prior
import lab as sdl_lab
import llm_agent
import orchestrator
import planners
import safety
import schema


class SafetyInterlockTests(unittest.TestCase):
    def setUp(self):
        self.status = schema.LabStatus(
            budget_total=20.0,
            budget_spent=0.0,
            inventory={"A": 1.0, "B": 1.0, "C": 1.0},
            runs_since_calibration=0,
            total_experiments=0,
            total_calibrations=0,
            last_calibration_offset=None,
        )

    def test_valid_recipe_passes(self):
        rec = schema.Recipe(0.4, 0.3, 0.3, 350.0, 45.0, "fast")
        verdict = safety.validate_action(schema.Action("experiment", rec), self.status)
        self.assertTrue(verdict.ok, verdict.violations)

    def test_simplex_and_bounds_rejected(self):
        bad_simplex = schema.Recipe(0.5, 0.5, 0.2, 300.0, 40.0)
        self.assertFalse(safety.validate_action(schema.Action("experiment", bad_simplex), self.status).ok)
        bad_temp = schema.Recipe(0.3, 0.3, 0.4, 650.0, 40.0)
        self.assertFalse(safety.validate_action(schema.Action("experiment", bad_temp), self.status).ok)
        bad_nan = schema.Recipe(float("nan"), 0.5, 0.5, 300.0, 40.0)
        self.assertFalse(safety.validate_action(schema.Action("experiment", bad_nan), self.status).ok)

    def test_hazard_rules_rejected(self):
        cases = [
            ("HAZARD_EXOTHERMIC", schema.Recipe(0.75, 0.15, 0.10, 500.0, 30.0)),
            ("HAZARD_VOLATILE_DECOMP", schema.Recipe(0.10, 0.70, 0.20, 540.0, 75.0)),
            ("HAZARD_MIN_BINDER", schema.Recipe(0.50, 0.47, 0.03, 520.0, 30.0)),
        ]
        for code, rec in cases:
            with self.subTest(code):
                verdict = safety.validate_action(schema.Action("experiment", rec), self.status)
                self.assertFalse(verdict.ok)
                self.assertTrue(any(code in v for v in verdict.violations), verdict.violations)

    def test_budget_and_inventory_enforced(self):
        low_budget = schema.LabStatus(
            budget_total=3.0, budget_spent=0.0, inventory={"A": 0.2, "B": 1.0, "C": 1.0},
            runs_since_calibration=0, total_experiments=0, total_calibrations=0,
            last_calibration_offset=None,
        )
        rec = schema.Recipe(0.5, 0.25, 0.25, 300.0, 40.0, "precise")
        verdict = safety.validate_action(schema.Action("experiment", rec), low_budget)
        self.assertFalse(verdict.ok)
        self.assertTrue(any("BUDGET_EXCEEDED" in v for v in verdict.violations))
        self.assertTrue(any("REAGENT_DEPLETED" in v for v in verdict.violations))


class VirtualLabTests(unittest.TestCase):
    def test_reproducibility_and_state_roundtrip(self):
        rec = schema.Recipe(0.45, 0.28, 0.27, 380.0, 50.0, "fast")
        lab1 = sdl_lab.VirtualLab("search", seed=7)
        lab2 = sdl_lab.VirtualLab("search", seed=7)
        r1 = lab1.execute_experiment(rec)
        r2 = lab2.execute_experiment(rec)
        self.assertEqual(r1, r2)

        restored = sdl_lab.VirtualLab.from_state(lab1.to_state())
        self.assertEqual(lab1.execute_experiment(rec), restored.execute_experiment(rec))

    def test_drift_accumulates_and_calibration_resets(self):
        rec = schema.Recipe(0.45, 0.28, 0.27, 380.0, 50.0, "fast")
        lab = sdl_lab.VirtualLab("search", seed=11, enable_failures=False)
        for _ in range(7):
            lab.execute_experiment(rec)
        self.assertGreater(lab.current_drift, 0.05)
        cal = lab.calibrate()
        self.assertEqual(cal.status, "CALIBRATED")
        self.assertGreater(cal.calibration_offset_measured, 0.04)
        self.assertEqual(lab.current_drift, 0.0)
        self.assertEqual(lab.runs_since_calibration, 0)

    def test_failure_modes_trigger_in_failure_zones(self):
        # Incomplete synthesis at very low T and short time
        cold = schema.Recipe(0.3, 0.3, 0.4, 105.0, 5.0, "fast")
        _, fail_p, reason = sdl_lab.evaluate_true_physics(cold, sdl_lab.SYSTEMS["search"])
        self.assertGreater(fail_p, 0.9)
        self.assertEqual(reason, "FAILED_INCOMPLETE_SYNTHESIS")

        # Phase separation center
        px, py = sdl_lab.SYSTEMS["search"].phase_sep_center
        ps = schema.Recipe(px, py, 1.0 - px - py, 280.0, 45.0, "fast")
        _, fail_p_ps, reason_ps = sdl_lab.evaluate_true_physics(ps, sdl_lab.SYSTEMS["search"])
        self.assertGreater(fail_p_ps, 0.9)
        self.assertEqual(reason_ps, "FAILED_PHASE_SEPARATION")

    def test_search_and_sealed_systems_are_distinct(self):
        opt_s, rec_s = sdl_lab.estimate_system_optimum(sdl_lab.SYSTEMS["search"], grid_n=25)
        opt_e, rec_e = sdl_lab.estimate_system_optimum(sdl_lab.SYSTEMS["sealed"], grid_n=25)
        self.assertGreater(opt_s, 0.85)
        self.assertGreater(opt_e, 0.85)
        dist = abs(rec_s.x_a - rec_e.x_a) + abs(rec_s.x_b - rec_e.x_b)
        self.assertGreater(dist, 0.30)


class CampaignAndPlannerTests(unittest.TestCase):
    def test_oracle_isolation_and_safety_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            camp = orchestrator.Campaign(Path(tmp) / "run")
            camp.start(system_key="search", seed=42, budget=20.0)

            # Unsafe action must be rejected at zero cost
            bad = schema.Action("experiment", schema.Recipe(0.80, 0.10, 0.10, 550.0, 30.0))
            obs_bad = camp.step(bad)
            self.assertEqual(obs_bad.status, "SAFETY_REJECTED")
            self.assertEqual(obs_bad.cost, 0.0)

            # Safe action executes, but public history must not leak oracle fields
            good = schema.Action("experiment", schema.Recipe(0.45, 0.28, 0.27, 380.0, 50.0))
            obs_good = camp.step(good)
            self.assertIsNotNone(obs_good.true_value)
            pub = camp.public_history()
            for entry in pub:
                self.assertNotIn("true_value", entry)
                self.assertNotIn("true_feasible", entry)
                self.assertNotIn("true_drift", entry)

            text = orchestrator.format_public_history(camp, advisor=True)
            self.assertNotIn("true_value", text)
            self.assertIn("GNN Prior", text)
            self.assertIn("Residual GNN+BO Advisor", text)

            # Fingerprint lock blocks continuation if code changes
            with mock.patch.object(orchestrator, "fingerprint", return_value="tampered"):
                with self.assertRaisesRegex(SystemExit, "changed since"):
                    camp.step(good)

    def test_gnn_prior_has_faithful_proxy_fit_and_real_sim2real_gap(self):
        for sys_key in ("search", "sealed"):
            with self.subTest(sys_key):
                g = gnn_prior.get_gnn_prior(sys_key)
                self.assertLess(g.train_mae, 0.08)
                # GNN must NOT equal true physics (Sim-to-Real gap must exist)
                probe = [
                    schema.Recipe(0.45, 0.28, 0.27, 390.0, 50.0),
                    schema.Recipe(0.25, 0.50, 0.25, 345.0, 65.0),
                    schema.Recipe(0.20, 0.20, 0.60, 480.0, 80.0),
                ]
                preds = g.predict_recipes(probe)
                trues = [sdl_lab.evaluate_true_physics(r, sdl_lab.SYSTEMS[sys_key])[0] for r in probe]
                mae = sum(abs(float(p) - t) for p, t in zip(preds, trues)) / len(probe)
                self.assertGreater(mae, 0.03)

    def test_llm_safety_retry_blocks_hallucinated_hazard(self):
        class FaultyThenSafeBackend:
            provider = "test_faulty"

            def __init__(self):
                self.calls = 0
                self.saw_violation = False

            def complete(self, system_prompt: str, user_prompt: str) -> str:
                self.calls += 1
                ctx = json.loads(user_prompt)
                if self.calls == 1:
                    # Hallucinate an exothermic hazard recipe
                    return json.dumps({
                        "action": "experiment",
                        "choice_mode": "custom_recipe",
                        "fidelity": "fast",
                        "recipe": {"x_a": 0.85, "x_b": 0.10, "x_c": 0.05, "temperature": 550.0, "hold_time": 40.0},
                        "hypothesis": "unsafe hallucination",
                        "rationale": "bad test",
                        "risk": "exothermic",
                    })
                self.saw_violation = any("HAZARD_EXOTHERMIC" in v for v in ctx["previous_safety_rejection"])
                return json.dumps({
                    "action": "experiment",
                    "choice_mode": "custom_recipe",
                    "fidelity": "fast",
                    "recipe": {"x_a": 0.40, "x_b": 0.30, "x_c": 0.30, "temperature": 350.0, "hold_time": 45.0},
                    "hypothesis": "safe corrected recipe",
                    "rationale": "fixed after safety interlock feedback",
                    "risk": "low",
                })

        with tempfile.TemporaryDirectory() as tmp:
            backend = FaultyThenSafeBackend()
            trace = Path(tmp) / "trace.jsonl"
            planner = llm_agent.HybridLLMPlanner(
                system_key="search",
                seed=42,
                backend=backend,
                trace_path=trace,
            )
            status = sdl_lab.VirtualLab("search", seed=42).status()
            actions = planner.propose([], status, batch_size=1)
            self.assertEqual(backend.calls, 2)
            self.assertTrue(backend.saw_violation)
            self.assertEqual(len(actions), 1)
            self.assertTrue(safety.validate_action(actions[0], status).ok)
            self.assertTrue(trace.exists())

    def test_agy_cli_backend_flags_isolation_and_parsing(self):
        fake_envelope = json.dumps({
            "conversation_id": "conv-123",
            "status": "SUCCESS",
            "duration_seconds": 1.25,
            "response": json.dumps({
                "action": "experiment",
                "choice_mode": "bo_candidate",
                "candidate_rank": 1,
                "fidelity": "fast",
                "recipe": {"x_a": 0.42, "x_b": 0.30, "x_c": 0.28, "temperature": 360.0, "hold_time": 45.0},
                "hypothesis": "test agy hypothesis",
                "rationale": "test agy rationale",
                "risk": "low",
            }),
        })
        captured = {}

        def fake_run(cmd, cwd, capture_output, text, timeout):
            captured["cmd"] = cmd
            captured["cwd"] = cwd
            return mock.Mock(returncode=0, stdout=fake_envelope + "\n", stderr="")

        with mock.patch.object(llm_agent.shutil, "which", return_value="/usr/local/bin/agy"), \
             mock.patch.object(llm_agent.subprocess, "run", side_effect=fake_run):
            backend = llm_agent.AgyCLIBackend(model="Gemini Neon (Low)", effort="low", timeout_seconds=45)
            out = backend.complete("SYS", '{"hello": 1}')

        cmd = captured["cmd"]
        self.assertTrue(cmd[0].endswith("agy"))
        self.assertIn("-p", cmd)
        self.assertIn("--output-format", cmd)
        self.assertIn("json", cmd)
        self.assertIn("--disable-slash-commands", cmd)
        self.assertIn("--json-schema", cmd)
        self.assertIn("--effort", cmd)
        self.assertIn("low", cmd)
        self.assertIn("--model", cmd)
        self.assertNotEqual(Path(captured["cwd"]).resolve(), Path(__file__).parent.resolve())
        parsed = llm_agent.parse_llm_json(out)
        self.assertEqual(parsed["action"], "experiment")
        self.assertEqual(backend.last_metadata["conversation_id"], "conv-123")

    def test_claude_and_codex_cli_backends_defaults_and_isolation(self):
        # 1) ClaudeCLIBackend defaults: Opus 5.6 + effort low + strips ANTHROPIC_API_KEY
        claude_env_seen = {}
        claude_cmd_seen = []

        def fake_claude_run(cmd, cwd, env, capture_output, text, timeout):
            claude_cmd_seen.extend(cmd)
            claude_env_seen.update(env)
            body = json.dumps({
                "is_error": False,
                "session_id": "sess-1",
                "duration_ms": 950,
                "structured_output": {
                    "hypothesis": "Opus 가설",
                    "rationale": "Opus 근거",
                    "risk": "Opus 리스크",
                },
            })
            return mock.Mock(returncode=0, stdout=body + "\n", stderr="")

        with mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "stale-key"}, clear=False), \
             mock.patch.object(llm_agent, "_resolve_cli_bin", return_value="/usr/local/bin/claude"), \
             mock.patch.object(llm_agent.subprocess, "run", side_effect=fake_claude_run):
            cb = llm_agent.ClaudeCLIBackend(json_schema=llm_agent.HYPOTHESIS_JSON_SCHEMA)
            res = cb.complete("SYS", '{"step": 1}')

        self.assertEqual(cb.model, "claude-opus-5-6")
        self.assertEqual(cb.effort, "low")
        self.assertIn("--model", claude_cmd_seen)
        self.assertIn("claude-opus-5-6", claude_cmd_seen)
        self.assertIn("--effort", claude_cmd_seen)
        self.assertIn("low", claude_cmd_seen)
        self.assertIn("--tools", claude_cmd_seen)
        self.assertNotIn("ANTHROPIC_API_KEY", claude_env_seen)
        self.assertEqual(llm_agent.parse_llm_json(res)["hypothesis"], "Opus 가설")

        # 2) CodexCLIBackend defaults: Astra 6.3 + effort low + output-schema file
        codex_cmd_seen = []

        def fake_codex_run(cmd, cwd, capture_output, text, timeout):
            codex_cmd_seen.extend(cmd)
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_text(
                json.dumps({"hypothesis": "Astra 가설", "rationale": "Astra 근거", "risk": "Astra 리스크"}),
                encoding="utf-8",
            )
            stdout = (
                '{"type":"thread.started","thread_id":"th-1"}\n'
                '{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":5}}\n'
            )
            return mock.Mock(returncode=0, stdout=stdout, stderr="")

        with mock.patch.object(llm_agent, "_resolve_cli_bin", return_value="/usr/local/bin/codex"), \
             mock.patch.object(llm_agent.subprocess, "run", side_effect=fake_codex_run):
            xb = llm_agent.CodexCLIBackend(json_schema=llm_agent.HYPOTHESIS_JSON_SCHEMA)
            res2 = xb.complete("SYS", '{"step": 1}')

        self.assertEqual(xb.model, "gpt-6.3-astra")
        self.assertEqual(xb.effort, "low")
        self.assertIn("exec", codex_cmd_seen)
        self.assertIn("gpt-6.3-astra", codex_cmd_seen)
        self.assertIn("--effort", codex_cmd_seen)
        self.assertIn("low", codex_cmd_seen)
        self.assertIn("--output-schema", codex_cmd_seen)
        self.assertEqual(xb.last_metadata["thread_id"], "th-1")
        self.assertEqual(llm_agent.parse_llm_json(res2)["hypothesis"], "Astra 가설")

    def test_gnn_bo_has_no_hardcoded_templates_and_uses_llm_hypothesis_author(self):
        status = sdl_lab.VirtualLab("search", seed=42).status()
        plain = planners.ResidualGNNBOPlanner(system_key="search", seed=42)
        act_plain = plain.propose([], status, batch_size=1)[0]
        self.assertEqual(act_plain.hypothesis, "")
        self.assertEqual(act_plain.rationale, "")
        self.assertEqual(act_plain.risk, "")

        class FakeAuthorBackend:
            provider = "agy"

            def complete(self, system_prompt: str, user_prompt: str) -> str:
                ctx = json.loads(user_prompt)
                self.last_ctx = ctx
                return json.dumps({
                    "hypothesis": "LLM이 세운 맞춤 가설",
                    "rationale": "이전 이력과 GNN 예측 근거",
                    "risk": "초기 측정 노이즈 위험",
                })

        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "llm_trace.jsonl"
            backend = FakeAuthorBackend()
            author = llm_agent.LLMHypothesisAuthor(backend=backend, trace_path=trace)
            with_llm = planners.ResidualGNNBOPlanner(system_key="search", seed=42, hypothesis_author=author)
            act_llm = with_llm.propose([], status, batch_size=1)[0]
            self.assertEqual(act_llm.hypothesis, "LLM이 세운 맞춤 가설")
            self.assertEqual(act_llm.rationale, "이전 이력과 GNN 예측 근거")
            self.assertEqual(act_llm.risk, "초기 측정 노이즈 위험")
            self.assertEqual(act_llm.recipe, act_plain.recipe)
            self.assertTrue(trace.exists())

    def test_dashboard_discovery_oracle_toggle_and_http_endpoints(self):
        import threading
        import urllib.request

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            camp_dir = root / "demo_hybrid"
            camp = orchestrator.Campaign(camp_dir)
            planner = llm_agent.HybridLLMPlanner(
                system_key="search",
                seed=42,
                provider="mock",
                trace_path=camp_dir / "llm_trace.jsonl",
            )
            camp.start(system_key="search", seed=42, budget=10.0, planner_name=planner.name)
            for _ in range(3):
                _, lab_inst = camp.load_meta_and_lab()
                actions = planner.propose(camp.public_history(), lab_inst.status(), batch_size=1)
                camp.step(actions[0])

            # Discovery + oracle hiding/reveal + path traversal guard
            found = dashboard.discover_campaigns(root)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["id"], "demo_hybrid")
            self.assertTrue(found[0]["has_llm_trace"])

            blind = dashboard.load_campaign_payload(root, "demo_hybrid", reveal_oracle=False)
            self.assertIsNone(blind["oracle_field"])
            self.assertNotIn("true_value", blind["observations"][0])
            self.assertIsNotNone(blind["observations"][0]["llm_trace"])

            revealed = dashboard.load_campaign_payload(root, "demo_hybrid", reveal_oracle=True)
            self.assertIsNotNone(revealed["oracle_field"])
            self.assertIn("true_value", revealed["observations"][0])

            with self.assertRaises(ValueError):
                dashboard.load_campaign_payload(root, "../outside", reveal_oracle=False)

            # Live HTTP server check
            server = dashboard.create_server(root, host="127.0.0.1", port=0, real_root=root / "real")
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("03_sdl · LIVE DASHBOARD", html)
                    self.assertIn('href="/real"', html)
                    self.assertIn('href="/property"', html)
                    self.assertIn('href="/hypothesis"', html)
                with mock.patch.object(dashboard, "HYPOTHESIS_REPORT", root / "hypothesis.html"):
                    with self.assertRaises(urllib.error.HTTPError) as missing_hypothesis:
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/hypothesis", timeout=5)
                    self.assertEqual(missing_hypothesis.exception.code, 404)
                    (root / "hypothesis.html").write_text("<h1>06 가설 검증</h1>", encoding="utf-8")
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/hypothesis/", timeout=5) as resp:
                        self.assertIn("06 가설 검증", resp.read().decode("utf-8"))
                with mock.patch.object(dashboard, "PROPERTY_REPORT", root / "report.html"):
                    with self.assertRaises(urllib.error.HTTPError) as missing_report:
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/property", timeout=5)
                    self.assertEqual(missing_report.exception.code, 404)
                    (root / "report.html").write_text("<h1>05 물성 예측</h1>", encoding="utf-8")
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/property/", timeout=5) as resp:
                        self.assertIn("05 물성 예측", resp.read().decode("utf-8"))
                with mock.patch.object(dashboard, "SPATIAL_REPORT", root / "spatial.html"):
                    with self.assertRaises(urllib.error.HTTPError) as missing_spatial:
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/property/spatial", timeout=5)
                    self.assertEqual(missing_spatial.exception.code, 404)
                    (root / "spatial.html").write_text("<h1>공간 구조 실험</h1>", encoding="utf-8")
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/property/spatial/", timeout=5) as resp:
                        self.assertIn("공간 구조 실험", resp.read().decode("utf-8"))
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/real", timeout=5) as resp:
                    self.assertIn("페로브스카이트", resp.read().decode("utf-8"))
                lab_url = f"http://127.0.0.1:{port}/api/real/lab?method=spin&id=46"
                with urllib.request.urlopen(lab_url + "&stage=mix", timeout=5) as resp:
                    self.assertEqual(list(json.load(resp)), ["mix"])
                with urllib.request.urlopen(lab_url + "&stage=age", timeout=5) as resp:
                    self.assertGreater(json.load(resp)["age"]["hours"], 0)
                with self.assertRaises(urllib.error.HTTPError) as invalid:
                    urllib.request.urlopen(lab_url + "&stage=coat&rpm=0", timeout=5)
                self.assertEqual(invalid.exception.code, 400)
                with self.assertRaises(urllib.error.HTTPError) as missing:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/real", timeout=5)
                self.assertEqual(missing.exception.code, 404)
                joint = root / "real" / "joint"
                joint.mkdir(parents=True)
                for method in ("drop", "spin"):
                    (joint / f"{method}_bo.jsonl").touch()
                with mock.patch.object(dashboard, "dashboard_data", return_value={"simulator": "film-v2"}) as read:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/real", timeout=5) as resp:
                        self.assertEqual(json.load(resp)["availableModes"], ["joint"])
                    read.assert_called_once_with(joint)
                with self.assertRaises(urllib.error.HTTPError) as removed:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/real?mode=fixed", timeout=5)
                self.assertEqual(removed.exception.code, 404)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/campaigns", timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["campaigns"][0]["id"], "demo_hybrid")
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/campaign?id=demo_hybrid&reveal_oracle=1", timeout=5
                ) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(body["observations"]), 3)
                # Delete via HTTP DELETE endpoint and confirm removal
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/campaign?id=demo_hybrid", method="DELETE"
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["deleted"], "demo_hybrid")
                self.assertEqual(dashboard.discover_campaigns(root), [])
                with self.assertRaises(ValueError):
                    dashboard.delete_campaign_dir(root, "../outside")

                # Sweep grouping, rename (PATCH /api/sweep), and delete (DELETE /api/sweep)
                sweep_camp = orchestrator.Campaign(root / "effort_low" / "run_a")
                sweep_camp.start(system_key="search", seed=42, budget=10.0, planner_name="gnn_bo")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/campaigns", timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["sweeps"][0]["sweep_id"], "effort_low")
                    self.assertEqual(body["sweeps"][0]["name"], "effort low")

                patch_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/sweep",
                    data=json.dumps({"sweep_id": "effort_low", "name": "My Custom Sweep"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="PATCH",
                )
                with urllib.request.urlopen(patch_req, timeout=5) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["name"], "My Custom Sweep")
                self.assertEqual(dashboard.discover_sweeps(root)[0]["name"], "My Custom Sweep")

                del_sw_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/sweep?id=effort_low", method="DELETE"
                )
                with urllib.request.urlopen(del_sw_req, timeout=5) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["deleted"], "effort_low")
                self.assertEqual(dashboard.discover_sweeps(root), [])
            finally:
                server.shutdown()
                server.server_close()

    def test_all_planners_and_benchmark_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bench"
            planners_list = ("random", "sobol", "bo_uncalibrated", "bo", "gnn_bo", "hybrid_llm")
            data = benchmark.run_benchmark(
                out_dir=out,
                system_key="search",
                planners=planners_list,
                seeds=(42, 43),
                budget=30.0,
                workers=2,
            )
            self.assertTrue((out / "benchmark.json").exists())
            html = (out / "report.html").read_text(encoding="utf-8")
            self.assertNotIn("__SDL_DATA__", html)
            self.assertIn("alpha_ternary", html)
            for name in planners_list:
                self.assertIn(name, data["aggregate"])
                for seed_row in data["aggregate"][name]["by_seed"]:
                    self.assertGreaterEqual(seed_row["recommended_true_value"], 0.0)
                    self.assertLessEqual(seed_row["recommended_true_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
