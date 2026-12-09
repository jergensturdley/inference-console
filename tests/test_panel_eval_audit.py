#!/usr/bin/env python3
"""HTTP tests for the eval audit fixes: atomic /api/eval/run start and /api/eval/cancel.

The eval backend is a temp-manifest bench with a fake model; no engine, no network.

    python3 -m pytest tests/test_panel_eval_audit.py
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if "panel" not in sys.modules:
    os.environ["HOME"] = tempfile.mkdtemp(prefix="inference-console-evalaudit-")
sys.path.insert(0, str(REPO))

from fastapi.testclient import TestClient   # noqa: E402

import panel                                 # noqa: E402
import eval_bench                            # noqa: E402

TOKEN = "eval-audit-test-token"


class EvalAuditApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="evalauditapi-"))
        src = self.tmp / "src"
        src.mkdir()
        (src / "calc.py").write_text("def add(a, b):\n    return a - b\n")
        (src / "check.py").write_text("from calc import add\nassert add(2, 3) == 5\n")
        manifest = self.tmp / "tasks.json"
        manifest.write_text(json.dumps({"tasks": [{
            "id": "calc-add", "local_path": str(src), "language": "python",
            "verifier": [f"{sys.executable} check.py"], "test_paths": ["check.py"]}]}))
        self.gate = threading.Event()
        self.bench = eval_bench.EvalBench(
            manifest, self.tmp / "work", self.tmp / "results.json",
            chat=lambda m, t: (self.gate.wait(10), "GIVE_UP")[1], max_turns=2)
        self._orig = (panel.EVAL, panel._chat_target, panel._current_llm)
        panel.EVAL = self.bench
        panel._chat_target = lambda: (1, "")
        panel._current_llm = lambda prefer=None: ("fake-model", 1, 8192, "", "panel")
        panel._sessions[TOKEN] = time.time() + 3600
        self.c = TestClient(panel.app, cookies={panel.SESSION_COOKIE: TOKEN})

    def tearDown(self):
        self.gate.set()
        for _ in range(200):
            if not self.bench.progress()["running"]:
                break
            time.sleep(0.05)
        panel.EVAL, panel._chat_target, panel._current_llm = self._orig

    def wait_idle(self):
        for _ in range(200):
            if not self.bench.progress()["running"]:
                return
            time.sleep(0.05)
        self.fail("eval run did not finish")

    def test_rapid_run_requests_start_exactly_one(self):
        def post(_):
            return self.c.post("/api/eval/run", json={"task_id": "calc-add"}).status_code

        with ThreadPoolExecutor(6) as ex:
            codes = list(ex.map(post, range(6)))
        self.assertEqual(codes.count(200), 1, codes)
        self.assertEqual(codes.count(409), 5, codes)
        self.gate.set()
        self.wait_idle()
        self.assertEqual(len(self.bench.results()), 1)

    def test_run_maps_a_lost_race_to_409(self):
        orig = self.bench.progress
        self.bench.progress = lambda: {"running": False}      # fast-path check passes
        self.bench._lock.acquire()
        try:
            r = self.c.post("/api/eval/run", json={"task_id": "calc-add"})
            self.assertEqual(r.status_code, 409)
            self.assertIn("already in progress", r.json()["detail"])
        finally:
            self.bench._lock.release()
            self.bench.progress = orig

    def test_cancel_idle(self):
        r = self.c.post("/api/eval/cancel")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["ok"], False)

    def test_cancel_running_and_status_fields(self):
        self.assertEqual(self.c.post("/api/eval/run", json={"task_id": "calc-add"}).status_code, 200)
        st = self.c.get("/api/eval/status").json()
        for key in ("running", "task", "stage", "turn", "started", "elapsed",
                    "cancel_requested", "cancelled", "run_id", "lines"):
            self.assertIn(key, st)
        r = self.c.post("/api/eval/cancel")
        self.assertEqual(r.json(), {"ok": True, "cancel_requested": True})
        self.assertTrue(self.c.get("/api/eval/status").json()["cancel_requested"])
        self.gate.set()
        self.wait_idle()
        st = self.c.get("/api/eval/status").json()
        self.assertTrue(st["cancelled"])
        self.assertEqual(st["stage"], "cancelled")
        rows = self.c.get("/api/eval/results").json()
        self.assertTrue(rows[0]["cancelled"])

    def test_cancel_requires_auth(self):
        self.assertEqual(TestClient(panel.app).post("/api/eval/cancel").status_code, 401)


if __name__ == "__main__":
    unittest.main(verbosity=2)
