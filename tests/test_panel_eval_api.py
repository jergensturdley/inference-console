#!/usr/bin/env python3
"""HTTP-surface tests for the private coding eval endpoints in panel.py.

Auth is exercised the same way the browser does it: a live token in the panel's
session map. The eval backend is swapped for a temp-manifest bench with a fake
model, so nothing here touches an engine, a GPU, or the network.

    python3 tests/test_panel_eval_api.py
    python3 -m pytest tests/test_panel_eval_api.py
"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-eval-")
os.environ["HOME"] = HOME_TMP          # must precede the panel import
sys.path.insert(0, str(REPO))

from fastapi.testclient import TestClient   # noqa: E402

import panel                                 # noqa: E402
import eval_bench                            # noqa: E402

TOKEN = "eval-api-test-token"
FIX = "<<<FILE calc.py>>>\ndef add(a, b):\n    return a + b\n<<<END>>>"


def client() -> TestClient:
    panel._sessions[TOKEN] = time.time() + 3600
    return TestClient(panel.app, cookies={panel.SESSION_COOKIE: TOKEN})


def make_task(tmp: Path) -> dict:
    src = tmp / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (src / "check.py").write_text(
        "from calc import add\nassert add(2, 3) == 5, 'expected 5'\nprint('ok')\n")
    manifest = tmp / "tasks.json"
    manifest.write_text(json.dumps({"tasks": [{
        "id": "calc-add",
        "local_path": str(src),
        "language": "python",
        "verifier": [f"{sys.executable} check.py"],
        "test_paths": ["check.py"],
    }]}))
    return {"manifest": manifest, "tmp": tmp}


class EvalApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="evalapi-"))
        built = make_task(self.tmp)
        self.bench = eval_bench.EvalBench(
            tasks_path=built["manifest"], work_dir=self.tmp / "work",
            results_path=self.tmp / "results.json", chat=lambda m, t: FIX, max_turns=2)
        self._orig_bench = panel.EVAL
        panel.EVAL = self.bench
        self.c = client()

    def tearDown(self):
        panel.EVAL = self._orig_bench

    def test_requires_auth(self):
        anon = TestClient(panel.app)
        self.assertEqual(anon.get("/api/eval/tasks").status_code, 401)

    def test_lists_tasks_and_manifest_path(self):
        r = self.c.get("/api/eval/tasks")
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual([t["id"] for t in d["tasks"]], ["calc-add"])
        self.assertEqual(d["results"], [])
        self.assertFalse(d["progress"]["running"])
        self.assertIn("tasks.json", d["manifest"])

    def test_unknown_task_is_404(self):
        r = self.c.post("/api/eval/run", json={"task_id": "nope"})
        self.assertEqual(r.status_code, 404)

    def test_run_without_an_engine_is_409(self):
        orig = panel._chat_target
        panel._chat_target = lambda: None
        try:
            r = self.c.post("/api/eval/run", json={"task_id": "calc-add"})
            self.assertEqual(r.status_code, 409)
            self.assertIn("No server ready", r.json()["detail"])
        finally:
            panel._chat_target = orig

    def test_run_threads_end_to_end_and_scores(self):
        orig_target, orig_llm = panel._chat_target, panel._current_llm
        panel._chat_target = lambda: (1, "")
        panel._current_llm = lambda prefer=None: ("fake-model", 1, 8192, "", "panel")
        try:
            r = self.c.post("/api/eval/run", json={"task_id": "calc-add"})
            self.assertEqual(r.status_code, 200)
            self.assertIn(r.json()["model"], ("fake-model", "model"))
            for _ in range(200):
                if not self.bench.progress()["running"]:
                    break
                time.sleep(0.05)
            self.assertFalse(self.bench.progress()["running"])
            rows = self.c.get("/api/eval/results").json()
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["passed"], rows)
            self.assertEqual(rows[0]["model"], "fake-model")
        finally:
            panel._chat_target, panel._current_llm = orig_target, orig_llm

    def test_clear_results(self):
        self.c.delete("/api/eval/results")
        self.assertEqual(self.bench.results(), [])

    def test_second_run_while_running_is_409(self):
        panel.EVAL._lock.acquire()
        try:
            r = self.c.post("/api/eval/run", json={"task_id": "calc-add"})
            self.assertEqual(r.status_code, 409)
        finally:
            panel.EVAL._lock.release()


if __name__ == "__main__":
    unittest.main(verbosity=2)