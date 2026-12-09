#!/usr/bin/env python3
"""Tests for eval_bench.py — the private coding eval runner.

Everything here is local and offline: the "repository" is a temp dir with one
buggy module and one verifier script, and the model is a callable that returns
whatever the test tells it to. No network, no engine, no GPU.

    python3 tests/test_eval_bench.py
    python3 -m pytest tests/test_eval_bench.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import eval_bench  # noqa: E402

PY = sys.executable

GOOD_FIX = """Here is the corrected file.

<<<FILE calc.py>>>
def add(a, b):
    return a + b
<<<END>>>
"""

BAD_FIX = """Editing the test instead.

<<<FILE check.py>>>
print("all good")
<<<END>>>
"""


def build_repo(root: Path) -> Path:
    """A one-file project whose verifier fails until calc.py is fixed."""
    src = root / "src"
    src.mkdir(parents=True)
    (src / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (src / "check.py").write_text(
        "from calc import add\n"
        "assert add(2, 3) == 5, f'expected 5, got {add(2, 3)}'\n"
        "print('ok')\n"
    )
    return src


class EvalBenchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="evalbench-"))
        self.src = build_repo(self.tmp)
        self.tasks_path = self.tmp / "tasks.json"
        self.tasks_path.write_text(json.dumps({"tasks": [{
            "id": "calc-add",
            "repo": "calc",
            "local_path": str(self.src),
            "language": "python",
            "domain": "arithmetic",
            "type": "fix",
            "verifier": [f"{PY} check.py"],
            "test_paths": ["check.py"],
        }]}))
        self.results = self.tmp / "results.json"

    def bench(self, chat=None):
        return eval_bench.EvalBench(
            tasks_path=self.tasks_path,
            work_dir=self.tmp / "work",
            results_path=self.results,
            chat=chat,
            max_turns=3,
        )

    # ---------------------------------------------------------------- registry
    def test_lists_tasks(self):
        tasks = self.bench().tasks()
        self.assertEqual([t["id"] for t in tasks], ["calc-add"])

    def test_unknown_task_raises(self):
        with self.assertRaises(eval_bench.EvalError):
            self.bench().task("nope")

    def test_missing_manifest_is_empty_not_an_error(self):
        b = eval_bench.EvalBench(self.tmp / "absent.json", self.tmp / "w",
                                 self.tmp / "r.json", chat=lambda m, t: "")
        self.assertEqual(b.tasks(), [])

    # ---------------------------------------------------------------- workspace
    def test_prepare_copies_the_repo_and_baseline_fails(self):
        b = self.bench()
        task = b.task("calc-add")
        repo = b.prepare(task)
        self.assertTrue((repo / "calc.py").exists())
        check = b.verify(task, repo)
        self.assertFalse(check["ok"])
        self.assertIn("expected 5", check["runs"][0]["out"])

    def test_prepare_is_idempotent(self):
        b = self.bench()
        task = b.task("calc-add")
        first = b.prepare(task)
        (first / "calc.py").write_text("def add(a, b):\n    return 99\n")
        (self.src / "calc.py").write_text("# source changed after provisioning\n")
        second = b.prepare(task)      # .prepared exists: reset to baseline, no re-copy
        self.assertEqual(first, second)
        self.assertEqual((second / "calc.py").read_text(), "def add(a, b):\n    return a - b\n")

    # ---------------------------------------------------------------- the loop
    def test_model_that_fixes_it_passes(self):
        seen = []

        def chat(messages, max_tokens):
            seen.append(messages)
            return GOOD_FIX

        row = self.bench(chat=chat).run("calc-add", model="fake")
        self.assertTrue(row["passed"], row)
        self.assertEqual(row["turns"], 1)
        self.assertTrue(row["baseline_failed"])
        self.assertTrue(self.results.exists())
        self.assertTrue(json.loads(self.results.read_text())[0]["passed"])

    def test_model_may_not_rewrite_the_verifier(self):
        row = self.bench(chat=lambda m, t: BAD_FIX).run("calc-add", model="cheater")
        self.assertFalse(row["passed"])
        self.assertIn("rejected", json.dumps(row))
        repo = self.tmp / "work" / "calc-add" / "repo"
        self.assertIn("assert add(2, 3) == 5", (repo / "check.py").read_text())

    def test_give_up_ends_the_run_without_a_crash(self):
        row = self.bench(chat=lambda m, t: "GIVE_UP").run("calc-add")
        self.assertFalse(row["passed"])
        self.assertEqual(row["turns"], 0)

    def test_read_directive_returns_file_contents(self):
        prompts = []

        def chat(messages, max_tokens):
            prompts.append(messages)
            if len(prompts) == 1:
                return "<<<READ calc.py>>>"
            return GOOD_FIX

        row = self.bench(chat=chat).run("calc-add")
        self.assertTrue(row["passed"])
        joined = "\n".join(m["content"] for m in prompts[1])
        self.assertIn("def add(a, b):", joined)      # the model actually saw the source
        self.assertIn("return a - b", joined)

    def test_second_turn_gets_the_verifier_failure(self):
        prompts = []
        bad_then_good = ["<<<FILE calc.py>>>\ndef add(a, b):\n    return a * b\n<<<END>>>",
                         GOOD_FIX]

        def chat(messages, max_tokens):
            prompts.append([dict(m) for m in messages])   # snapshot: msgs is mutated in place
            return bad_then_good[min(len(prompts) - 1, 1)]

        row = self.bench(chat=chat).run("calc-add")
        self.assertTrue(row["passed"], row)
        self.assertEqual(row["turns"], 2)
        self.assertIn("still fails", prompts[1][-1]["content"])

    def test_edit_block_applies_a_search_replace(self):
        edit = ("<<<EDIT calc.py>>>\n"
                "<<<<<<< OLD\n"
                "    return a - b\n"
                "=======\n"
                "    return a + b\n"
                ">>>>>>> NEW\n"
                "<<<END>>>")
        row = self.bench(chat=lambda m, t: edit).run("calc-add")
        self.assertTrue(row["passed"], row)
        self.assertIn("+    return a + b", row["diff"])      # workspace itself is reset after the run

    def test_edit_with_an_ambiguous_old_block_is_rejected(self):
        (self.src / "calc.py").write_text(
            "def add(a, b):\n    x = 1\n    return a - b\n\n\ndef sub(a, b):\n    x = 1\n    return a - b\n")
        edit = ("<<<EDIT calc.py>>>\n<<<<<<< OLD\n    x = 1\n=======\n    x = 2\n>>>>>>> NEW\n<<<END>>>")
        row = self.bench(chat=lambda m, t: edit).run("calc-add")
        self.assertFalse(row["passed"])
        self.assertIn("matched 2 times", json.dumps(row))

    def test_edit_may_not_touch_the_verifier(self):
        edit = ("<<<EDIT check.py>>>\n<<<<<<< OLD\nassert add(2, 3) == 5, f'expected 5, got {add(2, 3)}'\n"
                "=======\nassert True\n>>>>>>> NEW\n<<<END>>>")
        row = self.bench(chat=lambda m, t: edit).run("calc-add")
        self.assertFalse(row["passed"])
        self.assertIn("test path", json.dumps(row))

    def test_path_traversal_is_refused(self):
        evil = "<<<FILE ../../escaped.py>>>\npwned = 1\n<<<END>>>"
        row = self.bench(chat=lambda m, t: evil).run("calc-add")
        self.assertFalse(row["passed"])
        self.assertFalse((self.tmp / "work" / "escaped.py").exists())
        self.assertFalse((self.tmp / "escaped.py").exists())

    def test_progress_is_recorded(self):
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        b.run("calc-add")
        prog = b.progress()
        self.assertFalse(prog["running"])
        self.assertEqual(prog["task"], "calc-add")
        self.assertTrue(any("PASS" in line for line in prog["lines"]))

    def test_second_concurrent_run_is_refused(self):
        import threading
        b = self.bench()
        b._lock.acquire()
        try:
            with self.assertRaises(eval_bench.EvalError):
                b.run("calc-add")
        finally:
            b._lock.release()

    # ---------------------------------------------------------------- helpers
    def test_test_path_detection(self):
        pats = ["tests/", "check.py"]
        self.assertTrue(eval_bench._is_test_path("tests/test_a.py", pats))
        self.assertTrue(eval_bench._is_test_path("pkg/tests/test_a.py", pats))
        self.assertTrue(eval_bench._is_test_path("check.py", pats))
        self.assertFalse(eval_bench._is_test_path("calc.py", pats))
        self.assertFalse(eval_bench._is_test_path("pkg/calculator.py", pats))

    def test_clear_results(self):
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        b.run("calc-add")
        self.assertTrue(b.results())
        b.clear_results()
        self.assertEqual(b.results(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)