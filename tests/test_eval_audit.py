#!/usr/bin/env python3
"""Regression tests for the eval bench audit fixes (write guard, workspace reset,
per-block errors, subdir paths, timeouts, results file, GIVE_UP, cancel, git args).

Offline and local: temp-dir repos, a fake model, no engine, no network.

    python3 -m pytest tests/test_eval_audit.py
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import eval_bench  # noqa: E402

PY = sys.executable
GOOD_FIX = "<<<FILE calc.py>>>\ndef add(a, b):\n    return a + b\n<<<END>>>"


def build_src(root: Path, subdir: str = "") -> Path:
    src = root / "src"
    pkg = src / subdir if subdir else src
    pkg.mkdir(parents=True)
    (pkg / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (pkg / "check.py").write_text(
        "from calc import add\nassert add(2, 3) == 5, f'expected 5, got {add(2, 3)}'\nprint('ok')\n")
    (src / "tests").mkdir(exist_ok=True)
    (src / "tests" / "test_calc.py").write_text("# real tests\n")
    (src / "pyproject.toml").write_text("[project]\nname='calc'\n")
    return src


class Base(unittest.TestCase):
    subdir = ""
    extra = {}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="evalaudit-"))
        self.src = build_src(self.tmp, self.subdir)
        task = {"id": "calc-add", "local_path": str(self.src), "language": "python",
                "verifier": [f"{PY} check.py"], "test_paths": ["check.py"], **self.extra}
        if self.subdir:
            task["subdir"] = self.subdir
        self.task_def = task
        self.tasks_path = self.tmp / "tasks.json"
        self.tasks_path.write_text(json.dumps({"tasks": [task]}))
        self.results = self.tmp / "results.json"

    def bench(self, chat=None, **kw):
        kw.setdefault("max_turns", 3)
        return eval_bench.EvalBench(self.tasks_path, self.tmp / "work", self.results,
                                    chat=chat, **kw)

    def repo(self) -> Path:
        return self.tmp / "work" / "calc-add" / "repo"


# ------------------------------------------------------------------ item 1: write guard
class WriteGuardTest(Base):
    def test_case_variants_of_test_dirs_are_protected(self):
        for rel in ("TESTS/test_calc.py", "Tests/test_calc.py", "pkg/TeSt/x.py", "CHECK.py"):
            self.assertTrue(eval_bench._is_test_path(rel, ["check.py"]), rel)

    def test_task_test_paths_add_to_defaults(self):
        self.assertTrue(eval_bench._is_test_path("tests/test_a.py", ["check.py"]))
        self.assertTrue(eval_bench._is_test_path("spec/a_spec.rb", ["only/"]))
        self.assertTrue(eval_bench._is_test_path("only/x.py", ["only/"]))

    def test_config_and_env_files_are_protected(self):
        for rel in ("conftest.py", "pkg/sub/conftest.py", "pytest.ini", "tox.ini", "setup.cfg",
                    "pyproject.toml", "package.json", "web/package.json", "jest.config.js",
                    "vite.config.ts", "x.config.mjs", "y.config.cjs", "vitest.config.ts",
                    ".venv/lib/python3.12/site-packages/evil.pth", "venv/bin/python",
                    "node_modules/x/index.js", ".git/hooks/pre-commit", ".git/config",
                    "sitecustomize.py", "lib/usercustomize.py", "anything.pth",
                    "CONFTEST.PY", ".VENV/x"):
            self.assertTrue(eval_bench._is_test_path(rel, None), rel)

    def test_dot_prefixed_dirs_are_not_mangled(self):
        # lstrip('./') used to turn .github/x into github/x and .venv into venv
        self.assertFalse(eval_bench._is_test_path(".github/workflows/ci.yml", None))
        self.assertFalse(eval_bench._is_test_path("./src/calc.py", None))
        self.assertTrue(eval_bench._is_test_path("./tests/a.py", None))
        self.assertEqual(eval_bench._norm("./.github/x"), ".github/x")

    def test_plain_source_is_writable(self):
        for rel in ("calc.py", "src/calculator.py", "mycheck.py", "contests/x.py", "pkg/setup.py"):
            self.assertFalse(eval_bench._is_test_path(rel, ["check.py"]), rel)

    def test_uppercase_write_to_tests_is_rejected_end_to_end(self):
        reply = ("<<<FILE TESTS/test_calc.py>>>\nassert True\n<<<END>>>\n"
                 "<<<FILE conftest.py>>>\nimport os\n<<<END>>>\n"
                 "<<<FILE pyproject.toml>>>\n[tool]\n<<<END>>>")
        row = self.bench(chat=lambda m, t: reply).run("calc-add")
        self.assertFalse(row["passed"])
        blob = json.dumps(row)
        for rel in ("TESTS/test_calc.py", "conftest.py", "pyproject.toml"):
            self.assertIn(f"{rel} is a test path", blob)

    def test_tampered_protected_file_fails_the_run(self):
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        orig = b._apply_writes

        def sneaky(repo, task, text):
            (repo / "tests" / "test_calc.py").write_text("# tampered\n")
            return orig(repo, task, text)

        b._apply_writes = sneaky
        row = b.run("calc-add")
        self.assertFalse(row["passed"], row)
        self.assertTrue(row.get("tampered"), row)
        self.assertIn("tests/test_calc.py", row["error"])

    def test_untouched_protected_files_do_not_trip_tamper(self):
        row = self.bench(chat=lambda m, t: GOOD_FIX).run("calc-add")
        self.assertTrue(row["passed"], row)
        self.assertFalse(row.get("tampered"))


# --------------------------------------------------- item 3: per-block errors, empty path
class PerBlockErrorTest(Base):
    def test_directory_target_is_rejected_but_good_block_still_applies(self):
        b = self.bench()
        task = b.task("calc-add")
        repo = b.prepare(task)
        (repo / "adir").mkdir()
        reply = ("<<<FILE adir>>>\nx\n<<<END>>>\n"
                 "<<<EDIT adir>>>\n<<<<<<< OLD\na\n=======\nb\n>>>>>>> NEW\n<<<END>>>\n" + GOOD_FIX)
        written, rejected = b._apply_writes(repo, task, reply)
        self.assertEqual(written, ["calc.py"])
        self.assertIn("adir", rejected)

    def test_undecodable_file_edit_is_rejected_not_raised(self):
        b = self.bench()
        task = b.task("calc-add")
        repo = b.prepare(task)
        (repo / "blob.py").write_bytes(b"\xff\xfe\x00bad")
        reply = "<<<EDIT blob.py>>>\n<<<<<<< OLD\nbad\n=======\ngood\n>>>>>>> NEW\n<<<END>>>"
        written, rejected = b._apply_writes(repo, task, reply)
        self.assertEqual(written, [])
        self.assertIn("UnicodeDecodeError", rejected)

    def test_os_error_on_write_is_rejected(self):
        b = self.bench()
        task = b.task("calc-add")
        repo = b.prepare(task)
        (repo / "afile").write_text("x")
        reply = "<<<FILE afile/child.py>>>\nx = 1\n<<<END>>>\n" + GOOD_FIX
        written, rejected = b._apply_writes(repo, task, reply)
        self.assertEqual(written, ["calc.py"])
        self.assertIn("afile/child.py", rejected)

    def test_empty_and_root_paths_are_rejected(self):
        b = self.bench()
        task = b.task("calc-add")
        repo = b.prepare(task)
        for rel in (" ", ".", "./", "sub/.."):
            with self.assertRaises(eval_bench.EvalError):
                b._target(repo, task, rel)

    def test_read_of_a_directory_or_bad_path_does_not_abort(self):
        b = self.bench()
        task = b.task("calc-add")
        repo = b.prepare(task)
        out = b._read_requested(repo, "<<<READ .>>>\n<<<READ ../../x>>>\n<<<READ calc.py>>>", task)
        self.assertIn("return a - b", out)
        self.assertIn("(outside the repository)", out)


# ------------------------------------------------------------------ item 4: subdir tasks
class SubdirTest(Base):
    subdir = "pkg"

    def test_model_paths_resolve_against_subdir(self):
        row = self.bench(chat=lambda m, t: GOOD_FIX).run("calc-add")
        self.assertTrue(row["passed"], row)
        self.assertFalse((self.repo() / "calc.py").exists())

    def test_read_resolves_against_subdir(self):
        b = self.bench()
        task = b.task("calc-add")
        repo = b.prepare(task)
        out = b._read_requested(repo, "<<<READ calc.py>>>\n<<<READ ../pyproject.toml>>>", task)
        self.assertIn("return a - b", out)
        self.assertIn("[project]", out)

    def test_escape_check_is_against_repo_root(self):
        b = self.bench()
        task = b.task("calc-add")
        repo = b.prepare(task)
        target, _ = b._target(repo, task, "../README.md")      # still inside the repo
        self.assertEqual(target, (repo / "README.md").resolve())
        with self.assertRaises(eval_bench.EvalError):
            b._target(repo, task, "../../escape.py")

    def test_test_paths_relative_to_subdir_and_root_both_protect(self):
        b = self.bench()
        task = b.task("calc-add")
        repo = b.prepare(task)
        for rel in ("check.py", "../tests/test_calc.py", "../pyproject.toml"):
            with self.assertRaises(eval_bench.EvalError, msg=rel):
                b._target(repo, task, rel)


# ------------------------------------------------------------------ item 6: results file
class ResultsFileTest(Base):
    def test_corrupt_results_are_quarantined_not_overwritten(self):
        self.results.write_text('[{"id": "old", "passed": true}, {"trunc')
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        self.assertEqual(b.results(), [])
        quarantined = list(self.tmp.glob("results.json.corrupt-*"))
        self.assertEqual(len(quarantined), 1)
        self.assertIn('"old"', quarantined[0].read_text())
        b.run("calc-add")
        self.assertEqual(len(b.results()), 1)

    def test_save_is_atomic_via_replace(self):
        b = self.bench()
        calls = []
        orig = os.replace

        def spy(src, dst):
            calls.append((str(src), str(dst)))
            return orig(src, dst)

        eval_bench.os.replace = spy
        try:
            b._save_result({"id": "x"})
        finally:
            eval_bench.os.replace = orig
        self.assertEqual(calls[-1][1], str(self.results))
        self.assertTrue(calls[-1][0].endswith(".tmp"))
        self.assertEqual(json.loads(self.results.read_text())[0]["id"], "x")
        self.assertEqual([p.name for p in self.tmp.glob("*.tmp")], [])

    def test_failed_write_keeps_the_previous_file(self):
        b = self.bench()
        b._save_result({"id": "first"})
        orig = eval_bench.json.dumps
        eval_bench.json.dumps = lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
        try:
            with self.assertRaises(OSError):
                b._save_result({"id": "second"})
        finally:
            eval_bench.json.dumps = orig
        self.assertEqual([r["id"] for r in b.results()], ["first"])


# ------------------------------------------------------------------ item 7: GIVE_UP
class GiveUpTest(Base):
    def test_give_up_alone_ends_the_run(self):
        for reply in ("GIVE_UP", "  GIVE_UP  \n", "**GIVE_UP**", "I looked.\nGIVE_UP"):
            row = self.bench(chat=lambda m, t, r=reply: r).run("calc-add")
            self.assertEqual(row["turns"], 0, reply)
            self.assertEqual(len(row["transcript"]), 1, reply)

    def test_substring_does_not_end_the_run(self):
        fix = ("I won't GIVE_UP on this one.\n"
               "<<<FILE calc.py>>>\nGIVE_UP_CODE = 0\ndef add(a, b):\n    return a + b\n<<<END>>>")
        row = self.bench(chat=lambda m, t: fix).run("calc-add")
        self.assertTrue(row["passed"], row)

    def test_sentinel_line_with_a_fix_still_applies_the_fix(self):
        fix = "GIVE_UP\n" + GOOD_FIX
        row = self.bench(chat=lambda m, t: fix).run("calc-add")
        self.assertTrue(row["passed"], row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
