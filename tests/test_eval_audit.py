#!/usr/bin/env python3
"""Regression tests for the eval bench audit fixes (write guard, workspace reset,
per-block errors, subdir paths, timeouts, results file, GIVE_UP, cancel, git args).

Offline and local: temp-dir repos, a fake model, no engine, no network.

    python3 -m pytest tests/test_eval_audit.py
"""
import json
import os
import shutil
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


# ------------------------------------------- item 2: workspace reset, item 9: git argv
FIX_PATCH = """--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def add(a, b):
-    return a - b
+    return a + b
"""


def git(cwd, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t",
                           "-c", "commit.gpgsign=false", *args], cwd=str(cwd), env=env,
                          capture_output=True, text=True, check=True).stdout.strip()


class WorkspaceResetTest(Base):
    def use_break_patch(self, **extra):
        (self.src / "calc.py").write_text("def add(a, b):\n    return a + b\n")   # fixed upstream
        (self.tmp / "fix.patch").write_text(FIX_PATCH)
        self.task_def.update({"break": {"patch": "fix.patch", "reverse": True}, **extra})
        self.tasks_path.write_text(json.dumps({"tasks": [self.task_def]}))

    def test_second_run_with_a_break_patch_works(self):
        self.use_break_patch()
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        first, second = b.run("calc-add"), b.run("calc-add")
        self.assertTrue(first["passed"], first)
        self.assertTrue(second["passed"], second)
        self.assertTrue(second["baseline_failed"])

    def test_model_files_are_removed_and_setup_artifacts_kept(self):
        (self.src / ".gitignore").write_text("build_out/\n")
        self.task_def["setup"] = ["mkdir -p .venv build_out && touch .venv/marker build_out/x"]
        self.tasks_path.write_text(json.dumps({"tasks": [self.task_def]}))
        reply = "<<<FILE helper.py>>>\nX = 1\n<<<END>>>\n<<<FILE calc.py>>>\nbroken(\n<<<END>>>"
        b = self.bench(chat=lambda m, t: reply, max_turns=1)
        row = b.run("calc-add")
        self.assertFalse(row["passed"])
        repo = self.repo()
        self.assertFalse((repo / "helper.py").exists())
        self.assertEqual((repo / "calc.py").read_text(), "def add(a, b):\n    return a - b\n")
        self.assertTrue((repo / ".venv" / "marker").exists())
        self.assertTrue((repo / "build_out" / "x").exists())
        self.assertIn("helper.py", row["diff"])
        self.assertEqual(git(repo, "status", "--porcelain"), "")

    def test_workspace_inside_an_enclosing_repo_is_isolated(self):
        git(self.tmp, "init", "-q")
        (self.tmp / "outer.txt").write_text("keep me\n")
        git(self.tmp, "add", "outer.txt")
        git(self.tmp, "commit", "-q", "-m", "outer")
        outer_head = git(self.tmp, "rev-parse", "HEAD")
        (self.tmp / "untracked-outer.txt").write_text("also keep\n")
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        self.assertTrue(b.run("calc-add")["passed"])
        self.assertTrue(b.run("calc-add")["passed"])
        self.assertTrue((self.repo() / ".git").is_dir())
        self.assertEqual(git(self.tmp, "rev-parse", "HEAD"), outer_head)
        self.assertTrue((self.tmp / "untracked-outer.txt").exists())
        self.assertEqual(git(self.repo(), "rev-parse", "--show-toplevel"),
                         str(self.repo().resolve()))

    def test_reset_failure_raises_eval_error(self):
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        task = b.task("calc-add")
        b.prepare(task)
        b._baseline_path(task).write_text(json.dumps({"head": "0" * 40, "keep": []}))
        with self.assertRaises(eval_bench.EvalError):
            b._reset(task, self.repo())
        row = b.run("calc-add")
        self.assertFalse(row["passed"])
        self.assertIn("workspace reset failed", row["error"])

    def test_missing_baseline_reprovisions(self):
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        task = b.task("calc-add")
        b.prepare(task)
        b._baseline_path(task).unlink()             # workspace from an older version
        (self.repo() / "stray.py").write_text("x")
        b.prepare(task)
        self.assertFalse((self.repo() / "stray.py").exists())
        self.assertTrue(b._baseline_path(task).exists())

    def test_clone_task_records_head_and_resets(self):
        upstream = self.tmp / "upstream"
        shutil.copytree(self.src, upstream)
        (upstream / "calc.py").write_text("def add(a, b):\n    return a + b\n")
        git(upstream, "init", "-q")
        git(upstream, "add", "-A")
        git(upstream, "commit", "-q", "-m", "fixed")
        sha = git(upstream, "rev-parse", "HEAD")
        (self.tmp / "fix.patch").write_text(FIX_PATCH)
        self.task_def.pop("local_path")
        self.task_def.update(url=str(upstream), sha=sha,
                             **{"break": {"patch": "fix.patch", "reverse": True}})
        self.tasks_path.write_text(json.dumps({"tasks": [self.task_def]}))
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        for _ in range(2):
            row = b.run("calc-add")
            self.assertTrue(row["passed"], row)
        base = json.loads(b._baseline_path(b.task("calc-add")).read_text())
        self.assertEqual(base["head"], sha)
        self.assertEqual(git(self.repo(), "rev-parse", "HEAD"), sha)

    def test_url_and_sha_are_not_shell_interpolated(self):
        marker = self.tmp / "PWNED"
        self.task_def.pop("local_path")
        self.task_def["url"] = f"{self.tmp}/nope; touch {marker}"
        self.tasks_path.write_text(json.dumps({"tasks": [self.task_def]}))
        row = self.bench(chat=lambda m, t: GOOD_FIX).run("calc-add")
        self.assertIn("clone failed", row["error"])
        self.assertFalse(marker.exists())

    def test_option_like_url_or_sha_is_refused(self):
        for key, val in (("url", "--upload-pack=touch /tmp/x"), ("sha", "--orphan")):
            task = dict(self.task_def, **{key: val})
            with self.assertRaises(eval_bench.EvalError):
                self.bench().prepare(task)

    def test_git_calls_use_argument_lists(self):
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        seen = []
        orig = b._run_proc

        def spy(cmd, *a, **k):
            seen.append((cmd, k.get("shell", False)))
            return orig(cmd, *a, **k)

        b._run_proc = spy
        b.run("calc-add")
        gits = [c for c, sh in seen if isinstance(c, list) and c[0] == "git"]
        self.assertTrue(gits)
        self.assertFalse(any(sh and "git " in c for c, sh in seen if isinstance(c, str)))


# ------------------------------------------------------------------ item 5: timeouts
class TimeoutTest(Base):
    def test_timeout_kills_the_process_group_and_is_rc_124(self):
        pidfile = self.tmp / "child.pid"
        script = self.tmp / "slow.py"
        script.write_text(
            "import subprocess, sys, time\n"
            "p = subprocess.Popen(['sleep', '60'])\n"
            f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
            "time.sleep(60)\n")
        self.task_def["verifier"] = [f"{PY} {script}"]
        self.tasks_path.write_text(json.dumps({"tasks": [self.task_def]}))
        b = self.bench(verifier_timeout=1)
        task = b.task("calc-add")
        repo = b.prepare(task)
        t0 = time.time()
        check = b.verify(task, repo)
        self.assertLess(time.time() - t0, 15)
        self.assertFalse(check["ok"])
        self.assertEqual(check["runs"][0]["rc"], 124)
        self.assertIn("timed out", check["runs"][0]["out"])
        pid = int(pidfile.read_text())
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            self.fail(f"grandchild {pid} survived the timeout")

    def test_timeout_during_a_run_is_a_failed_turn_not_an_exception(self):
        self.task_def["verifier"] = [f"{PY} -c 'import time; time.sleep(30)'"]
        self.tasks_path.write_text(json.dumps({"tasks": [self.task_def]}))
        row = self.bench(chat=lambda m, t: GOOD_FIX, verifier_timeout=1, max_turns=1).run("calc-add")
        self.assertFalse(row["passed"])
        self.assertTrue(row["baseline_failed"])
        self.assertEqual(row["last_failure"]["rc"], 124)
        self.assertNotIn("error", row)


# ------------------------------------------------------- item 8: atomic start + cancel
class StartCancelTest(Base):
    def test_start_is_atomic(self):
        gate = threading.Event()

        def chat(m, t):
            gate.wait(10)
            return "GIVE_UP"

        b = self.bench(chat=chat)
        th = b.start("calc-add")
        self.assertTrue(b.progress()["running"])
        with self.assertRaises(eval_bench.EvalError):
            b.start("calc-add")
        gate.set()
        th.join(10)
        self.assertFalse(b.progress()["running"])
        self.assertFalse(b._lock.locked())

    def test_concurrent_starts_only_one_wins(self):
        gate = threading.Event()
        b = self.bench(chat=lambda m, t: (gate.wait(10), "GIVE_UP")[1])
        wins, losses = [], []
        barrier = threading.Barrier(8)

        def go():
            barrier.wait()
            try:
                wins.append(b.start("calc-add"))
            except eval_bench.EvalError:
                losses.append(1)

        ts = [threading.Thread(target=go) for _ in range(8)]
        [x.start() for x in ts]
        [x.join() for x in ts]
        self.assertEqual((len(wins), len(losses)), (1, 7))
        gate.set()
        wins[0].join(10)

    def test_cancel_between_turns_restores_the_workspace(self):
        holder = {}

        def chat(m, t):
            holder["b"].cancel()
            return GOOD_FIX

        b = holder["b"] = self.bench(chat=chat)
        row = b.run("calc-add")
        self.assertFalse(row["passed"])
        self.assertTrue(row["cancelled"])
        self.assertEqual(row["turns"], 0)                  # the fix was never verified
        p = b.progress()
        self.assertTrue(p["cancel_requested"])
        self.assertTrue(p["cancelled"])
        self.assertEqual(p["stage"], "cancelled")
        self.assertEqual((self.repo() / "calc.py").read_text(), "def add(a, b):\n    return a - b\n")
        self.assertTrue(json.loads(self.results.read_text())[0]["cancelled"])

    def test_cancel_kills_a_running_verifier(self):
        self.task_def["verifier"] = [f"{PY} -c 'import time; time.sleep(60)'"]
        self.tasks_path.write_text(json.dumps({"tasks": [self.task_def]}))
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        th = b.start("calc-add")
        for _ in range(200):
            if b._proc is not None:
                break
            time.sleep(0.05)
        self.assertIsNotNone(b._proc)
        t0 = time.time()
        self.assertTrue(b.cancel())
        th.join(15)
        self.assertFalse(th.is_alive())
        self.assertLess(time.time() - t0, 10)
        row = b.results()[0]
        self.assertTrue(row["cancelled"])
        self.assertFalse(row["passed"])

    def test_cancel_when_idle_is_a_noop(self):
        b = self.bench(chat=lambda m, t: GOOD_FIX)
        self.assertFalse(b.cancel())
        row = b.run("calc-add")                        # a stale flag must not leak in
        self.assertTrue(row["passed"], row)

    def test_progress_reports_elapsed(self):
        gate = threading.Event()
        b = self.bench(chat=lambda m, t: (gate.wait(10), "GIVE_UP")[1])
        th = b.start("calc-add")
        time.sleep(0.2)
        p = b.progress()
        self.assertGreater(p["elapsed"], 0)
        for key in ("running", "cancel_requested", "cancelled", "started", "run_id"):
            self.assertIn(key, p)
        gate.set()
        th.join(10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
