#!/usr/bin/env python3
"""Private coding eval — score the active model against tasks from your own repos.

Every public coding benchmark is contaminated in one direction or another: the
suite either over-rewards models that were trained near it or over-punishes
harnesses that were tuned to one prompt shape. This module sidesteps both by
grading on tasks taken from real merged PRs in real repositories: the checkout
holds the tests that describe the fix, the production hunks are reversed, and
the verifier command is the grade. No judge model, no rubric, no vibes.

A task is a small JSON record:

    {
      "id": "ic-strata-timeout",
      "repo": "inference-console",
      "url": "https://github.com/you/inference-console.git",
      "sha": "<merge commit>",
      "language": "python",
      "domain": "engine CLI supervisor",
      "type": "fix",
      "subdir": "",                       # work inside a subdirectory, optional
      "setup": ["uv venv -q .venv && ..."],      # once per workspace
      "verifier": [".venv/bin/python -m pytest -q tests/test_x.py -k y"],
      "break": {"patch": "patches/x.prod.patch", "reverse": true},
      "test_paths": ["tests/"],           # the model may not write these
      "prompt": "prompt.md"               # optional; defaults to a generated brief
    }

Grading rule, and the only rule: every verifier command exits 0.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path

FILE_BLOCK = re.compile(r"<<<FILE\s+([^\n>]+?)>>>[ \t]*\n(.*?)\n?<<<END>>>", re.S)
EDIT_BLOCK = re.compile(r"<<<EDIT\s+([^\n>]+?)>>>[ \t]*\n(.*?)\n?<<<END>>>", re.S)
EDIT_SPLIT = re.compile(r"<<<<<<<\s*OLD[ \t]*\n(.*?)\n?=======[ \t]*\n(.*?)\n?>>>>>>>\s*NEW", re.S)
READ_DIRECTIVE = re.compile(r"<<<READ\s+([^\n>]+?)>>>")
# The give-up sentinel counts only as a line of its own, never inside code or prose
# ("raise GIVE_UP_ERROR", "don't GIVE_UP yet").
GIVE_UP = re.compile(r"^[ \t*_`]*GIVE_UP[ \t*_`.!]*$", re.M)

DEFAULT_TEST_PATHS = ("tests/", "test/", "__tests__/", "spec/")
MAX_TREE_ENTRIES = 220
MAX_FILE_CHARS = 14000
MAX_READ_PER_TURN = 6

SYSTEM = (
    "You are a coding agent graded by a test command. You cannot run commands yourself; "
    "you request file contents and emit changes.\n\n"
    "To read a file, reply with the line:\n"
    "  <<<READ path/to/file>>>\n\n"
    "To change part of a file (preferred — exact, cheap, and safe on large files):\n"
    "  <<<EDIT path/to/file>>>\n"
    "  <<<<<<< OLD\n"
    "  <the exact existing lines, copied verbatim, enough to be unique>\n"
    "  =======\n"
    "  <the replacement lines>\n"
    "  >>>>>>> NEW\n"
    "  <<<END>>>\n\n"
    "To replace a whole small file:\n"
    "  <<<FILE path/to/file>>>\n"
    "  <the complete file, nothing omitted>\n"
    "  <<<END>>>\n\n"
    "Rules: never modify tests, fixtures, or verifier config; they are the specification. "
    "An OLD block must match the file exactly once or the edit is rejected. Keep changes "
    "minimal and in the project's existing style. If you are confident the code is already "
    "correct, reply with the word GIVE_UP and nothing else."
)


class EvalError(RuntimeError):
    pass


class EvalCancelled(EvalError):
    pass


# Files the model may never write no matter what the task lists: verifier config,
# interpreter start-up hooks, and the environments the verifier runs in. A model that
# can edit conftest.py or a .pth file can make any test suite pass.
PROTECTED_DIRS = (".git/", ".venv/", "venv/", "node_modules/")
PROTECTED_NAMES = frozenset({
    "conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml", "package.json",
    "sitecustomize.py", "usercustomize.py", ".git", "noxfile.py",
})
PROTECTED_GLOBS = ("*.pth", "*.config.js", "*.config.ts", "*.config.mjs", "*.config.cjs",
                   "jest.config*", "vitest.config*", "vitest.workspace*", "jest.setup*",
                   "vitest.setup*")


def _norm(rel: str) -> str:
    """Case- and separator-insensitive form of a repo-relative path.

    APFS (and NTFS) are case-insensitive by default, so TESTS/x.py is tests/x.py on
    disk; comparing anything but the folded form lets the model walk around the guard.
    """
    rel = os.path.normcase(str(rel)).replace(os.sep, "/").replace("\\", "/").casefold()
    while rel.startswith("./"):
        rel = rel.removeprefix("./")
    return rel


def _is_test_path(rel: str, patterns) -> bool:
    """True when rel is a test, fixture, or verifier-config path.

    The task's test_paths ADD to DEFAULT_TEST_PATHS and the protected config set;
    they never replace them.
    """
    rel = _norm(rel)
    if not rel or rel == ".":
        return False
    parts = rel.split("/")
    name = parts[-1]
    if name in PROTECTED_NAMES or any(fnmatch.fnmatchcase(name, g) for g in PROTECTED_GLOBS):
        return True
    for p in (*DEFAULT_TEST_PATHS, *PROTECTED_DIRS, *(patterns or ())):
        p = _norm(p)
        if not p:
            continue
        if p.endswith("/"):
            if rel.startswith(p) or f"/{p}" in f"/{rel}" or rel == p.rstrip("/"):
                return True
        elif rel == p or rel.endswith(f"/{p}") or rel.startswith(f"{p}/") \
                or fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(name, p):
            return True
    return False


def _tree(root: Path, subdir: str = "") -> str:
    """A depth-limited file listing; enough for the model to orient without dumping the repo."""
    base = (root / subdir) if subdir else root
    out, count = [], 0
    skip = {".git", "node_modules", ".venv", "venv", "target", "__pycache__", "dist", "build"}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in skip and not d.startswith("."))
        rel_dir = os.path.relpath(dirpath, base)
        for f in sorted(filenames)[:40]:
            rel = f if rel_dir == "." else f"{rel_dir}/{f}"
            out.append(rel)
            count += 1
            if count >= MAX_TREE_ENTRIES:
                out.append("… truncated")
                return "\n".join(out)
    return "\n".join(out)


def _tail(text: str, limit: int = 4000) -> str:
    text = text or ""
    return text if len(text) <= limit else "…\n" + text[-limit:]


def _purge_pycache(target: Path, root: Path):
    """Drop cached bytecode for a rewritten file.

    A rewrite that keeps the same byte length inside the same mtime tick leaves a
    .pyc that still validates (CPython checks mtime seconds + size), so the verifier
    would grade the previous code. Cheap to delete, expensive to debug.
    """
    for directory in [target.parent, *target.parents]:
        if directory != root and root not in directory.parents and directory != target.parent:
            break
        cache = directory / "__pycache__"
        if cache.is_dir():
            for pyc in cache.glob(f"{target.stem}.*pyc"):
                try:
                    pyc.unlink()
                except OSError:
                    pass
        if directory == root:
            break


class EvalBench:
    """Task registry, workspace provisioner, and the model-driven fix loop."""

    def __init__(self, tasks_path, work_dir, results_path, chat=None,
                 max_turns: int = 4, verifier_timeout: int = 900, log=None):
        self.tasks_path = Path(tasks_path)
        self.work_dir = Path(work_dir)
        self.results_path = Path(results_path)
        self.chat = chat                      # chat(messages, max_tokens) -> str
        self.max_turns = max(1, int(max_turns or 4))
        self.verifier_timeout = int(verifier_timeout)
        self._log = log
        self._lock = threading.Lock()
        self._results_lock = threading.Lock()
        self._cancel = threading.Event()
        self._proc = None                     # the live setup/verifier Popen, for cancel
        self._progress = {"running": False, "task": "", "stage": "", "turn": 0,
                          "lines": [], "started": 0, "run_id": "",
                          "cancel_requested": False, "cancelled": False, "elapsed": 0}

    # ---------------------------------------------------------------- registry
    def tasks(self) -> list[dict]:
        if not self.tasks_path.exists():
            return []
        try:
            data = json.loads(self.tasks_path.read_text())
        except Exception as e:
            raise EvalError(f"{self.tasks_path}: {e}")
        rows = data.get("tasks", data) if isinstance(data, dict) else data
        return [t for t in rows if isinstance(t, dict) and t.get("id")]

    def task(self, task_id: str) -> dict:
        for t in self.tasks():
            if t["id"] == task_id:
                return t
        raise EvalError(f"unknown task: {task_id}")

    def results(self) -> list[dict]:
        try:
            raw = self.results_path.read_text()
        except FileNotFoundError:
            return []
        except (OSError, UnicodeError):
            return []
        try:
            rows = json.loads(raw)
        except ValueError:
            self._quarantine_results()
            return []
        return rows if isinstance(rows, list) else []

    def _quarantine_results(self):
        """Move an unparseable results file aside so the next save doesn't wipe it."""
        dest = self.results_path.with_name(
            f"{self.results_path.name}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}")
        try:
            os.replace(self.results_path, dest)
            self._note(f"results file was corrupt; moved to {dest.name}")
        except OSError:
            pass

    def _write_results(self, rows: list):
        """tmp + fsync + rename, so a crash mid-write never leaves half a JSON file."""
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.results_path.with_name(f".{self.results_path.name}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            f.write(json.dumps(rows, indent=1))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.results_path)

    def _save_result(self, row: dict):
        with self._results_lock:
            rows = self.results()
            rows.insert(0, row)
            self._write_results(rows[:200])

    def clear_results(self):
        with self._results_lock:
            self._write_results([])

    # ---------------------------------------------------------------- progress
    def progress(self) -> dict:
        p = dict(self._progress)
        if p.get("running") and p.get("started"):
            p["elapsed"] = round(time.time() - p["started"], 1)
        return p

    def _note(self, msg: str):
        self._progress["lines"] = (self._progress["lines"] + [msg])[-200:]
        if self._log:
            try:
                self._log(msg)
            except Exception:
                pass

    # ---------------------------------------------------------------- workspace
    def workspace(self, task: dict) -> Path:
        return self.work_dir / task["id"]

    def _run_proc(self, cmd, cwd: Path, timeout: int | None = None, shell: bool = False,
                  env: dict | None = None, cancellable: bool = True):
        """Run cmd in its own session so a timeout or cancel kills the whole tree.

        With shell=True the direct child is /bin/sh; killing only that pid leaves the
        real verifier (pytest, cargo, node…) running and holding the pipes. A timeout
        becomes a failed run with rc 124, the same code coreutils' timeout(1) uses.
        """
        timeout = timeout or self.verifier_timeout
        if cancellable and self._cancel.is_set():
            return subprocess.CompletedProcess(cmd, 130, "", "cancelled before start")
        proc = subprocess.Popen(cmd, shell=shell, cwd=str(cwd), env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                errors="replace", start_new_session=True)
        if cancellable:
            self._proc = proc
            if self._cancel.is_set():               # cancel raced the launch
                _killpg(proc)
        try:
            out, err = proc.communicate(timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            _killpg(proc)
            try:
                out, err = proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:      # a grandchild escaped the group
                out, err = "", ""
            rc = 124
            err = (err or "") + f"\n[timed out after {timeout}s; process group killed]"
        finally:
            if cancellable and self._proc is proc:
                self._proc = None
        return subprocess.CompletedProcess(cmd, rc, out or "", err or "")

    def _sh(self, cmd: str, cwd: Path, timeout: int | None = None):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
        return self._run_proc(cmd, cwd, timeout, shell=True, env=env)

    def _git(self, args: list, repo: Path, timeout: int = 900, cwd: Path | None = None):
        """git with an argument list (no shell) pinned to repo's own .git.

        GIT_DIR/GIT_WORK_TREE stop git from walking up into an enclosing repository
        (the panel's own checkout, a dotfiles repo in $HOME…) when the workspace copy
        has no .git yet or it was deleted; reset/clean there would be destructive.
        """
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1",
                   GIT_CEILING_DIRECTORIES=str(Path(repo).resolve().parent))
        if (Path(repo) / ".git").is_dir():
            env.update(GIT_DIR=str(Path(repo).resolve() / ".git"),
                       GIT_WORK_TREE=str(Path(repo).resolve()))
        argv = ["git", "-c", "user.name=eval-bench", "-c", "user.email=eval-bench@localhost",
                "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args]
        return self._run_proc(argv, cwd or repo, timeout, env=env, cancellable=False)

    def _git_ok(self, args: list, repo: Path, what: str, timeout: int = 900, cwd=None):
        r = self._git(args, repo, timeout, cwd)
        if r.returncode != 0:
            raise EvalError(f"{what} failed: {_tail(r.stdout + r.stderr, 800)}")
        return r

    # The setup's environments survive a reset; everything else untracked is removed.
    KEEP = (".venv", "venv", "node_modules")

    def _baseline_path(self, task: dict) -> Path:
        return self.workspace(task) / ".baseline.json"

    def _snapshot_baseline(self, task: dict, repo: Path):
        """Record the provisioned (pre-break) state that every run resets to.

        local_path copies get their own git init + baseline commit; clones record HEAD.
        Untracked paths that setup produced (venvs, egg-info, build output) are kept
        out of git clean so a reset doesn't undo the setup.
        """
        if not (repo / ".git").is_dir():
            self._git_ok(["init", "-q"], repo, "git init")
            self._git_ok(["add", "-A"], repo, "git add")
            self._git_ok(["commit", "-q", "--allow-empty", "--no-verify", "-m",
                          "eval baseline"], repo, "baseline commit")
        head = self._git_ok(["rev-parse", "HEAD"], repo, "rev-parse").stdout.strip()
        r = self._git_ok(["ls-files", "--others", "--directory", "--no-empty-directory"],
                         repo, "ls-files")
        keep = sorted({*self.KEEP, *(ln.strip().rstrip("/") for ln in r.stdout.splitlines()
                                     if ln.strip())})
        self._baseline_path(task).write_text(json.dumps({"head": head, "keep": keep}))

    def _reset(self, task: dict, repo: Path):
        """git reset --hard <baseline> && git clean -fdx (minus setup artifacts)."""
        try:
            base = json.loads(self._baseline_path(task).read_text())
            head = base["head"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise EvalError(f"workspace has no baseline: {e}")
        if not (repo / ".git").is_dir():
            raise EvalError(f"workspace lost its .git: {repo}")
        self._git_ok(["reset", "-q", "--hard", head], repo, "workspace reset")
        excludes = [a for k in base.get("keep") or self.KEEP for a in ("-e", f"/{k}")]
        self._git_ok(["clean", "-q", "-f", "-d", "-x", *excludes], repo, "workspace clean")

    def _diff(self, repo: Path) -> str:
        """The model's changes against the baseline, captured before the reset."""
        self._git(["add", "-A", "-N"], repo, 120)
        return _tail(self._git(["diff", "--no-color", "HEAD"], repo, 120).stdout, 20000)

    def prepare(self, task: dict) -> Path:
        """Clone at the graded commit, run setup, snapshot a baseline, then break it.

        Cached per task: later runs reset to the baseline instead of re-cloning.
        """
        ws = self.workspace(task)
        repo = ws / "repo"
        sentinel = ws / ".prepared"
        if sentinel.exists() and repo.exists() and self._baseline_path(task).exists():
            self._reset(task, repo)
        else:
            ws.mkdir(parents=True, exist_ok=True)
            sentinel.unlink(missing_ok=True)
            if repo.exists():
                shutil.rmtree(repo)
            url = str(task.get("url") or "")
            local = task.get("local_path") or ""
            sha = str(task.get("sha") or "")
            for name, val in (("url", url), ("sha", sha)):
                if val.startswith("-") or "\n" in val:
                    raise EvalError(f"task {task['id']}: refusing suspicious {name} {val!r}")
            if url:
                self._git_ok(["clone", "-q", "--", url, "repo"], ws, "clone", 1800, cwd=ws)
            elif local:
                shutil.copytree(os.path.expanduser(local), repo,
                                ignore=shutil.ignore_patterns(".git", "node_modules", ".venv"))
            else:
                raise EvalError(f"task {task['id']} has neither url nor local_path")
            if sha:
                if not (repo / ".git").is_dir():
                    raise EvalError(f"task {task['id']}: sha needs a git url, not local_path")
                r = self._git(["checkout", "-q", "--detach", sha], repo, 900)
                if r.returncode != 0:
                    self._git(["fetch", "-q", "--depth", "1", "origin", sha], repo, 1800)
                    self._git_ok(["checkout", "-q", "--detach", sha], repo, "checkout", 900)
            for cmd in task.get("setup") or []:
                r = self._sh(cmd, repo / (task.get("subdir") or "."), timeout=3600)
                if r.returncode != 0:
                    raise EvalError(f"setup failed: {cmd}\n{_tail(r.stdout + r.stderr, 1200)}")
            self._snapshot_baseline(task, repo)
            sentinel.write_text("ok")

        br = task.get("break") or {}
        patch = br.get("patch")
        if patch:
            patch_path = (self.tasks_path.parent / patch)
            if not patch_path.exists():
                raise EvalError(f"break patch missing: {patch_path}")
            flags = ["-R"] if br.get("reverse", True) else []
            self._git_ok(["apply", *flags, "--whitespace=nowarn", str(patch_path.resolve())],
                         repo, "break patch")
        return repo

    def verify(self, task: dict, repo: Path) -> dict:
        cwd = repo / (task.get("subdir") or ".")
        outs = []
        for cmd in task.get("verifier") or []:
            r = self._sh(cmd, cwd)
            outs.append({"cmd": cmd, "rc": r.returncode, "out": _tail(r.stdout + r.stderr)})
            if r.returncode != 0:
                return {"ok": False, "runs": outs}
        return {"ok": bool(outs), "runs": outs}

    # ---------------------------------------------------------------- tamper check
    _HASH_SKIP = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}

    def _protected_hashes(self, task: dict, repo: Path) -> dict:
        """sha256 of every protected file (tests, fixtures, verifier config).

        Taken after prepare() and compared before each verify: whatever route a write
        took, a changed test means the run is graded as tampered, not as a pass. The
        environment dirs are skipped (large; the write guard already refuses them).
        """
        root = repo.resolve()
        sub = (task.get("subdir") or "").strip()
        base = (root / sub).resolve() if sub else root
        pats = task.get("test_paths")
        out = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in self._HASH_SKIP]
            for f in filenames:
                p = Path(dirpath) / f
                rel = os.path.relpath(p, root)
                hit = _is_test_path(rel, pats)
                if not hit and base != root and base in p.parents:
                    hit = _is_test_path(os.path.relpath(p, base), pats)
                if not hit:
                    continue
                try:
                    out[rel.replace(os.sep, "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
                except OSError:
                    out[rel.replace(os.sep, "/")] = "unreadable"
        return out

    def _tampered(self, task: dict, repo: Path, before: dict) -> list[str]:
        after = self._protected_hashes(task, repo)
        return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))

    # ---------------------------------------------------------------- the loop
    def _brief(self, task: dict, repo: Path, check: dict) -> str:
        sub = task.get("subdir") or ""
        base = repo / sub if sub else repo
        prompt_file = task.get("prompt")
        if prompt_file:
            p = self.tasks_path.parent / prompt_file
            brief = p.read_text() if p.exists() else ""
        else:
            brief = f"Task: make the failing verifier pass in the {task.get('language','')} project."
        fail = ""
        for run in check.get("runs") or []:
            if run["rc"] != 0:
                fail = f"\n$ {run['cmd']}\n{run['out']}"
                break
        return (
            f"{brief}\n\n"
            f"## Repository tree\n```\n{_tree(base, '')}\n```\n\n"
            f"## Failing verifier\n```{fail or '(verifier did not run)'}\n```\n\n"
            "Reply with <<<READ path>>> for any file you need to see, or with the complete "
            "rewritten file(s) in <<<FILE path>>> … <<<END>>> blocks."
        )

    def _target(self, repo: Path, task: dict, rel: str, write: bool = True) -> tuple[Path, str]:
        """Resolve a model-supplied path. Returns (absolute target, display rel).

        Paths are relative to the task's subdir (that is the tree the model was shown);
        the escape check is against the repository root so ../ inside the repo is fine.
        """
        rel = (rel or "").strip()
        if not rel:
            raise EvalError("empty path")
        root = repo.resolve()
        sub = (task.get("subdir") or "").strip()
        base = (root / sub).resolve() if sub else root
        target = (base / rel).resolve()
        if target == root or target == base:
            raise EvalError(f"{rel} is a directory, not a file")
        if root not in target.parents:
            raise EvalError(f"{rel} escapes the repository")
        if write:
            from_root = os.path.relpath(target, root)
            protected = _is_test_path(from_root, task.get("test_paths"))
            if not protected and base != root and base in target.parents:
                protected = _is_test_path(os.path.relpath(target, base), task.get("test_paths"))
            if protected:
                raise EvalError(f"{rel} is a test path and may not be modified")
        return target, rel

    def _apply_writes(self, repo: Path, task: dict, text: str) -> tuple[list[str], str]:
        """Apply FILE rewrites and EDIT (search/replace) blocks.

        Refuses anything outside the repo or inside the tests. An EDIT whose OLD block
        matches zero or several places is rejected rather than guessed at. Every block
        is judged on its own: one bad path never aborts the rest of the turn.
        """
        written, rejected = [], []
        root = repo.resolve()

        for rel, body in FILE_BLOCK.findall(text):
            try:
                target, rel = self._target(repo, task, rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(body.rstrip("\n") + "\n")
                _purge_pycache(target, root)
                written.append(rel)
            except EvalError as e:
                rejected.append(str(e))
            except (OSError, UnicodeError) as e:
                rejected.append(f"{rel.strip()}: {type(e).__name__}: {e}")

        for rel, body in EDIT_BLOCK.findall(text):
            try:
                target, rel = self._target(repo, task, rel)
                if not target.is_file():
                    raise EvalError(f"{rel} does not exist")
                parts = EDIT_SPLIT.search(body)
                if not parts:
                    raise EvalError(f"{rel}: malformed EDIT (need OLD/=======/NEW)")
                old, new = parts.group(1), parts.group(2)
                src = target.read_text()
                hits = src.count(old)
                if hits != 1:
                    raise EvalError(f"{rel}: OLD block matched {hits} times, need exactly 1")
                target.write_text(src.replace(old, new, 1))
                _purge_pycache(target, root)
                written.append(rel)
            except EvalError as e:
                rejected.append(str(e))
            except (OSError, UnicodeError) as e:
                rejected.append(f"{rel.strip()}: {type(e).__name__}: {e}")
        return written, "; ".join(rejected)

    def _read_requested(self, repo: Path, text: str, task: dict | None = None) -> str:
        chunks = []
        for rel in READ_DIRECTIVE.findall(text)[:MAX_READ_PER_TURN]:
            rel = rel.strip()
            try:
                target, rel = self._target(repo, task or {}, rel, write=False)
                if not target.is_file():
                    chunks.append(f"<<<{rel}>>>\n(no such file)")
                    continue
                body = target.read_text(errors="replace")[:MAX_FILE_CHARS]
                chunks.append(f"<<<{rel}>>>\n{body}\n<<<END>>>")
            except EvalError as e:
                msg = str(e)
                chunks.append(f"<<<{rel}>>>\n(outside the repository)" if "escapes" in msg
                              else f"<<<{rel}>>>\n({msg})")
            except (OSError, UnicodeError) as e:
                chunks.append(f"<<<{rel}>>>\n(unreadable: {type(e).__name__})")
        return "\n\n".join(chunks)

    def run(self, task_id: str, model: str = "", max_tokens: int = 4096) -> dict:
        """Run one task synchronously. Raises EvalError if a run is already going."""
        self._claim(task_id)
        return self._run_held(task_id, model, max_tokens)

    def start(self, task_id: str, model: str = "", max_tokens: int = 4096) -> threading.Thread:
        """Claim the bench and run in a background thread; check and start are atomic.

        Two requests racing through the panel can't both start: whichever loses the
        non-blocking lock acquire gets EvalError straight away.
        """
        self._claim(task_id)
        try:
            th = threading.Thread(target=self._run_held, args=(task_id, model, max_tokens),
                                  daemon=True, name=f"eval-{task_id}")
            th.start()
        except BaseException:
            self._progress["running"] = False
            self._lock.release()
            raise
        return th

    def cancel(self) -> bool:
        """Ask the running task to stop: kills the live verifier/setup process group.

        The flag is checked between turns and before each verify; a chat request that
        is already in flight finishes first. The workspace is reset by the run itself.
        """
        if not self._progress.get("running"):
            return False
        self._cancel.set()
        self._progress["cancel_requested"] = True
        self._note("cancel requested")
        proc = self._proc
        if proc is not None and proc.poll() is None:
            _killpg(proc)
        return True

    def _claim(self, task_id: str):
        if not self.chat:
            raise EvalError("no chat backend wired up")
        if not self._lock.acquire(blocking=False):
            raise EvalError("an eval run is already in progress")
        self._cancel.clear()
        self._progress = {"running": True, "task": task_id, "stage": "provisioning",
                          "turn": 0, "lines": [], "started": time.time(),
                          "run_id": uuid.uuid4().hex[:10], "cancel_requested": False,
                          "cancelled": False, "elapsed": 0}

    def _check_cancel(self):
        if self._cancel.is_set():
            raise EvalCancelled("cancelled")

    def _run_held(self, task_id: str, model: str, max_tokens: int) -> dict:
        """The fix loop. The caller holds self._lock; this releases it."""
        t0 = self._progress.get("started") or time.time()
        run_id = self._progress.get("run_id") or uuid.uuid4().hex[:10]
        row = {"id": run_id, "task": task_id, "model": model, "ts": t0,
               "passed": False, "turns": 0, "seconds": 0, "transcript": []}
        task = repo = None
        try:
            task = self.task(task_id)
            repo = self.workspace(task) / "repo"
            self._note(f"preparing {task_id}")
            self._check_cancel()
            self.prepare(task)
            guarded = self._protected_hashes(task, repo)
            self._check_cancel()
            self._progress["stage"] = "baseline"
            check = self.verify(task, repo)
            self._check_cancel()
            row["baseline_failed"] = not check["ok"]
            self._note("baseline: verifier fails as expected" if not check["ok"]
                       else "baseline: verifier already passes — task has no signal")
            if check["ok"]:
                row["error"] = "verifier passed before any change; task rejected"
                return row

            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": self._brief(task, repo, check)}]
            for turn in range(1, self.max_turns + 1):
                self._check_cancel()
                self._progress["turn"] = turn
                self._progress["stage"] = f"turn {turn}"
                self._note(f"turn {turn}: asking {model or 'the active model'}")
                reply = self.chat(msgs, max_tokens) or ""
                row["transcript"].append({"turn": turn, "reply": _tail(reply, 6000)})
                self._check_cancel()
                if GIVE_UP.search(reply) and not (FILE_BLOCK.search(reply) or EDIT_BLOCK.search(reply)):
                    self._note("model gave up")
                    break
                reads = READ_DIRECTIVE.findall(reply)
                if reads and not (FILE_BLOCK.search(reply) or EDIT_BLOCK.search(reply)):
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": self._read_requested(repo, reply, task)})
                    continue
                written, rejected = self._apply_writes(repo, task, reply)
                if rejected:
                    row.setdefault("rejected", []).append(rejected)
                    self._note(f"rejected writes: {rejected}")
                if written:
                    self._note(f"wrote {', '.join(written)}")
                msgs.append({"role": "assistant", "content": reply})
                row["turns"] = turn
                changed = self._tampered(task, repo, guarded)
                if changed:
                    row["tampered"] = True
                    row["error"] = "protected files changed: " + ", ".join(changed[:20])
                    self._note(f"tamper: {row['error']}")
                    break
                check = self.verify(task, repo)
                self._check_cancel()
                if check["ok"]:
                    row["passed"] = True
                    self._note(f"PASS after {turn} turn(s)")
                    break
                fail = next((r for r in check["runs"] if r["rc"] != 0), {})
                row["last_failure"] = {"cmd": fail.get("cmd", ""), "rc": fail.get("rc"),
                                       "out": fail.get("out", "")}
                self._note(f"turn {turn}: still failing ({fail.get('cmd','')})")
                msgs.append({"role": "user", "content":
                             f"The verifier still fails:\n\n$ {fail.get('cmd','')}\n{fail.get('out','')}\n\n"
                             "Emit an <<<EDIT path>>> block (OLD / ======= / NEW) or the complete "
                             "file in <<<FILE path>>> … <<<END>>>."})
            return row
        except EvalCancelled:
            row["passed"] = False
            return row
        except EvalError as e:
            row["error"] = str(e)
            self._note(f"error: {e}")
            return row
        except Exception as e:                      # never kill the panel thread
            row["error"] = f"{type(e).__name__}: {e}"
            self._note(f"error: {row['error']}")
            return row
        finally:
            self._wrap_up(row, t0, task, repo)

    def _wrap_up(self, row: dict, t0: float, task, repo):
        """Capture the diff, restore the workspace, save the row, release the bench."""
        try:
            if task is not None and repo is not None and (repo / ".git").is_dir() \
                    and self._baseline_path(task).exists():
                self._progress["stage"] = "restoring workspace"
                try:
                    row["diff"] = self._diff(repo)
                except Exception:
                    pass
                try:
                    self._reset(task, repo)
                except Exception as e:
                    row.setdefault("error", f"workspace reset failed: {e}")
                    self._note(f"workspace reset failed: {e}")
            if self._cancel.is_set():
                row["cancelled"] = True
                row["passed"] = False
                row.setdefault("error", "cancelled")
                self._progress["cancelled"] = True
                self._note("run cancelled")
            try:
                self._finish(row, t0)
            except Exception as e:
                self._note(f"could not save result: {type(e).__name__}: {e}")
        finally:
            self._proc = None
            self._progress["running"] = False
            self._progress["stage"] = "cancelled" if self._cancel.is_set() else "done"
            self._progress["elapsed"] = round(time.time() - t0, 1)
            self._lock.release()

    def _finish(self, row: dict, t0: float) -> dict:
        row["seconds"] = round(time.time() - t0, 1)
        self._save_result(row)
        return row


def _killpg(proc):
    """SIGKILL the process group started with start_new_session=True."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def shlex_quote(s: str) -> str:
    import shlex
    return shlex.quote(s)