#!/usr/bin/env python3
"""Engine updates (routes/updates.py): what counts as newer, and that a bad new version never replaces a
working one. Real git checkouts and a real signature; the engines and the compiler are small fakes.

    python3 -m pytest tests/test_engine_updates.py
"""
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if "panel" not in sys.modules:
    os.environ["HOME"] = tempfile.mkdtemp(prefix="inference-console-updates-")
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
from fastapi import HTTPException  # noqa: E402

CMAKE = """#!/bin/sh
[ "$1" = --build ] || exit 0
mkdir -p build/bin
echo half > build/bin/llama-server
grep -q broken version && { echo "error: it does not compile"; exit 2; }
printf '#!/bin/sh\\necho version %s\\n' "$(cat version)" > build/bin/llama-server
chmod +x build/bin/llama-server
"""
KEYHOLE = """#!{py}
import json, sys
a = sys.argv[1:]
print(json.dumps({{"ok": {ok}, "family": "Qwen4-35B-A3B", "errors": [], "mtp": {{"file": a[a.index("--mtp") + 1] if "--mtp" in a else None}}}}))
"""


def git(folder, *args):
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", "-C", str(folder), *who, *args], check=True, capture_output=True, text=True).stdout.strip()


def commit(folder: Path, name: str, text: str) -> str:
    (folder / name).write_text(text)
    git(folder, "add", name)
    git(folder, "commit", "-qm", text)
    return git(folder, "rev-parse", "HEAD")


def script(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


@pytest.fixture()
def box(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "HOME", tmp_path)
    monkeypatch.setattr(panel, "AVALON_BIN", str(tmp_path / "avalon/build/bin/llama-server"))
    monkeypatch.setattr(panel, "KEYHOLE_HOME", tmp_path / "keyhole")
    monkeypatch.setattr(panel, "strata_bin", lambda: None)
    monkeypatch.setattr(panel, "_keyhole_supported", lambda: True)
    monkeypatch.setattr(panel, "_gpu_busy", lambda *a: None)
    monkeypatch.setattr(panel.SMGR, "status", lambda *a, **k: {"running": False})
    monkeypatch.setattr(panel.MAYA, "status", lambda *a, **k: {"running": False})
    monkeypatch.setattr(panel.MAYA, "_maya_dir", lambda: tmp_path / "project-maya")
    script(tmp_path / "bin/cmake", CMAKE)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    panel._update_checks.clear()
    panel.SETUP_JOB.update(name=None, state="idle")
    yield tmp_path
    panel._update_checks.clear()
    panel.SETUP_JOB.update(name=None, state="idle")
    panel.SETUP_JOB["log"].clear()


def update(engine: str) -> str:
    """Runs the update to its end and returns the last line of its log."""
    panel.api_setup_update(panel.EngineUpdateBody(engine=engine, confirm=True))
    for _ in range(400):
        if panel.SETUP_JOB["state"] != "running":
            return panel.SETUP_JOB["log"][-1]
        time.sleep(0.05)
    raise AssertionError(list(panel.SETUP_JOB["log"]))


def check(engine: str) -> dict:
    return panel.api_setup_updates(refresh=True)["engines"][engine]


# ---------------------------------------------------------------- Avalon
@pytest.fixture()
def avalon(box):
    up = box / "upstream"
    up.mkdir()
    git(up, "init", "-q", "-b", "main")
    old = commit(up, "version", "1")
    git(box, "clone", "-q", str(up), "avalon")
    panel._build_avalon()
    return types.SimpleNamespace(up=up, src=box / "avalon", old=old, before=box / "avalon/build/bin.before",
                                 runs=lambda: subprocess.run([panel.AVALON_BIN], capture_output=True, text=True).stdout.strip())


def test_avalon_is_pulled_and_built(avalon):
    assert check("avalon")["update"] is False
    commit(avalon.up, "version", "2")
    st = check("avalon")
    assert st["update"] and st["note"] == "1 change behind" and not st["blocked"]
    assert update("avalon") == "done." and avalon.runs() == "version 2"
    assert not avalon.before.exists() and check("avalon")["update"] is False


def test_an_avalon_that_does_not_build_is_put_back(avalon):
    commit(avalon.up, "version", "broken")
    assert "The Avalon you had is back in place" in update("avalon") and panel.SETUP_JOB["state"] == "failed"
    assert avalon.runs() == "version 1" and git(avalon.src, "rev-parse", "HEAD") == avalon.old
    assert not avalon.before.exists() and not (avalon.src / "build/bin/source-commit").exists()
    assert check("avalon")["update"]                            # still on offer


def test_an_avalon_update_that_was_cut_off_is_offered_again(avalon):
    commit(avalon.up, "version", "broken")
    shutil.copytree(avalon.src / "build/bin", avalon.before)    # the panel stopped right after the pull
    (avalon.before / "source-commit").write_text(avalon.old)
    git(avalon.src, "pull", "-q", "--ff-only")
    (avalon.src / "build/bin/llama-server").write_text("half")
    st = check("avalon")
    assert st["update"] and st["note"] == "The last update was cut off"
    assert "back in place" in update("avalon")
    assert avalon.runs() == "version 1" and git(avalon.src, "rev-parse", "HEAD") == avalon.old


def test_avalon_with_own_changes_is_left_alone(avalon):
    commit(avalon.up, "version", "2")
    (avalon.src / "version").write_text("mine")
    assert "changed by hand" in check("avalon")["blocked"]
    assert "changed by hand" in update("avalon") and (avalon.src / "version").read_text() == "mine"
    git(avalon.src, "checkout", "-q", "version")
    commit(avalon.src, "own", "x")
    assert "commits of its own" in check("avalon")["blocked"]


# ---------------------------------------------------------------- Maya
def test_maya_moves_to_the_newest_release_but_not_over_own_changes(box, monkeypatch):
    up, root = box / "upstream", box / "project-maya"
    up.mkdir()
    git(up, "init", "-q", "-b", "main")
    commit(up, "VERSION", "1.2.32")
    git(box, "clone", "-q", str(up), str(root))
    commit(up, "VERSION", "2.0.0")
    git(up, "tag", "v2.0.0")
    commit(up, "VERSION", "2.1.0-dev")                          # newer than the release: not wanted
    asked = []
    monkeypatch.setattr(panel, "_latest_release", lambda repo: asked.append(repo) or "2.0.0")
    assert "does not come from GitHub" in check("maya")["error"]
    git(root, "remote", "set-url", "origin", "https://github.com/someone/project-maya.git")
    git(root, "config", f"url.{up}.insteadOf", "https://github.com/someone/project-maya.git")
    monkeypatch.setattr(panel, "_git", lambda folder, *a, _real=panel._git, **k:
                        "https://github.com/someone/project-maya.git" if a[0] == "remote" else _real(folder, *a, **k))
    (root / "VERSION").write_text("1.2.32 mine")
    assert "VERSION" in check("maya")["blocked"] and "changed by hand" in update("maya")
    git(root, "checkout", "-q", "VERSION")
    assert update("maya") == "done." and (root / "VERSION").read_text() == "2.0.0"
    assert asked[-1] == "someone/project-maya" and check("maya")["update"] is False


# ---------------------------------------------------------------- Keyhole
@pytest.fixture()
def keyhole(box, monkeypatch):
    key = box / "key.pem"
    if subprocess.run(["openssl", "genpkey", "-algorithm", "ed25519", "-out", str(key)], capture_output=True).returncode:
        pytest.skip("this openssl has no Ed25519")
    der = subprocess.run(["openssl", "pkey", "-in", str(key), "-pubout", "-outform", "DER"], check=True, capture_output=True).stdout
    monkeypatch.setattr(panel, "KEYHOLE_KEYS", ("MCowBQYDK2VwAyEA" + "A" * 43 + "=", base64.b64encode(der).decode()))
    monkeypatch.setattr(panel, "_latest_release", lambda repo: "0.1.34")
    monkeypatch.setattr(panel, "keyhole_models", lambda: [{"name": "Qwen4", "path": "/m/q.gguf", "arch": "qwen4exp", "draft": "/d/mtp.gguf"}])
    script(box / "keyhole/Keyhole-0.1.9/bin/keyhole-engine", KEYHOLE.format(py=sys.executable, ok=True))
    kit = types.SimpleNamespace(home=box / "keyhole", ok=True, version="0.1.34")

    def download(url, path, who=""):
        assert url.endswith("/v0.1.34/Keyhole-0.1.34-linux-x64.tar.gz")
        body = KEYHOLE.format(py=sys.executable, ok=kit.ok).encode()
        with tarfile.open(path, "w:gz") as tf:
            info = tarfile.TarInfo("Keyhole-0.1.34/bin/keyhole-engine")
            info.size, info.mode = len(body), 0o755
            tf.addfile(info, io.BytesIO(body))
        text = box / "signed.txt"
        text.write_text(f"Keyhole release\nversion {kit.version}\nfile {path.name}\nsha256 {panel._sha256(path)}\n")
        subprocess.run(["openssl", "pkeyutl", "-sign", "-inkey", str(key), "-rawin", "-in", str(text), "-out", str(box / "sig")], check=True)
    monkeypatch.setattr(panel, "_setup_download", download)
    monkeypatch.setattr(panel.httpx, "get", lambda url, **k: types.SimpleNamespace(
        text=base64.b64encode((box / "sig").read_bytes()).decode() + "\n", raise_for_status=lambda: None))
    return kit


def test_a_signed_keyhole_goes_next_to_the_old_one_and_takes_over(keyhole):
    st = check("keyhole")
    assert st["installed"] == "0.1.9" and st["latest"] == "0.1.34" and st["update"]      # by number, not by letter
    assert update("keyhole") == "done."
    assert "Keyhole-0.1.34" in panel.keyhole_bin() and (keyhole.home / "Keyhole-0.1.9").is_dir()
    assert not (keyhole.home / "updating").exists() and check("keyhole")["update"] is False


@pytest.mark.parametrize("change, says", [({"version": "0.1.33"}, "not signed by Keyhole's maker"), ({"ok": False}, "does not start Qwen4")])
def test_a_keyhole_that_is_not_right_is_not_used(keyhole, change, says):
    vars(keyhole).update(change)
    assert says in update("keyhole") and panel.SETUP_JOB["state"] == "failed"
    assert "Keyhole-0.1.9/" in panel.keyhole_bin() and [p.name for p in keyhole.home.iterdir()] == ["Keyhole-0.1.9"]


# ---------------------------------------------------------------- Strata, and what every update asks first
def test_strata_uses_its_own_updater(box, monkeypatch):
    report = {"ok": True, "engine": {"installed": {"version": "0.1.93"}, "offered": {"version": "0.1.98"}, "status": "available", "download_bytes": 491e6},
              "control": {"installed": "0.1.93", "offered": "0.1.100", "status": "available", "download_bytes": 97e6},
              "shape_engines": [{"installed": "0.1.94", "offered": "0.1.94", "status": "current", "download_bytes": 5}]}
    (box / "report.json").write_text(json.dumps(report))
    exe = script(box / "strata", f'#!/bin/sh\necho "$@" >> {box}/calls\ncase "$*" in *--check*) cat {box}/report.json;; *) echo switched;; esac\n')
    monkeypatch.setattr(panel, "strata_bin", lambda: str(exe))
    st = check("strata")
    assert (st["installed"], st["latest"], st["update"], st["note"]) == ("0.1.93", "0.1.98", True, "588 MB to download")
    monkeypatch.setattr(panel, "_gpu_busy", lambda *a: "Avalon")
    with pytest.raises(HTTPException) as e:
        update("strata")
    assert e.value.status_code == 409 and "Stop Avalon first" in e.value.detail
    monkeypatch.setattr(panel, "_gpu_busy", lambda *a: None)
    assert update("strata") == "done." and (box / "calls").read_text().splitlines()[-1] == "update --yes"


def test_an_update_needs_a_yes_and_an_installed_stopped_engine(avalon, monkeypatch):
    for body in ({"engine": "avalon"}, {"engine": "keyhole", "confirm": True}, {"engine": "bogus", "confirm": True}):
        with pytest.raises(HTTPException) as e:
            panel.api_setup_update(panel.EngineUpdateBody(**body))
        assert e.value.status_code == 400
    monkeypatch.setattr(panel.SMGR, "status", lambda *a, **k: {"running": True})
    with pytest.raises(HTTPException) as e:
        update("avalon")
    assert e.value.status_code == 409 and list(panel.api_setup_updates()["engines"]) == ["avalon"]


def test_a_check_that_fails_says_so_and_is_kept_for_a_while(keyhole, monkeypatch):
    calls = []

    def offline(repo):
        calls.append(repo)
        raise panel.httpx.ConnectError("no route")
    monkeypatch.setattr(panel, "_latest_release", offline)
    st = check("keyhole")
    assert st["error"] == "could not reach the project's site" and st["update"] is False
    panel.api_setup_updates()
    assert len(calls) == 1
