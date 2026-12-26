#!/usr/bin/env python3
"""Which engine runs which model (engines/match.py), Maya setup from the panel, and the Avalon
tune merge. The Strata CLI and the Maya checkout are small fakes run as real processes.

    python3 -m pytest tests/test_engine_match.py
"""
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if "panel" not in sys.modules:
    os.environ["HOME"] = tempfile.mkdtemp(prefix="inference-console-match-")
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

FAKE_STRATA = """#!/bin/sh
echo "$@" >> "{log}"
case "$*" in
  *"models list"*) cat "{rows}" ;;
  *--plan*) echo '{{"ok": false, "error": {{"code": 5, "message": "not a model Strata runs"}}}}'; exit 5 ;;
esac
"""
# Stands in for maya.py --setup: records its arguments and writes a config the way Maya names it.
FAKE_MAYA = """
import json, pathlib, sys, time
a = sys.argv[1:]
root = pathlib.Path(__file__).parent
(root / "argv.txt").write_text(json.dumps(a))
print("[1/8] checking this PC", flush=True)
if (root / "hang").exists():
    time.sleep(60)
src = a[a.index("--gguf-dir") + 1] if "--gguf-dir" in a else a[a.index("--model-dir") + 1]
(root / "engine").write_text("")
(root / "maya-new.json").write_text(json.dumps({"exe": "engine", "args": [], "model_name": "new",
    "port": int(a[a.index("--port") + 1]), "installer": {"gguf": src}}))
"""


def gguf(path: Path, arch: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()  # noqa: E731
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + s("general.architecture") + struct.pack("<I", 8) + s(arch)
    path.write_bytes(head + b"\0" * 1_100_000)
    return path


@pytest.fixture()
def env(tmp_path, monkeypatch):
    lib, maya = tmp_path / "models", tmp_path / "maya"
    lib.mkdir()
    (maya / ".venv/bin").mkdir(parents=True)
    (maya / ".venv/bin/python").symlink_to(sys.executable)
    (maya / "maya.py").write_text(FAKE_MAYA)
    rows, log, cli = tmp_path / "rows.json", tmp_path / "strata.log", tmp_path / "strata"
    rows.write_text('{"ok": true, "models": []}')
    cli.write_text(FAKE_STRATA.format(log=log, rows=rows))
    cli.chmod(0o755)
    llama = tmp_path / "llama-server"
    llama.write_bytes(b"\x7fELF qwen2moe\0gemma2\0llama\0")
    for k, v in {"model_dirs": [str(lib)], "maya_dir": str(maya), "strata_bin": str(cli), "server_binary": str(llama),
                 "avalon_tune": {}, "avalon_model": "", "avalon_draft": "", "avalon_snapshots": []}.items():
        monkeypatch.setitem(panel.CFG, k, v)
    monkeypatch.setattr(panel, "_save_config_secure", lambda *a, **k: None)
    monkeypatch.setattr(panel, "_gpu_busy", lambda *a: None)
    monkeypatch.setattr(panel, "_latest_llama_release", lambda: None)
    panel._strata_list_cache.update(ts=0.0, bin=None, rows=[], error="")
    panel._avalon_target_invalidate()
    panel.MAYA._invalidate()
    panel._sessions["match"] = time.time() + 600
    c = TestClient(panel.app, cookies={panel.SESSION_COOKIE: "match"})
    yield type("Env", (), dict(lib=lib, maya=maya, rows=rows, log=log, c=c, tmp=tmp_path))
    panel._sessions.pop("match", None)
    panel._avalon_target_invalidate()


def get(env):
    r = env.c.get("/api/models/engines?refresh=1")
    assert r.status_code == 200, r.text
    return r.json()


def engines(d, path):
    return {e["engine"]: e for e in d["by_path"][str(path)]["engines"]}


def wait_job(env):
    for _ in range(100):
        j = env.c.get("/api/setup/status").json()["job"]
        if j["state"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("setup job did not end")


# ---------------------------------------------------------------- recognition
def test_library_models_map_to_engines(env, monkeypatch):
    monkeypatch.setattr(panel, "AVALON_BIN", sys.executable)
    plain = gguf(env.lib / "a/Llama-3-8B-Q4_K_M.gguf", "llama")
    flash = gguf(env.lib / "b/Qwen3.8-Flash-Next-IQ3_S.gguf", "qwen4exp")
    q4 = gguf(env.lib / "c/Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "qwen4exp")
    glm = gguf(env.lib / "d/GLM-5.3-Flash-Custom.gguf", "glm5-next")
    pub = gguf(env.lib / "e/MiniMax-M3.1-Flash-Maya-XS.gguf", "minimax-m3")
    d = get(env)
    assert engines(d, plain) == {} and d["by_path"][str(plain)]["llama"] is True
    assert set(engines(d, flash)) == {"strata", "avalon"}
    assert d["by_path"][str(flash)]["llama"] is False       # not in this build's architecture table
    assert set(engines(d, q4)) == {"strata", "maya"} and engines(d, q4)["maya"]["state"] == "setup"
    assert set(engines(d, glm)) == {"maya"}
    assert engines(d, pub)["maya"]["state"] == "setup"
    assert engines(d, flash)["strata"]["form"] == {"model_path": str(flash)}


def test_missing_engines_say_why(env, monkeypatch):
    monkeypatch.setitem(panel.CFG, "maya_dir", str(env.tmp / "nowhere"))
    monkeypatch.setattr(panel, "strata_bin", lambda: None)
    p = gguf(env.lib / "c/Qwen4-35B-A3B.gguf", "qwen4exp")
    e = engines(get(env), p)
    assert e["strata"]["state"] == "off" and "not installed" in e["strata"]["reason"]
    assert e["maya"]["state"] == "off" and "nowhere" in e["maya"]["reason"]


def test_unreadable_llama_build_is_unknown_not_unsupported(env):
    Path(panel.CFG["server_binary"]).write_bytes(b"#!/bin/sh\nexec real-server\n")
    p = gguf(env.lib / "x/Foo.gguf", "qwen4exp")
    assert get(env)["by_path"][str(p)]["llama"] is None


def test_maya_config_links_to_its_model_only(env):
    a = gguf(env.lib / "glm/GLM-5.3-Flash-Maya-S.gguf", "glm5-next")
    b = gguf(env.lib / "flat/GLM-5.3-Flash-One.gguf", "glm5-next")
    c = gguf(env.lib / "flat/GLM-5.3-Flash-Two.gguf", "glm5-next")
    (a.parent / "maya-pack").mkdir()
    (env.maya / "engine").write_text("")
    # by the pack inside the model's own folder; by file; and one for a model that is not here
    for name, args, inst in (("pack", ["--glm-pack", str(a.parent / "maya-pack"), "--expert-cache", "auto"], {}),
                             ("file", [], {"gguf": str(b)}), ("gone", ["--pack", "/elsewhere/pack"], {})):
        (env.maya / f"maya-{name}.json").write_text(json.dumps(
            {"exe": "engine", "model_name": name, "args": args, "installer": inst}))
    d = get(env)
    assert engines(d, a)["maya"]["name"] == "pack" and engines(d, a)["maya"]["state"] == "ready"
    assert engines(d, b)["maya"]["name"] == "file"
    assert engines(d, c)["maya"]["state"] == "setup"        # shares b's folder, not b's config
    assert [x["name"] for x in d["extra"]] == ["gone"]


def test_strata_installed_models_and_failures(env):
    mine = gguf(env.lib / "m/My-Flash-Next.gguf", "qwen4exp")
    cfg = env.tmp / "strata-qwen-custom-my.json"
    cfg.write_text(json.dumps({"custom": True, "custom_source": str(mine)}))
    (env.lib / "Hy4.strata").write_bytes(b"STRATA")
    env.rows.write_text(json.dumps({"ok": True, "models": [
        {"id": "iq3_xxs", "name": "Flash", "component_status": "present"},
        {"id": "qwen36-ud-q4_k_xl", "component_status": "present"},
        {"id": "hy4-flash-sq-64", "component_status": "missing_or_invalid"},
        {"id": "qwen-custom-my", "custom": True, "source_config": str(cfg), "component_status": "present"}]}))
    d = get(env)
    by = {x["detail"]: x for x in d["extra"]}
    assert by["iq3_xxs"]["form"] == {"model": "iq3_xxs"}
    assert by["qwen36-ud-q4_k_xl"]["form"] == {"family": "qwen36", "model": "ud-q4_k_xl"}
    assert by["hy4-flash-sq-64"]["state"] == "off"
    assert "qwen-custom-my" not in by, "already shown on its library row"
    assert by[str(env.lib / "Hy4.strata")]["form"] == {"model_path": str(env.lib / "Hy4.strata")}
    Path(panel.CFG["strata_bin"]).write_text("#!/bin/sh\necho boom >&2; exit 1\n")
    assert "boom" in get(env)["engines"]["strata"]["error"]


def test_strata_plan_refusal_reaches_the_ui(env):
    r = env.c.post("/api/strata/launch", json={"model_path": "/x.gguf", "plan": True}).json()
    assert r["ok"] is False and r["json"]["error"]["message"] == "not a model Strata runs"


# ---------------------------------------------------------------- Maya setup
def test_maya_setup_runs_and_becomes_startable(env):
    p = gguf(env.lib / "d/GLM-5.3-Flash-Custom.gguf", "glm5-next")
    assert env.c.post("/api/maya/setup", json={"path": str(p)}).status_code == 400     # needs confirm
    r = env.c.post("/api/maya/setup", json={"path": str(p), "confirm": True})
    assert r.status_code == 200, r.text
    j = wait_job(env)
    assert j["state"] == "done", j["log"]
    argv = json.loads((env.maya / "argv.txt").read_text())
    assert argv == ["--setup", "--yes", "--plain", "--no-start", "--port", "8098", "--gguf-dir", str(p)]
    assert "--download-model" not in argv
    assert engines(get(env), p)["maya"]["state"] == "ready"


def test_maya_setup_refuses_unknown_paths_and_a_busy_gpu(env, monkeypatch):
    p = gguf(env.lib / "a/Llama-3-8B.gguf", "llama")
    for bad in (str(p), "/etc/passwd", "--rebuild"):
        assert env.c.post("/api/maya/setup", json={"path": bad, "confirm": True}).status_code == 400
    g = gguf(env.lib / "d/GLM-5.3-Flash.gguf", "glm5-next")
    monkeypatch.setattr(panel, "_gpu_busy", lambda *a: "the llama.cpp server")
    r = env.c.post("/api/maya/setup", json={"path": str(g), "confirm": True})
    assert r.status_code == 409 and "Stop the llama.cpp server first" in r.json()["detail"]
    assert not (env.maya / "argv.txt").exists()


def test_maya_setup_can_be_cancelled(env):
    (env.maya / "hang").write_text("")
    p = gguf(env.lib / "d/GLM-5.3-Flash.gguf", "glm5-next")
    assert env.c.post("/api/maya/setup", json={"path": str(p), "confirm": True}).status_code == 200
    for _ in range(100):
        if (env.maya / "argv.txt").exists():
            break
        time.sleep(0.05)
    assert env.c.get("/api/setup/status").json()["job"]["cancellable"] is True
    assert env.c.post("/api/setup/cancel").status_code == 200
    j = wait_job(env)
    assert j["state"] == "failed" and j["log"][-1] == "failed: cancelled"
    assert env.c.post("/api/setup/cancel").status_code == 409


def test_maya_launcher_failure_is_reported(env, monkeypatch):
    """maya.py can die before the engine writes its log; its own message is the reason, not an older run's."""
    monkeypatch.setattr(panel, "MAYA_LOG_PATH", env.tmp / "launcher.log")
    monkeypatch.setattr(panel, "MAYA_STATE_PATH", env.tmp / "maya-state.json")
    monkeypatch.setattr(panel.AvalonManager, "_gpu_conflict", staticmethod(lambda: False))
    (env.tmp / "launcher.log").write_text("Error: from an older run\n")
    (env.maya / "engine").write_text("")
    (env.maya / "maya-a.json").write_text(json.dumps({"exe": "engine", "model_name": "a", "port": 1}))
    (env.maya / "maya.py").write_text("print('Error: no compatible GPU'); raise SystemExit(1)")
    panel.MAYA.start("maya-a")
    for _ in range(100):
        st = panel.MAYA.status(refresh=True)
        if not st["running"]:
            break
        time.sleep(0.05)
    assert st["last_exit"]["error"] == "Error: no compatible GPU"
    panel.MAYA.last_exit = None


# ---------------------------------------------------------------- Avalon
BLANK_FORM = {"ctx": 0, "batch": None, "ubatch": None, "ctk": "", "ctv": "", "draft_n": None, "ubd": None,
              "parallel": 0, "device": "ROCm0", "ngl": None, "n_cmoe": None, "fa": None, "threads": None, "mlock": None}


def test_avalon_untouched_form_keeps_profile_defaults(env, monkeypatch):
    tgt = {"model": Path("/m/x.gguf"), "draft": None, "mmproj": None, "base": "x"}
    want = panel.SMGR.build_args("compact", target=tgt)
    assert panel.SMGR.build_args("compact", BLANK_FORM, target=tgt) == want
    # blanks an older version saved are ignored too, and a real value still applies
    monkeypatch.setitem(panel.CFG, "avalon_tune", {"compact": BLANK_FORM})
    assert panel.SMGR.build_args("compact", target=tgt) == want
    a = panel.SMGR.build_args("compact", {"draft_n": 0, "ctx": 32768}, target=tgt)
    assert a[a.index("-c") + 1] == "32768"


def test_avalon_snapshot_relaunches_its_own_pack(env, monkeypatch):
    one = gguf(env.lib / "1/Flash-Next-One.gguf", "qwen4exp")
    two = gguf(env.lib / "2/Flash-Next-Two.gguf", "qwen4exp")
    env.c.post("/api/avalon/target", json={"model": str(one)})
    snap = env.c.post("/api/avalon/snapshots", json={"name": "s", "profile": "compact", "tune": {}}).json()
    env.c.post("/api/avalon/target", json={"model": str(two)})
    started = []
    monkeypatch.setattr(panel.SMGR, "start", lambda prof, tune=None, previous=None: started.append(str(panel._avalon_target()["model"])) or {})
    assert env.c.post("/api/avalon/snapshots/launch", json={"id": snap["id"]}).status_code == 200
    assert started == [str(one)]


@pytest.fixture()
def packs(env, monkeypatch):
    """Two packs, the first selected, and an Avalon that dies while loading the second one."""
    one, bad = (gguf(env.lib / n / f"Flash-Next-{n}.gguf", "qwen4exp") for n in ("One", "Bad"))
    exe = env.tmp / "avalon"
    exe.write_text(f"#!{sys.executable}\nimport sys, time\ntime.sleep(0.3 if 'Bad' in ' '.join(sys.argv) else 60)\nsys.exit('out of memory')\n")
    exe.chmod(0o755)
    health = {"state": "loading"}
    monkeypatch.setattr(panel, "AVALON_BIN", str(exe))
    monkeypatch.setattr(panel, "AVALON_STATE_PATH", env.tmp / "avalon-state.json")
    monkeypatch.setattr(panel, "AVALON_LOG_PATH", env.tmp / "avalon.log")
    monkeypatch.setattr(panel.AvalonManager, "_gpu_conflict", staticmethod(lambda: False))
    monkeypatch.setattr(panel.AvalonManager, "_port_free", staticmethod(lambda: True))
    monkeypatch.setattr(panel.SMGR, "_health", lambda timeout=1.5: (health["state"] if panel.SMGR.info else "down", {}))
    panel.SMGR.proc, panel.SMGR.info, panel.SMGR.last_exit = None, {}, None
    env.c.post("/api/avalon/target", json={"model": str(one)})
    yield type("Packs", (), dict(one=str(one), bad=str(bad), health=health, exe=exe))
    panel.SMGR.stop()
    panel.SMGR.last_exit = None


def wait_exit():
    for _ in range(100):
        st = panel.SMGR.status()
        if not st["running"]:
            return st
        time.sleep(0.05)
    raise AssertionError("Avalon did not exit")


@pytest.mark.parametrize("how", ["button", "snapshot"])
def test_failed_load_reselects_the_previous_pack(env, packs, how):
    if how == "button":
        r = env.c.post("/api/avalon/start", json={"profile": "compact", "model": packs.bad})
    else:
        panel.CFG["avalon_snapshots"] = [{"id": "x", "profile": "compact", "tune": {}, "model": packs.bad}]
        r = env.c.post("/api/avalon/snapshots/launch", json={"id": "x"})
    assert r.status_code == 200, r.text
    assert panel.CFG["avalon_model"] == packs.bad
    st = wait_exit()
    assert panel.CFG["avalon_model"] == packs.one
    assert st["last_exit"]["reselected"] == "Flash-Next-One" and "out of memory" in " ".join(st["last_exit"]["tail"])


def test_failed_load_from_auto_goes_back_to_auto(env, packs):
    env.c.post("/api/avalon/target", json={"model": ""})
    os.utime(packs.one, (time.time() + 60,) * 2)       # newest, so auto means this one
    panel._avalon_target_invalidate()
    env.c.post("/api/avalon/start", json={"profile": "compact", "model": packs.bad})
    wait_exit()
    assert panel.CFG["avalon_model"] == ""


def test_selection_stays_when_the_load_was_fine_or_the_user_chose(env, packs):
    start = {"profile": "compact", "model": packs.bad}
    packs.health["state"] = "ready"                    # served, then died later: not a failed load
    env.c.post("/api/avalon/start", json=start)
    wait_exit()
    assert panel.CFG["avalon_model"] == packs.bad
    packs.health["state"] = "loading"                  # picked by hand on the Avalon tab: keep it to tune and retry
    env.c.post("/api/avalon/start", json={"profile": "compact"})
    wait_exit()
    assert panel.CFG["avalon_model"] == packs.bad
    env.c.post("/api/avalon/target", json={"model": packs.one})
    env.c.post("/api/avalon/start", json=start)        # cancelled by the user: not a failure either
    assert env.c.post("/api/avalon/stop").json()["stopped"] is True
    assert panel.CFG["avalon_model"] == packs.bad


def test_refused_start_reselects_at_once(env, packs):
    packs.exe.unlink()
    r = env.c.post("/api/avalon/start", json={"profile": "compact", "model": packs.bad})
    assert r.status_code == 503 and panel.CFG["avalon_model"] == packs.one


def test_vram_conflict_names_the_holder(monkeypatch):
    import vram_stack
    seg = lambda label, mb: {"label": label, "used_mb": mb, "evict": None}  # noqa: E731
    monkeypatch.setattr(vram_stack, "stack", lambda refresh=False: {"gpus": [{"segments": [seg("Xorg", 90), seg("ComfyUI", 6144)]}]})
    assert panel.vram_held_message() == "GPU memory is held by ComfyUI (6.0 GB) — release it first."
