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
  *--plan*Refused*|*Refused*--plan*) echo '{{"ok": false, "error": {{"code": 5, "message": "These files cannot be used as they are (not a model size Strata knows (yet)). Choose the matching model in the list."}}}}'; exit 5 ;;
  *--plan*nosuch*|*nosuch*--plan*) echo '{{"ok": false, "error": {{"code": 2, "message": "There is no model called nosuch. Models: Q2_0, IQ2_XS"}}}}'; exit 2 ;;
  *--plan*Flaky*|*Flaky*--plan*) echo '{{"ok": false, "error": {{"code": 6, "message": "the graphics card did not answer"}}}}'; exit 6 ;;
  *--plan*) echo '{{"ok": true, "plan": {{}}}}' ;;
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


def gguf(path: Path, arch: str, **general) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()  # noqa: E731
    kv = {**general, "architecture": arch}
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(
        s("general." + k) + struct.pack("<I", 8) + s(v) for k, v in kv.items())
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
    panel._strata_plan_cache.clear()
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
    r = env.c.post("/api/strata/launch", json={"model_path": "/Refused.gguf", "plan": True}).json()
    assert r["ok"] is False and "not a model size Strata knows" in r["json"]["error"]["message"]


def plans(env):
    return [x for x in env.log.read_text().splitlines() if "--plan" in x]


def test_strata_has_the_last_word_on_a_model(env):
    good = gguf(env.lib / "a/Qwen4-Good.gguf", "qwen4exp")
    bad = gguf(env.lib / "b/Qwen4-Refused.gguf", "qwen4exp")
    flaky = gguf(env.lib / "c/Qwen4-Flaky.gguf", "qwen4exp")
    plain = gguf(env.lib / "d/Llama-3-8B.gguf", "llama")
    env.rows.write_text(json.dumps({"ok": True, "models": [
        {"id": "glimmer-gsq-rco-iq3_xxs", "component_status": "present"},
        {"id": "nosuch-32k", "component_status": "present"}]}))
    d = get(env)
    assert engines(d, good)["strata"]["state"] == "ready"
    e = engines(d, bad)["strata"]
    assert (e["state"], e["refused"], e["reason"]) == ("off", True, "not a model size Strata knows (yet)")
    assert engines(d, flaky)["strata"]["state"] == "ready", "an unrelated failure is not a refusal"
    by = {x["detail"]: x for x in d["extra"]}
    assert by["glimmer-gsq-rco-iq3_xxs"]["form"] == {"family": "glimmer", "model": "gsq-rco-iq3_xxs"}
    assert by["glimmer-gsq-rco-iq3_xxs"]["state"] == "ready"
    assert by["nosuch-32k"]["state"] == "off" and by["nosuch-32k"]["reason"] == "There is no model called nosuch."
    assert len(plans(env)) == 5 and not any(str(plain) in x for x in plans(env))


def test_strata_answers_are_kept_until_the_file_changes(env):
    p = gguf(env.lib / "b/Qwen4-Refused.gguf", "qwen4exp")

    def ask(q=""):
        return env.c.get("/api/models/engines" + q).json()
    ask()
    ask()
    assert len(plans(env)) == 1
    os.utime(p, (1, 1))
    assert engines(ask(), p)["strata"]["state"] == "off" and len(plans(env)) == 2
    ask("?refresh=1")
    assert len(plans(env)) == 3


def test_a_lora_is_not_offered_to_an_engine(env):
    glm = gguf(env.lib / "g/glm-lora.gguf", "glm5-next", type="adapter")
    q4 = gguf(env.lib / "q/Qwen4-35B-A3B-lora.gguf", "qwen4exp", type="adapter")
    d = get(env)
    assert engines(d, glm) == {} == engines(d, q4)
    assert env.c.post("/api/maya/setup", json={"path": str(glm), "confirm": True}).status_code == 400
    full = gguf(env.lib / "f/GLM-5.3-Flash.gguf", "glm5-next", type="model")
    assert engines(get(env), full)["maya"]["state"] == "setup"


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


def test_avalon_starts_other_models_with_a_safe_batch_and_the_fast_load(env, monkeypatch, tmp_path):
    def args(name, profile="compact", tune=None):
        return panel.SMGR.build_args(profile, tune, target={"model": Path(f"/m/{name}.gguf"), "draft": None, "mmproj": None, "base": name})
    ub = lambda a: a[a.index("-ub") + 1]  # noqa: E731
    exe = tmp_path / "llama-server"
    monkeypatch.setattr(panel, "AVALON_BIN", str(exe))
    exe.write_bytes(b"x\0LLAMA_ARG_CTX_SIZE\0")                     # a build without the load mode option
    assert "-lm" not in args("Qwen4-35B")
    exe.write_bytes(b"x\0LLAMA_ARG_CTX_SIZE\0LLAMA_ARG_LOAD_MODE\0")
    a = args("Qwen4-35B", tune={"batch": 4096, "ubatch": 4096})
    assert ub(a) == "1024" and a[a.index("-b") + 1] == "4096" and a[a.index("-lm") + 1] == "none"
    assert ub(args("Qwen4-35B", "everyday")) == "512"
    flash = args("Qwen3.8-Flash-Next-IQ4", tune={"ubatch": 4096})     # tuned for these settings: left alone
    assert ub(flash) == "4096" and "-lm" not in flash


@pytest.mark.parametrize("name,suggested", [("Qwen4-35B", "everyday"), ("Qwen3.8-Flash-Next-IQ4", "flagship")])
def test_avalon_page_suggests_the_profile_that_suits_the_model(env, name, suggested):
    env.c.post("/api/avalon/target", json={"model": str(gguf(env.lib / f"{name}.gguf", "qwen4exp"))})
    rows = {p["key"]: p for p in env.c.get("/api/avalon/profiles").json()}
    assert [k for k, p in rows.items() if p["suggested"]] == [suggested]
    assert [k for k, p in rows.items() if p["warning"]] == (["flagship", "prefast", "compact"] if suggested == "everyday" else [])


def test_avalon_load_progress_counts_every_shard(tmp_path, monkeypatch):
    for i in (1, 2):
        (tmp_path / f"m-0000{i}-of-00002.gguf").write_bytes(b"0" * 500)
    (tmp_path / "other.gguf").write_bytes(b"0" * 5000)
    io = tmp_path / "io"
    monkeypatch.setattr(panel.sys.modules["inference_console.engines.avalon"], "Path",
                        lambda p: io if str(p).startswith("/proc/") else Path(p))
    head = str(tmp_path / "m-00001-of-00002.gguf")
    seen = []
    for rchar, disk in ((400, 0), (10, 250), (9000, 0)):
        io.write_text(f"rchar: {rchar}\nwchar: 0\nread_bytes: {disk}\n")
        seen.append(panel._load_progress(1, head))
    io.unlink()
    assert seen == [40, 25, 99] and panel._load_progress(1, head) is None


def test_avalon_that_stops_answering_is_not_loading(env, packs):
    env.c.post("/api/avalon/start", json={"profile": "compact"})
    packs.health["state"] = "down"
    assert panel.SMGR.status()["state"] == "loading"        # the port is not open yet
    packs.health["state"] = "ready"
    assert panel.SMGR.status()["state"] == "ready"
    packs.health["state"] = "down"
    st = panel.SMGR.status()
    assert st["running"] and st["state"] == "down" and "progress" not in st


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


def test_avalon_runs_every_model_its_build_knows(env, monkeypatch):
    exe = env.tmp / "avalon"
    exe.write_bytes(b"\x7fELF qwen2moe\0gemma2\0llama\0qwen4exp\0")
    monkeypatch.setattr(panel, "AVALON_BIN", str(exe))
    plain = gguf(env.lib / "a/Llama-3-8B-Q4_K_M.gguf", "llama")
    flash = gguf(env.lib / "b/Qwen3.8-Flash-Next-IQ3_S.gguf", "qwen4exp")
    other = gguf(env.lib / "c/GLM-5.3-Flash-Custom.gguf", "glm5-next")
    os.utime(plain, (time.time() + 60,) * 2)
    d = get(env)
    assert engines(d, plain)["avalon"]["profile"] == "everyday" and engines(d, flash)["avalon"]["profile"] == ""
    assert "avalon" not in engines(d, other)
    assert panel._avalon_target()["model"] == flash          # automatic still means Flash-Next, however new the rest
    assert {t["path"] for t in env.c.get("/api/avalon/targets").json()["targets"]} == {"", str(plain), str(flash)}


def test_avalon_draft_belongs_to_the_model(env):
    a = gguf(env.lib / "Gemma-4-12B-Q4_K_M.gguf", "gemma4")
    b = gguf(env.lib / "Llama-3-8B-Q4_K_M.gguf", "llama")
    mtp = gguf(env.lib / "mtp-Gemma-4-12B-Q8_0.gguf", "gemma4")
    assert panel._avalon_drafts(a) == [mtp] and panel._avalon_drafts(b) == []


def test_avalon_context_stops_at_what_the_model_was_trained_for():
    tgt = {"model": Path("/m/x.gguf"), "draft": None, "mmproj": None, "base": "x", "ctx_len": 32768}
    a = panel.SMGR.build_args("flagship", target=tgt)
    assert a[a.index("-c") + 1] == "32768"


def _hdr(path, **kv):
    """A GGUF with only a header: string keys, enough for what the panel reads."""
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()  # noqa: E731
    path.parent.mkdir(parents=True, exist_ok=True)
    body = b"".join(s(k) + struct.pack("<I", 8) + s(v) for k, v in kv.items())
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + body + b"\0" * 2_000_000)
    return path


def test_a_build_that_is_too_old_is_told_apart_from_a_bad_model(env, monkeypatch):
    exe = env.tmp / "avalon"
    names = (b"qwen2moe", b"gemma2", b"qwen4exp", b"muse-glimmer", b"qwen2", b"llama-bpe", b"qwen35", b"gpt-4o", b"gemma3", b"pixtral")
    exe.write_bytes(b"\x7fELF\0" + b"\0".join(names) + b"\0")
    monkeypatch.setattr(panel, "AVALON_BIN", str(exe))
    tok = lambda arch, pre: {"general.architecture": arch, "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre}  # noqa: E731
    q4 = _hdr(env.lib / "a/Qwen4-35B-A3B-Q4_K_M.gguf", **tok("qwen4exp", "qwen4"))
    muse = _hdr(env.lib / "b/Muse-Glimmer-1.5-30B-Q4_K_M.gguf", **tok("muse-glimmer", "gpt-4o"))
    mm = _hdr(env.lib / "b/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", **{"general.architecture": "clip", "clip.vision.projector_type": "muse-glimmer-1.5"})
    d = get(env)
    a = engines(d, q4)["avalon"]
    assert a["state"] == "off" and a["refused"] and "too old" in a["reason"]        # known architecture, unknown tokenizer
    b = engines(d, muse)["avalon"]
    assert b["state"] == "ready" and b["note"].startswith("Text only")
    env.c.post("/api/avalon/target", json={"model": str(muse)})
    assert "--mmproj" not in panel.SMGR.build_args("everyday") and env.c.get("/api/avalon/targets").json()["note"]
    exe.write_bytes(exe.read_bytes() + b"qwen4\0muse-glimmer-1.5\0")                  # the updated build
    os.utime(exe, (1, 1))
    panel._avalon_target_invalidate()
    d = get(env)
    assert engines(d, q4)["avalon"]["state"] == "ready" and engines(d, muse)["avalon"]["note"] == ""
    assert str(mm) in panel.SMGR.build_args("everyday")


@pytest.mark.parametrize("line", ["error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'", "load_hparams: unknown projector type: muse-glimmer-1.5"])
def test_an_old_engine_is_not_blamed_on_the_model_file(line):
    r = panel.OPT_AGENT.diagnose_failure(engine="avalon", log_text=f"{line}\nE failed to load model, 'x.gguf'", last_config={}, use_llm=False)
    assert r["pattern_id"] == "engine_too_old" and "Download" not in r["plain"]["todo"] and "Update the engine" in r["plain"]["todo"]


def test_qwen25_vl_reads_images_on_the_processor_in_an_old_avalon(env, monkeypatch):
    exe = env.tmp / "avalon"
    monkeypatch.setattr(panel, "AVALON_BIN", str(exe))
    for proj, extra, cpu in (("qwen2.5vl_merger", b"", True), ("gemma4v", b"", False), ("qwen2.5vl_merger", b"muse-glimmer-1.5\0", False)):
        exe.write_bytes(b"\x7fELF\0gemma3\0pixtral\0" + extra)
        mm = _hdr(env.lib / f"mmproj-{proj}.gguf", **{"general.architecture": "clip", "clip.projector_type": proj})
        a = panel.SMGR.build_args("everyday", target={"model": Path("/m/x.gguf"), "draft": None, "mmproj": str(mm), "base": "x"})
        assert ("--no-mmproj-offload" in a) is cpu


def test_everyday_profile_leaves_the_draft_file_alone(env):
    mtp = gguf(env.lib / "mtp-Qwen4-35B-A3B-Q4_K_M.gguf", "qwen4exp")
    tgt = {"model": Path("/m/x.gguf"), "draft": mtp, "mmproj": None, "base": "x"}
    assert "-md" not in panel.SMGR.build_args("everyday", target=tgt)
    assert "-md" in panel.SMGR.build_args("everyday", {"draft_n": 2}, target=tgt) and "-md" in panel.SMGR.build_args("compact", target=tgt)
