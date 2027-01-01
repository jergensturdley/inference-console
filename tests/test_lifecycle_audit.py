#!/usr/bin/env python3
"""Regression tests for the engine process lifecycle audit fixes (W1).

Linux-only probes (/proc, amdgpu sysfs) are exercised against fake trees by pointing
panel._PROC_ROOT / _SYS_DRM / _SYS_PCI at a tmp dir. Real short-lived shell scripts stand
in for llama-server, so pipes, files, signals and reaping are the real kernel behaviour.

    python -m pytest tests/test_lifecycle_audit.py
"""
import asyncio
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-lifecycle-")
os.environ["HOME"] = HOME_TMP  # must be set before importing panel
sys.path.insert(0, str(REPO))

from fastapi import HTTPException  # noqa: E402
import launch_knobs  # noqa: E402
import panel  # noqa: E402


# ---------------------------------------------------------------- helpers
def _script(tmp_path: Path, name: str, body: str) -> Path:
    p = tmp_path / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return p


def _wait(pred, timeout=6.0, step=0.05):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


def _fake_proc(root: Path, pid: int, state="S", starttime="12345", cmdline=b"", pgrp=None):
    d = root / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    # field 3 = state ... field 22 = starttime (index 19 after the comm)
    rest = [state, "1", str(pgrp or pid)] + ["0"] * 16 + [starttime, "0", "0"]
    (d / "stat").write_text(f"{pid} (llama-server) " + " ".join(rest) + "\n")
    (d / "cmdline").write_bytes(cmdline)
    return d


@pytest.fixture
def mgr_env(tmp_path, monkeypatch):
    """Isolated ServerManager state with every host probe stubbed out."""
    monkeypatch.setattr(panel, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(panel, "LLAMA_LOG_PATH", tmp_path / "llama-server.log")
    monkeypatch.setattr(panel, "MODEL_META_PATH", tmp_path / "model-meta.json")
    monkeypatch.setattr(panel, "LAUNCH_PROFILES_PATH", tmp_path / "profiles.json")
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": []})
    monkeypatch.setattr(panel, "bin_caps", lambda b: {})
    monkeypatch.setattr(launch_knobs, "_help_text", lambda b: "")   # the scripts never answer --help
    monkeypatch.setattr(panel, "find_mmproj", lambda m: None)
    monkeypatch.setattr(panel, "_gpu_busy", lambda except_engine="": None)
    monkeypatch.setattr(panel.ServerManager, "_health", staticmethod(lambda port, timeout=1.5: False))
    monkeypatch.setattr(panel.ServerManager, "_port_busy", staticmethod(lambda port: False))
    monkeypatch.setattr(panel.ServerManager, "_discover_running", staticmethod(lambda: []))
    monkeypatch.setattr(panel.MGR, "proc", None)
    monkeypatch.setattr(panel.MGR, "info", {})
    monkeypatch.setattr(panel.MGR, "last_exit", None)
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"GGUF")
    yield model
    try:
        if panel.MGR.proc is not None:
            panel._stop_popen(panel.MGR.proc, timeout=1.0)
    finally:
        panel.MGR._log_gen += 1    # retire the follower thread


# ---------------------------------------------------------------- 1. file-backed logs
def test_llama_child_logs_to_a_file_not_a_pipe(mgr_env, tmp_path, monkeypatch):
    srv = _script(tmp_path, "llama-server",
                  'echo "prompt eval time =  10 ms / 5 tokens (2.0 ms per token, 500.00 tokens per second)"\n'
                  'echo "       eval time =  10 ms / 5 tokens (2.0 ms per token,  42.50 tokens per second)"\n'
                  "exec sleep 30\n")
    monkeypatch.setitem(panel.CFG, "server_binary", str(srv))
    seen = {}
    real_popen = subprocess.Popen

    def spy(args, **kw):
        seen.update(kw)
        return real_popen(args, **kw)

    monkeypatch.setattr(panel.subprocess, "Popen", spy)
    st = panel.MGR.start(str(mgr_env), preset="cpu-only", save_profile=False)
    assert st["running"] is True
    assert seen["stdin"] is subprocess.DEVNULL
    assert seen["stdout"] not in (subprocess.PIPE, None) and hasattr(seen["stdout"], "fileno")
    assert seen["stdout"].closed, "parent must close its copy of the log fd"
    assert seen["start_new_session"] is True
    assert panel.MGR.info["log"] == str(panel.LLAMA_LOG_PATH)
    assert _wait(lambda: any("42.50 tokens per second" in ln for ln in panel.MGR.logbuf))
    assert panel.MGR.last_tok_s == pytest.approx(42.5)
    assert panel.MGR.last_prompt_s == pytest.approx(500.0)
    assert "42.50 tokens per second" in panel.api_log()["log"]


def test_new_launch_rotates_previous_log(tmp_path):
    lp = tmp_path / "engine.log"
    lp.write_text("old run\n")
    fh = panel._open_engine_log(lp)
    fh.write(b"new run\n")
    fh.close()
    assert lp.read_text() == "new run\n"
    assert (tmp_path / "engine.log.1").read_text() == "old run\n"


def test_follower_truncates_past_cap_and_keeps_reading(tmp_path):
    lp = tmp_path / "engine.log"
    got, stop = [], threading.Event()
    with open(lp, "ab") as w:
        w.write(b"a" * 50 + b"\nfirst\n")
        w.flush()
        t = threading.Thread(target=panel._follow_engine_log,
                             args=(lp, 0, got.append, lambda: not stop.is_set()),
                             kwargs={"poll": 0.02, "cap": 40})
        t.start()
        assert _wait(lambda: "first" in got)
        assert _wait(lambda: lp.stat().st_size == 0), "file was not truncated at the cap"
        w.write(b"after-trunc\npartial")   # O_APPEND: lands at the new end
        w.flush()
        assert _wait(lambda: "after-trunc" in got)
        stop.set()
        t.join(3)
    assert "partial" in got, "the unterminated last line is flushed on exit"


# ---------------------------------------------------------------- 2. zombies + waiting stop
def test_zombie_is_not_alive_and_gets_reaped(tmp_path, monkeypatch):
    p = subprocess.Popen(["sh", "-c", "exit 7"])
    pid = p.pid
    time.sleep(0.3)               # exited but not waited on: a zombie
    os.kill(pid, 0)               # signal-0 still succeeds on a zombie
    _fake_proc(tmp_path, pid, state="Z")
    monkeypatch.setattr(panel, "_PROC_ROOT", str(tmp_path))
    assert panel._pid_alive(pid) is False
    assert panel._REAPED.get(pid) == 7
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    p.returncode = 7              # keep Popen's own bookkeeping quiet


def test_pid_alive_without_proc_falls_back_to_signal_probe(monkeypatch):
    monkeypatch.setattr(panel, "_PROC_ROOT", "/definitely/not/proc")
    assert panel._pid_alive(os.getpid()) is True
    assert panel._pid_alive(0) is False


def test_stop_popen_escalates_to_kill_and_waits():
    p = subprocess.Popen(["sh", "-c", "trap '' TERM; while :; do sleep 0.1; done"],
                         start_new_session=True)
    time.sleep(0.2)
    t0 = time.time()
    rc = panel._stop_popen(p, timeout=0.5, group=True)
    assert rc == -signal.SIGKILL
    assert time.time() - t0 < 3


def test_stop_waits_on_owned_child_instead_of_polling_5s(mgr_env, tmp_path, monkeypatch):
    srv = _script(tmp_path, "llama-server", "exec sleep 30\n")
    monkeypatch.setitem(panel.CFG, "server_binary", str(srv))
    panel.MGR.start(str(mgr_env), preset="cpu-only", save_profile=False)
    proc = panel.MGR.proc
    t0 = time.time()
    assert panel.MGR.stop() == {"stopped": True}
    assert time.time() - t0 < 2.0
    assert proc.returncode is not None, "child was reaped"
    assert panel.MGR.status().get("last_exit") is None, "a requested stop is not a crash"


# ---------------------------------------------------------------- 10. last_exit
def test_crash_reports_last_exit_with_error_tail_and_clears_on_start(mgr_env, tmp_path, monkeypatch):
    srv = _script(tmp_path, "llama-server",
                  'echo "loading model"\n'
                  'echo "ggml_vulkan: Device memory allocation failed: ErrorOutOfDeviceMemory"\n'
                  'echo "main: exiting due to model loading error"\n'
                  "exit 3\n")
    monkeypatch.setitem(panel.CFG, "server_binary", str(srv))
    panel.MGR.start(str(mgr_env), preset="cpu-only", save_profile=False)
    assert _wait(lambda: panel.MGR.proc.poll() is not None)
    st = panel.MGR.status()
    assert st["running"] is False
    le = st["last_exit"]
    assert le["rc"] == 3
    assert le["model"] == str(mgr_env)
    assert isinstance(le["ts"], float)
    assert le["tail"] == ["ggml_vulkan: Device memory allocation failed: ErrorOutOfDeviceMemory",
                          "main: exiting due to model loading error"]
    # still reported on later polls, cleared by the next successful start
    assert panel.MGR.status()["last_exit"] == le
    ok = _script(tmp_path, "llama-server", "exec sleep 30\n")
    monkeypatch.setitem(panel.CFG, "server_binary", str(ok))
    panel.MGR.start(str(mgr_env), preset="cpu-only", save_profile=False)
    assert panel.MGR.last_exit is None


def test_exit_tail_falls_back_to_last_lines():
    lines = [f"line {i}" for i in range(20)]
    assert panel._exit_tail(lines) == lines[-8:]


def test_avalon_status_reports_last_exit_dict(tmp_path, monkeypatch):
    lp = tmp_path / "avalon.log"
    lp.write_text("load_tensors: offloading\nerror: failed to allocate ROCm0 buffer\n")
    p = subprocess.Popen(["sh", "-c", "exit 1"])
    p.wait()
    monkeypatch.setattr(panel, "AVALON_STATE_PATH", tmp_path / "avalon-state.json")
    monkeypatch.setattr(panel.AvalonManager, "_health", lambda self, timeout=1.5: ("down", {}))
    monkeypatch.setattr(panel.SMGR, "proc", p)
    monkeypatch.setattr(panel.SMGR, "info", {"pid": p.pid, "profile": "flagship", "log": str(lp),
                                             "model": "/m/flash-next.gguf"})
    monkeypatch.setattr(panel.SMGR, "last_exit", None)
    monkeypatch.setattr(panel.SMGR, "_stop_pid", None)
    st = panel.SMGR.status()
    assert st["running"] is False
    assert st["last_exit"]["rc"] == 1
    assert st["last_exit"]["tail"] == ["error: failed to allocate ROCm0 buffer"]
    assert st["profile"] == "flagship"
    assert panel.SMGR.info == {}, "dead tracked state is dropped, not kept forever"


# ---------------------------------------------------------------- 3. discovery skips Avalon
def test_discover_running_only_adopts_configured_binary(tmp_path, monkeypatch):
    root = tmp_path / "proc"
    root.mkdir()
    (root / "stat").write_text("btime 1700000000\n")
    llama = tmp_path / "llama/bin/llama-server"
    avalon = tmp_path / "avalon/build/bin/llama-server"
    other = tmp_path / "other/llama-server"
    for b in (llama, avalon, other):
        b.parent.mkdir(parents=True, exist_ok=True)
        b.write_bytes(b"ELF")

    def proc(pid, binary, port, exe=True):
        argv = [str(binary), "-m", "/m/x.gguf", "--port", str(port), "-ngl", "99"]
        d = _fake_proc(root, pid, cmdline=b"\0".join(a.encode() for a in argv) + b"\0")
        if exe:
            os.symlink(str(binary), d / "exe")

    proc(101, llama, 8831)
    proc(102, avalon, 8086)
    proc(103, other, 8832)
    proc(104, llama, 8086)            # even the right binary never claims Avalon's port
    proc(105, llama, 8833, exe=False)  # exe unreadable: absolute argv0 still identifies it
    monkeypatch.setattr(panel, "_PROC_ROOT", str(root))
    monkeypatch.setitem(panel.CFG, "server_binary", str(llama))
    found = panel.ServerManager._discover_running()
    assert sorted(c["port"] for c in found) == [8831, 8833]



def test_discover_running_adopts_other_build_on_llama_port(tmp_path, monkeypatch):
    """A systemd llama-server from another llama.cpp build is adopted when it listens on a
    llama port (port_base or llama_port), never on other ports and never Avalon's build."""
    root = tmp_path / "proc"
    root.mkdir()
    (root / "stat").write_text("btime 1700000000\n")
    conf = tmp_path / "panel/bin/llama-server"
    other = tmp_path / "llama-b12977/llama-server"
    avalon = tmp_path / "avalon/build/bin/llama-server"
    for b in (conf, other, avalon):
        b.parent.mkdir(parents=True, exist_ok=True)
        b.write_bytes(b"ELF")

    def proc(pid, binary, port):
        argv = [str(binary), "-m", "/m/x.gguf", "--host", "0.0.0.0", "--port", str(port)]
        d = _fake_proc(root, pid, cmdline=b"\0".join(a.encode() for a in argv) + b"\0")
        os.symlink(str(binary), d / "exe")

    proc(201, other, 8080)    # llama_port: adopted
    proc(202, other, 8830)    # port_base: adopted
    proc(203, other, 8832)    # some other port: not ours
    proc(204, avalon, 8080)   # Avalon's build never counts, even on a llama port
    proc(205, conf, 8835)     # configured binary: any port, as before
    monkeypatch.setattr(panel, "_PROC_ROOT", str(root))
    monkeypatch.setattr(panel, "AVALON_BIN", str(avalon))
    monkeypatch.setitem(panel.CFG, "server_binary", str(conf))
    monkeypatch.setitem(panel.CFG, "port_base", 8830)
    monkeypatch.setitem(panel.CFG, "llama_port", 8080)
    found = {c["pid"]: c for c in panel.ServerManager._discover_running()}
    assert sorted(found) == [201, 202, 205]
    assert found[201]["external"] is True and found[201]["host"] == "0.0.0.0"
    assert found[202]["external"] is True
    assert found[205]["external"] is False

    monkeypatch.setitem(panel.CFG, "llama_port", 0)   # unset: only port_base for other builds
    assert sorted(c["pid"] for c in panel.ServerManager._discover_running()) == [202, 205]


def test_discover_running_adopts_gpu_server_run_by_a_unit_on_any_port(tmp_path, monkeypatch):
    """Another build on a non-llama port is adopted when a systemd service runs it on a GPU
    (an RP model's own unit); a CPU-only helper unit or an unmanaged process is not."""
    root = tmp_path / "proc"
    root.mkdir()
    (root / "stat").write_text("btime 1700000000\n")
    conf = tmp_path / "panel/bin/llama-server"
    other = tmp_path / "llama.cpp-heretic/build-hip/bin/llama-server"
    for b in (conf, other):
        b.parent.mkdir(parents=True, exist_ok=True)
        b.write_bytes(b"ELF")
    cg = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/{}.service\n"

    def proc(pid, port, extra, unit=None):
        argv = [str(other), "-m", f"/m/{pid}.gguf", "--port", str(port)] + extra
        d = _fake_proc(root, pid, cmdline=b"\0".join(a.encode() for a in argv) + b"\0")
        os.symlink(str(other), d / "exe")
        (d / "cgroup").write_text(cg.format(unit) if unit else "0::/user.slice/user-1000.slice/session-2.scope\n")

    proc(301, 8090, ["--device", "ROCm0", "-ngl", "99"], unit="llama-rpbizkit")   # adopted
    proc(302, 8891, ["--device", "none", "-ngl", "0"], unit="vision-llm")          # CPU helper: no
    proc(303, 8095, ["-ngl", "99"])                                                # shell-started: no
    monkeypatch.setattr(panel, "_PROC_ROOT", str(root))
    import inference_console.procs as P
    monkeypatch.setattr(P, "_PROC_ROOT", str(root))
    monkeypatch.setitem(panel.CFG, "server_binary", str(conf))
    monkeypatch.setitem(panel.CFG, "port_base", 8830)
    monkeypatch.setitem(panel.CFG, "llama_port", 0)
    found = {c["pid"]: c for c in panel.ServerManager._discover_running()}
    assert sorted(found) == [301]
    c = found[301]
    assert c["external"] is True and c["unit"] == "llama-rpbizkit.service" and c["user_unit"] is True
    assert c["preset"] == "dense-gpu" and c["alias"] == "301"


def test_external_adoption_keeps_identity_and_is_never_idle_stopped(mgr_env, tmp_path, monkeypatch):
    """An adopted other-build server records PID-reuse identity, survives the idle watchdog,
    and a state file whose start time no longer matches is discarded on reload."""
    root = tmp_path / "proc"
    (root / "sys/kernel/random").mkdir(parents=True)
    (root / "sys/kernel/random/boot_id").write_text("boot-A\n")
    pid = os.getpid()
    _fake_proc(root, pid, starttime="4242",
               cmdline=b"/opt/llama-b12977/llama-server\0-m\0/m/q.gguf\0--port\08080\0")
    monkeypatch.setattr(panel, "_PROC_ROOT", str(root))
    cand = {"pid": pid, "port": 8080, "model": "/m/q.gguf", "alias": "q", "preset": "dense-gpu",
            "host": "0.0.0.0", "started_at": time.time(), "external": True}
    monkeypatch.setattr(panel.ServerManager, "_discover_running", staticmethod(lambda: [cand]))
    monkeypatch.setattr(panel.ServerManager, "_health", staticmethod(lambda port, timeout=1.5: True))
    monkeypatch.setattr(panel.MGR, "telemetry", lambda port: {})
    st = panel.MGR.status()
    assert st["running"] is True and st["adopted"] is True and st["pid"] == pid
    assert panel.MGR.info["external"] is True
    saved = json.loads(panel.STATE_PATH.read_text())
    assert saved["starttime"] == "4242" and saved["boot_id"] == "boot-A"
    assert saved["cmd_marker"] == "llama-server" and saved["external"] is True

    stopped = []
    monkeypatch.setattr(panel.MGR, "stop", lambda: stopped.append(1) or {"stopped": True})
    monkeypatch.setitem(panel.CFG, "idle_unload_min", 1)
    panel.MGR.last_active = time.time() - 3600
    panel.MGR._idle_tick()
    assert stopped == [], "only an explicit Stop may end a server started outside the panel"

    saved["starttime"] = "4243"              # PID reused by a newer process
    panel.STATE_PATH.write_text(json.dumps(saved))
    monkeypatch.setattr(panel.ServerManager, "_discover_running", staticmethod(lambda: []))
    assert panel.ServerManager().info == {}
    assert not panel.STATE_PATH.exists()


# ---------------------------------------------------------------- 4. identity on adoption
@pytest.fixture
def ident_proc(tmp_path, monkeypatch):
    root = tmp_path / "proc"
    (root / "sys/kernel/random").mkdir(parents=True)
    (root / "sys/kernel/random/boot_id").write_text("boot-A\n")
    pid = os.getpid()                 # alive, so the signal-0 probe passes
    _fake_proc(root, pid, starttime="777",
               cmdline=f"{panel.AVALON_BIN}\0-m\0x.gguf\0".encode())
    monkeypatch.setattr(panel, "_PROC_ROOT", str(root))
    monkeypatch.setattr(panel, "AVALON_STATE_PATH", tmp_path / "avalon-state.json")
    return pid


@pytest.mark.parametrize("override,adopt", [
    ({}, True),
    ({"starttime": "778"}, False),       # PID reused by a newer process
    ({"boot_id": "boot-B"}, False),      # state file from before a reboot
    ({"cmd_marker": "/x/maya.py"}, False),
])
def test_avalon_state_adoption_checks_identity(ident_proc, override, adopt):
    st = {"pid": ident_proc, "profile": "flagship", "boot_id": "boot-A", "starttime": "777",
          "cmd_marker": panel.AVALON_BIN, **override}
    panel.AVALON_STATE_PATH.write_text(json.dumps(st))
    m = panel.AvalonManager()
    assert bool(m.info) is adopt
    assert panel.AVALON_STATE_PATH.exists() is adopt


def test_legacy_state_without_identity_needs_cmdline_marker(ident_proc):
    panel.AVALON_STATE_PATH.write_text(json.dumps({"pid": ident_proc, "profile": "flagship"}))
    assert panel.AvalonManager().info.get("pid") == ident_proc


def test_maya_state_with_wrong_cmdline_is_discarded(ident_proc, tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "MAYA_STATE_PATH", tmp_path / "maya-state.json")
    panel.MAYA_STATE_PATH.write_text(json.dumps({"pid": ident_proc, "config_id": "x"}))
    assert panel.MayaMgr().info == {}
    assert not panel.MAYA_STATE_PATH.exists()


def test_save_state_persists_identity(ident_proc):
    m = panel.AvalonManager.__new__(panel.AvalonManager)
    m.info = {"pid": ident_proc, "profile": "flagship"}
    m._save_state()
    saved = json.loads(panel.AVALON_STATE_PATH.read_text())
    assert saved["boot_id"] == "boot-A"
    assert saved["starttime"] == "777"
    assert saved["cmd_marker"] == panel.AVALON_BIN


def test_signal_group_only_killpgs_a_group_leader(monkeypatch):
    calls = []
    monkeypatch.setattr(panel.os, "getpgid", lambda pid: 999)
    monkeypatch.setattr(panel.os, "killpg", lambda pg, sig: calls.append(("killpg", pg)))
    monkeypatch.setattr(panel.os, "kill", lambda pid, sig: calls.append(("kill", pid)))
    panel._signal_group(1234, signal.SIGTERM)
    assert calls == [("kill", 1234)]
    calls.clear()
    monkeypatch.setattr(panel.os, "getpgid", lambda pid: pid)
    panel._signal_group(1234, signal.SIGTERM)
    assert calls == [("killpg", 1234)]


# ---------------------------------------------------------------- 5. ENGINE_LOCK + _gpu_busy
@pytest.mark.parametrize("fn", [
    panel.ServerManager.start, panel.ServerManager.stop, panel.ServerManager.restart,
    panel.AvalonManager.start, panel.AvalonManager.stop,
    panel.MayaMgr.start, panel.MayaMgr.stop, panel.MayaMgr.switch,
    panel.api_strata_stop,
])
def test_engine_paths_hold_the_engine_lock(fn):
    assert getattr(fn, "__wrapped__", None) is not None, fn.__qualname__


def test_stop_blocks_while_another_engine_op_holds_the_lock(monkeypatch):
    monkeypatch.setattr(panel.MGR, "info", {})
    done = threading.Event()
    with panel.ENGINE_LOCK:
        t = threading.Thread(target=lambda: (panel.MGR.stop(), done.set()))
        t.start()
        assert not done.wait(0.3), "stop() ran while the lock was held"
    assert done.wait(2)


def test_gpu_busy_is_shared_and_symmetric(monkeypatch):
    state = {"llama": False, "avalon": False, "maya": False, "strata": False, "preset": "dense-gpu"}
    monkeypatch.setattr(panel.MGR, "status", lambda: {"running": state["llama"], "port": 8830,
                                                      "preset": state["preset"]})
    monkeypatch.setattr(panel.SMGR, "status", lambda: {"running": state["avalon"]})
    monkeypatch.setattr(panel.MAYA, "status", lambda refresh=False: {"running": state["maya"]})
    monkeypatch.setattr(panel, "strata_status", lambda refresh=False: {"running": state["strata"]})
    engines = ["llama", "avalon", "maya", "strata"]
    for holder in engines:
        for k in engines:
            state[k] = (k == holder)
        for asker in engines:
            got = panel._gpu_busy(asker)
            assert (got is not None) is (asker != holder), (holder, asker, got)
    for k in engines:
        state[k] = False
    state["llama"], state["preset"] = True, "cpu-only"
    assert panel._gpu_busy("avalon") is None, "a CPU-only llama.cpp server holds no VRAM"


def test_strata_launch_now_refuses_a_running_llama_server(monkeypatch):
    monkeypatch.setattr(panel, "strata_bin", lambda: "/usr/bin/true")
    monkeypatch.setattr(panel, "_gpu_busy", lambda except_engine="": "the llama.cpp server")
    with pytest.raises(HTTPException) as e:
        panel.api_strata_launch(panel.StrataLaunchBody(plan=False))
    assert e.value.status_code == 409
    assert "llama.cpp" in e.value.detail


def test_start_never_orphans_an_owned_child(mgr_env, tmp_path, monkeypatch):
    srv = _script(tmp_path, "llama-server", "exec sleep 30\n")
    monkeypatch.setitem(panel.CFG, "server_binary", str(srv))
    stray = subprocess.Popen(["sleep", "30"], start_new_session=True)
    panel.MGR.proc, panel.MGR.info = stray, {}   # owned child the panel lost track of
    panel.MGR.start(str(mgr_env), preset="cpu-only", save_profile=False)
    assert stray.poll() is not None, "previous Popen was left running"
    assert panel.MGR.proc is not stray


# ---------------------------------------------------------------- 6. eGPU discovery
@pytest.fixture
def drm(tmp_path, monkeypatch):
    def card(n, total, used):
        d = tmp_path / "drm" / f"card{n}" / "device"
        d.mkdir(parents=True)
        (d / "mem_info_vram_total").write_text(str(total))
        (d / "mem_info_vram_used").write_text(str(used))
        return d
    monkeypatch.setattr(panel, "_SYS_DRM", str(tmp_path / "drm"))
    monkeypatch.setattr(panel, "_SYS_PCI", str(tmp_path / "pci"))
    monkeypatch.setitem(panel.CFG, "egpu_pci", "")
    monkeypatch.setattr(panel, "_egpu_cache", {"at": 0.0, "dev": None, "warning": None})
    return card


def test_vram_guard_picks_largest_card(drm):
    drm(0, 2 * 1024**3, 1900 * 1024**2)       # iGPU carve-out, nearly full
    big = drm(1, 20 * 1024**3, 5 * 1024**3)
    assert panel.AvalonManager._gpu_conflict() is True
    assert panel._egpu_device() == big.resolve()
    (big / "mem_info_vram_used").write_text(str(1024**3))
    assert panel.AvalonManager._gpu_conflict() is False


def test_vram_guard_honours_egpu_pci_override(drm, tmp_path, monkeypatch):
    drm(0, 20 * 1024**3, 0)
    pin = tmp_path / "pci" / "0000:07:00.0"
    pin.mkdir(parents=True)
    (pin / "mem_info_vram_used").write_text(str(10 * 1024**3))
    monkeypatch.setitem(panel.CFG, "egpu_pci", "0000:07:00.0")
    assert panel.AvalonManager._gpu_conflict() is True


def test_vram_guard_unknown_is_not_a_conflict_but_is_surfaced(drm, monkeypatch):
    assert panel.AvalonManager._gpu_conflict() == "unknown"
    monkeypatch.setattr(panel.AvalonManager, "_health", lambda self, timeout=1.5: ("down", {}))
    monkeypatch.setattr(panel.SMGR, "info", {})
    monkeypatch.setattr(panel.SMGR, "last_exit", None)
    assert "VRAM conflict guard is off" in panel.SMGR.status()["gpu_warning"]


# ---------------------------------------------------------------- 7. api_chat off the loop
def test_api_chat_runs_chat_target_in_a_worker_thread(monkeypatch):
    where = {}

    def target():
        where["thread"] = threading.get_ident()
        return None

    monkeypatch.setattr(panel, "_chat_target", target)

    async def call():
        where["loop"] = threading.get_ident()
        await panel.api_chat(None)

    with pytest.raises(HTTPException) as e:
        asyncio.run(call())
    assert e.value.status_code == 409
    assert where["thread"] != where["loop"]


# ---------------------------------------------------------------- 8. idle watchdog
def test_idle_watchdog_counts_direct_agent_traffic(monkeypatch):
    counters = {"p": 100}
    stopped = []
    monkeypatch.setitem(panel.CFG, "idle_unload_min", 1)
    monkeypatch.setattr(panel.MGR, "info", {"pid": 4242, "alias": "m"})
    monkeypatch.setattr(panel.MGR, "status", lambda: {"running": True, "port": 8830, "pid": 4242, "alias": "m"})
    monkeypatch.setattr(panel.MGR, "telemetry", lambda port=None, api_key="": {
        "active_slots": 0, "tokens_predicted_total": counters["p"], "tokens_prompted_total": 10})
    monkeypatch.setattr(panel.MGR, "stop", lambda: stopped.append(1))
    monkeypatch.setattr(panel.MGR, "_idle_tok", None)
    monkeypatch.setattr(panel.MGR, "last_active", time.time())
    panel.MGR._idle_tick()                       # baseline
    panel.MGR.last_active = time.time() - 3600   # no panel traffic for an hour...
    counters["p"] = 180                          # ...but an agent generated tokens on :8830
    panel.MGR._idle_tick()
    assert not stopped
    assert time.time() - panel.MGR.last_active < 5
    panel.MGR.last_active = time.time() - 3600   # now truly idle
    panel.MGR._idle_tick()
    assert stopped == [1]


# ---------------------------------------------------------------- 9. strata CLI without pipes
def test_strata_run_does_not_wait_on_an_inherited_stdout(tmp_path, monkeypatch):
    cli = _script(tmp_path, "strata",
                  "sleep 8 &\n"                  # a 'server' left running with our stdout
                  'echo \'{"address": "http://127.0.0.1:9123", "port": 9123}\'\n'
                  "echo done >&2\n")
    monkeypatch.setattr(panel, "strata_bin", lambda: str(cli))
    t0 = time.time()
    r = panel._strata_run(["launch"], timeout=6)
    assert time.time() - t0 < 4, "run() waited on the inherited pipe"
    assert r["ok"] is True and r["rc"] == 0
    assert r["json"] == {"address": "http://127.0.0.1:9123", "port": 9123}
    assert r["stderr"] == "done"


def test_strata_run_timeout_reads_partial_output_from_files(tmp_path, monkeypatch):
    cli = _script(tmp_path, "strata", 'echo "Downloading 14%" >&2\necho "Loading"\nexec sleep 10\n')
    monkeypatch.setattr(panel, "strata_bin", lambda: str(cli))
    r = panel._strata_run(["launch"], timeout=1)
    assert r["ok"] is False
    assert "Downloading 14%" in r["stderr"] and "Loading" in r["stdout"]
    assert "14%" in r["error"]
