#!/usr/bin/env python3
"""Keyhole: which models it is offered for, its launch, and every place a running one must show up.
The engine is a small fake run as a real process.

    python3 -m pytest tests/test_keyhole.py
"""
import json
import os
import socket
import struct
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if "panel" not in sys.modules:
    os.environ["HOME"] = tempfile.mkdtemp(prefix="inference-console-keyhole-")
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
import proxy  # noqa: E402
import quickstart as Q  # noqa: E402
import vram_stack  # noqa: E402
from fastapi import HTTPException  # noqa: E402

# `inspect` answers like the real one; `serve` loads for a moment, then is healthy.
FAKE = """#!{py}
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
a = sys.argv[1:]
model = a[1]
if a[0] == "inspect":
    head = a[a.index("--mtp") + 1] if "--mtp" in a else ""
    if "Broken" in model:
        print(json.dumps({{"ok": False, "family": "Qwen4-35B-A3B", "errors": [model + ": it lacks a tensor"]}})); sys.exit(1)
    family = "Qwen3.8-Flash-Next" if "Flash" in model else "Qwen4-35B-A3B"
    print(json.dumps({{"ok": True, "family": family, "errors": [], "mtp": {{"file": head if "Q4_0" in head else None}}}}))
    sys.exit(0)
print("args", json.dumps(a), "kv16", os.environ.get("KEYHOLE_KV16"), flush=True)
if "Crash" in model:
    print("error: the graphics card ran out of memory", flush=True); sys.exit(3)
t0 = time.time()
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        up = time.time() - t0 > 0.4
        body = json.dumps({{"data": [{{"id": "Qwen4-35B-Test"}}]}} if "models" in self.path else {{"status": "ok"}}).encode()
        self.send_response(404 if self.path == "/props" else 200 if up else 503); self.end_headers(); self.wfile.write(body)
    def log_message(self, *x): pass
HTTPServer(("127.0.0.1", int(a[a.index("--port") + 1])), H).serve_forever()
"""


def gguf(path: Path, arch: str = "qwen4exp") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()  # noqa: E731
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + s("general.architecture") + struct.pack("<I", 8) + s(arch) + b"\0" * 1_100_000)
    return path


def install(home: Path, version: str) -> Path:
    b = home / f"Keyhole-{version}/bin/keyhole-engine"
    b.parent.mkdir(parents=True)
    b.write_text(FAKE.format(py=sys.executable))
    b.chmod(0o755)
    return b


@pytest.fixture()
def kh(tmp_path, monkeypatch):
    home, lib = tmp_path / "keyhole", tmp_path / "models"
    lib.mkdir()
    install(home, "0.1.30")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setattr(panel, "KEYHOLE_HOME", home)
    monkeypatch.setattr(panel, "KEYHOLE_PORT", port)
    monkeypatch.setattr(panel, "KEYHOLE_STATE_PATH", tmp_path / "keyhole-state.json")
    monkeypatch.setattr(panel, "KEYHOLE_LOG_PATH", tmp_path / "keyhole.log")
    monkeypatch.setitem(panel.CFG, "model_dirs", [str(lib)])
    monkeypatch.setitem(panel.CFG, "keyhole_ctx", 131072)
    monkeypatch.setattr(panel, "_save_config_secure", lambda: None)
    monkeypatch.setattr(panel.AvalonManager, "_gpu_conflict", staticmethod(lambda: False))
    for mgr in (panel.MGR, panel.SMGR):
        monkeypatch.setattr(mgr, "status", lambda *a, **k: {"running": False})
    monkeypatch.setattr(panel.MAYA, "status", lambda *a, **k: {"running": False})
    monkeypatch.setattr(panel, "strata_status", lambda *a, **k: {"running": False})
    panel._keyhole_checks.clear()
    panel._model_cache.clear()
    panel.KMGR.last_exit = None
    yield types.SimpleNamespace(home=home, lib=lib, port=port)
    panel.KMGR.stop()
    panel._model_cache.clear()


def wait(want):
    for _ in range(100):
        st = panel.KMGR.status()
        if want(st):
            return st
        time.sleep(0.05)
    raise AssertionError(st)


def test_only_models_it_was_measured_with_are_offered(kh):
    good = gguf(kh.lib / "a/Qwen4-35B-A3B-Heretic.gguf")
    gguf(kh.lib / "b/Qwen3.8-Flash-Next.gguf")          # Keyhole says yes, but nobody tried it from here
    broken = gguf(kh.lib / "c/Qwen4-35B-Broken.gguf")
    gguf(kh.lib / "d/gemma.gguf", "gemma4")
    gguf(kh.lib / "e/Qwen4-35B-Part-00001-of-00002.gguf")
    assert [m["path"] for m in panel.keyhole_models()] == [str(good)]
    rows = panel.engine_matches(panel.scan_models()["models"], "", False)["by_path"]
    mine = {Path(p).name: x for p, r in rows.items() for x in r["engines"] if x["engine"] == "keyhole"}
    assert mine[good.name]["state"] == "ready" and "Qwen3.8-Flash-Next.gguf" not in mine and "gemma.gguf" not in mine
    assert mine[broken.name]["refused"] and mine[broken.name]["reason"] == "it lacks a tensor"


def test_the_first_draft_that_fits_is_used_and_the_newest_engine(kh):
    m = gguf(kh.lib / "a/Qwen4-35B-A3B.gguf")
    assert panel.keyhole_check(str(m))["draft"] == ""
    (m.parent / "mtp-own-Q4_K_M.gguf").write_bytes(b"x")        # the model's own, in a format Keyhole refuses
    stock = kh.home / "drafts/mtp-Qwen4-35B-A3B-Q4_0.gguf"
    stock.parent.mkdir()
    stock.write_bytes(b"x")
    assert panel.keyhole_check(str(m))["draft"] == str(stock)
    install(kh.home, "0.1.9")
    assert "0.1.30" in panel.keyhole_bin()              # by number, not by letter


def test_start_serve_stop_and_every_place_it_shows(kh, monkeypatch):
    m = gguf(kh.lib / "a/Qwen4-35B-A3B.gguf")
    panel.KMGR.start(str(m), 262144)
    assert panel.KMGR.status()["state"] == "loading"
    st = wait(lambda s: s.get("state") == "ready")
    assert st["model_path"] == str(m) and st["ctx"] == panel.CFG["keyhole_ctx"] == 262144
    assert "kv16 1" in panel.KEYHOLE_LOG_PATH.read_text()       # past 131k the conversation is kept smaller
    assert panel._gpu_busy("llama") == "Keyhole" and panel._gpu_busy("keyhole") is None
    assert panel._chat_target() == (kh.port, "") == panel._bench_engine_target("keyhole")
    assert panel._current_llm() == ("Qwen4-35B-Test", kh.port, 262144, "", "keyhole")
    row = next(r for r in proxy.make_local_provider(panel)() if r["name"] == "keyhole")
    assert row["ready"] and row["port"] == kh.port
    assert any(o["target"] == "keyhole" and o["pid"] == st["pid"] for o in vram_stack.owners())
    env = panel.OPT_AGENT.environment()
    assert env["active"]["engine"] == "keyhole" and env["active"]["ready"]
    vram_stack.evict("keyhole")
    assert panel.KMGR.status() == {"running": False, "installed": True}


def test_a_running_server_survives_a_panel_restart(kh):
    m = gguf(kh.lib / "a/Qwen4-35B-A3B.gguf")
    pid = panel.KMGR.start(str(m))["pid"]
    wait(lambda s: s.get("state") == "ready")
    again = panel.KeyholeManager()
    assert again.status()["pid"] == pid and again.status()["adopted"]


def test_a_failed_load_says_why(kh):
    m = gguf(kh.lib / "a/Qwen4-35B-Crash.gguf")
    panel.KMGR.start(str(m))
    st = wait(lambda s: not s["running"])
    assert st["last_exit"]["rc"] == 3 and "ran out of memory" in st["last_exit"]["tail"][-1]


def test_refusals(kh, monkeypatch):
    m = gguf(kh.lib / "a/Qwen4-35B-A3B.gguf")
    for model, ctx, code in ((str(m), 5000, 400), ("/etc/passwd", None, 400)):
        with pytest.raises(HTTPException) as e:
            panel.KMGR.start(model, ctx)
        assert e.value.status_code == code
    monkeypatch.setattr(panel.SMGR, "status", lambda: {"running": True})
    with pytest.raises(HTTPException) as e:
        panel.KMGR.start(str(m))
    assert e.value.detail.startswith("Stop Avalon first")
    monkeypatch.setattr(panel, "OPT_AGENT", types.SimpleNamespace(thermal_lockout=True))
    with pytest.raises(HTTPException) as e:
        panel.KMGR.start(str(m))
    assert "thermal lockout" in e.value.detail


def test_a_download_that_is_not_the_tested_file_is_thrown_away(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "_setup_download", lambda url, path, who="": path.write_bytes(b"something else"))
    with pytest.raises(HTTPException):
        panel._fetch_checked("http://x/y.gguf", "0" * 64, tmp_path / "y.gguf")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("use,first", [("chat", "keyhole"), ("coding", "keyhole"), ("docs", "llama"), ("vision", None)])
def test_quick_setup_leads_with_it_except_for_long_documents(kh, monkeypatch, use, first):
    m = gguf(kh.lib / "a/Qwen4-35B-A3B.gguf")
    row = {**next(x for x in panel.scan_models()["models"]), "path": str(m), "size": 30 << 30, "moe": True}
    monkeypatch.setattr(panel, "scan_models", lambda *a, **k: {"models": [row]})
    monkeypatch.setattr(panel, "llama_loads", lambda *a: True)
    fit = {"place": "shared", "tight": False, "need_mb": 1, "have_mb": 2, "outside": 0.0, "ctx": 16384}
    monkeypatch.setattr(Q, "_best_fit", lambda *a: fit)
    monkeypatch.setattr(Q, "_avalon_built", lambda: False)
    vit = {"gpu": {"total_mb": 20464}, "mem": {"total_gb": 62}}
    got = Q._local_choices(use, vit)
    if first is None:
        assert not got
        return
    assert got[0]["engines"][0] == first and "keyhole" in got[0]["engines"]
    small = Q._local_choices("chat", {"gpu": {"total_mb": 12000}, "mem": {"total_gb": 62}})
    assert "keyhole" not in small[0]["engines"]


def test_quick_setup_starts_it_and_skips_tuning(kh, monkeypatch):
    m = gguf(kh.lib / "a/Qwen4-35B-A3B.gguf")
    monkeypatch.setattr(Q, "POLL_S", 0.05)
    monkeypatch.setattr(Q, "_do_check", lambda engine: {"tok_s": 300})
    Q.JOB.clear()
    Q.JOB.update(state="running", cancel=False, steps=[{"id": i, "label": t, "state": "pending", "detail": "", "pct": None} for i, t in Q._STEPS])
    Q._run({"id": str(m), "local": True, "path": str(m), "name": "Qwen4", "engine": "keyhole", "ctx": 131072, "fit": "shared"}, "chat", True)
    assert Q.JOB["state"] == "done", Q.JOB
    assert Q.JOB["steps"][-1]["state"] == "skipped" and panel.KMGR.status()["running"]
    Q.JOB.clear()
    Q.JOB.update(state="idle")
