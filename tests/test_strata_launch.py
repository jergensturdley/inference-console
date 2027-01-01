#!/usr/bin/env python3
"""Launching Strata from the panel: the port when 8080 is taken, its API key in Chat and benchmarks
only, readable errors, and which model is running. The CLI is a stub; ports and HTTP are real.

    python3 -m pytest tests/test_strata_launch.py
"""
import json
import os
import socket
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if "panel" not in sys.modules:
    os.environ["HOME"] = tempfile.mkdtemp(prefix="inference-console-strata-")
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

KEY = "sk-strata-test-0123456789"
GLIMMER = {"family": "glimmer", "model": "gsq-rco-iq3_xxs"}


class FakeStrata(BaseHTTPRequestHandler):
    """Says it is Strata on /health and answers chat only with the right key."""
    def log_message(self, *a):
        pass

    def _send(self, code, body, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, b'{"service": "strata", "model": "m"}')

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.headers.get("Authorization") != "Bearer " + KEY:
            return self._send(401, b'{"error": {"message": "missing or wrong API key"}}')
        chunk = {"choices": [{"delta": {"content": "102"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
        self._send(200, b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n\n", "text/event-stream")


def free_run(n):
    """A port with n free ones after it."""
    for base in range(21000, 60000, 97):
        if not any(panel._port_taken(p) for p in range(base, base + n + 1)):
            return base
    raise AssertionError("no free ports")


@pytest.fixture()
def env(monkeypatch):
    cli = {"calls": [], "running": [], "launch": None, "plan_port": None}

    def run(args, timeout=25):
        cli["calls"].append(args)
        j, out, ok = {"ok": True}, "", True
        if "--show-key" in args:
            j, out = None, KEY + "\n"
        elif "--status" in args:
            j = {"ok": True, "running": cli["running"]}
        elif "--stop" in args:
            cli["running"] = []
        elif "--plan" in args:
            j = {"ok": True, "plan": {"settings": {"port": cli["plan_port"]}}}
        elif cli["launch"]:
            j, ok = cli["launch"], False
        else:
            port = int(args[args.index("--port") + 1]) if "--port" in args else panel.STRATA_DEFAULT_PORT
            cli["running"] = [{"name": "GSQ 128k", "profile": "launch-gsq", "state": "ready", "port": port}]
            j = {"ok": True, "profile": "launch-gsq"}
        return {"ok": ok, "rc": 0 if ok else 6, "installed": True, "json": j,
                "stdout": out or json.dumps(j), "stderr": "", "error": None}

    for k, v in {"strata_last": {}, "strata_api_key": "", "strata_port": None}.items():
        monkeypatch.setitem(panel.CFG, k, v)
    monkeypatch.setattr(panel, "_save_config_secure", lambda *a, **k: None)
    monkeypatch.setattr(panel, "_gpu_busy", lambda *a: None)
    monkeypatch.setattr(panel, "_strata_run", run)
    monkeypatch.setattr(panel, "strata_bin", lambda: "/bin/strata")
    monkeypatch.setattr(panel, "STRATA_DEFAULT_PORT", free_run(6))
    panel._strata_cache.update(ts=0.0, data=None)
    panel._sessions["strata"] = time.time() + 600
    cli["c"] = TestClient(panel.app, cookies={panel.SESSION_COOKIE: "strata"})
    yield type("Env", (), dict(cli=cli, c=cli["c"], base=panel.STRATA_DEFAULT_PORT))
    panel._sessions.pop("strata", None)
    panel._strata_cache.update(ts=0.0, data=None)


@pytest.fixture()
def listen():
    socks = []

    def go(port, host="127.0.0.1"):
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # Linux holds on to a port an earlier test served
        s.bind((host, port))
        s.listen()
        socks.append(s)
    yield go
    for s in socks:
        s.close()


@pytest.fixture()
def serve():
    servers = []

    def go(port):
        s = ThreadingHTTPServer(("127.0.0.1", port), FakeStrata)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
    yield go
    for s in servers:
        s.shutdown()
        s.server_close()


def launch(env, **form):
    return env.c.post("/api/strata/launch", json={**GLIMMER, **form})


def port_arg(env):
    a = next(c for c in reversed(env.cli["calls"]) if "--no-tui" in c)
    return int(a[a.index("--port") + 1]) if "--port" in a else None


# ---------------------------------------------------------------- port
def test_default_port_is_left_alone_when_free(env):
    r = launch(env)
    assert r.status_code == 200, r.text
    assert port_arg(env) is None and r.json()["moved_port"] is None


def test_a_taken_default_port_moves_to_the_next_free_one(env, listen):
    listen(env.base)
    listen(env.base + 1)
    r = launch(env)
    assert r.json()["moved_port"] == port_arg(env) == env.base + 2


def test_a_chosen_port_is_never_changed(env, listen):
    listen(env.base)
    launch(env, port=env.base + 4)
    assert port_arg(env) == env.base + 4


def test_strata_itself_on_the_default_port_is_not_dodged(env, serve):
    serve(env.base)
    launch(env)
    assert port_arg(env) is None, "a second Strata beside the first would fight for the GPU"


def test_a_restart_keeps_the_moved_port(env, listen, serve):
    listen(env.base)
    serve(env.base + 1)
    launch(env, restart=True)
    assert port_arg(env) == env.base + 1


def test_a_preset_moves_only_off_the_default_port(env, listen):
    listen(env.base)
    env.cli["plan_port"] = env.base + 40
    env.c.post("/api/strata/launch", json={"preset": "mine"})
    assert port_arg(env) is None
    env.cli["plan_port"] = env.base
    env.c.post("/api/strata/launch", json={"preset": "mine"})
    assert port_arg(env) == env.base + 1


# ---------------------------------------------------------------- errors
def test_a_failed_launch_shows_stratas_own_words(env):
    env.cli["launch"] = {"schema_version": 1, "ok": False, "error": {"code": 6, "message": "Port 8080 is already in use."}}
    r = launch(env)
    assert r.status_code == 502 and r.json()["detail"] == "Port 8080 is already in use."


# ---------------------------------------------------------------- what is running
def test_status_names_the_launched_form(env, serve):
    serve(env.base)
    env.cli["running"] = []
    launch(env, restart=True)
    assert env.c.get("/api/strata/status").json()["form"] == GLIMMER
    env.cli["running"][0]["profile"] = "launch-other"          # started from a shell since
    panel._strata_cache.update(ts=0.0)
    assert env.c.get("/api/strata/status").json()["form"] is None


# ---------------------------------------------------------------- key
@pytest.fixture()
def up(env, serve, monkeypatch):
    serve(env.base + 1)
    env.cli["running"] = [{"name": "m", "profile": "p", "state": "ready", "port": env.base + 1}]
    monkeypatch.setattr(panel.MGR, "status", lambda: {"running": False})
    monkeypatch.setattr(panel.SMGR, "status", lambda: {"running": False})
    return env


def test_chat_and_benchmarks_use_stratas_key(up, monkeypatch):
    body = {"model": "m", "messages": [{"role": "user", "content": "17*6?"}]}
    assert "102" in up.c.post("/api/chat", json=body).text
    monkeypatch.setattr(panel.lastgood, "on_bench", lambda e: None)
    r = up.c.post("/api/benchmarks/run", json={"engine": "strata", "runs": 1, "warmup": False})
    assert r.status_code == 200, r.text
    assert r.json()["completion_tokens"] == 3
    assert KEY not in json.dumps(panel.CFG, default=str) + r.text


def test_nothing_else_gets_the_key(up):
    assert panel._chat_target() == (up.base + 1, "")             # the agent and evals
    assert panel._current_llm("strata")[3] == ""                 # synced agent configs
    assert not any("--show-key" in c for c in up.cli["calls"])


@pytest.mark.parametrize("cfg,ok", [({"bind": "0.0.0.0", "require_key": "mine"}, True), ({"bind": "0.0.0.0"}, False)])
def test_the_proxy_gets_it_only_when_strangers_are_kept_out(up, monkeypatch, cfg, ok):
    monkeypatch.setitem(panel.CFG, "proxy", cfg)
    panel.PROXY._strata_key = None
    panel.PROXY.invalidate()
    try:
        with TestClient(panel.PROXY.app) as c:
            r = c.post("/v1/chat/completions", json={"model": "strata", "messages": []}, headers={"Authorization": "Bearer mine"})
        assert (r.status_code == 200 and "102" in r.text) if ok else r.status_code == 401
        assert any("--show-key" in c for c in up.cli["calls"]) is ok
        assert KEY not in json.dumps(panel.CFG, default=str) + json.dumps(panel.PROXY.list_records(), default=str)
    finally:
        panel.PROXY._strata_key = None
        panel.PROXY.invalidate()


def test_a_key_from_settings_wins(up, monkeypatch):
    monkeypatch.setitem(panel.CFG, "strata_api_key", "mine")
    assert panel.with_strata_key(panel._chat_target()) == (up.base + 1, "mine")
    assert not any("--show-key" in c for c in up.cli["calls"])


def test_the_key_goes_to_strata_only(up):
    assert panel.with_strata_key((up.base + 3, "")) == (up.base + 3, "")
    assert panel.with_strata_key(("http://remote:8080", "")) == ("http://remote:8080", "")
    assert panel.with_strata_key(None) is None
