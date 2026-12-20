#!/usr/bin/env python3
"""F4 remote engines: registry CRUD, polling, chat/bench targets, ssh control, proxy contract,
--rpc hook and the UI glue. No network: probes go through an httpx.MockTransport and ssh
through a stubbed runner.

    python -m pytest tests/test_feat_remote.py
"""
import asyncio
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pytest

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-remote-")
if "panel" not in sys.modules:
    os.environ["HOME"] = HOME_TMP          # must be set before panel is imported
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
import remote_engines as RE  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

TOK = "remote-test-tok"

METRICS = """# HELP llamacpp:prompt_tokens_seconds Average prompt throughput in tokens/s.
# TYPE llamacpp:prompt_tokens_seconds gauge
llamacpp:prompt_tokens_seconds 412.5
llamacpp:predicted_tokens_seconds 23.4
llamacpp:tokens_predicted_total {tot}
llamacpp:requests_processing 1
llamacpp:requests_deferred 2
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="0"}} 3
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="1"}} 4
"""


class FakeServer:
    """A llama-server double: /health, /props, /slots, /metrics, /v1/models."""

    def __init__(self):
        self.health = 200
        self.metrics = True
        self.tot = 1000
        self.key = None
        self.down = False
        self.seen = []

    def __call__(self, req: httpx.Request):
        self.seen.append((req.url.path, req.headers.get("authorization")))
        if self.down:
            raise httpx.ConnectError("connection refused", request=req)
        path = req.url.path
        if path == "/health":
            return httpx.Response(self.health, json={"status": "ok"} if self.health == 200 else
                                  {"error": {"code": 503, "message": "Loading model"}})
        if self.key and req.headers.get("authorization") != f"Bearer {self.key}":
            return httpx.Response(401, json={"error": {"code": 401, "message": "Invalid API Key"}})
        if path == "/props":
            return httpx.Response(200, json={
                "default_generation_settings": {"n_ctx": 32768}, "total_slots": 2,
                "model_path": "/home/acer/models/Qwen3-8B-Q4_K_M.gguf", "build_info": "b6500-abc123",
                "is_sleeping": False})
        if path == "/slots":
            return httpx.Response(200, json=[{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False}])
        if path == "/metrics":
            if not self.metrics:
                return httpx.Response(501, json={"error": {"code": 501}})
            return httpx.Response(200, text=METRICS.format(tot=self.tot))
        if path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "qwen3-8b", "object": "model"}]})
        return httpx.Response(404)


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Isolated remote_engines config + a fake server reachable at http://acer:8080."""
    cfg = {}
    saved = []
    monkeypatch.setattr(RE.DEPS, "get_cfg", lambda: cfg)
    monkeypatch.setattr(RE.DEPS, "save_cfg", lambda: saved.append(json.loads(json.dumps(cfg))))
    srv = FakeServer()
    monkeypatch.setattr(RE, "_transport", httpx.MockTransport(srv))
    # Other test files evict and re-import panel, which re-runs remote_engines.setup() against
    # the newer module: point the panel hooks back at the module this file drives.
    monkeypatch.setattr(RE.DEPS, "bench_request", lambda *a, **k: panel._bench_request(*a, **k))
    monkeypatch.setattr(RE.DEPS, "record_bench", lambda e: panel._record_remote_bench(e))
    monkeypatch.setattr(RE.DEPS, "bench_prompts", lambda: panel.BENCH_PROMPTS)
    RE._status.clear()
    RE._hist.clear()
    yield cfg, saved, srv
    RE._status.clear()
    RE._hist.clear()


@pytest.fixture
def client(monkeypatch):
    panel._sessions[TOK] = time.time() + 600
    c = TestClient(panel.app, cookies={panel.SESSION_COOKIE: TOK})
    yield c
    panel._sessions.pop(TOK, None)


def _add(client, **kw):
    body = {"name": "Acer laptop", "base_url": "http://acer:8080"}
    body.update(kw)
    r = client.post("/api/remote", json=body)
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------- registry
@pytest.mark.parametrize("url", ["ftp://acer:21", "file:///etc/passwd", "acer:8080", "http://",
                                 "http://u:p@acer:8080", "http://acer:8080/?x=1", "javascript:alert(1)",
                                 "http://acer:99999"])
def test_base_url_rejects_non_http(url):
    with pytest.raises(HTTPException) as e:
        RE.normalize_base_url(url)
    assert e.value.status_code == 400


def test_base_url_normalized():
    assert RE.normalize_base_url(" http://192.0.2.10:8080/ ") == "http://192.0.2.10:8080"
    assert RE.normalize_base_url("https://acer.tail.ts.net/v1/") == "https://acer.tail.ts.net"


def test_crud_masks_key_and_persists(env, client):
    cfg, saved, _ = env
    h = _add(client, api_key="sk-secret-1234567890")
    assert h["id"] == "acer-laptop"
    assert h["api_key"] == "••••7890" and h["has_api_key"] is True
    assert cfg["remote_engines"]["hosts"][0]["api_key"] == "sk-secret-1234567890"
    assert saved, "config must be written"
    listing = client.get("/api/remote").json()
    assert "sk-secret" not in json.dumps(listing)
    assert listing["hosts"][0]["status"]["state"] == "unknown"

    # echoing the mask keeps the stored key; a new value replaces it; "" clears it
    r = client.put("/api/remote/acer-laptop", json={"api_key": "••••7890", "name": "Acer"})
    assert r.status_code == 200 and r.json()["name"] == "Acer"
    assert cfg["remote_engines"]["hosts"][0]["api_key"] == "sk-secret-1234567890"
    client.put("/api/remote/acer-laptop", json={"api_key": "new-key-abcdefgh"})
    assert cfg["remote_engines"]["hosts"][0]["api_key"] == "new-key-abcdefgh"
    client.put("/api/remote/acer-laptop", json={"api_key": ""})
    assert cfg["remote_engines"]["hosts"][0]["api_key"] is None

    assert client.put("/api/remote/acer-laptop", json={"base_url": "gopher://x"}).status_code == 400
    assert client.put("/api/remote/nope", json={"name": "x"}).status_code == 404

    # duplicate names get distinct ids
    assert _add(client)["id"] == "acer-laptop-2"
    assert client.delete("/api/remote/acer-laptop").json()["ok"] is True
    assert [x["id"] for x in client.get("/api/remote").json()["hosts"]] == ["acer-laptop-2"]
    assert client.delete("/api/remote/acer-laptop").status_code == 404


def test_crud_requires_csrf_header(env, client):
    client.headers.pop("x-ic")
    assert client.post("/api/remote", json={"base_url": "http://acer:8080"}).status_code == 403


def test_ssh_and_rpc_validation(env, client):
    for bad in ({"host": "-oProxyCommand=sh", "user": "me", "unit": "x.service"},
                {"host": "acer", "user": "me;rm", "unit": "x.service"},
                {"host": "acer", "user": "me", "unit": "x;reboot"},
                {"host": "acer", "user": "me", "unit": "$(id)"},
                {"host": "acer", "user": "", "unit": "x.service"}):
        r = client.post("/api/remote", json={"base_url": "http://acer:8080", "ssh": bad})
        assert r.status_code == 400, bad
    assert client.post("/api/remote", json={"base_url": "http://acer:8080", "rpc_endpoint": "acer"}).status_code == 400
    h = _add(client, ssh={"host": "192.0.2.10", "user": "me", "unit": "llama-server.service"},
             rpc_endpoint="192.0.2.10:50052")
    assert h["ssh"]["unit"] == "llama-server.service" and h["rpc_endpoint"] == "192.0.2.10:50052"
    r = client.put(f"/api/remote/{h['id']}", json={"clear_ssh": True})
    assert r.json()["ssh"] is None


# ---------------------------------------------------------------- polling
def test_probe_reads_all_endpoints(env, client):
    cfg, _, srv = env
    srv.key = "k-123456789"
    _add(client, api_key="k-123456789")
    RE.poll_once()
    st = client.get("/api/remote").json()["hosts"][0]["status"]
    assert st["state"] == "up" and st["fails"] == 0
    assert st["model"] == "qwen3-8b" and st["ctx"] == 32768 and st["build"] == "b6500-abc123"
    assert st["total_slots"] == 2 and st["slots_busy"] == 1
    assert st["avg_tok_s"] == 23.4 and st["requests_processing"] == 1 and st["requests_deferred"] == 2
    assert st["metrics_enabled"] is True and st["auth_error"] is False
    # /health is public; the rest carry the key
    auth = dict(srv.seen)
    assert auth["/health"] is None and auth["/props"] == "Bearer k-123456789"


def test_live_tok_s_history(env, client):
    _, _, srv = env
    h = _add(client)
    RE.poll_once()
    RE._status[h["id"]]["_tok_ts"] -= 5.0          # pretend the last sample was 5 s ago
    srv.tot += 100
    RE.poll_once()
    st = RE.host_status(h["id"])
    assert 15 <= st["live_tok_s"] <= 25
    assert len(st["history"]) == 1


def test_metrics_disabled_and_loading(env, client):
    _, _, srv = env
    srv.metrics = False
    srv.health = 503
    h = _add(client)
    RE.poll_once()
    st = RE.host_status(h["id"])
    assert st["state"] == "loading" and st["metrics_enabled"] is False and st["avg_tok_s"] is None


def test_down_after_n_failures(env, client):
    cfg, _, srv = env
    h = _add(client)
    RE.poll_once()
    assert RE.host_status(h["id"])["state"] == "up"
    srv.down = True
    RE.poll_once()
    RE.poll_once()
    st = RE.host_status(h["id"])
    assert st["state"] == "degraded" and st["fails"] == 2
    RE.poll_once()
    st = RE.host_status(h["id"])
    assert st["state"] == "down" and "refused" in st["error"]
    srv.down = False
    RE.poll_once()
    assert RE.host_status(h["id"])["state"] == "up"
    cfg["remote_engines"]["down_after"] = 1
    srv.down = True
    RE.poll_once()
    assert RE.host_status(h["id"])["state"] == "down"


def test_disabled_host_not_polled(env, client):
    _, _, srv = env
    h = _add(client, enabled=False)
    RE.poll_once()
    assert srv.seen == []
    assert client.get("/api/remote").json()["hosts"][0]["status"]["state"] == "disabled"
    with pytest.raises(HTTPException):
        RE.chat_target("remote:" + h["id"])


def test_test_connection(env, client):
    _, _, srv = env
    r = client.post("/api/remote/test", json={"base_url": "http://acer:8080"}).json()
    assert r["ok"] and r["reachable"] and r["model"] == "qwen3-8b" and "metrics" not in r
    srv.key = "secret-key-xyz123"
    r = client.post("/api/remote/test", json={"base_url": "http://acer:8080"}).json()
    assert r["reachable"] and r["auth_error"] and not r["ok"]
    # editing a host: the masked key in the form resolves to the stored key
    h = _add(client, api_key="secret-key-xyz123")
    r = client.post("/api/remote/test", json={"base_url": "http://acer:8080", "id": h["id"],
                                              "api_key": h["api_key"]}).json()
    assert r["ok"], r
    srv.down = True
    r = client.post("/api/remote/test", json={"base_url": "http://acer:8080"}).json()
    assert r["reachable"] is False and r["error"]
    assert client.post("/api/remote/test", json={"base_url": "ftp://x"}).status_code == 400


def test_poller_not_started_on_import():
    assert RE._poller is None or not RE._poller.is_alive()
    assert RE.start_poller in panel.app.router.on_startup


# ---------------------------------------------------------------- proxy contract
def test_backend_provider_shape(env, client):
    _, _, srv = env
    a = _add(client, name="acer", api_key="key-abcdefghij", priority=5)
    b = _add(client, name="spare", base_url="http://spare:8080")
    _add(client, name="off", enabled=False)
    RE.poll_once()
    RE._status[b["id"]]["state"] = "down"
    out = RE.backend_provider()
    assert out == [{"name": "remote:acer", "base_url": "http://acer:8080", "api_key": "key-abcdefghij",
                    "models": ["qwen3-8b"], "ready": True, "kind": "remote", "priority": 5}]
    assert a["id"] == "acer"


def test_proxy_registration_is_guarded():
    src = (REPO / "panel.py").read_text()
    assert "proxy.register_backend_provider(remote_engines.backend_provider)" in src
    assert "except (ImportError, AttributeError):" in src


# ---------------------------------------------------------------- chat target
def test_chat_target_default_unchanged(monkeypatch):
    monkeypatch.setattr(panel.MGR, "status", lambda: {"running": True, "ready": True, "port": 8831})
    assert panel._chat_target() == (8831, "")
    assert RE.target_base(8831) == "http://127.0.0.1:8831"
    assert RE.target_base("http://acer:8080/") == "http://acer:8080"


def test_chat_target_remote(env, client):
    _, _, srv = env
    h = _add(client, api_key="kkkkkkkkkk1")
    assert panel._chat_target("remote:" + h["id"]) == ("http://acer:8080", "kkkkkkkkkk1")
    with pytest.raises(HTTPException) as e:
        panel._chat_target("remote:nope")
    assert e.value.status_code == 404
    srv.down = True
    for _ in range(3):
        RE.poll_once()
    with pytest.raises(HTTPException) as e:
        panel._chat_target("remote:" + h["id"])
    assert e.value.status_code == 409 and "down" in e.value.detail


def test_api_chat_streams_from_remote(env, client, monkeypatch):
    h = _add(client, api_key="kkkkkkkkkk1")
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        seen["auth"] = req.headers.get("authorization")
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n')

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(panel, "_chat_target", lambda target="": (_ for _ in ()).throw(AssertionError("local"))
                        if not target else RE.chat_target(target))
    r = client.post(f"/api/chat?target=remote:{h['id']}", json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and "hi" in r.text
    assert seen == {"url": "http://acer:8080/v1/chat/completions", "auth": "Bearer kkkkkkkkkk1"}


# ---------------------------------------------------------------- bench
def test_bench_request_accepts_base_url(monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): pass
        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"hello"}}],"timings":{"predicted_n":5,"prompt_n":9,"predicted_per_second":12.5,"prompt_per_second":99}}'
            yield "data: [DONE]"

    def fake_stream(method, url, **kw):
        seen["url"] = url
        return Resp()

    monkeypatch.setattr(panel.httpx, "stream", fake_stream)
    r = panel._bench_request("http://acer:8080", {}, "p", 32, no_cache=True)
    assert seen["url"] == "http://acer:8080/v1/chat/completions" and r["tok_s"] == 12.5
    panel._bench_request(8830, {}, "p", 32, no_cache=True)
    assert seen["url"] == "http://127.0.0.1:8830/v1/chat/completions"


def test_remote_bench_records_entry(env, client, monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "BENCHMARKS_PATH", tmp_path / "benchmarks.json")
    calls = []

    def fake_req(base, headers, prompt, max_toks, *, no_cache):
        calls.append((base, headers, max_toks, no_cache))
        return {"tok_s": 20.0 + len(calls), "prompt_s": 300.0, "ttft_ms": 120, "total_s": 1.0,
                "prompt_toks": 50, "comp_toks": 100}

    monkeypatch.setattr(panel, "_bench_request", fake_req)
    h = _add(client, api_key="benchkey12345")
    RE.poll_once()
    r = client.post(f"/api/remote/{h['id']}/bench", json={"runs": 3, "warmup": True})
    assert r.status_code == 200, r.text
    e = r.json()
    assert len(calls) == 4 and calls[0][2] == 16          # warmup + 3 measured
    assert all(c[0] == "http://acer:8080" and c[1] == {"Authorization": "Bearer benchkey12345"} and c[3]
               for c in calls)
    assert e["tok_s"] == 23.0 and e["engine"] == "remote:" + h["id"] and e["source"] == "remote"
    assert e["model"] == "qwen3-8b"
    assert json.loads((tmp_path / "benchmarks.json").read_text())[0]["id"] == e["id"]
    monkeypatch.setattr(panel, "_bench_request", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("x")))
    assert client.post(f"/api/remote/{h['id']}/bench", json={}).status_code == 502
    assert client.post("/api/remote/nope/bench", json={}).status_code == 404


# ---------------------------------------------------------------- ssh
def test_ssh_actions_use_argv_and_batchmode(env, client, monkeypatch):
    runs = []

    def fake_run(cmd, **kw):
        runs.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, stdout="journal line\n", stderr="")

    monkeypatch.setattr(RE, "_run", fake_run)
    h = _add(client, ssh={"host": "192.0.2.10", "user": "me", "unit": "llama-server.service"})
    for a in ("start", "stop", "restart"):
        assert client.post(f"/api/remote/{h['id']}/ssh", json={"action": a}).json()["ok"]
    cmd, kw = runs[0]
    assert cmd == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "--", "me@192.0.2.10",
                   "systemctl", "--user", "start", "llama-server.service"]
    assert "shell" not in kw and kw["timeout"] and kw["stdin"] == subprocess.DEVNULL
    r = client.get(f"/api/remote/{h['id']}/logs").json()
    assert runs[-1][0][-7:] == ["journalctl", "--user", "-u", "llama-server.service", "-n", "200", "--no-pager"]
    assert r["stdout"] == "journal line\n"
    assert client.post(f"/api/remote/{h['id']}/ssh", json={"action": "enable"}).status_code == 400


def test_ssh_failure_is_reported(env, client, monkeypatch):
    monkeypatch.setattr(RE, "_run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 255, stdout="", stderr="me@acer: Permission denied (publickey).\n"))
    h = _add(client, ssh={"host": "acer", "user": "me", "unit": "llama.service"})
    r = client.post(f"/api/remote/{h['id']}/ssh", json={"action": "restart"})
    assert r.status_code == 502 and "Permission denied" in r.json()["detail"]

    def boom(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 25)
    monkeypatch.setattr(RE, "_run", boom)
    assert client.get(f"/api/remote/{h['id']}/logs").status_code == 504


def test_ssh_needs_config_and_revalidates(env, client, monkeypatch):
    monkeypatch.setattr(RE, "_run", lambda *a, **k: pytest.fail("ssh must not run"))
    h = _add(client)
    assert client.post(f"/api/remote/{h['id']}/ssh", json={"action": "start"}).status_code == 400
    h2 = _add(client, name="nounit", ssh={"host": "acer", "user": "me"})
    assert client.get(f"/api/remote/{h2['id']}/logs").status_code == 400
    # a hand-edited config.json cannot smuggle a hostile unit/host past the API checks
    cfg = env[0]
    cfg["remote_engines"]["hosts"][1]["ssh"] = {"host": "-oProxyCommand=x", "user": "me", "unit": "a.service"}
    assert client.post(f"/api/remote/{h2['id']}/ssh", json={"action": "start"}).status_code == 400
    cfg["remote_engines"]["hosts"][1]["ssh"] = {"host": "acer", "user": "me", "unit": "a;reboot"}
    assert client.post(f"/api/remote/{h2['id']}/ssh", json={"action": "start"}).status_code == 400


# ---------------------------------------------------------------- --rpc (experimental)
def test_bin_caps_detects_rpc(tmp_path):
    fake = tmp_path / "llama-server"
    fake.write_text("#!/bin/sh\nif [ \"$1\" = --help ]; then\n"
                    "echo '--rpc SERVERS                         comma-separated list of RPC servers (host:port)'\n"
                    "echo '-ngl, --gpu-layers N                   max. number of layers to store in VRAM'\nfi\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    assert panel.bin_caps(str(fake))["rpc"] is True
    fake.write_text("#!/bin/sh\necho '-ngl, --gpu-layers N   layers'\n")
    os.utime(fake, (time.time() + 5, time.time() + 5))
    assert panel.bin_caps(str(fake))["rpc"] is False


def test_rpc_args_and_endpoints(env, client):
    assert RE.rpc_args("", {"rpc": True}) == []
    assert RE.rpc_args("a:1", {}) == []
    assert RE.rpc_args("a:1,b:2", {"rpc": True}) == ["--rpc", "a:1,b:2"]
    _add(client, name="a", rpc_endpoint="10.0.0.2:50052")
    _add(client, name="b", base_url="http://b:8080", rpc_endpoint="10.0.0.3:50052")
    _add(client, name="c", base_url="http://c:8080", rpc_endpoint="10.0.0.4:50052", enabled=False)
    _add(client, name="d", base_url="http://d:8080")
    assert RE.rpc_endpoints() == "10.0.0.2:50052,10.0.0.3:50052"


def test_build_args_rpc_hook(monkeypatch, tmp_path):
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": []})
    monkeypatch.setattr(panel, "find_mmproj", lambda m: None)
    monkeypatch.setattr(panel, "bin_caps", lambda b: {"rpc": True})
    args, _, _ = panel.MGR.build_args(str(model), preset="dense-gpu", rpc="10.0.0.2:50052", port=8830)
    i = args.index("--rpc")
    assert args[i + 1] == "10.0.0.2:50052" and args[-2:] == ["--port", "8830"]
    args, _, _ = panel.MGR.build_args(str(model), preset="dense-gpu", port=8830)
    assert "--rpc" not in args
    monkeypatch.setattr(panel, "bin_caps", lambda b: {})
    args, _, _ = panel.MGR.build_args(str(model), preset="dense-gpu", rpc="10.0.0.2:50052", port=8830)
    assert "--rpc" not in args


def test_api_start_passes_rpc_only_when_ticked(env, client, monkeypatch):
    seen = []
    monkeypatch.setattr(panel.MGR, "start", lambda *a, **k: seen.append(k.get("rpc")) or {"ok": True})
    _add(client, rpc_endpoint="10.0.0.2:50052")
    client.post("/api/server/start", json={"model": "/m.gguf"})
    client.post("/api/server/start", json={"model": "/m.gguf", "rpc": True})
    assert seen == ["", "10.0.0.2:50052"]
    monkeypatch.setattr(RE.DEPS, "bin_caps", lambda: {"rpc": True})
    assert client.get("/api/remote/rpc/info").json() == {"supported": True, "endpoints": "10.0.0.2:50052",
                                                        "experimental": True}


# ---------------------------------------------------------------- UI glue
def _main_script():
    return max(re.findall(r"<script>(.*?)</script>", panel.HTML, re.S), key=len)


def test_ui_remote_tab_and_shortcuts():
    html, js = panel.HTML, _main_script()
    assert '<section id="t-remote" class="hide">' in html and '<button data-t="remote">' in html
    tabs = re.search(r"const TABS=\[(.*?)\];", js).group(1).replace("'", "").split(",")
    nav = re.search(r'<nav class="nav" id="nav".*?</nav>', html, re.S).group(0)
    rail = re.findall(r'<button data-t="([a-z]+)"', nav)
    assert tabs[:len(rail)] == rail, "TABS must follow rail order"
    assert rail[-1] == "settings" and "remote" in tabs and '<button data-t="remote">' in html
    assert "TABS[i]==='settings'?'0'" in js and "TABS.indexOf('settings')" in js
    a, b = js.index("/* ==== feature:remote ==== */"), js.index("/* ==== end feature:remote ==== */")
    assert a < b < js.index("/* ============================== boot ============================== */")
    assert "loadRemote();loadRemoteRpc();" in js.split("/* ============================== boot")[1]


def test_ui_chat_and_launch_hooks():
    html, js = panel.HTML, _main_script()
    assert 'id="chatremote"' in html and "if(window.RC_TARGET)return window.RC_TARGET;" in js
    assert "'/api/chat'+(ct.target?'?target='+encodeURIComponent(ct.target):'')" in js
    assert 'id="ld-rpc"' in html and "rpc:!$('#ld-rpc-field').classList.contains('hide')&&$('#ld-rpc').checked" in js
    assert re.search(r"Experimental.*slower than local over a LAN", html)
