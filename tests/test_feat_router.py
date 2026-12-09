#!/usr/bin/env python3
"""F3 router mode: preset INI generation, router argv, ServerManager glue and the
/api/router/* endpoints. The router's HTTP API is an httpx.MockTransport; a shell script
stands in for llama-server, so nothing here needs a real engine or GPU.

    python -m pytest tests/test_feat_router.py
"""
import json
import os
import stat
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-router-")
os.environ["HOME"] = HOME_TMP  # must be set before importing panel
sys.path.insert(0, str(REPO))

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import panel  # noqa: E402
import router_mode as rm  # noqa: E402

GOLDEN = REPO / "tests" / "golden" / "router-preset.ini"
TOKEN = "router-test-token"


def client() -> TestClient:
    panel._sessions[TOKEN] = time.time() + 3600
    return TestClient(panel.app, cookies={panel.SESSION_COOKIE: TOKEN})


def _models_payload(states):
    return {"data": [{"id": k, "path": f"/m/{k}.gguf", "status": {"value": v}} for k, v in states.items()]}


class FakeRouter:
    """Minimal llama-server router: GET /models, POST /models/load|unload, GET /models/sse."""

    def __init__(self, states=None):
        self.states = dict(states or {})
        self.calls = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.calls.append((req.method, req.url.path, req.content.decode() if req.content else ""))
        if req.url.path == "/models" and req.method == "GET":
            return httpx.Response(200, json=_models_payload(self.states))
        if req.url.path in ("/models/load", "/models/unload"):
            mid = json.loads(req.content)["model"]
            if mid not in self.states:
                return httpx.Response(400, json={"error": {"code": 400, "message": f"model {mid} not found"}})
            self.states[mid] = "loaded" if req.url.path.endswith("load") and "unload" not in req.url.path else "unloaded"
            return httpx.Response(200, json={"success": True})
        if req.url.path == "/models/sse":
            body = b'data: {"model":"a","event":"model_status","data":{"status":"loading"}}\n\n'
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        return httpx.Response(404)


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch, tmp_path):
    # Other test modules re-import panel under their own HOME; point the hooks back at ours.
    monkeypatch.setattr(rm, "H", {})
    panel._router_bind()
    monkeypatch.setitem(rm.STATE, "selected", None)
    monkeypatch.setitem(rm.STATE, "ids", {})
    rm._MODELS_CACHE.clear()
    monkeypatch.setitem(panel.CFG, "router", {})
    monkeypatch.setattr(panel, "_save_config_secure", lambda: None)
    monkeypatch.setitem(rm.H, "save_cfg", lambda: None)
    monkeypatch.setitem(rm.H, "app_dir", tmp_path)
    yield
    rm._TRANSPORT = None
    rm._ATRANSPORT = None


@pytest.fixture
def router_running(monkeypatch):
    fake = FakeRouter({"Qwen3-8B": "loaded", "GLM-Air": "unloaded"})
    rm._TRANSPORT = httpx.MockTransport(fake)
    rm._ATRANSPORT = httpx.MockTransport(fake)
    monkeypatch.setitem(rm.H, "info", lambda: {"mode": "router", "port": 8831, "pid": 1})
    return fake


# ---------------------------------------------------------------- config
def test_cfg_defaults_applied_at_read_time():
    c = rm.get_cfg({})
    assert c == {"enabled": False, "models_max": 1, "memory_margin_mb": "auto", "autoload": True,
                 "stop_timeout": 10}
    c = rm.get_cfg({"router": {"models_max": "99", "memory_margin_mb": "1024", "enabled": 1}})
    assert c["models_max"] == 16 and c["memory_margin_mb"] == 1024 and c["enabled"] is True
    assert rm.get_cfg({"router": {"memory_margin_mb": "bogus"}})["memory_margin_mb"] == "auto"


def test_default_config_not_touched():
    assert "router" not in panel.DEFAULT_CONFIG


# ---------------------------------------------------------------- INI
def test_argv_to_pairs_long_names_bools_and_lists():
    argv = ["llama-server", "-m", "/a.gguf", "-c", "4096", "--jinja", "-ot", "a=CPU", "b=CPU",
            "--tensor-split", "1", "2", "-ngl", "-1", "--no-mmap", "--port", "9", "--x=y"]
    assert rm.argv_to_pairs(argv) == [
        ("model", "/a.gguf"), ("ctx-size", "4096"), ("jinja", "true"),
        ("override-tensor", "a=CPU,b=CPU"), ("tensor-split", "1,2"), ("n-gpu-layers", "-1"),
        ("no-mmap", "true"), ("port", "9"), ("x", "y")]


def test_model_ids_strip_shards_and_dedupe():
    ids = rm.model_ids([{"path": "/m/A-Q4.gguf"}, {"path": "/n/A-Q4.gguf"},
                        {"path": "/m/B-00001-of-00002.gguf"}])
    assert ids == {"/m/A-Q4.gguf": "A-Q4", "/n/A-Q4.gguf": "n/A-Q4",
                   "/m/B-00001-of-00002.gguf": "B"}


def test_build_preset_ini_golden():
    models = [{"path": "/m/Qwen3-8B-Q4_K_M.gguf"},
              {"path": "/m/big/GLM-4.5-Air-Q4_K_M-00001-of-00003.gguf"},
              {"path": "/other/Qwen3-8B-Q4_K_M.gguf"}]
    profiles = {
        "/m/Qwen3-8B-Q4_K_M.gguf": {"ctx": 16384, "fa": "on", "ctk": "q8_0", "ctv": "q8_0",
                                    "parallel": 2,
                                    "extra_args": "--top-k 20 --port 9999 --host 0.0.0.0 --alias x"},
        "/m/big/GLM-4.5-Air-Q4_K_M-00001-of-00003.gguf": {"ctx": 32768, "ncmoe": 30, "mlock": True},
    }
    caps = {"jinja": True, "fa_value": True, "ctk": True, "ncmoe": True}
    ini = rm.build_preset_ini(models, profiles, caps, startup=["/m/Qwen3-8B-Q4_K_M.gguf"])
    assert ini == GOLDEN.read_text()


def test_build_preset_ini_falls_back_when_profile_rejected():
    def argv_fn(path, prof):
        if prof.get("preset") == "vision":
            raise HTTPException(400, "vision preset needs an mmproj file next to the model")
        return ["llama-server", "-m", path, "-c", "2048"]
    ini = rm.build_preset_ini([{"path": "/m/v.gguf"}], {"/m/v.gguf": {"preset": "vision"}}, {},
                              argv_fn=argv_fn)
    assert "; saved profile rejected (vision preset needs an mmproj" in ini
    assert "ctx-size = 2048" in ini

    def broken(path, prof):
        raise RuntimeError("nope")
    ini = rm.build_preset_ini([{"path": "/m/x.gguf"}], {}, {}, argv_fn=broken)
    assert "; skipped /m/x.gguf: nope" in ini and "[x]" not in ini


def test_preset_uses_panel_arg_builder(monkeypatch, tmp_path):
    """Sections carry exactly the single-launch flags minus host/port/alias/-m."""
    model = tmp_path / "Dense-Q4_K_M.gguf"
    model.write_bytes(b"GGUF")
    meta = {"path": str(model), "name": "Dense", "moe": False, "vl": False}
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": [meta]})
    monkeypatch.setattr(panel, "find_mmproj", lambda m: None)
    caps = {"jinja": True, "fa_value": True, "metrics": True, "ctk": True, "parallel": True}
    monkeypatch.setattr(panel, "bin_caps", lambda b: caps)
    prof = {"preset": "dense-gpu", "ctx": 12288, "fa": "on", "threads": 6, "ngl": None}
    profiles = {str(model): prof}
    ini = rm.build_preset_ini([meta], profiles, caps, argv_fn=panel._router_argv)
    single = panel.MGR.build_args(str(model), preset="dense-gpu", ctx=12288, fa="on", threads=6, port=8830)[0]
    assert "--host" in single and "--port" in single and "--alias" in single
    body = [ln for ln in ini.splitlines() if " = " in ln and not ln.startswith("version")]
    keys = [ln.split(" = ")[0] for ln in body]
    assert "host" not in keys and "port" not in keys and "alias" not in keys
    assert f"model = {model}" in body
    for want in ("ctx-size = 12288", "n-gpu-layers = 99", "threads = 6", "jinja = true",
                 "flash-attn = on", "metrics = true"):
        assert want in body


def test_write_preset_is_atomic_and_records_ids(monkeypatch, tmp_path):
    written = {}
    monkeypatch.setitem(rm.H, "atomic_write", lambda p, d: written.update({str(p): d}))
    monkeypatch.setitem(rm.H, "models", lambda: [{"path": "/m/a.gguf"}])
    monkeypatch.setitem(rm.H, "profiles", lambda: {})
    monkeypatch.setitem(rm.H, "caps", lambda: {})
    monkeypatch.setitem(rm.H, "argv", None)
    res = rm.write_preset(startup=["/m/a.gguf"])
    assert res["path"] == str(tmp_path / "models-preset.ini")
    assert "load-on-startup = true" in written[res["path"]]
    assert rm.STATE["ids"] == {"/m/a.gguf": "a"}
    assert rm.resolve_id("/m/a.gguf") == "a" and rm.path_for("a") == "/m/a.gguf"


def test_panel_wires_atomic_write(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(panel, "_atomic_write", lambda p, d, **kw: calls.append((str(p), d)))
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": [{"path": "/m/a.gguf"}]})
    monkeypatch.setattr(panel, "LAUNCH_PROFILES_PATH", tmp_path / "none.json")
    monkeypatch.setitem(rm.H, "argv", None)
    res = rm.write_preset()
    assert calls == [(res["path"], res["ini"])] and "[a]" in res["ini"]


# ---------------------------------------------------------------- router argv
def test_router_args_full_and_capped():
    cfg = rm.get_cfg({"router": {"models_max": 2, "autoload": False}})
    caps = {"models_max": True, "models_memory_margin": True, "models_autoload": True}
    a = rm.router_args("/bin/llama-server", "/x/models-preset.ini", cfg, 8831, "127.0.0.1", 768, caps)
    assert a == ["/bin/llama-server", "--models-preset", "/x/models-preset.ini", "--models-max", "2",
                 "--models-memory-margin", "768", "--no-models-autoload",
                 "--host", "127.0.0.1", "--port", "8831"]
    assert "-m" not in a
    b = rm.router_args("s", "p", rm.get_cfg({}), 1, "h", 0, {"models_memory_margin": False})
    assert "--models-memory-margin" not in b and "--no-models-autoload" not in b


def test_auto_margin_from_fit_estimator(monkeypatch):
    assert rm.auto_margin_mb({"usable_mb": 19000}, 20464, 512) == 1464
    assert rm.auto_margin_mb(None, None, 512) == 512
    assert rm.auto_margin_mb({"usable_mb": 20400}, 20464, 512) == 512
    monkeypatch.setitem(panel.CFG, "vram_reserve_mb", 1024)
    monkeypatch.setitem(rm.H, "vitals", lambda: {"gpu": {"total_mb": 20464, "used_mb": 300}})
    # panel's estimator: usable = total - min(used,1024) - reserve
    assert rm.resolve_margin(rm.get_cfg({})) == 300 + 1024
    assert rm.resolve_margin(rm.get_cfg({"router": {"memory_margin_mb": 0}})) == 0


def test_router_caps_from_help(tmp_path):
    bin_ = tmp_path / "llama-server"
    bin_.write_text("#!/bin/sh\necho '  --models-preset PATH  x'\necho '  --models-max N  y'\n")
    bin_.chmod(bin_.stat().st_mode | stat.S_IXUSR)
    c = rm.router_caps(str(bin_))
    assert c["router"] and c["models_max"] and not c["models_memory_margin"]
    assert rm.router_caps(str(tmp_path / "missing"))["exists"] is False


def test_prepare_launch_refuses_build_without_router(monkeypatch):
    monkeypatch.setattr(rm, "router_caps", lambda b: {"exists": True, "router": False})
    with pytest.raises(HTTPException) as e:
        rm.prepare_launch("/bin/llama-server", 8831, "127.0.0.1")
    assert e.value.status_code == 400


# ---------------------------------------------------------------- fit-aware models_max
def test_suggest_models_max():
    assert rm.suggest_models_max([9000, 8000, 5000], 19968) == 2
    assert rm.suggest_models_max([25000], 19968) == 1
    assert rm.suggest_models_max([], 19968) == 1
    assert rm.suggest_models_max([4000] * 6, 19968) == 4


def test_rank_used_pins_then_recency():
    ms = [{"path": p} for p in ("a", "b", "c", "d")]
    meta = {"pins": ["c"], "recents": {"a": 10, "b": 30}}
    assert [m["path"] for m in rm.rank_used(ms, meta)] == ["c", "b", "a"]


def test_suggest_endpoint(monkeypatch):
    ms = [{"path": "/m/a.gguf"}, {"path": "/m/b.gguf"}, {"path": "/m/c.gguf"}]
    monkeypatch.setitem(rm.H, "models", lambda: ms)
    monkeypatch.setitem(rm.H, "profiles", lambda: {})
    monkeypatch.setitem(rm.H, "model_meta", lambda: {"pins": [], "recents": {"/m/a.gguf": 3, "/m/b.gguf": 2, "/m/c.gguf": 1}})
    monkeypatch.setitem(rm.H, "vitals", lambda: {})
    sizes = {"/m/a.gguf": 9000, "/m/b.gguf": 9000, "/m/c.gguf": 9000}
    monkeypatch.setitem(rm.H, "estimate", lambda m, p, v, s: {"total_vram_mb": sizes[m["path"]], "usable_mb": 19968})
    r = client().get("/api/router/suggest").json()
    assert r["suggested"] == 2 and r["usable_mb"] == 19968
    assert [x["fits"] for x in r["models"]] == [True, True, False]


# ---------------------------------------------------------------- endpoints (httpx mocked)
def test_models_requires_running_router(monkeypatch):
    monkeypatch.setitem(rm.H, "info", lambda: {})
    c = client()
    assert c.get("/api/router/models").status_code == 409
    assert c.post("/api/router/load", json={"model": "x"}).status_code == 409


def test_models_list_and_load_unload(router_running):
    c = client()
    r = c.get("/api/router/models").json()
    assert {m["id"]: m["state"] for m in r["models"]} == {"Qwen3-8B": "loaded", "GLM-Air": "unloaded"}
    assert r["chat_model"] == "Qwen3-8B"
    r = c.post("/api/router/load", json={"model": "GLM-Air"})
    assert r.status_code == 200 and r.json()["model"] == "GLM-Air"
    assert ("POST", "/models/load", '{"model":"GLM-Air"}') in router_running.calls
    assert rm.STATE["selected"] == "GLM-Air"
    assert rm.model_for(8831) == "GLM-Air"
    r = c.post("/api/router/unload", json={"model": "GLM-Air"})
    assert r.status_code == 200 and router_running.states["GLM-Air"] == "unloaded"
    assert rm.STATE["selected"] is None


def test_load_accepts_library_path(router_running, monkeypatch):
    monkeypatch.setitem(rm.STATE, "ids", {"/lib/GLM-Air.gguf": "GLM-Air"})
    r = client().post("/api/router/load", json={"model": "/lib/GLM-Air.gguf"})
    assert r.status_code == 200 and r.json()["model"] == "GLM-Air"


def test_load_error_is_relayed(router_running):
    r = client().post("/api/router/load", json={"model": "nope"})
    assert r.status_code == 400 and "not found" in r.json()["detail"]


def test_router_unreachable_is_502(monkeypatch):
    def boom(req):
        raise httpx.ConnectError("refused")
    rm._TRANSPORT = httpx.MockTransport(boom)
    monkeypatch.setitem(rm.H, "info", lambda: {"mode": "router", "port": 8831})
    assert client().post("/api/router/load", json={"model": "a"}).status_code == 502


def test_sse_passthrough(router_running):
    r = client().get("/api/router/events")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert '"event":"model_status"' in r.text


def test_sse_unavailable_reports_event(monkeypatch):
    rm._ATRANSPORT = httpx.MockTransport(lambda req: httpx.Response(404))
    monkeypatch.setitem(rm.H, "info", lambda: {"mode": "router", "port": 8831})
    assert "event: unavailable" in client().get("/api/router/events").text


def test_config_roundtrip(monkeypatch):
    saved = []
    monkeypatch.setitem(rm.H, "save_cfg", lambda: saved.append(1))
    c = client()
    r = c.post("/api/router/config", json={"enabled": True, "models_max": 3, "memory_margin_mb": "auto"})
    assert r.status_code == 200 and saved
    assert panel.CFG["router"]["enabled"] is True and panel.CFG["router"]["models_max"] == 3
    assert rm.enabled() is True
    r = c.post("/api/router/config", json={"memory_margin_mb": 2048})
    assert panel.CFG["router"]["memory_margin_mb"] == 2048 and panel.CFG["router"]["models_max"] == 3


def test_preset_preview_endpoint(monkeypatch):
    monkeypatch.setitem(rm.H, "models", lambda: [{"path": "/m/a.gguf"}])
    monkeypatch.setitem(rm.H, "profiles", lambda: {})
    monkeypatch.setitem(rm.H, "caps", lambda: {})
    monkeypatch.setitem(rm.H, "argv", None)
    r = client().get("/api/router/preset").json()
    assert "[a]" in r["ini"] and r["ids"] == {"/m/a.gguf": "a"}


def test_csrf_guard_covers_router_routes():
    c = client()
    c.headers.pop("x-ic")
    assert c.post("/api/router/config", json={"enabled": True}).status_code == 403


# ---------------------------------------------------------------- model routing
def test_model_for_only_answers_for_the_router_port(router_running):
    assert rm.model_for(8999) is None
    assert rm.model_for(8831, "GLM-Air") == "GLM-Air"
    assert rm.model_for(8831, "not-a-model") == "Qwen3-8B"   # first loaded


def test_status_reports_router_mode(router_running):
    st = rm.annotate_status({"mode": "router", "preset_file": "/x.ini"},
                            {"running": True, "ready": True, "port": 8831, "alias": "router"})
    assert st["mode"] == "router" and st["loaded"] == ["Qwen3-8B"] and st["alias"] == "Qwen3-8B"
    assert len(st["models"]) == 2
    assert rm.annotate_status({"model": "/a"}, {"running": True})["mode"] == "single"


def test_eval_chat_sends_router_model(router_running, monkeypatch):
    monkeypatch.setattr(panel, "_chat_target", lambda: (8831, ""))
    seen = {}
    orig = httpx.Client

    def handler(req):
        if req.url.path == "/v1/chat/completions":
            seen.update(json.loads(req.content))
        return router_running(req)
    monkeypatch.setattr(panel.httpx, "Client", lambda **kw: orig(**{**kw, "transport": httpx.MockTransport(handler)}))
    assert panel._eval_chat([{"role": "user", "content": "hi"}]) == "ok"
    assert seen["model"] == "Qwen3-8B"


def test_bench_request_passes_model(monkeypatch):
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n')

    @contextmanager
    def fake_stream(method, url, **kw):
        kw.pop("timeout", None)
        with httpx.Client(transport=httpx.MockTransport(handler)) as c:
            with c.stream(method, url, **kw) as r:
                yield r
    monkeypatch.setattr(panel.httpx, "stream", fake_stream)
    panel._bench_request(8831, {}, "x", 8, no_cache=True, model="GLM-Air")
    assert seen["model"] == "GLM-Air"
    seen.clear()
    panel._bench_request(8831, {}, "x", 8, no_cache=True)
    assert "model" not in seen


def test_chat_proxy_sets_router_model(router_running, monkeypatch):
    monkeypatch.setattr(panel, "_chat_target", lambda: (8831, ""))
    seen = {}
    orig = httpx.AsyncClient

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, content=b"data: [DONE]\n\n")
    monkeypatch.setattr(panel.httpx, "AsyncClient",
                        lambda **kw: orig(**{**kw, "transport": httpx.MockTransport(handler)}))
    r = client().post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and seen["model"] == "Qwen3-8B"


def test_current_llm_reports_router_id(router_running, monkeypatch):
    monkeypatch.setattr(panel.MGR, "status", lambda: {"running": True, "mode": "router", "port": 8831,
                                                     "alias": "router"})
    cur = panel._current_llm()
    assert cur[0] == "Qwen3-8B" and cur[1] == 8831 and cur[4] == "panel"


# ---------------------------------------------------------------- ServerManager glue
def _script(tmp_path: Path, name: str, body: str) -> Path:
    p = tmp_path / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return p


@pytest.fixture
def mgr_env(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(panel, "LLAMA_LOG_PATH", tmp_path / "llama-server.log")
    monkeypatch.setattr(panel, "MODEL_META_PATH", tmp_path / "model-meta.json")
    monkeypatch.setattr(panel, "LAUNCH_PROFILES_PATH", tmp_path / "profiles.json")
    model = tmp_path / "tiny-Q4_K_M.gguf"
    model.write_bytes(b"GGUF")
    meta = {"path": str(model), "name": "tiny", "moe": False, "vl": False}
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": [meta]})
    monkeypatch.setattr(panel, "bin_caps", lambda b: {"jinja": True})
    monkeypatch.setattr(panel, "find_mmproj", lambda m: None)
    monkeypatch.setattr(panel, "_gpu_busy", lambda except_engine="": None)
    monkeypatch.setattr(panel, "vitals", lambda refresh=False: {})
    monkeypatch.setitem(rm.H, "vitals", lambda: {})
    monkeypatch.setattr(panel.ServerManager, "_health", staticmethod(lambda port, timeout=1.5: True))
    monkeypatch.setattr(panel.ServerManager, "_port_busy", staticmethod(lambda port: False))
    monkeypatch.setattr(panel.ServerManager, "_discover_running", staticmethod(lambda: []))
    monkeypatch.setattr(panel.MGR, "proc", None)
    monkeypatch.setattr(panel.MGR, "info", {})
    monkeypatch.setattr(panel.MGR, "last_exit", None)
    monkeypatch.setitem(rm.H, "info", lambda: panel.MGR.info)
    srv = _script(tmp_path, "llama-server",
                  'if [ "$1" = "--help" ]; then echo "--models-preset P --models-max N '
                  '--models-memory-margin N --no-models-autoload"; exit 0; fi\nexec sleep 30\n')
    monkeypatch.setitem(panel.CFG, "server_binary", str(srv))
    rm._TRANSPORT = httpx.MockTransport(FakeRouter({"tiny-Q4_K_M": "loading"}))
    yield model
    if panel.MGR.proc is not None:
        panel._stop_popen(panel.MGR.proc, timeout=1.0)
    panel.MGR._log_gen += 1


def test_start_router_spawns_preset_launch(mgr_env, tmp_path, monkeypatch):
    monkeypatch.setitem(panel.CFG, "router", {"enabled": True, "models_max": 2, "memory_margin_mb": 600})
    st = panel.MGR.start(str(mgr_env), ctx=4096, router=True)
    assert st["running"] and st["mode"] == "router"
    assert st["models"] == [{"id": "tiny-Q4_K_M", "state": "loading", "path": "/m/tiny-Q4_K_M.gguf"}]
    cmd = panel.MGR.info["cmd"]
    assert "--models-preset" in cmd and "--models-max 2" in cmd and "--models-memory-margin 600" in cmd
    assert " -m " not in cmd
    ini = (tmp_path / "models-preset.ini").read_text()
    assert "[tiny-Q4_K_M]" in ini and "ctx-size = 4096" in ini and "load-on-startup = true" in ini
    assert json.loads(panel.LAUNCH_PROFILES_PATH.read_text())[str(mgr_env)]["ctx"] == 4096
    assert panel.MGR.info["model"] == "" and json.loads(panel.STATE_PATH.read_text())["mode"] == "router"
    assert rm.STATE["selected"] == "tiny-Q4_K_M"


def test_start_router_respects_gpu_busy_and_thermal(mgr_env, monkeypatch):
    monkeypatch.setattr(panel, "_gpu_busy", lambda except_engine="": "Avalon")
    with pytest.raises(HTTPException) as e:
        panel.MGR.start("", router=True)
    assert e.value.status_code == 409 and "Avalon" in e.value.detail
    monkeypatch.setattr(panel, "_gpu_busy", lambda except_engine="": None)
    monkeypatch.setattr(panel.OPT_AGENT, "_thermal_lockout", True)
    with pytest.raises(HTTPException) as e:
        panel.MGR.start("", router=True)
    assert "thermal" in e.value.detail


def test_start_router_holds_engine_lock(mgr_env, monkeypatch):
    held = []
    monkeypatch.setattr(rm, "prepare_launch", lambda *a, **k: (held.append(panel.ENGINE_LOCK._is_owned()),
                                                                ["/bin/false"])[1])
    try:
        panel.MGR.start("", router=True)
    except Exception:
        pass
    assert held == [True]


def test_api_start_follows_toggle(mgr_env, monkeypatch):
    seen = {}
    monkeypatch.setattr(panel.MGR, "start", lambda model, **kw: seen.update(kw) or {"running": True})
    monkeypatch.setitem(panel.CFG, "router", {"enabled": True})
    assert client().post("/api/server/start", json={"model": str(mgr_env)}).status_code == 200
    assert seen["router"] is True
    monkeypatch.setitem(panel.CFG, "router", {"enabled": False})
    client().post("/api/server/start", json={"model": str(mgr_env)})
    assert seen["router"] is False


def test_restart_keeps_router_mode(mgr_env, monkeypatch):
    calls = []
    monkeypatch.setattr(panel.MGR, "info", {"mode": "router", "pid": None, "port": 8831})
    monkeypatch.setattr(panel.MGR, "stop", lambda: calls.append("stop"))
    monkeypatch.setattr(panel.MGR, "start", lambda model, **kw: calls.append(("start", model, kw)) or {})
    assert panel.MGR.restart()["restarted"] is True
    assert calls == ["stop", ("start", "", {"router": True})]


def test_idle_watchdog_skips_router(mgr_env, monkeypatch):
    monkeypatch.setitem(panel.CFG, "idle_unload_min", 1)
    monkeypatch.setattr(panel.MGR, "info", {"mode": "router", "pid": 1, "port": 8831})
    monkeypatch.setattr(panel.MGR, "last_active", 0)
    monkeypatch.setattr(panel.MGR, "stop", lambda: pytest.fail("router must not be idle-killed"))
    panel.MGR._idle_tick()
