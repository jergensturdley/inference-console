"""Ops tokens (bearer auth scoped to the ops routes) and the `ic` CLI."""
import importlib.machinery
import importlib.util
import json
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

import panel
from inference_console import auth

REPO = Path(__file__).resolve().parents[1]


def _load_ic():
    loader = importlib.machinery.SourceFileLoader("ic_cli", str(REPO / "scripts" / "ic"))
    spec = importlib.util.spec_from_loader("ic_cli", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "TOKENS_PATH", tmp_path / "api_tokens.json")
    panel._sessions["sess"] = time.time() + 600
    c = TestClient(panel.app, cookies={panel.SESSION_COOKIE: "sess"})
    yield c
    panel._sessions.pop("sess", None)


def _bearer(tok):
    c = TestClient(panel.app)
    c.headers.pop("x-ic", None)            # a CLI sends no CSRF header: the token must suffice
    c.headers["Authorization"] = "Bearer " + tok
    return c


def test_token_lifecycle_and_scope(web, tmp_path):
    assert web.post("/api/tokens", json={"name": "  "}).status_code == 400
    r = web.post("/api/tokens", json={"name": "laptop"}).json()
    tok = r["token"]
    assert tok.startswith("ic_") and len(tok) > 40
    stored = json.loads((tmp_path / "api_tokens.json").read_text())
    assert tok not in json.dumps(stored) and stored[0]["hash"] and stored[0]["name"] == "laptop"
    assert oct((tmp_path / "api_tokens.json").stat().st_mode & 0o777) == "0o600"
    assert [t["name"] for t in web.get("/api/tokens").json()["tokens"]] == ["laptop"]
    assert "hash" not in web.get("/api/tokens").json()["tokens"][0]

    b = _bearer(tok)
    assert b.get("/api/modes").status_code == 200                 # allowed, no cookie, no X-IC
    assert b.get("/api/vram").status_code == 200
    assert web.get("/api/tokens").json()["tokens"][0]["last_used"] > 0
    # outside the ops scope: settings, config writes, token management, chats, files
    for method, path in (("GET", "/api/settings"), ("POST", "/api/settings"), ("PUT", "/api/modes"),
                         ("GET", "/api/tokens"), ("POST", "/api/tokens"), ("GET", "/api/chats"),
                         ("POST", "/api/models/delete"), ("POST", "/api/panel/restart"),
                         ("GET", "/api/modes/../settings/plan")):
        assert b.request(method, path, json={}).status_code == 403, (method, path)
    assert _bearer("ic_wrong").get("/api/modes").status_code == 403
    assert _bearer("not-a-token").get("/api/modes").status_code == 403
    noauth = TestClient(panel.app)
    assert noauth.get("/api/modes").status_code == 401

    tid = web.get("/api/tokens").json()["tokens"][0]["id"]
    assert web.delete(f"/api/tokens/{tid}").json()["ok"]
    assert b.get("/api/modes").status_code == 403
    assert web.delete(f"/api/tokens/{tid}").status_code == 404


def test_ops_allowlist_is_exact():
    assert auth.ops_allowed("POST", "/api/modes/abc123/apply")
    assert not auth.ops_allowed("POST", "/api/modes/abc123/apply/x")
    assert not auth.ops_allowed("GET", "/api/vram/evict")
    assert not auth.ops_allowed("POST", "/api/server/start2")
    assert auth.ops_allowed("POST", "/api/modes/unit") and auth.ops_allowed("GET", "/api/vram/fit")


class FakeAPI:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, method, path, body=None, cfg=None, timeout=30):
        self.calls.append((method, path, body))
        v = self.routes.get((method, path.split("?")[0]))
        if v is None:
            raise AssertionError(f"unexpected {method} {path}")
        return v(body) if callable(v) else v


def test_cli_pick():
    ic = _load_ic()
    items = [{"n": "Image gen"}, {"n": "RP chat"}, {"n": "GPU free"}]
    k = lambda i: i["n"]
    assert ic.pick(items, "rp", k, "mode")["n"] == "RP chat"
    assert ic.pick(items, "image gen", k, "mode")["n"] == "Image gen"
    assert ic.pick(items, "free", k, "mode")["n"] == "GPU free"
    with pytest.raises(ic.Fail):
        ic.pick(items, "zzz", k, "mode")
    with pytest.raises(ic.Fail, match="several"):
        ic.pick([{"n": "Qwen a"}, {"n": "Qwen b"}], "qwen", k, "model")


def test_cli_mode_switch_follows_steps(monkeypatch, capsys):
    ic = _load_ic()
    jobs = iter([
        {"name": "RP chat", "running": True, "steps": [{"text": "Start rp", "status": "running", "note": "loading… 3s"}]},
        {"name": "RP chat", "running": False, "ok": True, "steps": [{"text": "Start rp", "status": "done", "secs": 9.2}]},
    ])
    modes = {"modes": [{"id": "m1", "name": "RP chat", "services": {}}], "current": None}
    n = [0]

    def get_modes(b):
        n[0] += 1
        return modes if n[0] == 1 else dict(modes, job=next(jobs))       # first: the lookup, then polls
    api = FakeAPI({("GET", "/api/modes"): get_modes,
                   ("GET", "/api/modes/m1/plan"): {"steps": [{"text": "Start rp"}], "thermal": None, "comfy_busy": 0},
                   ("POST", "/api/modes/m1/apply"): {"running": True}})
    monkeypatch.setattr(ic, "call", api)
    monkeypatch.setattr(ic.time, "sleep", lambda s: None)
    assert ic.main(["mode", "rp"]) == 0
    out = capsys.readouterr().out
    assert "Switching to RP chat" in out and "Start rp" in out and "RP chat ready" in out
    assert ("POST", "/api/modes/m1/apply", {}) in api.calls


def test_cli_load_releases_then_starts(monkeypatch, capsys):
    ic = _load_ic()
    m = {"name": "gemma-27b", "path": "/m/gemma.gguf", "quant": "Q4_K_M",
         "fit": {"vram_used_mb": 18000, "preset_resolved": "dense-gpu"}, "saved_profile": {"preset": "dense-gpu", "ctx": 32768}}
    st = iter([{"running": False}, {"running": True, "ready": True, "model": "/m/gemma.gguf", "port": 8080}])
    api = FakeAPI({("GET", "/api/models"): {"models": [m]},
                   ("GET", "/api/vram/fit"): {"fit": {"status": "evict", "avail_mb": 9000, "short_mb": 9000,
                                                      "release": [{"target": "comfy:h", "label": "ComfyUI", "mb": 10000}]}},
                   ("POST", "/api/vram/evict"): {"done": True},
                   ("GET", "/api/server/status"): lambda b: next(st),
                   ("POST", "/api/server/start"): {"ok": True}})
    monkeypatch.setattr(ic, "call", api)
    monkeypatch.setattr(ic.time, "sleep", lambda s: None)
    monkeypatch.setattr(ic.sys.stdin, "isatty", lambda: False)
    assert ic.main(["load", "gemma"]) == 1                       # not a tty and no -y: refuses
    assert not any(c[1] == "/api/vram/evict" for c in api.calls)
    assert ic.main(["load", "gemma", "-y"]) == 0
    started = [c for c in api.calls if c[1] == "/api/server/start"][0][2]
    assert started == {"preset": "dense-gpu", "ctx": 32768, "model": "/m/gemma.gguf"}
    assert ("POST", "/api/vram/evict", {"target": "comfy:h"}) in api.calls
    assert "ready on :8080" in capsys.readouterr().out


def test_cli_load_stops_when_comfy_is_busy(monkeypatch, capsys):
    ic = _load_ic()
    m = {"name": "big", "path": "/m/big.gguf", "quant": "Q4", "fit": {"vram_used_mb": 18000}}
    api = FakeAPI({("GET", "/api/models"): {"models": [m]},
                   ("GET", "/api/vram/fit"): {"fit": {"status": "evict", "avail_mb": 1, "short_mb": 1,
                                                      "release": [{"target": "comfy:h", "label": "ComfyUI", "mb": 10000}]}},
                   ("POST", "/api/vram/evict"): {"scheduled": True, "note": "Omarchy has 2 job(s) queued"}})
    monkeypatch.setattr(ic, "call", api)
    assert ic.main(["load", "big", "-y"]) == 2
    assert not any(c[1] == "/api/server/start" for c in api.calls)


def test_cli_without_setup(monkeypatch, tmp_path, capsys):
    ic = _load_ic()
    monkeypatch.setattr(ic, "CONF", str(tmp_path / "none.json"))
    monkeypatch.delenv("IC_URL", raising=False)
    monkeypatch.delenv("IC_TOKEN", raising=False)
    assert ic.main([]) == 1 and "ic setup" in capsys.readouterr().err


def test_settings_card_wired():
    html = (REPO / "web" / "index.html").read_text()
    js = (REPO / "web" / "static" / "app.js").read_text()
    assert 'id="tk-list"' in html and 'id="tk-new"' in html
    assert "post('/api/tokens'" in js and "'ic setup '" in js and "tkLoad();" in js


def test_cli_mode_plan_changes_nothing(monkeypatch, capsys):
    ic = _load_ic()
    api = FakeAPI({("GET", "/api/modes"): {"modes": [{"id": "m1", "name": "Image gen", "services": {}}]},
                   ("GET", "/api/modes/m1/plan"): {"steps": [{"text": "Stop rp"}, {"text": "Move comfyui"}],
                                                   "thermal": None, "comfy_busy": 2}})
    monkeypatch.setattr(ic, "call", api)
    assert ic.main(["mode", "image", "--plan"]) == 0
    out = capsys.readouterr().out
    assert "would:" in out and "Move comfyui" in out and "2 job(s) queued" in out
    assert all(m == "GET" for m, _, _ in api.calls)
