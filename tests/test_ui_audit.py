#!/usr/bin/env python3
"""Regression tests for the W5 UI/UX audit fixes (2026-12-08).

Backend bits are exercised directly with stubs (no engines, no GPU). The inline UI is
checked two ways: static assertions on panel.HTML / panel.LOGIN_HTML, and, when node is
on PATH, by extracting small pure JS helpers from the inline script and running them.

    python3 -m pytest tests/test_ui_audit.py
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-ui-")
if "panel" not in sys.modules:
    os.environ["HOME"] = HOME_TMP      # must be set before panel is imported
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

NODE = shutil.which("node") or ""


def main_script() -> str:
    """The big inline <script> of the main page (the one that defines api())."""
    blocks = re.findall(r"<script>(.*?)</script>", panel.HTML, re.S)
    return max(blocks, key=len)


def login_script() -> str:
    return re.findall(r"<script>(.*?)</script>", panel.LOGIN_HTML, re.S)[-1]


def js_func(src: str, name: str) -> str:
    """Extract `function name(...){...}` by brace matching (helpers avoid braces in strings)."""
    i = src.index("function " + name + "(")
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise AssertionError("unbalanced " + name)


def run_node(code: str):
    out = subprocess.run([NODE, "-e", code], capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


needs_node = pytest.mark.skipif(not NODE, reason="node not installed")


# ----------------------------------------------------------------- syntax
@needs_node
@pytest.mark.parametrize("page", ["HTML", "LOGIN_HTML"])
def test_inline_scripts_parse(page, tmp_path):
    for n, block in enumerate(re.findall(r"<script>(.*?)</script>", getattr(panel, page), re.S)):
        f = tmp_path / f"{page}-{n}.js"
        f.write_text(block)
        r = subprocess.run([NODE, "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


# ----------------------------------------------------------------- item 1: 401 -> /login?next
@pytest.mark.parametrize("raw,want", [
    ("/", "/"),
    ("/?tab=chat", "/?tab=chat"),
    ("//evil.example/x", "/"),
    ("/\\evil.example", "/"),
    ("https://evil.example/", "/"),
    ("javascript:alert(1)", "/"),
    ("/login?next=/x", "/"),
    ("/a\nb", "/"),
    ("", "/"),
    (None, "/"),
])
def test_safe_next(raw, want):
    assert panel._safe_next(raw) == want


def test_auth_gate_redirect_carries_next():
    c = TestClient(panel.app, follow_redirects=False)
    r = c.get("/some/page?x=1")
    assert r.status_code == 302
    assert r.headers["location"] == "/login?next=%2Fsome%2Fpage%3Fx%3D1"
    r = c.get("/")
    assert r.headers["location"] == "/login"


def test_login_page_honors_next_when_already_signed_in():
    panel._sessions["ui-audit-tok"] = time.time() + 600
    try:
        c = TestClient(panel.app, follow_redirects=False,
                       cookies={panel.SESSION_COOKIE: "ui-audit-tok"})
        assert c.get("/login?next=/x%3Fy%3D1").headers["location"] == "/x?y=1"
        assert c.get("/login?next=//evil.example").headers["location"] == "/"
    finally:
        panel._sessions.pop("ui-audit-tok", None)


def test_api_redirects_with_next_on_401():
    js = main_script()
    assert "function authRedirect(" in js
    assert "'/login?next='+encodeURIComponent(" in js
    fn = js_func(js, "api")
    assert "authRedirect()" in fn


def test_login_page_validates_next():
    js = login_script()
    assert "function safeNext(" in js
    assert "location.replace(safeNext(" in js


@needs_node
def test_login_safe_next_js():
    fn = js_func(login_script(), "safeNext")
    cases = ["/", "/?a=1", "//evil.example", "/\\\\evil", "https://x", "/login", "", "/ok#h"]
    res = run_node(fn + ";console.log(JSON.stringify(" + json.dumps(cases) + ".map(safeNext)))")
    assert res == ["/", "/?a=1", "/", "/", "/", "/", "/", "/ok#h"]


# ----------------------------------------------------------------- item 2: X-IC header
def test_every_fetch_carries_x_ic():
    js = main_script()
    # one global wrapper installed before anything fetches
    assert "window.fetch=function(" in js
    assert "'X-IC'" in js
    wrap_at = js.index("window.fetch=function(")
    first_api = js.index("async function api(")
    assert wrap_at < first_api
    # the login page posts with the header too
    assert "'X-IC':'1'" in login_script()


@needs_node
def test_fetch_wrapper_adds_header_same_origin_only():
    js = main_script()
    start = js.index("/* X-IC fetch wrapper */")
    end = js.index("/* end X-IC */")
    wrapper = js[start:end]
    code = (
        "const seen=[];globalThis.location={origin:'http://h'};"
        "class Headers{constructor(h){this.m={};if(h&&h.m)Object.assign(this.m,h.m);"
        "else if(h)for(const k in h)this.m[k.toLowerCase()]=h[k];}"
        "set(k,v){this.m[k.toLowerCase()]=v}has(k){return k.toLowerCase() in this.m}get(k){return this.m[k.toLowerCase()]}}"
        "globalThis.Headers=Headers;globalThis.window=globalThis;"
        "window.fetch=(u,o)=>{seen.push([u,o&&o.headers?o.headers.get('x-ic'):null]);return Promise.resolve()};"
        + wrapper +
        ";(async()=>{await fetch('/api/x',{method:'DELETE'});"
        "await fetch('/api/y',{headers:{'Content-Type':'application/json'}});"
        "await fetch('http://h/api/z');await fetch('https://other/');"
        "console.log(JSON.stringify(seen))})()"
    )
    assert run_node(code) == [["/api/x", "1"], ["/api/y", "1"], ["http://h/api/z", "1"],
                              ["https://other/", None]]


# ----------------------------------------------------------------- item 8: error detail parsing
@needs_node
def test_fmt_detail_js():
    fn = js_func(main_script(), "fmtDetail")
    cases = [
        {"detail": [{"loc": ["body", "ctx"], "msg": "value is not a valid integer"},
                    {"loc": ["body", "model"], "msg": "field required"}]},
        {"detail": {"code": 7, "why": "x"}},
        {"detail": "plain"},
        "raw text",
        None,
    ]
    res = run_node(fn + ";console.log(JSON.stringify(" + json.dumps(cases) + ".map(fmtDetail)))")
    assert res[0] == "ctx: value is not a valid integer; model: field required"
    assert res[1] == '{"code":7,"why":"x"}'
    assert res[2] == "plain"
    assert res[3] == "raw text"
    assert res[4] == ""


# ----------------------------------------------------------------- item 5: shlex.join commands
def test_models_fit_cmd_quotes_spaces(monkeypatch):
    mp = "/M.2 2TB/models/my model.gguf"
    monkeypatch.setattr(panel, "scan_models", lambda *a, **k: {"models": [{"path": mp}]})
    monkeypatch.setattr(panel, "estimate_vram", lambda *a, **k: {"status": "fit"})
    monkeypatch.setattr(panel.MGR, "build_args", lambda model, **kw: (
        ["/opt/llama-server", "-m", model, "-ot", "*.ffn_.*_exps.=CPU", "--api-key", "sekrit"],
        "auto", 4096))
    r = panel.api_model_fit(panel.FitQueryBody(model=mp))
    argv = shlex.split(r["cmd"])
    assert argv[2] == mp
    assert argv[4] == "*.ffn_.*_exps.=CPU"
    assert "sekrit" not in r["cmd"]


def test_avalon_cmd_uses_shlex(monkeypatch):
    monkeypatch.setattr(panel.SMGR, "build_args",
                        lambda *a, **k: ["/opt/llama server", "-m", "/M.2 2TB/a b.gguf"])
    rows = panel.api_avalon_profiles()
    assert rows and shlex.split(rows[0]["cmd"]) == ["/opt/llama server", "-m", "/M.2 2TB/a b.gguf"]


def test_no_space_join_for_displayed_cmds():
    src = (REPO / "panel.py").read_text()
    assert 'cmd_str = " ".join(' not in src
    assert 'rec["cmd"] = " ".join(' not in src
    assert '_redact_cmd(" ".join(' not in src


@needs_node
def test_strata_preview_shell_quotes():
    js = main_script()
    fn = js_func(js, "shq")
    res = run_node(fn + ";console.log(JSON.stringify(['a','/M.2 2TB/x',\"it's\",'',"
                   "'k=v'].map(shq)))")
    assert res == ["a", "'/M.2 2TB/x'", "'it'\\''s'", "''", "k=v"]
    assert "shq(f[k])" in js_func(js, "stPreview")


# ----------------------------------------------------------------- item 20: status TTL cache
def test_telemetry_reuses_fresh_status(monkeypatch):
    calls = []

    def fake_status():
        calls.append(1)
        return {"running": False}
    monkeypatch.setattr(panel.MGR, "status", fake_status)
    monkeypatch.setattr(panel.SMGR, "status", lambda: {"running": False})
    panel._STATUS_CACHE.update(ts=0.0, st=None)
    panel.api_status()                 # the UI's status poll refreshes the cache
    panel.api_telemetry()              # same tick: reuses it
    panel.api_telemetry()
    assert len(calls) == 1
    panel._STATUS_CACHE["ts"] -= 5     # stale -> recompute
    panel.api_telemetry()
    assert len(calls) == 2
    panel.api_status()                 # status itself is never served stale
    assert len(calls) == 3
