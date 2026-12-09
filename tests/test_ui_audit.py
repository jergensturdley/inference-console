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


# ----------------------------------------------------------------- item 3: panel unreachable
def test_unreachable_after_two_failures_static():
    js = main_script()
    fn = js_func(js, "panelReachable")
    assert "PANEL_FAILS>=2" in fn and "panel unreachable · retrying" in fn and "'stale'" in fn
    ps = js_func(js, "pollStatus")
    assert "panelReachable(true)" in ps and "()=>panelReachable(false)" in ps
    assert ".pill.err" in panel.HTML and "body.stale" in panel.HTML


@needs_node
def test_unreachable_counter_js():
    js = main_script()
    code = (
        "const cls=new Set();const el={className:'',textContent:''};"
        "globalThis.document={body:{classList:{add:c=>cls.add(c),remove:c=>cls.delete(c)}},title:''};"
        "const $=()=>el;let PANEL_FAILS=0;" + js_func(js, "panelReachable") +
        ";const out=[];panelReachable(false);out.push([PANEL_FAILS,cls.has('stale')]);"
        "panelReachable(false);out.push([PANEL_FAILS,cls.has('stale'),el.className,el.textContent]);"
        "panelReachable(true);out.push([PANEL_FAILS,cls.has('stale')]);console.log(JSON.stringify(out))"
    )
    assert run_node(code) == [[1, False], [2, True, "pill err", "panel unreachable · retrying"],
                              [0, False]]


# ----------------------------------------------------------------- item 4: crash-on-load toast
@needs_node
def test_crash_toast_only_for_new_exit_after_running():
    js = main_script()
    code = (
        "const toasts=[];function toast(m,k,ms,o){toasts.push([m,k,!!(o&&o.sticky),(o&&o.actions||[]).map(a=>a.label)])}"
        "function setTab(){};let PREV_SRV=null,LAST_EXIT_TS=null,LAST_EXIT_SEEDED=false,USER_STOP_AT=0;"
        + js_func(js, "exitHeadline") + js_func(js, "noteLastExit") +
        ";const old={ts:1,rc:1,model:'/m/old.gguf',tail:['x']};"
        "noteLastExit({running:false,last_exit:old},null);"            # first poll: seed, no toast
        "noteLastExit({running:true,ready:false},'stopped');"
        "const le={ts:2,rc:-6,model:'/M.2 2TB/a b.gguf',tail:['loading','CUDA error: out of memory','bye']};"
        "noteLastExit({running:false,last_exit:le},'loading');"        # crash while loading: toast
        "noteLastExit({running:false,last_exit:le},'stopped');"        # same exit again: nothing
        "noteLastExit({running:false,last_exit:{ts:3,rc:-15,tail:[]}},'ready');"  # our SIGTERM
        "USER_STOP_AT=Date.now();noteLastExit({running:false,last_exit:{ts:4,rc:1,tail:[]}},'ready');"
        "console.log(JSON.stringify(toasts))"
    )
    res = run_node(code)
    assert len(res) == 1
    msg, kind, sticky, actions = res[0]
    assert kind == "err" and sticky and actions == ["Open log"]
    assert "rc -6" in msg and "a b.gguf" in msg and "out of memory" in msg


def test_last_exit_tail_shown_when_stopped():
    js = main_script()
    assert "lastExitHtml(st.last_exit)" in js_func(js, "pollStatus")


# ----------------------------------------------------------------- item 6: no repeat toasts
def test_seen_state_seeded_on_first_poll():
    js = main_script()
    dl = js_func(js, "pollDownloads")
    assert "if(!DL_SEEDED){DL_SEEDED=true;" in dl
    assert dl.index("DL_SEEDED=true") < dl.index("Download finished")
    setup = js_func(js, "drawSetup")
    assert "SETUP._told" not in setup
    assert "if(SETUP_SEEN===null)SETUP_SEEN=jk;" in setup


# ----------------------------------------------------------------- item 10/20: pollers
def test_single_vitals_timer():
    js = main_script()
    timers = re.findall(r"setInterval\((.*?)\},\s*\d+\);", js, re.S)
    assert sum("refreshVitals" in body for body in timers) == 1
    assert "tab==='vitals'?2000:5000" in js


def test_pollers_guarded_and_pause_when_hidden():
    js = main_script()
    tick = js_func(js, "tick")
    for name in ("'status'", "'telemetry'", "'jobs'"):
        assert "poll(" + name in tick
    assert "if(!document.hidden)poll('downloads',pollDownloads)" in js
    assert "if(!document.hidden)poll('setup',loadSetup)" in js
    assert "if(document.hidden||INFLIGHT.evalpoll)return;" in js


@needs_node
def test_poll_guard_skips_while_pending():
    fn = js_func(main_script(), "poll")
    code = ("const INFLIGHT={};" + fn + ";let n=0,rel;"
            "const slow=()=>{n++;return new Promise(r=>rel=r)};"
            "poll('a',slow);poll('a',slow);poll('a',slow);const before=n;rel();"
            "setTimeout(()=>{poll('a',slow);console.log(JSON.stringify([before,n]))},10)")
    assert run_node(code) == [1, 2]


# ----------------------------------------------------------------- item 18: jobs chip
def test_jobs_chip():
    js = main_script()
    assert 'id="jobs"' in panel.HTML
    dj = js_func(js, "drawJobs")
    for bit in ("'tuning '", "'eval '", "' running'", "' download'", "data-jobtab"):
        assert bit in dj
    pj = js_func(js, "pollJobs")
    assert "/api/agent/status" in pj and "/api/eval/status" in pj and "pollDownloads()" in pj
    # /api/setup/status hits GitHub, so it is only polled while a setup job runs
    assert "SETUP.job.state==='running'" in pj


# ----------------------------------------------------------------- item 12 (toasts)
def test_error_toasts_alert_copy_sticky_on_mobile():
    fn = js_func(main_script(), "toast")
    assert "setAttribute('role','alert')" in fn
    assert "label:'Copy'" in fn
    assert "kind==='err'&&MOBILE_MQ.matches" in fn
