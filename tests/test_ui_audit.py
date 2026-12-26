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
    if src[max(0, i - 6):i] == "async ":
        i -= 6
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
    src = "\n".join(f.read_text() for f in [REPO / "panel.py", *sorted((REPO / "inference_console").rglob("*.py"))])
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


# ----------------------------------------------------------------- item 7: download cancel
def test_download_cancel_confirms_and_reports_errors():
    js = main_script()
    i = js.index("$('#downloads').addEventListener('click'")
    handler = js[i:js.index("\n});", i)]
    assert "confirmDlg('Cancel download'" in handler and "delete_part:true" in handler
    da = js_func(js, "dlAction")
    assert "toast(verb+' failed: '+err.message,'err')" in da
    assert "DL_BUSY.add(" in da and "btn.disabled=true" in da
    assert "'+dis+'>Cancel</button>" in js_func(js, "pollDownloads")


# ----------------------------------------------------------------- item 9: VRAM estimate
def test_launch_estimate_drops_stale_and_shows_error():
    fn = js_func(main_script(), "updateLaunchPreview")
    assert "const seq=++LD_SEQ" in fn
    assert fn.count("if(seq!==LD_SEQ)return;") == 2
    assert "'estimate failed: '+e.message" in fn


# ----------------------------------------------------------------- item 11: digit shortcuts
def test_tabs_follow_rail_order_and_zero_is_settings():
    nav = re.search(r'<nav class="nav" id="nav".*?</nav>', panel.HTML, re.S).group(0)
    rail = re.findall(r'<button data-t="(\w+)"', nav)
    sub = re.search(r'<nav class="nav subtabs[^"]*" id="subtabs".*?</nav>', panel.HTML, re.S).group(0)
    pages = re.findall(r'<button data-t="(\w+)"', sub)
    m = re.search(r"const TABS=\[(.*?)\];", main_script())
    tabs = re.findall(r"'(\w+)'", m.group(1))
    # rail entries first (they own the digits), Settings last of them, then every sub-page once
    assert tabs[:len(rail)] == rail and rail[-1] == "settings" and len(rail) >= 7
    assert set(tabs) == set(rail) | set(pages) and len(tabs) == len(set(tabs))
    js = main_script()
    assert "e.key==='0'?TABS.indexOf('settings'):Number(e.key)-1" in js
    assert "TABS[i]==='settings'?'0':i<RAIL_N?String(i+1):''" in js
    assert "RAIL_N=TABS.indexOf('settings')" in js
    assert "<kbd>0</kbd> switch tabs" in panel.HTML
    assert "aria-keyshortcuts" in js and "aria-current','page'" in js


# ----------------------------------------------------------------- item 12: mobile CSS
def test_mobile_and_touch_css():
    h = panel.HTML
    i = h.index("@media (max-width: 600px) {\n  .view-title")
    block = h[i:h.index("}\n@media (pointer: coarse)", i)]
    for bit in (".view-title", ".cmdbtn kbd", "#agentdrawerbtn .lbl", "#hdrhostlbl", ".tele-strip { flex: 1 1 auto; min-width: 0; }",
                ".toasts { top: 0.75rem; bottom: auto;"):
        assert bit in block
    assert "#hdrtext { min-width: 0; overflow: hidden; text-overflow: ellipsis;" in h
    j = h.index("@media (pointer: coarse) {")
    coarse = h[j:h.index("}\n}", j)]
    assert ".btn.xs, .btn.sm { min-block-size: 2.125rem; }" in coarse and ".btn.danger" in coarse


# ----------------------------------------------------------------- item 13: launch dialog
def test_launch_dialog_keeps_edits():
    h = panel.HTML
    assert '<dialog id="launchdlg" closedby="closerequest">' in h
    js = main_script()
    assert "dlg.getAttribute('closedby')==='any'" in js      # polyfill must not light-dismiss it
    assert "saveLaunchDraft();" in js_func(js, "schedLaunchPreview")
    assert "loadLaunchDraft(m.path)" in js_func(js, "openLaunchModal")
    assert "clearLaunchDraft(LD_MODEL.path)" in js
    assert "l.htmlFor=c.id" in js


# ----------------------------------------------------------------- item 14: logs
def test_logs_follow_only_near_bottom_and_maya_has_controls():
    js = main_script()
    assert "nearBottom(el)" in js_func(js, "paintFilteredLog")
    assert "nearBottom(p)" in js_func(js, "paintLog")
    assert "if(nb)el.scrollTop=1e9" in js_func(js, "paintInto")
    for i in ('id="mayalogfilter"', 'id="mayalogauto"', 'id="mayalogcopy"'):
        assert i in panel.HTML
    assert "paintFilteredLog($('#mayalog')" in js_func(js, "refreshMayaLog")
    assert "tab==='maya')$('#mayalogfilter').focus()" in js


@needs_node
def test_near_bottom_js():
    fn = js_func(main_script(), "nearBottom")
    res = run_node(fn + ";console.log(JSON.stringify([nearBottom({scrollHeight:1000,scrollTop:600,clientHeight:380}),"
                   "nearBottom({scrollHeight:1000,scrollTop:100,clientHeight:380})]))")
    assert res == [True, False]


# ----------------------------------------------------------------- item 15: Esc closes drawer
def test_escape_closes_agent_drawer():
    js = main_script()
    i = js.index("document.addEventListener('keydown'")
    kd = js[i:i + 2500]
    assert "e.key==='Escape'&&$('#agentdrawer')?.classList.contains('open')" in kd
    assert "toggleAgentDrawer(false);$('#agentdrawerbtn')?.focus()" in kd
    assert "setAttribute('aria-expanded'" in js_func(js, "toggleAgentDrawer")


# ----------------------------------------------------------------- item 16: load guards
def test_load_confirms_replacement_and_offers_stop_and_retry():
    js = main_script()
    lw = js_func(js, "launchWithConflictRetry")
    assert "ACTIVE.model!==body.model" in lw and "'Unload & load'" in lw
    wr = js_func(js, "withConflictRetry")
    assert "CONFLICT_STOPS.find(" in wr and "return await run()" in wr
    assert js.count("launchWithConflictRetry(") >= 4    # def + row Load + dialog + palette
    assert "post('/api/server/start'" not in js.replace(
        "withConflictRetry(()=>post('/api/server/start',body))", "")


@needs_node
def test_conflict_retry_js():
    js = main_script()
    i = js.index("const CONFLICT_STOPS=[")
    table = js[i:js.index("];", i) + 2]
    code = (
        "let USER_STOP_AT=0;const esc=s=>s;const posts=[];let tries=0;"
        "async function post(u){posts.push(u)}"
        "async function confirmDlg(){return true}"
        "globalThis.setTimeout=(f)=>f();"
        + table + js_func(js, "cancelled") + js_func(js, "withConflictRetry") +
        ";(async()=>{const r=await withConflictRetry(async()=>{if(tries++===0)"
        "throw new Error('Stop Maya first — this model needs its GPU VRAM.');return 'ok'});"
        "let other='';try{await withConflictRetry(async()=>{throw new Error('model not found')})}catch(e){other=e.message}"
        "console.log(JSON.stringify([r,posts,other]))})()"
    )
    assert run_node(code) == ["ok", ["/api/maya/stop"], "model not found"]


# ----------------------------------------------------------------- item 2 (raw fetches)
def test_raw_fetches_send_x_ic_explicitly():
    js = main_script()
    body = js.replace(js[js.index("/* X-IC fetch wrapper */"):js.index("/* end X-IC */")], "")
    raw = re.findall(r"fetch\('([^']+)',\{([^}]*)\}", body)
    assert raw, "expected raw fetch calls"
    for url, opts in raw:
        assert "'X-IC':'1'" in opts, url


# ----------------------------------------------------------------- item 17: agent destructive
def test_agent_destructive_actions_confirm_and_report():
    js = main_script()
    assert "confirm(" not in re.sub(r"confirm(Dlg|Relaunch)\(", "", js)   # no native confirm()
    for frag in ("confirmDlg('Delete checkpoint'", "confirmDlg('Delete preset'",
                 "confirmDlg('Clear agent memory'", "confirmDlg('Delete launch'",
                 "toast('Rollback failed: '", "toast('Stop failed: '"):
        assert frag in js, frag
    assert "fetch('/api/agent" not in js
    assert "This restarts <b>" in js
    for frag in ("confirmRelaunch('Checkpoint, apply and launch this config'",
                 "confirmRelaunch('Restore checkpoint '", "confirmRelaunch('Apply preset '",
                 "confirmRelaunch('Launch '"):
        assert frag in js, frag


# ----------------------------------------------------------------- item 19: spec tuner
def test_speculation_tuner_confirms_and_labels():
    js = main_script()
    i = js.index("$('#ag-spec-run')?.addEventListener")
    h = js[i:js.index("\n});", i)]
    assert "confirmDlg('Auto-pair speculative decoding'" in h and "relaunches the llama.cpp server" in h
    assert "'Tuning... (do not close)'" in h
    assert h.index("confirmDlg(") < h.index("post('/api/agent/speculate'")


# ----------------------------------------------------------------- item 21: chat
def test_chat_draft_partial_and_deferred_truncate():
    js = main_script()
    assert "localStorage.setItem('ic.draft'" in js and "localStorage.getItem('ic.draft')" in js
    assert "window.addEventListener('pagehide'" in js and "keepalive:true" in js
    i = js.index("$('#chat').addEventListener('click'")
    h = js[i:js.index("\n});", i)]
    assert "/truncate" not in h                      # edit/regenerate no longer cut the server copy
    sd = js_func(js, "send")
    assert sd.index("if(!ct)return") < sd.index("PENDING_TRUNC")   # truncate only once really sending
    assert "'/api/chats/'+CID+'/truncate',{keep:pt.keep}" in sd
    assert "await errText(r)" in sd and "authRedirect()" in sd
    assert ">Retry</button>" in sd and "data-regen=" in sd


# ----------------------------------------------------------------- item 22: eval & bench
def test_eval_running_state_cancel_and_bench_elapsed():
    js = main_script()
    assert 'id="evalcancel"' in panel.HTML
    pe = js_func(js, "paintEvalStatus")
    assert "b.disabled=true;b.textContent='Running…'" in pe and "fmtUp(" in pe
    i = js.index("$('#evalcancel').addEventListener")
    h = js[i:js.index("\n});", i)]
    assert "/api/eval/cancel" in h and "r.status===404" in h and "EVAL_CANCEL_OK=false" in h
    i = js.index("$('#benchrun').addEventListener")
    h = js[i:js.index("\n});", i)]
    assert "'Benchmarking… '+Math.round((Date.now()-t0)/1000)+'s'" in h and "clearInterval(tm)" in h


# ----------------------------------------------------------------- item 23: strata confirm
def test_strata_confirm_only_when_download_needed():
    fn = js_func(main_script(), "stLaunchConfirm")
    assert "plan:true" in fn and "stPlanVerdict(" in fn
    if not NODE:
        pytest.skip("node not on PATH")

    def plan(own, gb):
        return {"ok": True, "json": {"plan": {"model": {"title": "M", "own_files": own, "model_gb": 9},
                                              "download": {"gb": gb}}}}
    cases = [plan(True, None), plan(False, 0), plan(False, 5.5), plan(False, None),
             {"ok": False, "json": {"ok": False, "error": {"message": "pruned model"}}},
             {"ok": False, "json": None, "error": "strata timed out after 60s"}]
    js = js_func(main_script(), "stPlanVerdict") + "\nconsole.log(JSON.stringify(" + json.dumps(cases) + ".map(stPlanVerdict)))"
    own, installed, partial, unknown, refused, timeout = json.loads(
        subprocess.run([NODE, "-e", js], capture_output=True, text=True, timeout=30, check=True).stdout)
    assert own == installed == {"local": True}, "nothing to download: no question"
    assert "5.5 GB" in partial["msg"] and "9 GB" in unknown["msg"]
    assert refused == {"refuse": "pruned model"}, "a refusal is shown, not offered as a download"
    assert "timed out" in timeout["msg"]
