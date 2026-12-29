"""Which engine serves chat: the current LLM and the chat target (port, key).

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
from pathlib import Path

import httpx

import remote_engines
import router_mode

from ..config import CFG
from ..library import SPLIT_RE
from ..engines.llama import MGR
from ..engines.avalon import _avalon_target, AVALON_PORT, SMGR
from ..engines.keyhole import KMGR
from ..engines.maya import MAYA
from ..engines.strata import strata_status

def _proc_ctx(pid):
    try:
        argv = [a.decode() for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if a]
        if "-c" in argv:
            return int(argv[argv.index("-c") + 1])
    except Exception:
        pass
    return 8192

def _server_facts(port, timeout: float = 1.5):
    """(model id, n_ctx) as the running server reports them over HTTP. /proc only exists on
    Linux, so the old cmdline probe told every agent `-c 8192` on macOS no matter what the
    server was really loaded with; /props answers the same question on every platform."""
    alias = nctx = None
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=timeout)
        if r.status_code == 200:
            data = (r.json() or {}).get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                alias = str(data[0]["id"])
    except Exception:
        pass
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/props", timeout=timeout)
        if r.status_code == 200:
            j = r.json() or {}
            nctx = (j.get("default_generation_settings") or {}).get("n_ctx") or j.get("n_ctx")
            nctx = int(nctx) if nctx else None
    except Exception:
        nctx = None
    if alias and ("/" in alias or "\\" in alias or alias.lower().endswith(".gguf")):
        alias = Path(alias.replace("\\", "/")).name.removesuffix(".gguf")
        alias = SPLIT_RE.sub("", alias) or None
    return alias, nctx

def _strata_alias() -> str:
    last = CFG.get("strata_last") or {}
    return str(last.get("model") or CFG.get("strata_alias") or "strata")

def _current_llm(prefer: str | None = None):
    """(alias, port, ctx, api_key, source) for whichever llama-server the panel manages is running.
    `prefer` pins the source: None/'auto' keeps the fallback order; a source name answers
    only that server, so the sync endpoint can say "this tab's server isn't running".
    Alias and context come from the server itself, falling back to manifest/panel state."""
    want = lambda s: prefer in (None, "auto", s)

    def from_server(fallback_alias, port, pid, fallback_ctx, key, source):
        alias, ctx = _server_facts(port)
        return (alias or fallback_alias), port, (ctx or fallback_ctx), key, source

    m = MGR.status()
    if want("panel") and m.get("running") and m.get("mode") == "router":
        rid = router_mode.model_for(m["port"]) or m.get("alias")
        return rid, m["port"], (router_mode.ctx_for(rid) or int(CFG.get("ctx", 8192) or 8192)), "", "panel"
    if want("panel") and m.get("running") and m["port"] != AVALON_PORT:
        return from_server(m.get("alias"), m["port"], m.get("pid"), _proc_ctx(m.get("pid")), "", "panel")
    a = SMGR.status()
    if want("avalon") and a.get("running"):
        return from_server(_avalon_target()["base"].lower() or "qwen3.8-flash-next", AVALON_PORT,
                           a.get("pid"), _proc_ctx(a.get("pid")), CFG.get("avalon_api_key", ""), "avalon")
    if want("avalon") and m.get("running"):  # discovery adopted the systemd avalon on 8086
        return from_server(_avalon_target()["base"].lower() or "qwen3.8-flash-next", AVALON_PORT,
                           m.get("pid"), _proc_ctx(m.get("pid")), CFG.get("avalon_api_key", ""), "avalon")
    k = KMGR.status()
    if want("keyhole") and k.get("running"):
        return from_server(k["model"], k["port"], None, k["ctx"], "", "keyhole")
    s = strata_status()
    if want("strata") and s.get("running") and s.get("port"):
        # The key is only forwarded if the operator set strata_api_key deliberately. Strata
        # owns its own key (`strata launch --show-key`); auto-reading it would push a real
        # secret into every synced agent config and into panel state without being asked.
        return from_server(_strata_alias(), s["port"], None, int(CFG.get("strata_ctx") or 8192),
                           CFG.get("strata_api_key", ""), "strata")
    my = MAYA.status()
    if want("maya") and my.get("running") and my.get("port"):
        return (my.get("alias") or my.get("model_name") or "maya"), my["port"], \
            int(my.get("ctx") or 131072), MAYA.active_api_key(), "maya"
    return None

def _chat_target(target: str = ""):
    """(port, api_key) for whichever server can answer chat completions right now, else None.
    An explicit remote target ('remote:<id>') returns (base_url, api_key) instead."""
    if target:
        return remote_engines.chat_target(target)
    m = MGR.status()
    if m.get("running") and m.get("ready") and m["port"] != AVALON_PORT:
        return m["port"], ""
    a = SMGR.status()
    if a.get("running") and a.get("state") == "ready":
        return AVALON_PORT, CFG.get("avalon_api_key", "")
    if m.get("running") and m.get("ready"):  # discovery adopted the systemd avalon on 8086
        return AVALON_PORT, CFG.get("avalon_api_key", "")
    k = KMGR.status()
    if k.get("running") and k.get("state") == "ready":
        return k["port"], ""
    s = strata_status()
    if s.get("running") and s.get("port") and s.get("health") == "ready":
        return s["port"], CFG.get("strata_api_key", "")
    my = MAYA.status()
    if my.get("running") and my.get("state") == "ready" and my.get("port"):
        return my["port"], MAYA.active_api_key()
    return None
