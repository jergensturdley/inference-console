"""llama-server routes: status, telemetry, log, model host exposure, start/stop.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import threading, time

from fastapi import HTTPException, Request
from pydantic import BaseModel

import remote_engines
import router_mode

from ..routing import RouteTable
from ..config import _save_config_secure, CFG
from ..procs import _engine_locked, _lan_ip, _normalize_model_host, model_server_host
from ..engines.llama import MGR
from ..engines.avalon import AVALON_PORT, SMGR
from ..engines.maya import MAYA
from ..engines.strata import strata_status

status_router = RouteTable()
host_router = RouteTable()
control_router = RouteTable()

_STATUS_CACHE = {"ts": 0.0, "st": None}
_STATUS_CACHE_LOCK = threading.Lock()

def _cached_mgr_status(ttl: float = 1.0) -> dict:
    """MGR.status() probes the child's /health; the UI polls status and telemetry in the
    same tick, so telemetry reuses a result younger than `ttl` seconds. ttl=0 refreshes."""
    now = time.monotonic()
    with _STATUS_CACHE_LOCK:
        if ttl > 0 and _STATUS_CACHE["st"] is not None and now - _STATUS_CACHE["ts"] < ttl:
            return dict(_STATUS_CACHE["st"])
    st = MGR.status()
    with _STATUS_CACHE_LOCK:
        _STATUS_CACHE.update(ts=now, st=dict(st))
    return st

@status_router.get("/api/server/status")
def api_status():
    return _cached_mgr_status(ttl=0)

@status_router.get("/api/server/telemetry")
def api_telemetry():
    st = _cached_mgr_status()
    if st.get("running") and st.get("ready") and st.get("port") != AVALON_PORT:
        tel = MGR.telemetry(st["port"])
        tel["source"] = "panel"
        tel["alias"] = st.get("alias")
        return tel
    av = SMGR.status()
    if av.get("running") and av.get("state") == "ready":
        tel = MGR.telemetry(AVALON_PORT, CFG.get("avalon_api_key", ""))
        tel["source"] = "avalon"
        tel["alias"] = av.get("model") or "qwen3.8-flash-next"
        return tel
    if st.get("running") and st.get("ready"):
        tel = MGR.telemetry(AVALON_PORT, CFG.get("avalon_api_key", ""))
        tel["source"] = "avalon"
        tel["alias"] = "qwen3.8-flash-next"
        return tel
    return {"ready": False}

@status_router.get("/api/server/log")
def api_log():
    return {"log": "\n".join(list(MGR.logbuf)[-250:])}

def _model_host_state():
    host = model_server_host()
    lan = host == "0.0.0.0"
    ip = _lan_ip()
    m = MGR.status()
    a = SMGR.status()
    s = strata_status()
    my = MAYA.status()
    llama_running = bool(m.get("running") and m.get("port") != AVALON_PORT)
    llama_host = m.get("host", "127.0.0.1") if llama_running else host
    avalon_running = bool(a.get("running"))
    want_av_host = "0.0.0.0" if CFG.get("avalon_lan") else "127.0.0.1"
    avalon_host = a.get("host", "127.0.0.1") if avalon_running else want_av_host
    strata_running = bool(s.get("running"))
    maya_running = bool(my.get("running"))
    maya_host = my.get("host", "127.0.0.1") if maya_running else None
    needs_restart = []
    if llama_running and llama_host != host:
        needs_restart.append("llama.cpp")
    if avalon_running and avalon_host != want_av_host:
        needs_restart.append("avalon")
    return {
        "host": host,
        "lan": lan,
        "ip": ip,
        "avalon_lan": bool(CFG.get("avalon_lan")),
        "running": {
            "llama": {"running": llama_running, "host": llama_host,
                      "port": m.get("port") if llama_running else None,
                      "mismatch": llama_running and llama_host != host},
            "avalon": {"running": avalon_running, "host": avalon_host,
                       "port": AVALON_PORT if avalon_running else None,
                       "mismatch": avalon_running and avalon_host != want_av_host},
            "strata": {"running": strata_running, "port": s.get("port") if strata_running else None},
            "maya": {"running": maya_running, "host": maya_host,
                     "port": my.get("port") if maya_running else None},
        },
        "needs_restart": needs_restart,
    }

class ModelServerHostBody(BaseModel):
    host: str | None = None
    lan: bool | None = None
    restart: bool = False

@host_router.get("/api/server/host")
def api_server_host_get():
    return _model_host_state()

@host_router.post("/api/server/host")
@_engine_locked
def api_server_host_set(b: ModelServerHostBody):
    if b.host is not None:
        host = _normalize_model_host(b.host)
    elif b.lan is not None:
        host = "0.0.0.0" if b.lan else "127.0.0.1"
    else:
        host = model_server_host()
    CFG["model_server_host"] = host
    CFG["avalon_lan"] = (host == "0.0.0.0")
    _save_config_secure()

    restarted = []
    restart_errors = {}
    if b.restart:
        m = MGR.status()
        if m.get("running") and m.get("port") != AVALON_PORT and m.get("host", "127.0.0.1") != host:
            try:
                res = MGR.restart()
                if res.get("restarted"):
                    restarted.append("llama.cpp")
                else:
                    restart_errors["llama.cpp"] = res.get("reason", "could not restart")
            except HTTPException as e:
                restart_errors["llama.cpp"] = str(e.detail)
            except Exception as e:
                restart_errors["llama.cpp"] = str(e)
        a = SMGR.status()
        want_av_host = "0.0.0.0" if CFG.get("avalon_lan") else "127.0.0.1"
        if a.get("running") and a.get("profile") and a.get("host", "127.0.0.1") != want_av_host:
            try:
                SMGR.stop()
                SMGR.start(a["profile"])
                restarted.append("avalon")
            except HTTPException as e:
                restart_errors["avalon"] = str(e.detail)
            except Exception as e:
                restart_errors["avalon"] = str(e)

    state = _model_host_state()
    state["restarted"] = restarted
    state["restart_errors"] = restart_errors
    return state

class StartReq(Request):
    pass


class StartBody(BaseModel):
    model: str
    preset: str = "auto"
    extra_args: str = ""
    ctx: int | None = None
    ngl: int | None = None
    threads: int | None = None
    fa: str = "auto"
    ctk: str = ""
    ctv: str = ""
    parallel: int | None = None
    batch: int | None = None
    ubatch: int | None = None
    ncmoe: int | None = None
    mlock: bool = False
    no_mmap: bool = False
    draft: str = ""
    draft_max: int = 16
    draft_min: int = 0
    ot: str = ""
    tensor_split: str = ""
    tbatch: int | None = None
    keep: int | None = None
    jinja: str = "on"
    save_profile: bool = True
    knobs: dict = {}
    rpc: bool = False          # EXPERIMENTAL: add --rpc <remote rpc_endpoints> (F4)

@control_router.post("/api/server/start")
def api_start(b: StartBody):
    return MGR.start(
        b.model, preset=b.preset, extra_args=b.extra_args, ctx=b.ctx,
        ngl=b.ngl, threads=b.threads, fa=b.fa, ctk=b.ctk, ctv=b.ctv,
        parallel=b.parallel, batch=b.batch, ubatch=b.ubatch,
        ncmoe=b.ncmoe, mlock=b.mlock, no_mmap=b.no_mmap,
        draft=b.draft, draft_max=b.draft_max, draft_min=b.draft_min,
        ot=b.ot, tensor_split=b.tensor_split, tbatch=b.tbatch, keep=b.keep,
        jinja=b.jinja, save_profile=b.save_profile, knobs=b.knobs,
        router=router_mode.enabled(),
        rpc=remote_engines.rpc_endpoints() if b.rpc else "",
    )

@status_router.get("/api/server/deduce")
def api_server_deduce():
    """The launch profile the running server corresponds to (works for one started outside
    the panel: argv, LLAMA_ARG_* env and /props)."""
    return MGR.deduce()

@control_router.post("/api/server/deduce/save")
def api_server_deduce_save():
    return MGR.save_deduced()

@control_router.post("/api/server/stop")
def api_stop():
    return MGR.stop()
