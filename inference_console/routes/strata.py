"""Strata routes.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import re, shlex

import httpx
from fastapi import HTTPException
from pydantic import BaseModel

from ..routing import RouteTable
from ..config import _save_config_secure, CFG
from ..procs import _engine_locked, _redact_cmd, ENGINE_LOCK, unit_log_for_port
from ..hardware import _gpu_busy
from ..engines.strata import (_parse_ctx_words, _strata_form, _strata_launching, _strata_port,
                              _strata_remember, _strata_run, _strata_why, strata_bin, strata_build_args,
                              STRATA_DEFAULT_PORT, STRATA_INSTALL_CMD, STRATA_LOG, strata_log,
                              strata_other_port, strata_presets, strata_status, StrataLaunchBody)

# Defined in modules that load after this one. panel.py binds them (_late_bind) as soon
# as they exist, so call sites resolve them at call time exactly as in the single file.
_LATE = ("OPT_AGENT",)
OPT_AGENT = None

router = RouteTable()

@router.get("/api/strata/status")
def api_strata_status():
    return strata_status()

@router.get("/api/strata/presets")
def api_strata_presets():
    return strata_presets()


class StrataPresetDeleteBody(BaseModel):
    name: str

@router.post("/api/strata/presets/delete")
def api_strata_preset_delete(b: StrataPresetDeleteBody):
    if not strata_bin():
        raise HTTPException(503, f"Strata CLI not found. Install it: {STRATA_INSTALL_CMD}")
    name = b.name.strip()
    if not name:
        raise HTTPException(400, "preset name required")
    r = _strata_run(["launch", "--delete-preset", name, "--output", "json"], timeout=30)
    if not r["ok"]:
        raise HTTPException(502, _strata_why(r, "delete-preset failed"))
    strata_log(f"deleted preset {name}")
    return {"deleted": name, **strata_presets()}

def _strata_server_key() -> dict:
    """The running Strata's own key: {"key", "source": launch | unit, "open": the unit has none, "error"}."""
    err = ""
    if strata_bin():
        r = _strata_run(["launch", "--show-key"], timeout=15)
        key = (r["stdout"] or "").strip().splitlines()[-1] if r["ok"] and r["stdout"] else ""
        if key:
            return {"key": key, "source": "launch", "open": False, "error": ""}
        err = r["error"] or r["stderr"]
    # A server the panel did not launch (the strata-server systemd unit): its key is
    # on its command line or in its run config, and "none" is a real answer there.
    from .. import strata_profiles
    u = strata_profiles.unit_api_key()
    return {"key": u["key"], "source": "unit" if u["found"] else "launch", "open": u["found"] and not u["key"], "error": err}

def with_strata_key(tgt):
    """A local chat target with Strata's own key filled in, for the panel's Chat and benchmarks. Those
    two routes call this: _chat_target() also feeds the agent and status polls, and agent configs
    must never get a key nobody put there. The proxy asks for it itself, and only while strangers
    can't use the proxy (ProxyService._fill_strata_key). It is asked for on every
    use and never stored. A strata_api_key from Settings still wins."""
    if not tgt or tgt[1] or not isinstance(tgt[0], int):
        return tgt
    s = strata_status()
    return (tgt[0], _strata_server_key()["key"]) if s.get("running") and s.get("port") == tgt[0] else tgt

@router.get("/api/strata/key")
def api_strata_key(reveal: bool = False):
    """`strata launch --show-key` for the running launch. Masked by default; reveal=1 returns
    the raw key for the operator who is already authenticated against the panel."""
    k = _strata_server_key()
    key, source = k["key"], k["source"]
    if k["open"]:
        return {"key_set": False, "open": True, "masked": "", "key": "", "source": source,
                "note": "strata-server runs without an API key: any client that can reach the port can use it"}
    if not key:
        if not strata_bin():
            raise HTTPException(503, f"Strata CLI not found. Install it: {STRATA_INSTALL_CMD}")
        return {"key_set": False, "masked": "", "note": _redact_cmd(k["error"] or "no key reported")}
    masked = (key[:4] + "…" + key[-4:]) if len(key) >= 8 else "(short key)"
    return {"key_set": True, "masked": masked, "key": key if reveal else "", "source": source}

@router.get("/api/strata/doctor")
def api_strata_doctor():
    """`strata doctor --live`: Strata's own environment/GPU/health report, raw text."""
    r = _strata_run(["doctor", "--live"], timeout=90)
    return {"ok": r["ok"], "raw": r["stdout"] or r["stderr"] or "", "error": r["error"]}

@router.get("/api/strata/update")
def api_strata_update():
    """`strata update --check`: report-only update check; applying it is the operator's call."""
    r = _strata_run(["update", "--check", "--output", "json"], timeout=60)
    return {"ok": r["ok"], "json": r["json"], "raw": r["stdout"] or r["stderr"] or "", "error": r["error"]}

@router.post("/api/strata/launch")
def api_strata_launch(b: StrataLaunchBody):
    if b.plan:   # read-only: no need to hold other engines' start/stop for it
        return _strata_launch(b)
    with ENGINE_LOCK:
        return _strata_launch(b)

def _strata_launch(b: StrataLaunchBody):
    if not strata_bin():
        raise HTTPException(503, f"Strata CLI not found. Install it: {STRATA_INSTALL_CMD}")
    opt = globals().get("OPT_AGENT")
    if not b.plan and opt is not None and getattr(opt, "thermal_lockout", False):
        raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
    busy = None if b.plan else _gpu_busy("strata")
    if busy:
        raise HTTPException(409, f"Stop {busy} first — Strata needs its GPU VRAM.")
    moved = None if b.plan else strata_other_port(b)
    if moved:
        b = b.model_copy(update={"port": moved})
        strata_log(f"port {STRATA_DEFAULT_PORT} is in use by another program; launching on {moved}")
    args = strata_build_args(b, plan=b.plan)
    # A plan is read-only, so it is worth the long timeout; a real launch downloads and
    # loads a model and must not be cut off mid-download by a short client-side wait.
    if b.plan:
        r = _strata_run(args, timeout=60)
    else:
        _strata_launching["form"] = _strata_form(b)
        try:
            r = _strata_run(args, timeout=900)
        finally:
            _strata_launching["form"] = None
    cmd = _redact_cmd(shlex.join(["strata"] + args))
    if b.plan:
        return {"plan": True, "cmd": cmd, "json": r["json"],
                "raw": r["stdout"] or r["stderr"] or "", "ok": r["ok"], "error": r["error"]}
    if not r["ok"]:
        raise HTTPException(502, _strata_why(r, "strata launch failed"))
    j = r["json"] if isinstance(r["json"], dict) else {}
    addr = {"address": j.get("address") or j.get("url"), "port": j.get("port"),
            "model": j.get("model"), "preset": j.get("preset"), "profile": j.get("profile")}
    if addr.get("address"):
        m = re.search(r":(\d{2,5})\b", str(addr["address"]))
        if m and not addr.get("port"):
            addr["port"] = int(m.group(1))
    state = strata_status(refresh=True)
    # Always written, so a form from an earlier launch never outlives it.
    addr.update(profile=addr["profile"] or state.get("preset"), form=_strata_form(b))
    _strata_remember(addr)
    state = strata_status()
    # Remember the context so agent sync advertises the real window, not the config default.
    ctx_src = j.get("context") or b.context
    n = _parse_ctx_words(ctx_src) if ctx_src else None
    if n:
        CFG["strata_ctx"] = n
        _save_config_secure()
    strata_log(f"launch: {cmd}")
    for ln in (r["stdout"] or r["stderr"] or "").splitlines()[-12:]:
        strata_log(ln)
    return {"started": True, "cmd": cmd, "json": r["json"],
            "raw": r["stdout"] or r["stderr"] or "", "state": state, "moved_port": moved}

@router.post("/api/strata/stop")
@_engine_locked
def api_strata_stop():
    if not strata_bin():
        raise HTTPException(503, f"Strata CLI not found. Install it: {STRATA_INSTALL_CMD}")
    r = _strata_run(["launch", "--stop", "--output", "json"], timeout=120)
    if not r["ok"]:
        raise HTTPException(502, _strata_why(r, "strata stop failed"))
    strata_log("stop requested")
    return {"stopped": True, "json": r["json"], "raw": r["stdout"] or r["stderr"] or "",
            "state": strata_status(refresh=True)}

@router.get("/api/strata/telemetry")
def api_strata_telemetry():
    """Strata's server exposes /metrics and its own Monitor reads it, but the counter names
    are not llama.cpp's. Parse generically and report the names actually seen, so a mapping
    can be written against real output instead of guessed llama:* names."""
    port = strata_status().get("port") or _strata_port()     # the launcher knows a moved port
    out = {"port": port, "ready": False, "metrics": {}, "metric_keys": []}
    if not port:
        out["note"] = "no Strata address recorded yet — launch one from this tab"
        return out
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=1.5)
        out["ready"] = r.status_code == 200
        if not out["ready"]:
            out["note"] = f"/metrics returned {r.status_code}"
            return out
        seen, vals = [], {}
        for ln in r.text.splitlines():
            if ln.startswith("#") or not ln.strip():
                continue
            parts = ln.split()
            if len(parts) < 2:
                continue
            try:
                vals[parts[0]] = float(parts[-1])
            except ValueError:
                continue
            seen.append(parts[0])
        out["metric_keys"] = sorted(set(seen))[:120]
        out["metrics"] = {k: vals[k] for k in sorted(set(seen))[:120]}
    except Exception as e:
        out["note"] = f"could not read /metrics: {type(e).__name__}"
    return out

@router.get("/api/strata/profiles")
def api_strata_profiles():
    """Run configs the strata-server unit can serve, and which one it serves now."""
    from .. import strata_profiles
    return strata_profiles.profiles()

class StrataProfileBody(BaseModel):
    name: str

@router.post("/api/strata/profiles/switch")
def api_strata_profile_switch(b: StrataProfileBody):
    from .. import strata_profiles
    with ENGINE_LOCK:
        try:
            out = strata_profiles.switch(b.name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(502, _redact_cmd(str(e)))
    strata_log(f"server profile -> {b.name}")
    return out

@router.get("/api/strata/log")
def api_strata_log():
    """The server's own output plus the panel's Strata events. A Strata the panel did not
    launch (the strata-server systemd unit) logs to its unit's journal, so that is read
    from whichever unit owns the listening port."""
    events = list(STRATA_LOG)[-120:]
    src = unit_log_for_port(strata_status().get("port") or _strata_port(), max_lines=300)
    lines = src.get("lines") or []
    key = str(CFG.get("strata_api_key") or "")
    text = "\n".join(lines)
    if key and len(key) >= 6:
        text = text.replace(key, "***")
    parts = []
    if text:
        parts.append(text)
    if events:
        parts.append(("--- panel events ---\n" if text else "") + "\n".join(events))
    return {"log": "\n".join(parts),
            "source": f"journal: {src['unit']}" if lines else ("panel" if events else "")}
