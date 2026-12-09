"""F3: llama.cpp router mode (multi-model serving) for the Inference Console.

llama-server started without -m runs as a *router*: it lists models from a preset INI
(--models-preset), spawns one child instance per loaded model, and routes each request by
its "model" field (POST) or ?model= query (GET). Upstream reference (checked against
tools/server/README.md, "Using multiple models"):

  flags     --models-preset PATH, --models-dir PATH, --models-max N (0 = unlimited),
            --models-memory-margin MiB (0 = off), --models-autoload / --no-models-autoload
  preset    INI, `version = 1`, optional `[*]` global section, one section per model; keys
            are CLI args without dashes (long or short form); preset-only keys
            `load-on-startup` (bool) and `stop-timeout` (s). host/port/api-key/alias are
            owned by the router and dropped or overwritten upstream.
  endpoints GET /models, POST /models/load {model}, POST /models/unload {model},
            GET /models/sse (events: model_status, model_memory, models_reload, ...)

The panel binds its helpers in with bind(); everything here is testable without it.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

CFG_KEY = "router"
DEFAULTS = {
    "enabled": False,
    "models_max": 1,
    "memory_margin_mb": "auto",   # "auto" = fit estimator headroom + vram_reserve_mb; 0 = off
    "autoload": True,
    "stop_timeout": 10,           # preset `stop-timeout` per model (upstream default 10)
}
PRESET_NAME = "models-preset.ini"

# Short CLI forms the panel's arg builder emits, mapped to the long names so the INI
# reads the same way the upstream docs do. Unknown flags just lose their dashes.
SHORT_TO_LONG = {
    "-m": "model", "-c": "ctx-size", "-ngl": "n-gpu-layers", "-t": "threads",
    "-tb": "threads-batch", "-fa": "flash-attn", "-ctk": "cache-type-k",
    "-ctv": "cache-type-v", "-b": "batch-size", "-ub": "ubatch-size",
    "-ot": "override-tensor", "-np": "parallel", "-ts": "tensor-split", "-a": "alias",
    "-dev": "device", "-md": "model-draft", "-mm": "mmproj", "-hf": "hf-repo",
    "-ngld": "n-gpu-layers-draft", "-devd": "device-draft", "-cd": "ctx-size-draft",
}
# Owned by the router (upstream drops/overwrites them) or meaningless per model.
ROUTER_OWNED = {
    "host", "port", "alias", "api-key", "api-key-file", "hf-repo", "hf-file",
    "ssl-key-file", "ssl-cert-file", "models-dir", "models-preset", "models-max",
    "models-memory-margin", "models-autoload", "no-models-autoload",
}
_NUM_RE = re.compile(r"^-\d")
_SECTION_BAD = re.compile(r"[\[\]\r\n;#=]")
_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})$")

# Panel hooks (see bind()). Tests set these directly.
H: dict = {}
STATE = {"selected": None, "ids": {}}   # chat target id; last path -> id map
_LOCK = threading.Lock()
_MODELS_CACHE: dict = {}                 # port -> (ts, list)
_MODELS_TTL = 1.5
_CAPS_CACHE: dict = {}
_TRANSPORT = None                        # tests: httpx.MockTransport for sync calls
_ATRANSPORT = None                       # tests: transport for the async SSE proxy


def bind(**hooks):
    """Wire panel internals in: cfg, save_cfg, atomic_write, app_dir, models, profiles,
    model_meta, caps, binary, argv, vitals, estimate, info, status, start."""
    H.update(hooks)


# ---------------------------------------------------------------- config
def get_cfg(cfg: dict | None = None) -> dict:
    """CFG['router'] with defaults applied at read time, values clamped."""
    if cfg is None:
        cfg = H["cfg"]() if "cfg" in H else {}
    raw = cfg.get(CFG_KEY)
    out = {**DEFAULTS, **(raw if isinstance(raw, dict) else {})}
    out["enabled"] = bool(out["enabled"])
    out["autoload"] = bool(out["autoload"])
    try:
        out["models_max"] = max(0, min(16, int(out["models_max"])))
    except (TypeError, ValueError):
        out["models_max"] = DEFAULTS["models_max"]
    out["memory_margin_mb"] = _norm_margin(out["memory_margin_mb"])
    try:
        out["stop_timeout"] = max(0, min(600, int(out["stop_timeout"])))
    except (TypeError, ValueError):
        out["stop_timeout"] = DEFAULTS["stop_timeout"]
    return out


def _norm_margin(v):
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "auto")):
        return "auto"
    try:
        return max(0, min(65536, int(v)))
    except (TypeError, ValueError):
        return "auto"


def enabled() -> bool:
    return get_cfg()["enabled"]


# ---------------------------------------------------------------- capabilities
def router_caps(binary: str) -> dict:
    """Router flags advertised by `llama-server --help` (cached per binary build).
    Kept here rather than in panel.bin_caps so parallel feature branches don't collide;
    unknown help output is treated as a modern build, like bin_caps does."""
    try:
        st = os.stat(binary)
    except OSError:
        return {"exists": False, "router": False}
    key = (binary, st.st_mtime_ns)
    if key in _CAPS_CACHE:
        return _CAPS_CACHE[key]
    txt = ""
    try:
        txt = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=20).stdout or ""
    except Exception:
        pass
    caps = {
        "exists": True,
        "router": "--models-preset" in txt,
        "models_dir": "--models-dir" in txt,
        "models_max": "--models-max" in txt,
        "models_memory_margin": "--models-memory-margin" in txt,
        "models_autoload": "--no-models-autoload" in txt,
    }
    if not txt:
        caps.update(router=True, models_dir=True, models_max=True,
                    models_memory_margin=True, models_autoload=True)
    _CAPS_CACHE.clear()
    _CAPS_CACHE[key] = caps
    return caps


# ---------------------------------------------------------------- INI generation
def model_id(path: str) -> str:
    """Router id for a library file: the file stem without the -0000N-of-0000M shard tail."""
    stem = Path(path).name
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    return _SECTION_BAD.sub("_", _SPLIT_RE.sub("", stem)).strip() or "model"


def model_ids(models: list) -> dict:
    """path -> unique router id, stable for a given library order."""
    out, used = {}, set()
    for m in models:
        p = m["path"] if isinstance(m, dict) else str(m)
        base = model_id(p)
        mid = base
        if mid in used:   # same file name in two dirs: qualify with the parent dir
            mid = _SECTION_BAD.sub("_", f"{Path(p).parent.name}/{base}")
        n = 2
        while mid in used:
            mid = f"{base}-{n}"
            n += 1
        used.add(mid)
        out[p] = mid
    return out


def argv_to_pairs(argv: list) -> list:
    """Turn a llama-server argv (binary first) into ordered (key, value) INI pairs.
    Flags without a value become `true`; repeated flags and multi-token values are
    joined with commas (llama.cpp's list syntax for -ot / --tensor-split)."""
    pairs: list = []
    idx: dict = {}
    i = 1
    while i < len(argv):
        a = str(argv[i])
        if not a.startswith("-") or _NUM_RE.match(a):
            i += 1   # stray positional: nothing to key it on
            continue
        if "=" in a and a.startswith("--"):
            flag, val = a.split("=", 1)
            vals = [val]
            i += 1
        else:
            flag, vals = a, []
            i += 1
            while i < len(argv):
                v = str(argv[i])
                if v.startswith("-") and not _NUM_RE.match(v):
                    break
                vals.append(v)
                i += 1
        key = SHORT_TO_LONG.get(flag) or flag.lstrip("-")
        val = ",".join(vals) if vals else "true"
        if key in idx:
            k0, v0 = pairs[idx[key]]
            pairs[idx[key]] = (k0, f"{v0},{val}" if vals else v0)
        else:
            idx[key] = len(pairs)
            pairs.append((key, val))
    return pairs


def default_argv(path: str, prof: dict, caps: dict) -> list:
    """Built-in arg builder used when the panel's isn't bound (tests, tools)."""
    p = prof or {}
    a = ["llama-server", "-m", path, "-c", str(int(p.get("ctx") or 8192)),
         "-ngl", str(99 if p.get("ngl") is None else int(p["ngl"]))]
    if p.get("threads"):
        a += ["-t", str(int(p["threads"]))]
    if (p.get("jinja") or "on") in ("on", "auto") and caps.get("jinja", True):
        a += ["--jinja"]
    fa = p.get("fa") or "auto"
    if fa in ("on", "off") and caps.get("fa_value", True):
        a += ["-fa", fa]
    for k, flag in (("ctk", "-ctk"), ("ctv", "-ctv")):
        if p.get(k) and p[k] != "f16" and caps.get("ctk", True):
            a += [flag, p[k]]
    if p.get("parallel") and int(p["parallel"]) > 1:
        a += ["--parallel", str(int(p["parallel"]))]
    if p.get("batch"):
        a += ["-b", str(int(p["batch"]))]
    if p.get("ubatch"):
        a += ["-ub", str(int(p["ubatch"]))]
    if p.get("ncmoe") and int(p["ncmoe"]) > 0 and caps.get("ncmoe", True):
        a += ["--n-cpu-moe", str(int(p["ncmoe"]))]
    if p.get("mlock"):
        a += ["--mlock"]
    if p.get("no_mmap"):
        a += ["--no-mmap"]
    if p.get("extra_args"):
        a += shlex.split(str(p["extra_args"]))
    return a


def _section_pairs(path: str, argv: list) -> list:
    """Key/value pairs for one model, from launch_knobs.preset_section (the same encoder the
    launch-dialog INI export uses) so the router file and the exporter can't drift apart.
    Falls back to argv_to_pairs when launch_knobs isn't importable."""
    try:
        import launch_knobs
        text = launch_knobs.preset_section(path, list(argv))
    except Exception:
        return argv_to_pairs(argv)
    pairs = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith((";", "#", "[")) or "=" not in line:
            continue
        k, v = (x.strip() for x in line.split("=", 1))
        pairs.append((k, v))
    return pairs


def build_preset_ini(models: list, profiles: dict, caps: dict, argv_fn=None,
                     startup=(), stop_timeout: int = 10) -> str:
    """--models-preset INI for the library: one section per model, its flags taken from the
    per-model launch profile through the same arg builder as single-model launches, encoded
    by launch_knobs.preset_section.
    """
    ids = model_ids(models)
    start = set(startup or ())
    out = ["; Inference Console router preset. Generated: edits are overwritten.",
           "version = 1", ""]
    for m in models:
        path = m["path"] if isinstance(m, dict) else str(m)
        prof = (profiles or {}).get(path) or {}
        note = ""
        argv = None
        for attempt in (prof, {}):
            try:
                argv = argv_fn(path, attempt) if argv_fn else default_argv(path, attempt, caps or {})
                break
            except Exception as e:   # e.g. vision preset without an mmproj: fall back to defaults
                note = getattr(e, "detail", None) or str(e)
                argv = None
        if argv is None:
            out += [f"; skipped {path}: {note}", ""]
            continue
        pairs = [(k, v) for k, v in _section_pairs(path, argv) if k not in ROUTER_OWNED and k != "model"]
        out.append(f"[{ids[path]}]")
        if note:
            out.append(f"; saved profile rejected ({note}); using defaults")
        out.append(f"model = {path}")
        out += [f"{k} = {v}" for k, v in pairs]
        out.append(f"load-on-startup = {'true' if path in start else 'false'}")
        out.append(f"stop-timeout = {int(stop_timeout)}")
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def preset_path() -> Path:
    return Path(H["app_dir"]) / PRESET_NAME


def render_library(startup=()) -> tuple[str, dict]:
    models = H["models"]()
    ids = model_ids(models)
    text = build_preset_ini(models, H["profiles"](), H["caps"](), argv_fn=H.get("argv"),
                            startup=startup, stop_timeout=get_cfg()["stop_timeout"])
    return text, ids


def write_preset(startup=()) -> dict:
    text, ids = render_library(startup)
    p = preset_path()
    H["atomic_write"](p, text)
    with _LOCK:
        STATE["ids"] = dict(ids)
    return {"path": str(p), "ini": text, "ids": ids}


# ---------------------------------------------------------------- launch args
def auto_margin_mb(fit: dict | None, gpu_total_mb, reserve_mb: int) -> int:
    """MiB the router keeps free per device. The fit estimator's usable budget is the GPU
    total minus external use minus vram_reserve_mb; the margin is everything outside it."""
    reserve_mb = max(0, int(reserve_mb or 0))
    if fit and gpu_total_mb:
        return max(reserve_mb, int(gpu_total_mb) - int(fit.get("usable_mb") or 0))
    return reserve_mb


def resolve_margin(cfg: dict) -> int:
    m = cfg["memory_margin_mb"]
    if m != "auto":
        return int(m)
    full = H["cfg"]() if "cfg" in H else {}
    reserve = int(full.get("vram_reserve_mb", 512) or 512)
    try:
        vit = H["vitals"]() if "vitals" in H else {}
        gpu = (vit or {}).get("gpu") or {}
        fit = H["estimate"]({"size": 0, "blocks": 1}, {}, vit, False) if gpu.get("total_mb") and "estimate" in H else None
        return auto_margin_mb(fit, gpu.get("total_mb"), reserve)
    except Exception:
        return reserve


def router_args(binary: str, preset: str, cfg: dict, port: int, host: str,
                margin_mb: int, caps: dict) -> list:
    """argv for llama-server in router mode (no -m)."""
    a = [str(binary), "--models-preset", str(preset)]
    if caps.get("models_max", True):
        a += ["--models-max", str(int(cfg["models_max"]))]
    if margin_mb and int(margin_mb) > 0 and caps.get("models_memory_margin", True):
        a += ["--models-memory-margin", str(int(margin_mb))]
    if not cfg["autoload"] and caps.get("models_autoload", True):
        a += ["--no-models-autoload"]
    a += ["--host", str(host), "--port", str(int(port))]
    return a


def prepare_launch(binary: str, port: int, host: str, model_hint: str = "") -> list:
    """Write the preset and return the router argv. Raises HTTPException when the build
    has no router mode, so the caller never spawns a server that rejects its flags."""
    caps = router_caps(binary)
    if caps.get("exists") is False:
        raise HTTPException(503, f"llama-server binary not found at {binary}: check Settings")
    if not caps.get("router"):
        raise HTTPException(400, "this llama-server build has no router mode (--models-preset); "
                                 "update llama.cpp in Settings")
    cfg = get_cfg()
    res = write_preset(startup=[model_hint] if model_hint else ())
    if model_hint and model_hint in res["ids"]:
        STATE["selected"] = res["ids"][model_hint]
    return router_args(binary, res["path"], cfg, port, host, resolve_margin(cfg), caps)


# ---------------------------------------------------------------- fit-aware models_max
def rank_used(models: list, meta: dict) -> list:
    """Library entries in "most used" order: pinned, then most recently launched."""
    pins = set((meta or {}).get("pins") or [])
    rec = (meta or {}).get("recents") or {}
    used = [m for m in models if m["path"] in pins or rec.get(m["path"])]
    return sorted(used, key=lambda m: (m["path"] not in pins, -float(rec.get(m["path"]) or 0)))


def suggest_models_max(estimates_mb: list, usable_mb: int) -> int:
    """Largest N such that the N most-used models' VRAM estimates fit together."""
    total, n = 0, 0
    for e in estimates_mb:
        if total + int(e) > int(usable_mb):
            break
        total += int(e)
        n += 1
    return max(1, n)


def suggestion() -> dict:
    models = H["models"]()
    profs = H["profiles"]()
    ids = model_ids(models)
    vit = H["vitals"]()
    rows, usable = [], None
    for m in rank_used(models, H["model_meta"]())[:8]:
        fit = H["estimate"](m, profs.get(m["path"]) or {}, vit, True)
        usable = fit.get("usable_mb") if usable is None else usable
        rows.append({"id": ids[m["path"]], "path": m["path"], "vram_mb": int(fit.get("total_vram_mb") or 0)})
    if usable is None:
        gpu = (vit or {}).get("gpu") or {}
        reserve = int((H["cfg"]() or {}).get("vram_reserve_mb", 512) or 512)
        usable = max(512, int(gpu.get("total_mb") or 20480) - reserve)
    n = suggest_models_max([r["vram_mb"] for r in rows], usable)
    cum = 0
    for i, r in enumerate(rows):
        cum += r["vram_mb"]
        r["cum_mb"] = cum
        r["fits"] = i < n
    return {"suggested": n, "usable_mb": int(usable), "models": rows}


# ---------------------------------------------------------------- router HTTP
def _client(timeout: float | httpx.Timeout = 2.0) -> httpx.Client:
    return httpx.Client(timeout=timeout, transport=_TRANSPORT)


def _norm_model(d: dict) -> dict:
    st = d.get("status")
    if not isinstance(st, dict):
        st = {"value": st}
    out = {"id": str(d.get("id") or ""), "state": str(st.get("value") or "unknown"),
           "path": d.get("path") or ""}
    if st.get("failed"):
        out["failed"] = True
        out["exit_code"] = st.get("exit_code")
    prog = st.get("progress")
    if isinstance(prog, dict) and "value" in prog:
        out["progress"] = prog["value"]
    return out


def list_models(port: int, refresh: bool = False) -> list:
    """Router's GET /models, normalized to {id, state, path[, failed, exit_code]}."""
    now = time.time()
    hit = _MODELS_CACHE.get(port)
    if hit and not refresh and now - hit[0] < _MODELS_TTL:
        return hit[1]
    try:
        with _client(2.0) as c:
            r = c.get(f"http://127.0.0.1:{port}/models")
        data = (r.json() or {}).get("data") if r.status_code == 200 else None
        out = [_norm_model(d) for d in (data or []) if isinstance(d, dict)]
    except Exception:
        out = hit[1] if hit else []
    _MODELS_CACHE[port] = (now, out)
    return out


def _post(port: int, path: str, model: str) -> dict:
    try:
        with _client(httpx.Timeout(10.0, read=300.0)) as c:
            r = c.post(f"http://127.0.0.1:{port}{path}", json={"model": model})
    except httpx.HTTPError as e:
        raise HTTPException(502, f"router unreachable: {e}")
    _MODELS_CACHE.pop(port, None)
    try:
        j = r.json()
    except Exception:
        j = {"detail": r.text[:300]}
    if not isinstance(j, dict):
        j = {"result": j}
    if r.status_code >= 400:
        err = j.get("error")
        msg = err.get("message") if isinstance(err, dict) else None
        raise HTTPException(r.status_code if r.status_code < 500 else 502,
                            msg or j.get("detail") or f"router returned {r.status_code}")
    return j


def router_port() -> int | None:
    """Port of the panel's router when one is tracked (no HTTP probe)."""
    info = H["info"]() if "info" in H else {}
    if info and info.get("mode") == "router" and info.get("port"):
        return int(info["port"])
    return None


def resolve_id(name: str) -> str:
    """Accept a router id or a library path; return the router id."""
    name = (name or "").strip()
    with _LOCK:
        ids = dict(STATE["ids"])
    if not ids and "models" in H:
        ids = model_ids(H["models"]())
    return ids.get(name) or name


def path_for(mid: str | None) -> str:
    with _LOCK:
        ids = dict(STATE["ids"])
    return next((p for p, i in ids.items() if i == mid), "")


def model_for(port, requested: str | None = None) -> str | None:
    """Router-known model id for a request to `port`, or None when `port` isn't the router.
    Order: the requested id, the panel's selected model, the first loaded one, the first
    listed one (the router autoloads it)."""
    rp = router_port()
    try:
        if not rp or int(port) != rp:
            return None
    except (TypeError, ValueError):   # a remote engine target is a URL, never the local router
        return None
    ms = list_models(rp)
    ids = [m["id"] for m in ms]
    if requested:
        rid = resolve_id(requested)
        if rid in ids:
            return rid
    sel = STATE.get("selected")
    if sel and sel in ids:
        return sel
    loaded = [m["id"] for m in ms if m["state"] == "loaded"]
    if loaded:
        return loaded[0]
    return ids[0] if ids else (sel or None)


def ctx_for(mid: str | None) -> int | None:
    p = path_for(mid)
    prof = (H["profiles"]() or {}).get(p) if p and "profiles" in H else None
    try:
        return int(prof["ctx"]) if prof and prof.get("ctx") else None
    except (TypeError, ValueError):
        return None


def annotate_status(info: dict, st: dict) -> dict:
    """ServerManager.status() hook: mode, the router's model list and loaded ids."""
    if not info or info.get("mode") != "router":
        st.setdefault("mode", "single")
        return st
    st["mode"] = "router"
    ms = list_models(int(st["port"])) if st.get("ready") and st.get("port") else []
    st["models"] = ms
    st["loaded"] = [m["id"] for m in ms if m["state"] == "loaded"]
    st["preset_file"] = info.get("preset_file") or ""
    sel = model_for(st["port"]) if ms else None
    if sel:
        st["alias"] = sel
    return st


# ---------------------------------------------------------------- API
router = APIRouter(prefix="/api/router")


class RouterCfgBody(BaseModel):
    enabled: bool | None = None
    models_max: int | None = None
    memory_margin_mb: str | int | None = None
    autoload: bool | None = None
    stop_timeout: int | None = None


class RouterModelBody(BaseModel):
    model: str


class RouterStartBody(BaseModel):
    model: str = ""


def _require_port() -> int:
    p = router_port()
    if not p:
        raise HTTPException(409, "router mode is not running: start it on the llama.cpp tab")
    return p


@router.get("/state")
def api_state():
    cfg = get_cfg()
    p = router_port()
    out = {"cfg": cfg, "running": bool(p), "port": p, "preset_file": str(preset_path()),
           "caps": router_caps(H["binary"]()) if "binary" in H else {},
           "selected": STATE.get("selected"), "models": []}
    if p:
        out["models"] = list_models(p)
        out["chat_model"] = model_for(p)
    return out


@router.post("/config")
def api_config(b: RouterCfgBody):
    cfg = H["cfg"]()
    cur = dict(cfg.get(CFG_KEY) or {}) if isinstance(cfg.get(CFG_KEY), dict) else {}
    for k, v in b.model_dump(exclude_none=True).items():
        cur[k] = _norm_margin(v) if k == "memory_margin_mb" else v
    cfg[CFG_KEY] = get_cfg({CFG_KEY: cur})
    H["save_cfg"]()
    return {"cfg": cfg[CFG_KEY]}


@router.get("/preset")
def api_preset_preview():
    text, ids = render_library()
    return {"ini": text, "path": str(preset_path()), "ids": ids}


@router.post("/preset")
def api_preset_write():
    return write_preset()


@router.get("/suggest")
def api_suggest():
    return suggestion()


@router.post("/start")
def api_start(b: RouterStartBody | None = None):
    return H["start"]((b.model if b else "") or "")


@router.get("/models")
def api_models(refresh: bool = True):
    p = _require_port()
    return {"port": p, "models": list_models(p, refresh=refresh), "chat_model": model_for(p)}


@router.post("/load")
def api_load(b: RouterModelBody):
    p = _require_port()
    mid = resolve_id(b.model)
    res = _post(p, "/models/load", mid)
    STATE["selected"] = mid
    return {"model": mid, "result": res}


@router.post("/unload")
def api_unload(b: RouterModelBody):
    p = _require_port()
    mid = resolve_id(b.model)
    res = _post(p, "/models/unload", mid)
    if STATE.get("selected") == mid:
        STATE["selected"] = None
    return {"model": mid, "result": res}


@router.post("/select")
def api_select(b: RouterModelBody):
    """Pick the model the panel chat/benchmark/eval route to (no load is forced)."""
    STATE["selected"] = resolve_id(b.model)
    return {"selected": STATE["selected"]}


@router.get("/events")
async def api_events():
    """Pass-through of the router's GET /models/sse so the UI updates live. If the build
    has no SSE endpoint the stream ends at once and the UI falls back to polling."""
    p = _require_port()
    client = httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=None), transport=_ATRANSPORT)

    async def gen():
        try:
            async with client.stream("GET", f"http://127.0.0.1:{p}/models/sse") as r:
                if r.status_code != 200:
                    yield f"event: unavailable\ndata: {r.status_code}\n\n".encode()
                    return
                async for chunk in r.aiter_bytes():
                    _MODELS_CACHE.pop(p, None)
                    yield chunk
        except httpx.HTTPError:
            yield b"event: unavailable\ndata: error\n\n"
        finally:
            await client.aclose()

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
