#!/usr/bin/env python3
"""Inference Console — local model library, llama-server control, system vitals, chat.

Entry point and compatibility facade: the code lives in the inference_console package,
loaded and wired up below. Dependencies: fastapi, uvicorn, httpx.
Config: ~/.config/inference-console/config.json (created with defaults on first run).
"""
import json, os, re, secrets, shutil, signal, socket, struct, subprocess, sys, tarfile, threading, time, uuid, zipfile, platform
import hashlib
import shlex
from collections import deque
from functools import wraps
from pathlib import Path
import tempfile

import httpx
import yaml
import remote_engines
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, RedirectResponse, Response
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

import launch_knobs
import gguf_tensors
import vram_budget


# ---------------------------------------------------------------- package + compatibility facade
# The code lives in the inference_console package (see docs/architecture.md). This file is the entry
# point and a compatibility facade: every global of every package module is re-exported here,
# so `panel.X` keeps working for tests, lastgood/hf_rank/proxy (which read panel at call time)
# and anyone else. Setting `panel.X` (monkeypatch) also rebinds X in every package module that
# holds the same object, which keeps the single-namespace semantics the code was written for.
import importlib  # noqa: E402
import types  # noqa: E402

_PKG = "inference_console"
# Importing panel again (tests do, under a fresh HOME) must re-run every module, as the single
# file did, so drop cached package modules first.
for _k in [k for k in sys.modules if k == _PKG or k.startswith(_PKG + ".")]:
    del sys.modules[_k]
_PKG_MODULES: list = []
# Module globals rebound at runtime via `global`; panel reads and writes them on the owner.
_LIVE = {'_prev_cpu': 'hardware', '_gpu_last': 'hardware'}
_MISSING = object()


def _late_bind():
    """Fill each module's forward references (its _LATE names) once they exist here."""
    g = globals()
    for mod in _PKG_MODULES:
        for k in getattr(mod, "_LATE", ()):
            if getattr(mod, k) is None and g.get(k) is not None:
                setattr(mod, k, g[k])


def _load(name: str):
    """Import inference_console.<name>, re-export its globals here and bind forward refs."""
    mod = importlib.import_module(f"{_PKG}.{name}")
    _PKG_MODULES.append(mod)
    skip = set(getattr(mod, "_LATE", ())) | {"_LATE"}
    g = globals()
    for k, v in vars(mod).items():
        if k.startswith("__") or k in skip or k in _LIVE or k == "router" or k.endswith("_router"):
            continue
        g.setdefault(k, v)
    _late_bind()
    return mod


def _live_owner(name: str):
    # this panel's own module, not sys.modules: a later re-import replaces those
    return next(m for m in _PKG_MODULES if m.__name__ == f"{_PKG}.{_LIVE[name]}")


def __getattr__(name):
    if name in _LIVE:
        return getattr(_live_owner(name), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _Facade(types.ModuleType):
    def __setattr__(self, name, value):
        if name in _LIVE:
            setattr(_live_owner(name), name, value)
            return
        old = self.__dict__.get(name, _MISSING)
        super().__setattr__(name, value)
        if old is _MISSING:
            return
        for mod in _PKG_MODULES:
            if mod.__dict__.get(name, _MISSING) is old:
                mod.__dict__[name] = value


sys.modules[__name__].__class__ = _Facade

_config = _load("config")
_procs = _load("procs")
_library = _load("library")
_engines_llama = _load("engines.llama")
_engines_avalon = _load("engines.avalon")
_engines_maya = _load("engines.maya")
_engines_keyhole = _load("engines.keyhole")
_hardware = _load("hardware")
_engines_strata = _load("engines.strata")
_engines_targets = _load("engines.targets")
_engines_match = _load("engines.match")
_routes_chats = _load("routes.chats")

app = FastAPI(title="Inference Console")
_auth = _load("auth")
app.middleware("http")(_auth_gate)
_pages = _load("pages")
_pages.router.register(app)
_auth.router.register(app)
_routes_chats.router.register(app)
_routes_hf = _load("routes.hf")
_routes_hf.router.register(app)
_routes_models = _load("routes.models")
_routes_models.router.register(app)
_routes_system = _load("routes.system")
_routes_system.vitals_router.register(app)
_routes_llama = _load("routes.llama")
_routes_llama.status_router.register(app)
_routes_bench = _load("routes.bench")
_routes_bench.router.register(app)
_routes_avalon = _load("routes.avalon")
_routes_avalon.router.register(app)
_routes_llama.host_router.register(app)
_routes_avalon.access_router.register(app)
_routes_coding_agents = _load("routes.coding_agents")
_routes_strata = _load("routes.strata")
_routes_strata.router.register(app)
_routes_maya = _load("routes.maya")
_routes_maya.router.register(app)
_routes_keyhole = _load("routes.keyhole")
_routes_keyhole.router.register(app)
_routes_coding_agents.router.register(app)
_routes_llama.control_router.register(app)
_routes_system.router.register(app)
_routes_updates = _load("routes.updates")
_routes_updates.router.register(app)
_routes_agent = _load("routes.agent")
# never leave the GPU capped / fan in manual mode when the panel exits
app.router.on_shutdown.append(THERMAL_GUARD.shutdown)

# ---------------------------------------------------------------- stable /v1 proxy (proxy.py)
import proxy as _proxy                                # noqa: E402  (needs _chat_target, MGR, ...)
PROXY = _proxy.PROXY.configure(
    get_cfg=lambda: CFG, save_cfg=_save_config_secure, atomic_write=_atomic_write,
    data_dir=APP_DIR, panel=sys.modules[__name__],
    bind_host=lambda: "127.0.0.1", panel_port=PORT)   # loopback unless the user sets proxy.bind
_late_bind()
app.include_router(_proxy.router)
app.router.on_startup.append(PROXY.startup)           # background thread: a taken port never blocks boot
app.router.on_shutdown.append(PROXY.shutdown)

# ---------------------------------------------------------------- remote engines (F4)
def _record_remote_bench(entry):
    benches = _read_json(BENCHMARKS_PATH, [])
    benches.insert(0, entry)
    _write_json(BENCHMARKS_PATH, benches[:100])

remote_engines.setup(
    get_cfg=lambda: CFG, save_cfg=lambda: _save_config_secure(),
    bench_request=lambda *a, **k: _bench_request(*a, **k),
    bench_prompts=lambda: BENCH_PROMPTS,
    bench_long_prompt=lambda n: _bench_long_prompt(n),
    record_bench=_record_remote_bench,
    bin_caps=lambda: bin_caps(CFG.get("server_binary", BIN)),
)
app.include_router(remote_engines.router)
app.router.on_startup.append(remote_engines.start_poller)   # not at import: tests stay offline
app.router.on_shutdown.append(remote_engines.stop_poller)
try:   # F2 proxy (sibling branch): feed it healthy remote hosts once both are merged
    import proxy
    proxy.register_backend_provider(remote_engines.backend_provider)
except (ImportError, AttributeError):
    pass
# ---------------------------------------------------------------- image generation (ComfyUI)
import image_gen  # noqa: E402
image_gen.setup(get_cfg=lambda: CFG, save_cfg=lambda: _save_config_secure(),
                data_dir=APP_DIR, atomic_write=lambda p, d: _atomic_write(p, d))
app.include_router(image_gen.router)
import prompt_bank  # noqa: E402
prompt_bank.setup(data_dir=APP_DIR, atomic_write=lambda p, d: _atomic_write(p, d))
app.include_router(prompt_bank.router)

_routes_eval = _load("routes.eval")
_routes_eval.router.register(app)
_routes_agent.router.register(app)
_routes_chats.stream_router.register(app)

# ---------------------------------------------------------------- launch knobs (F1)
def _lk_build_args(model: str, opts: dict, port):
    allowed = set(StartBody.model_fields) - {"model", "save_profile"}
    args, _, _ = MGR.build_args(model, port=port, **{k: v for k, v in opts.items() if k in allowed})
    return args

launch_knobs.init(
    app_dir=APP_DIR, status=lambda: _cached_mgr_status(), atomic_write=_atomic_write,
    launch_opts=lambda: (MGR.info or {}).get("launch_opts") or {}, build_args=_lk_build_args,
    default_port=lambda: int(CFG.get("port_base", 8830) or 8830),
    server_binary=lambda: CFG.get("server_binary", BIN),
)
app.include_router(launch_knobs.router)

# ---------------------------------------------------------------- router mode (F3)
def _router_argv(path: str, prof: dict) -> list:
    """Single-model argv for one library entry, built by the same builder as a normal launch."""
    keys = ("preset", "extra_args", "ctx", "ngl", "threads", "fa", "ctk", "ctv", "parallel",
            "batch", "ubatch", "ncmoe", "mlock", "no_mmap", "draft", "draft_max", "draft_min",
            "ot", "tensor_split", "tbatch", "keep", "jinja", "knobs")
    return MGR.build_args(path, **{k: prof[k] for k in keys if prof.get(k) is not None})[0]

def _router_estimate(m: dict, prof: dict, vit: dict, srv_running: bool) -> dict:
    return estimate_vram(
        m, ctx=int(prof.get("ctx") or CFG.get("ctx", 8192) or 8192),
        ngl=99 if prof.get("ngl") is None else int(prof["ngl"]),
        ctk=prof.get("ctk") or "f16", ctv=prof.get("ctv") or "f16",
        parallel=int(prof.get("parallel") or 1), preset=prof.get("preset") or "auto",
        ncmoe=int(prof.get("ncmoe") or 0), vit=vit, srv_running=srv_running,
        no_kv_offload=bool((prof.get("knobs") or {}).get("no_kv_offload")))

def _router_bind():
    # Lambdas resolve panel globals at call time, so tests can monkeypatch them.
    router_mode.bind(
        cfg=lambda: CFG, save_cfg=lambda: _save_config_secure(),
        atomic_write=lambda p, d: _atomic_write(p, d), app_dir=APP_DIR,
        models=lambda: scan_models()["models"],
        profiles=lambda: _read_json(LAUNCH_PROFILES_PATH, {}),
        model_meta=lambda: _read_json(MODEL_META_PATH, {"pins": [], "recents": {}}),
        caps=lambda: bin_caps(CFG.get("server_binary", BIN)),
        binary=lambda: CFG.get("server_binary", BIN),
        argv=lambda p, prof: _router_argv(p, prof), vitals=lambda: vitals(),
        estimate=lambda *a: _router_estimate(*a),
        info=lambda: MGR.info, start=lambda model: MGR.start(model or "", router=True),
    )

_router_bind()
app.include_router(router_mode.router)

# ---------------------------------------------------------------- UI
# ---------------------------------------------------------------- F5: last-good, A/B, notify, HF fit
import notify, lastgood, hf_rank  # noqa: E402
_late_bind()
notify.bind(lambda: CFG, _save_config_secure, MGR.log)
lastgood.install(sys.modules[__name__])
hf_rank.bind(sys.modules[__name__])
app.include_router(notify.router)
app.include_router(lastgood.router)
app.include_router(hf_rank.router)
import vram_stack  # noqa: E402
vram_stack.bind(sys.modules[__name__])
app.include_router(vram_stack.router)
import modes  # noqa: E402
modes.bind(sys.modules[__name__])
app.include_router(modes.router)
import quickstart  # noqa: E402
quickstart.bind(sys.modules[__name__])
app.include_router(quickstart.router)
# not at import: it starts llama-server --list-devices
app.router.on_startup.append(lambda: threading.Thread(target=probe_engine_gpu, daemon=True).start())
app.router.on_startup.append(lastgood.WATCHER.start)
app.router.on_shutdown.append(lastgood.WATCHER.stop)
_pages.index_router.register(app)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=CFG.get("bind_host", "0.0.0.0"), port=PORT, log_level="info")
