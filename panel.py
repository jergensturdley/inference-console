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
# The code lives in the inference_console package (see README, Layout). This file is the entry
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
    return sys.modules[f"{_PKG}.{_LIVE[name]}"]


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
_hardware = _load("hardware")
_engines_strata = _load("engines.strata")
_engines_targets = _load("engines.targets")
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
_routes_coding_agents.router.register(app)
_routes_llama.control_router.register(app)
_routes_system.router.register(app)

# ---------------------------------------------------------------- optimization agent api
from agent_memory import AgentStore
from optimizer_agent import AGENT_ACTION_TEMPLATES, HostContext, OptimizerAgent, PROVIDER_PRESETS
from thermal_guard import GPUHardwareController, ThermalGuard, proc_vram_mb

AGENT_STORE = AgentStore(APP_DIR / "agent")
OPT_AGENT = OptimizerAgent(
    host=HostContext(
        cfg=CFG,
        default_bin=BIN,
        avalon_bin=AVALON_BIN,
        avalon_profiles=AVALON_PROFILES,
        launch_profiles_path=LAUNCH_PROFILES_PATH,
        vitals=vitals,
        scan_models=scan_models,
        estimate_vram=estimate_vram,
        bin_caps=bin_caps,
        find_draft=find_draft,
        save_config=_save_config_secure,
        mgr=MGR,
        smgr=SMGR,
        avalon_target=_avalon_target,
        strata_bin=strata_bin,
        strata_status=strata_status,
        strata_build_args=strata_build_args,
        strata_run=_strata_run,
        strata_launch_body_cls=StrataLaunchBody,
        strata_stop=api_strata_stop,
        strata_log_path=STRATA_LOG,
        chat_target=_chat_target,
        benchmark_run=lambda pk, mt, **kw: api_benchmark_run(BenchRunBody(prompt_key=pk, max_tokens=mt, **kw)),
        read_json=_read_json,
        write_json=_write_json,
        sync_agents_fn=lambda ags, src: api_agents_sync(AgentSyncBody(agents=ags, source=src)),
        coding_agents_list=lambda: list(AGENTS.keys()),
        hf_search_fn=api_hf_search,
        hf_files_fn=api_hf_files,
        hf_pull_fn=lambda repo, files, sizes: api_hf_pull(PullBody(repo=repo, files=files, sizes=sizes)),
        downloads_fn=api_downloads,
        thermal_status_fn=lambda: THERMAL_GUARD.status(),
        thermal_eval_fn=lambda: THERMAL_GUARD.evaluate_once(),
        strata_doctor_fn=api_strata_doctor,
        maya_mgr=MAYA,
    ),
    store=AGENT_STORE,
)
_late_bind()

def _save_thermal_cfg(c: dict):
    CFG["thermal_guard"] = c
    _save_config_secure()

def _thermal_own_vram():
    """VRAM held by the panel's own engines (DRM fdinfo of their pids), so the guard's
    VRAM-pressure check only counts *external* users of the shared GPU."""
    pids, running = [], False
    for fn in (MGR.status, SMGR.status, MAYA.status, lambda: strata_status(refresh=False)):
        try:
            st = fn() or {}
        except Exception:
            continue
        if st.get("running"):
            running = True
            if st.get("pid"):
                pids.append(int(st["pid"]))
    return {"engines_running": running, "own_mb": proc_vram_mb(pids) if pids else None}

THERMAL_GUARD = ThermalGuard(
    get_config=lambda: CFG.get("thermal_guard") or {},
    save_config=_save_thermal_cfg,
    vitals_fn=vitals,
    downshift_fn=OPT_AGENT.downshift_active_engine,
    killswitch_fn=OPT_AGENT.emergency_killswitch,
    hw=GPUHardwareController(state_path=APP_DIR / "agent" / "thermal_hw_override.json"),
    own_vram_fn=_thermal_own_vram,
    on_normal_fn=OPT_AGENT.clear_thermal_lockout,
)
if (CFG.get("thermal_guard") or {}).get("enabled"):
    THERMAL_GUARD.start_loop()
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

# ---------------------------------------------------------------- private coding eval
from eval_bench import EvalBench, EvalError      # noqa: E402  (needs _chat_target defined)

def _eval_chat(messages, max_tokens=4096):
    """One non-streaming completion from whichever engine is serving.

    The eval loop needs whole replies (file blocks), not token deltas, and it wants the
    engine's real refusal/truncation behaviour rather than a stream that silently ends.
    """
    tgt = _chat_target()
    if not tgt:
        raise HTTPException(409, "No server ready — load a model or start an engine first")
    port, key = tgt
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    MGR.touch()
    rmodel = router_mode.model_for(port)
    with httpx.Client(timeout=httpx.Timeout(60.0, read=1800.0)) as c:
        r = c.post(f"http://127.0.0.1:{port}/v1/chat/completions", headers=headers,
                   json={"messages": messages, "max_tokens": int(max_tokens),
                         "temperature": 0.2, "stream": False,
                         **({"model": rmodel} if rmodel else {})})
        r.raise_for_status()
        j = r.json()
    return ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

EVAL = EvalBench(
    tasks_path=Path(CFG.get("eval_tasks") or (APP_DIR / "evals/tasks.json")),
    work_dir=APP_DIR / "evals/work",
    results_path=APP_DIR / "evals/results.json",
    chat=_eval_chat,
    max_turns=int(CFG.get("eval_max_turns") or 4),
    verifier_timeout=int(CFG.get("eval_verifier_timeout") or 900),
    log=lambda m: MGR.logbuf.append(f"[eval] {m}"),
)

@app.get("/api/eval/tasks")
def api_eval_tasks():
    try:
        tasks = EVAL.tasks()
    except EvalError as e:
        raise HTTPException(400, str(e))
    return {"tasks": tasks, "results": EVAL.results()[:50], "progress": EVAL.progress(),
            "manifest": str(EVAL.tasks_path)}

class EvalRunBody(BaseModel):
    task_id: str
    max_tokens: int = 4096

@app.post("/api/eval/run")
def api_eval_run(b: EvalRunBody):
    if EVAL.progress().get("running"):
        raise HTTPException(409, "an eval run is already in progress")
    if OPT_AGENT.thermal_lockout:
        raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
    if b.task_id not in {t["id"] for t in EVAL.tasks()}:
        raise HTTPException(404, f"unknown task: {b.task_id}")
    if not _chat_target():
        raise HTTPException(409, "No server ready — load a model or start an engine first")
    cur = _current_llm()
    model = cur[0] if cur else "model"
    try:
        EVAL.start(b.task_id, model, b.max_tokens)    # lock check + thread start are atomic
    except EvalError as e:
        raise HTTPException(409, str(e))
    return {"started": True, "task": b.task_id, "model": model}

@app.post("/api/eval/cancel")
def api_eval_cancel():
    """Stop the running eval: kills the verifier process group; the run resets its workspace."""
    if not EVAL.cancel():
        return {"ok": False, "cancel_requested": False, "detail": "no eval run in progress"}
    return {"ok": True, "cancel_requested": True}

@app.get("/api/eval/status")
def api_eval_status():
    return EVAL.progress()

@app.get("/api/eval/results")
def api_eval_results():
    return EVAL.results()

@app.delete("/api/eval/results")
def api_eval_results_clear():
    EVAL.clear_results()
    return {"cleared": True}

class AgentAdviseBody(BaseModel):
    engine: str = "llama"
    goal: str = "balanced"
    model: str = ""
    profile: str = "flagship"
    constraints: dict | None = None
    user_prompt: str = ""
    use_llm: bool = True

class AgentApplyBody(BaseModel):
    engine: str = "llama"
    config: dict
    launch: bool = True
    save_preset_name: str = ""
    goal: str = "balanced"
    checkpoint_label: str = ""

class AgentTuneStartBody(BaseModel):
    engine: str = "llama"
    goal: str = "fastest"
    model: str = ""
    profile: str = "flagship"
    constraints: dict | None = None
    user_prompt: str = ""
    max_trials: int = 5
    max_seconds: int = 240
    save_preset_name: str = ""

class AgentTuneStopBody(BaseModel):
    rollback: bool = False

class AgentDiagnoseBody(BaseModel):
    engine: str = "llama"
    log_text: str | None = None
    last_config: dict | None = None
    use_llm: bool = True

class AgentCheckpointCreateBody(BaseModel):
    engine: str = "llama"
    label: str = ""
    reason: str = "manual"

class AgentCheckpointRestoreBody(BaseModel):
    relaunch: bool = False

class AgentPresetSaveBody(BaseModel):
    name: str
    engine: str = "llama"
    goal: str = "balanced"
    config: dict
    notes: str = ""
    model_key: str = ""

class AgentDocsBody(BaseModel):
    engine: str = "llama"
    query: str = ""

class AgentChatBody(BaseModel):
    message: str = ""
    engine: str = "llama"
    model: str = ""
    action_id: str = ""
    params: dict | None = None
    tab: str = ""          # UI tab the chat was sent from

@app.get("/api/agent/actions")
def api_agent_actions():
    return {"actions": AGENT_ACTION_TEMPLATES}

@app.get("/api/agent/status")
def api_agent_status():
    return {
        "llm": OPT_AGENT.llm_status(),
        "tune": OPT_AGENT.tune_status(),
        "checkpoints_count": len(AGENT_STORE.list_checkpoints(limit=50)),
        "presets_count": len(AGENT_STORE.list_presets()),
        "memory": AGENT_STORE.memory_summary(limit=10),
    }

@app.post("/api/agent/advise")
def api_agent_advise(b: AgentAdviseBody):
    try:
        return OPT_AGENT.advise(
            engine=b.engine, goal=b.goal, model=b.model, profile=b.profile,
            constraints=b.constraints, user_prompt=b.user_prompt, use_llm=b.use_llm,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.post("/api/agent/apply")
def api_agent_apply(b: AgentApplyBody):
    try:
        return OPT_AGENT.apply_config(
            engine=b.engine, config=b.config, launch=b.launch,
            save_preset_name=b.save_preset_name, goal=b.goal,
            checkpoint_label=b.checkpoint_label,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:   # ThermalLockoutError
        raise HTTPException(409, str(e))

@app.post("/api/agent/tune/start")
def api_agent_tune_start(b: AgentTuneStartBody):
    try:
        return OPT_AGENT.start_tune(
            engine=b.engine, goal=b.goal, model=b.model, profile=b.profile,
            constraints=b.constraints, user_prompt=b.user_prompt,
            max_trials=b.max_trials, max_seconds=b.max_seconds,
            save_preset_name=b.save_preset_name,
        )
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.get("/api/agent/tune/status")
def api_agent_tune_status():
    return OPT_AGENT.tune_status()

@app.post("/api/agent/tune/stop")
def api_agent_tune_stop(b: AgentTuneStopBody):
    return OPT_AGENT.stop_tune(rollback=b.rollback)

@app.post("/api/agent/diagnose")
def api_agent_diagnose(b: AgentDiagnoseBody):
    return OPT_AGENT.diagnose_failure(
        engine=b.engine, log_text=b.log_text, last_config=b.last_config, use_llm=b.use_llm,
    )

@app.post("/api/agent/heal")
def api_agent_heal(b: AgentDiagnoseBody):
    return OPT_AGENT.heal_failure(engine=b.engine, last_config=b.last_config)

@app.get("/api/agent/checkpoints")
def api_agent_checkpoints():
    return {"checkpoints": AGENT_STORE.list_checkpoints(limit=30)}

@app.post("/api/agent/checkpoints")
def api_agent_checkpoint_create(b: AgentCheckpointCreateBody):
    return OPT_AGENT.capture_checkpoint(engine=b.engine, label=b.label, reason=b.reason)

@app.post("/api/agent/checkpoints/{cp_id}/restore")
def api_agent_checkpoint_restore(cp_id: str, b: AgentCheckpointRestoreBody):
    try:
        return OPT_AGENT.restore_checkpoint(cp_id, relaunch=b.relaunch)
    except ValueError as e:
        raise HTTPException(404, str(e))

@app.delete("/api/agent/checkpoints/{cp_id}")
def api_agent_checkpoint_delete(cp_id: str):
    if not AGENT_STORE.delete_checkpoint(cp_id):
        raise HTTPException(404, "checkpoint not found")
    return {"ok": True}

@app.get("/api/agent/presets")
def api_agent_presets(engine: str | None = None):
    return {"presets": AGENT_STORE.list_presets(engine=engine)}

@app.post("/api/agent/presets")
def api_agent_preset_save(b: AgentPresetSaveBody):
    return AGENT_STORE.save_preset(
        name=b.name, engine=b.engine, goal=b.goal, config=b.config,
        notes=b.notes, model_key=b.model_key,
    )

@app.delete("/api/agent/presets/{preset_id}")
def api_agent_preset_delete(preset_id: str):
    if not AGENT_STORE.delete_preset(preset_id):
        raise HTTPException(404, "preset not found or builtin")
    return {"ok": True}

@app.get("/api/agent/memory")
def api_agent_memory():
    return AGENT_STORE.memory_summary(limit=30)

@app.delete("/api/agent/memory")
def api_agent_memory_clear():
    AGENT_STORE.clear_memory()
    return {"ok": True}

@app.post("/api/agent/docs")
def api_agent_docs(b: AgentDocsBody):
    return OPT_AGENT.docs.lookup(b.engine, b.query)

@app.post("/api/agent/chat")
def api_agent_chat(b: AgentChatBody):
    return OPT_AGENT.chat(
        message=b.message,
        engine=b.engine,
        model=b.model,
        action_id=b.action_id,
        params=b.params,
        tab=b.tab,
    )

@app.delete("/api/agent/chat")
def api_agent_chat_clear():
    return OPT_AGENT.clear_chat_history()

class AgentThermalConfigBody(BaseModel):
    enabled: bool | None = None
    auto_act: bool | None = None
    warn_temp_c: int | None = None
    throttle_temp_c: int | None = None
    kill_temp_c: int | None = None
    cool_temp_c: int | None = None
    power_throttle_pct: int | None = None
    vram_pressure_pct: int | None = None
    edge_warn_c: int | None = None
    edge_throttle_c: int | None = None
    edge_kill_c: int | None = None
    junction_warn_c: int | None = None
    junction_throttle_c: int | None = None
    junction_kill_c: int | None = None
    mem_warn_c: int | None = None
    mem_throttle_c: int | None = None
    mem_kill_c: int | None = None
    hysteresis_c: int | None = None
    deescalate_polls: int | None = None
    action_cooldown_sec: int | None = None
    vram_pressure_polls: int | None = None

class AgentThermalActionBody(BaseModel):
    action: str

class AgentRouteBody(BaseModel):
    task: str = "coding"
    apply: bool = False
    sync_agents: bool = False
    agents: list[str] | None = None

class AgentSpeculateBody(BaseModel):
    model: str = ""
    draft_candidates: list[str] | None = None
    apply_best: bool = True

class AgentHFRecommendBody(BaseModel):
    query: str
    goal: str = "balanced"
    max_repos: int = 4
    assume_empty_gpu: bool = True

@app.get("/api/agent/thermal")
def api_agent_thermal():
    return THERMAL_GUARD.status()

@app.post("/api/agent/thermal/config")
def api_agent_thermal_config(b: AgentThermalConfigBody):
    patch = {k: v for k, v in b.model_dump().items() if v is not None}
    return {"ok": True, "config": THERMAL_GUARD.update_config(patch), "status": THERMAL_GUARD.status()}

@app.post("/api/agent/thermal/evaluate")
def api_agent_thermal_evaluate():
    return THERMAL_GUARD.evaluate_once()

@app.post("/api/agent/thermal/action")
def api_agent_thermal_action(b: AgentThermalActionBody):
    return THERMAL_GUARD.run_manual_action(b.action)

@app.post("/api/agent/route")
def api_agent_route(b: AgentRouteBody):
    try:
        return OPT_AGENT.route_workload(
            task=b.task, apply=b.apply, sync_agents=b.sync_agents, agents=b.agents,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.post("/api/agent/speculate")
def api_agent_speculate(b: AgentSpeculateBody):
    try:
        return OPT_AGENT.tune_speculation(
            model=b.model, draft_candidates=b.draft_candidates, apply_best=b.apply_best,
        )
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))

@app.post("/api/agent/speculate/start")
def api_agent_speculate_start(b: AgentSpeculateBody):
    """Background speculation tune: returns at once; poll /api/agent/tune/status
    (session.kind == "speculation", final result in session.result), cancel via
    /api/agent/tune/stop. The sync /api/agent/speculate endpoint is unchanged."""
    try:
        return OPT_AGENT.start_speculation(
            model=b.model, draft_candidates=b.draft_candidates, apply_best=b.apply_best,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))

@app.post("/api/agent/hf/recommend")
def api_agent_hf_recommend(b: AgentHFRecommendBody):
    try:
        return OPT_AGENT.recommend_hf(
            query=b.query,
            goal=b.goal,
            max_repos=b.max_repos,
            assume_empty_gpu=b.assume_empty_gpu,
        )
    except Exception as e:
        raise HTTPException(502, f"HF recommendation failed: {e}")

class AgentProviderBody(BaseModel):
    provider: str | None = None
    url: str | None = None
    model: str | None = None
    api_key: str | None = None
    headers: str | None = None
    fallback_local: bool | None = None

class AgentProviderModelsBody(BaseModel):
    provider: str | None = None
    url: str | None = None
    api_key: str | None = None

@app.get("/api/agent/provider")
def api_agent_provider_get():
    akey = CFG.get("agent_llm_key", "")
    akey_masked = (akey[:4] + "…" + akey[-4:]) if len(akey) >= 8 else ""
    return {
        "presets": PROVIDER_PRESETS,
        "provider": CFG.get("agent_llm_provider", "custom"),
        "url": CFG.get("agent_llm_url", ""),
        "model": CFG.get("agent_llm_model", ""),
        "headers": CFG.get("agent_llm_headers", ""),
        "key_set": bool(akey),
        "key_masked": akey_masked,
        "fallback_local": bool(CFG.get("agent_llm_fallback_local", True)),
        "status": OPT_AGENT.llm_status(),
    }

@app.post("/api/agent/provider")
def api_agent_provider_set(b: AgentProviderBody):
    if b.provider is not None:
        CFG["agent_llm_provider"] = b.provider.strip() or "custom"
    if b.url is not None:
        CFG["agent_llm_url"] = b.url.strip()
    if b.model is not None:
        CFG["agent_llm_model"] = b.model.strip()
    if b.headers is not None:
        CFG["agent_llm_headers"] = b.headers.strip()
    if b.api_key is not None:
        val = b.api_key.strip()
        if val == "clear":
            CFG["agent_llm_key"] = ""
        elif val and val != "__keep__":
            CFG["agent_llm_key"] = val
    if b.fallback_local is not None:
        CFG["agent_llm_fallback_local"] = bool(b.fallback_local)
    _save_config_secure()
    return api_agent_provider_get()

@app.post("/api/agent/provider/models")
def api_agent_provider_models(b: AgentProviderModelsBody):
    return OPT_AGENT.fetch_provider_models(provider=b.provider, url=b.url, api_key=b.api_key)

@app.post("/api/agent/provider/test")
def api_agent_provider_test():
    return OPT_AGENT.test_provider()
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
app.router.on_startup.append(lastgood.WATCHER.start)
app.router.on_shutdown.append(lastgood.WATCHER.stop)
_pages.index_router.register(app)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=CFG.get("bind_host", "0.0.0.0"), port=PORT, log_level="info")
