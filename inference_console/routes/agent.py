"""Optimizer agent: AGENT_STORE, OPT_AGENT, THERMAL_GUARD and the /api/agent routes.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import time

from fastapi import HTTPException
from pydantic import BaseModel

import agent_plain
from agent_memory import AgentStore
from optimizer_agent import AGENT_ACTION_TEMPLATES, HostContext, OptimizerAgent, PROVIDER_PRESETS
from thermal_guard import GPUHardwareController, ThermalGuard, proc_vram_mb

from ..routing import RouteTable
from ..config import _read_json, _save_config_secure, _write_json, APP_DIR, BIN, CFG
from ..library import BENCHMARKS_PATH, bin_caps, estimate_vram, find_draft, LAUNCH_PROFILES_PATH, scan_models
from ..engines.llama import MGR
from ..engines.avalon import _avalon_target, AVALON_BIN, AVALON_PROFILES, SMGR
from ..engines.keyhole import KMGR
from ..engines.maya import MAYA
from ..hardware import vitals
from ..engines.strata import (_strata_run, strata_bin, strata_build_args, STRATA_LOG, strata_status,
                              StrataLaunchBody)
from ..engines.targets import _chat_target
from ..routes.system import llama_update_known
from ..routes.hf import api_downloads, api_hf_files, api_hf_pull, api_hf_search, PullBody
from ..routes.bench import api_benchmark_run, BenchRunBody
from ..routes.coding_agents import AGENTS, AgentSyncBody, api_agents_sync
from ..routes.strata import api_strata_doctor, api_strata_stop

router = RouteTable()

# ---------------------------------------------------------------- optimization agent api

_srv_seen = {"ts": 0.0, "running": False}

def _agent_estimate(meta: dict, **kw) -> dict:
    """estimate_vram for the advisor, which asks dozens of times per plan: whether our own server
    is running is probed once (over HTTP) instead of once per question."""
    if kw.get("srv_running") is None:
        if time.time() - _srv_seen["ts"] > 2.0:
            _srv_seen.update(running=any(x.status().get("running") for x in (MGR, SMGR, KMGR)), ts=time.time())
        kw["srv_running"] = _srv_seen["running"]
    return estimate_vram(meta, **kw)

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
        estimate_vram=_agent_estimate,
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
        keyhole_mgr=KMGR,
        benchmarks_fn=lambda: _read_json(BENCHMARKS_PATH, []),
        setup_plan_fn=lambda use: __import__("quickstart").plan(use),
        engine_update_fn=llama_update_known,
    ),
    store=AGENT_STORE,
)

def _save_thermal_cfg(c: dict):
    CFG["thermal_guard"] = c
    _save_config_secure()

def _thermal_own_vram():
    """VRAM held by the panel's own engines (DRM fdinfo of their pids), so the guard's
    VRAM-pressure check only counts *external* users of the shared GPU."""
    pids, running = [], False
    for fn in (MGR.status, SMGR.status, KMGR.status, MAYA.status, lambda: strata_status(refresh=False)):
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

@router.get("/api/agent/actions")
def api_agent_actions():
    return {"actions": AGENT_ACTION_TEMPLATES}

@router.get("/api/agent/status")
def api_agent_status():
    return {
        "llm": OPT_AGENT.llm_status(),
        "tune": OPT_AGENT.tune_status(),
        "checkpoints_count": len(AGENT_STORE.list_checkpoints(limit=50)),
        "presets_count": len(AGENT_STORE.list_presets()),
        "memory": AGENT_STORE.memory_summary(limit=10),
    }

@router.get("/api/agent/checkup")
def api_agent_checkup():
    """This computer, what is running and what could be better, in plain words."""
    env = OPT_AGENT.environment()
    return {"env": env, "machine": agent_plain.machine_sentence(env["machine"]), "findings": agent_plain.checkup(env)}

@router.post("/api/agent/advise")
def api_agent_advise(b: AgentAdviseBody):
    try:
        return OPT_AGENT.advise(
            engine=b.engine, goal=b.goal, model=b.model, profile=b.profile,
            constraints=b.constraints, user_prompt=b.user_prompt, use_llm=b.use_llm,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))

@router.post("/api/agent/apply")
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

@router.post("/api/agent/tune/start")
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

@router.get("/api/agent/tune/status")
def api_agent_tune_status():
    return OPT_AGENT.tune_status()

@router.post("/api/agent/tune/stop")
def api_agent_tune_stop(b: AgentTuneStopBody):
    return OPT_AGENT.stop_tune(rollback=b.rollback)

@router.post("/api/agent/diagnose")
def api_agent_diagnose(b: AgentDiagnoseBody):
    return OPT_AGENT.diagnose_failure(
        engine=b.engine, log_text=b.log_text, last_config=b.last_config, use_llm=b.use_llm,
    )

@router.post("/api/agent/heal")
def api_agent_heal(b: AgentDiagnoseBody):
    return OPT_AGENT.heal_failure(engine=b.engine, last_config=b.last_config)

@router.get("/api/agent/checkpoints")
def api_agent_checkpoints():
    return {"checkpoints": AGENT_STORE.list_checkpoints(limit=30)}

@router.post("/api/agent/checkpoints")
def api_agent_checkpoint_create(b: AgentCheckpointCreateBody):
    return OPT_AGENT.capture_checkpoint(engine=b.engine, label=b.label, reason=b.reason)

@router.post("/api/agent/checkpoints/{cp_id}/restore")
def api_agent_checkpoint_restore(cp_id: str, b: AgentCheckpointRestoreBody):
    try:
        return OPT_AGENT.restore_checkpoint(cp_id, relaunch=b.relaunch)
    except ValueError as e:
        raise HTTPException(404, str(e))

@router.delete("/api/agent/checkpoints/{cp_id}")
def api_agent_checkpoint_delete(cp_id: str):
    if not AGENT_STORE.delete_checkpoint(cp_id):
        raise HTTPException(404, "checkpoint not found")
    return {"ok": True}

@router.get("/api/agent/presets")
def api_agent_presets(engine: str | None = None):
    return {"presets": AGENT_STORE.list_presets(engine=engine)}

@router.post("/api/agent/presets")
def api_agent_preset_save(b: AgentPresetSaveBody):
    return AGENT_STORE.save_preset(
        name=b.name, engine=b.engine, goal=b.goal, config=b.config,
        notes=b.notes, model_key=b.model_key,
    )

@router.delete("/api/agent/presets/{preset_id}")
def api_agent_preset_delete(preset_id: str):
    if not AGENT_STORE.delete_preset(preset_id):
        raise HTTPException(404, "preset not found or builtin")
    return {"ok": True}

@router.get("/api/agent/memory")
def api_agent_memory():
    return AGENT_STORE.memory_summary(limit=30)

@router.delete("/api/agent/memory")
def api_agent_memory_clear():
    AGENT_STORE.clear_memory()
    return {"ok": True}

@router.post("/api/agent/docs")
def api_agent_docs(b: AgentDocsBody):
    return OPT_AGENT.docs.lookup(b.engine, b.query)

@router.post("/api/agent/chat")
def api_agent_chat(b: AgentChatBody):
    return OPT_AGENT.chat(
        message=b.message,
        engine=b.engine,
        model=b.model,
        action_id=b.action_id,
        params=b.params,
        tab=b.tab,
    )

@router.delete("/api/agent/chat")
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

@router.get("/api/agent/thermal")
def api_agent_thermal():
    return THERMAL_GUARD.status()

@router.post("/api/agent/thermal/config")
def api_agent_thermal_config(b: AgentThermalConfigBody):
    patch = {k: v for k, v in b.model_dump().items() if v is not None}
    return {"ok": True, "config": THERMAL_GUARD.update_config(patch), "status": THERMAL_GUARD.status()}

@router.post("/api/agent/thermal/evaluate")
def api_agent_thermal_evaluate():
    return THERMAL_GUARD.evaluate_once()

@router.post("/api/agent/thermal/action")
def api_agent_thermal_action(b: AgentThermalActionBody):
    return THERMAL_GUARD.run_manual_action(b.action)

@router.post("/api/agent/route")
def api_agent_route(b: AgentRouteBody):
    try:
        return OPT_AGENT.route_workload(
            task=b.task, apply=b.apply, sync_agents=b.sync_agents, agents=b.agents,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))

@router.post("/api/agent/speculate")
def api_agent_speculate(b: AgentSpeculateBody):
    try:
        return OPT_AGENT.tune_speculation(
            model=b.model, draft_candidates=b.draft_candidates, apply_best=b.apply_best,
        )
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))

@router.post("/api/agent/speculate/start")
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

@router.post("/api/agent/hf/recommend")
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

@router.get("/api/agent/provider")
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

@router.post("/api/agent/provider")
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

@router.post("/api/agent/provider/models")
def api_agent_provider_models(b: AgentProviderModelsBody):
    return OPT_AGENT.fetch_provider_models(provider=b.provider, url=b.url, api_key=b.api_key)

@router.post("/api/agent/provider/test")
def api_agent_provider_test():
    return OPT_AGENT.test_provider()
