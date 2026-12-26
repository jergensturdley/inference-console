"""Maya routes.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
from fastapi import HTTPException
from pydantic import BaseModel

from ..routing import RouteTable
from ..library import scan_models
from ..engines.maya import _mask_secret, MAYA
from ..engines.match import maya_setup_argv
from ..hardware import _gpu_busy
from .system import _setup_log, _setup_start, _setup_stream

router = RouteTable()

# ---------------------------------------------------------------- maya api
@router.get("/api/maya/status")
def api_maya_status():
    return MAYA.status()

@router.get("/api/maya/configs")
def api_maya_configs():
    return {"configs": MAYA.discover_configs()}

class MayaStartBody(BaseModel):
    config: str
    switch: bool = False

@router.post("/api/maya/start")
def api_maya_start(b: MayaStartBody):
    return MAYA.switch(b.config) if b.switch else MAYA.start(b.config)

class MayaSetupBody(BaseModel):
    path: str
    confirm: bool = False

@router.post("/api/maya/setup")
def api_maya_setup(b: MayaSetupBody):
    """Prepare a model on disk for Maya (its own `--setup`, no questions, no download, no start)
    as the panel's background setup job. The config it writes then shows up as startable."""
    if not b.confirm:
        raise HTTPException(400, "setup requires confirm: true")
    try:
        argv = maya_setup_argv(b.path, scan_models()["models"])
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not MAYA._maya_dir().is_dir():
        raise HTTPException(503, f"Maya was not found at {MAYA._maya_dir()}")
    busy = _gpu_busy("")   # the setup sizes the model against the GPU memory that is free now
    if busy:
        raise HTTPException(409, f"Stop {busy} first — Maya's setup measures free GPU memory.")
    env = {"ROCM_PATH": MAYA._rocm_path()}
    before = {c["path"] for c in MAYA.discover_configs()}

    def job():
        _setup_stream(argv, cwd=str(MAYA._maya_dir()), env=env)
        if not {c["path"] for c in MAYA.discover_configs()} - before:
            # Exit 0 without a new config is how Maya says files are missing (nothing is downloaded
            # here), or it refreshed the config the model already had.
            _setup_log("Maya wrote no new config. If the model is still not startable, the lines above say what is missing.")
    return _setup_start("Maya setup", job)

@router.post("/api/maya/switch")
def api_maya_switch(b: MayaStartBody):
    return MAYA.switch(b.config)

class MayaAblateBody(BaseModel):
    config: str
    on: bool

@router.post("/api/maya/ablate")
def api_maya_ablate(b: MayaAblateBody):
    return MAYA.set_ablate(b.config, b.on)

class MayaThinkBody(BaseModel):
    config: str
    budget: int

@router.post("/api/maya/thinking-budget")
def api_maya_thinking_budget(b: MayaThinkBody):
    return MAYA.set_think_budget(b.config, b.budget)

@router.post("/api/maya/stop")
def api_maya_stop():
    return MAYA.stop()

@router.get("/api/maya/log")
def api_maya_log():
    return MAYA.tail_log(max_lines=250)

@router.get("/api/maya/key")
def api_maya_key(reveal: bool = False, config: str | None = None):
    """Masked API key for the active (or specified) Maya config; reveal=1 returns the raw key."""
    key = MAYA.active_api_key(config)
    if not key:
        return {"key_set": False, "masked": "", "key": ""}
    return {"key_set": True, "masked": _mask_secret(key), "key": key if reveal else ""}
