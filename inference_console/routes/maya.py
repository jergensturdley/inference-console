"""Maya routes.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
from pydantic import BaseModel

from ..routing import RouteTable
from ..engines.maya import _mask_secret, MAYA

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
