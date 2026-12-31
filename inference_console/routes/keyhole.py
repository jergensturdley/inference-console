"""Keyhole routes: status, the models it can run, start, stop and log."""
from pydantic import BaseModel

from ..routing import RouteTable
from ..config import CFG
from ..engines.keyhole import KEYHOLE_0134, KEYHOLE_CTX, KEYHOLE_CTXS, keyhole_bin, keyhole_models, keyhole_version, KMGR

router = RouteTable()


@router.get("/api/keyhole/status")
def api_keyhole_status():
    return KMGR.status()


@router.get("/api/keyhole/models")
def api_keyhole_models():
    binary = keyhole_bin()
    return {"models": keyhole_models(), "ctx": int(CFG.get("keyhole_ctx") or KEYHOLE_CTX), "ctx_choices": list(KEYHOLE_CTXS),
            "fast": bool(CFG.get("keyhole_fast", True)), "can_fast": bool(binary) and keyhole_version(binary) >= KEYHOLE_0134}


class KeyholeStartBody(BaseModel):
    model: str
    ctx: int | None = None
    fast: bool | None = None    # read long prompts faster; None keeps the last choice


@router.post("/api/keyhole/start")
def api_keyhole_start(b: KeyholeStartBody):
    return KMGR.start(b.model, b.ctx, b.fast)


@router.post("/api/keyhole/stop")
def api_keyhole_stop():
    return KMGR.stop()


@router.get("/api/keyhole/log")
def api_keyhole_log():
    return {"log": "\n".join(list(KMGR.logbuf)[-250:])}
