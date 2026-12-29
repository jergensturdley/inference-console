"""Keyhole routes: status, the models it can run, start, stop and log."""
from pydantic import BaseModel

from ..routing import RouteTable
from ..config import CFG
from ..engines.keyhole import KEYHOLE_CTX, KEYHOLE_CTXS, keyhole_models, KMGR

router = RouteTable()


@router.get("/api/keyhole/status")
def api_keyhole_status():
    return KMGR.status()


@router.get("/api/keyhole/models")
def api_keyhole_models():
    return {"models": keyhole_models(), "ctx": int(CFG.get("keyhole_ctx") or KEYHOLE_CTX), "ctx_choices": list(KEYHOLE_CTXS)}


class KeyholeStartBody(BaseModel):
    model: str
    ctx: int | None = None


@router.post("/api/keyhole/start")
def api_keyhole_start(b: KeyholeStartBody):
    return KMGR.start(b.model, b.ctx)


@router.post("/api/keyhole/stop")
def api_keyhole_stop():
    return KMGR.stop()


@router.get("/api/keyhole/log")
def api_keyhole_log():
    return {"log": "\n".join(list(KMGR.logbuf)[-250:])}
