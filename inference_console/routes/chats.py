"""Chat persistence routes and the streaming /api/chat proxy.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import json, re, time, uuid
from pathlib import Path

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

import remote_engines
import router_mode

from ..routing import RouteTable
from ..config import _atomic_write, APP_DIR
from ..engines.llama import MGR
from ..engines.targets import _chat_target
from .strata import with_strata_key

router = RouteTable()
stream_router = RouteTable()

# ---------------------------------------------------------------- hf search & pull
# ---------------------------------------------------------------- chat persistence
CHATS_DIR = APP_DIR / "chats"
_CID_RE = re.compile(r"^[0-9a-f]{8,64}$")

def _chat_file(cid: str) -> Path:
    if not _CID_RE.match(cid):
        raise HTTPException(400, "bad chat id")
    return CHATS_DIR / f"{cid}.json"


@router.get("/api/chats")
def api_chats_list():
    if not CHATS_DIR.exists():
        return []
    out = []
    for f in CHATS_DIR.glob("*.json"):
        try:
            c = json.loads(f.read_text())
            out.append({"id": c["id"], "title": c.get("title", "(untitled)"),
                        "created": c.get("created", 0), "model": c.get("model", ""),
                        "updated": c.get("updated", c.get("created", 0)),
                        "msgs": len(c.get("messages", []))})
        except Exception:
            continue
    return sorted(out, key=lambda c: -c["updated"])

@router.get("/api/chats/{cid}")
def api_chat_get(cid: str):
    f = _chat_file(cid)
    if not f.exists():
        raise HTTPException(404)
    return json.loads(f.read_text())

class AppendBody(BaseModel):
    id: str | None = None
    model: str = ""
    role: str
    content: str = ""
    reasoning: str = ""

@router.post("/api/chats/append")
def api_chat_append(b: AppendBody):
    if b.role not in ("user", "assistant", "system"):
        raise HTTPException(400, "bad role")
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    chat = None
    if b.id:
        f = _chat_file(b.id)
        if f.exists():
            chat = json.loads(f.read_text())
    if chat is None:
        cid = uuid.uuid4().hex
        chat = {"id": cid, "title": "", "created": time.time(), "model": b.model, "messages": []}
    else:
        cid = chat["id"]
    msg = {"role": b.role, "content": b.content, "ts": time.time()}
    if b.reasoning:
        msg["reasoning"] = b.reasoning
    chat["messages"].append(msg)
    chat["updated"] = time.time()
    if b.model:
        chat["model"] = b.model
    if not chat["title"]:
        first = next((m["content"] for m in chat["messages"] if m["role"] == "user"), "")
        chat["title"] = first[:70] or "(untitled)"
    _atomic_write(CHATS_DIR / f"{cid}.json", json.dumps(chat))
    return {"id": cid, "title": chat["title"], "msgs": len(chat["messages"])}

@router.delete("/api/chats/{cid}")
def api_chat_delete(cid: str):
    _chat_file(cid).unlink(missing_ok=True)
    return {"deleted": cid}

class RenameChatBody(BaseModel):
    title: str

@router.post("/api/chats/{cid}/rename")
def api_chat_rename(cid: str, b: RenameChatBody):
    f = _chat_file(cid)
    if not f.exists():
        raise HTTPException(404)
    c = json.loads(f.read_text())
    c["title"] = (b.title or "").strip()[:100] or "(untitled)"
    c["updated"] = time.time()
    _atomic_write(f, json.dumps(c))
    return {"id": cid, "title": c["title"]}

class TruncateChatBody(BaseModel):
    keep: int
    content: str | None = None

@router.post("/api/chats/{cid}/truncate")
def api_chat_truncate(cid: str, b: TruncateChatBody):
    """Truncate a conversation to `keep` messages (optionally updating the last user message) for edit/regenerate."""
    f = _chat_file(cid)
    if not f.exists():
        raise HTTPException(404)
    c = json.loads(f.read_text())
    msgs = c.get("messages", [])
    keep = max(0, min(len(msgs), int(b.keep)))
    msgs = msgs[:keep]
    if b.content is not None and msgs and msgs[-1].get("role") == "user":
        msgs[-1]["content"] = b.content
        msgs[-1]["ts"] = time.time()
    c["messages"] = msgs
    c["updated"] = time.time()
    _atomic_write(f, json.dumps(c))
    return {"id": cid, "msgs": len(msgs)}

# ---------------------------------------------------------------- chat api
@stream_router.post("/api/chat")
async def api_chat(req: Request):
    # _chat_target() probes engines over HTTP and may fork the strata CLI: keep it off the loop.
    target = (req.query_params.get("target") or "") if req is not None else ""   # F4: remote:<id>
    tgt = await run_in_threadpool(_chat_target, target) if target else await run_in_threadpool(_chat_target)
    if not tgt:
        raise HTTPException(409, "no model ready — load one in the Models, Strata, Avalon, or Maya tab")
    tgt = await run_in_threadpool(with_strata_key, tgt)
    MGR.touch()
    port, key = tgt
    body = await req.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "expected a JSON object body")
    body.setdefault("stream", True)
    rmodel = await run_in_threadpool(router_mode.model_for, port, body.get("model"))
    if rmodel:   # router mode: the body's model must be a router-known id
        body["model"] = rmodel
    url = f"{remote_engines.target_base(port)}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    client = httpx.AsyncClient(timeout=None)
    async def gen():
        try:
            async with client.stream("POST", url, json=body, headers=headers) as r:
                async for chunk in r.aiter_bytes():
                    MGR.touch()
                    yield chunk
        finally:
            await client.aclose()
    return StreamingResponse(gen(), media_type="text/event-stream")
