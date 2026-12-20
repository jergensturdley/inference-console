"""Prompt bank for the Images tab: saved prompts, wildcards and a recent-prompt log.

Stored panel-side in APP_DIR/image_prompts.json so it follows the panel, not one ComfyUI.

Entries
  kind "prompt"    name, body (positive), negative, tags, notes, starred, uses, last_used,
                   thumb (an output reference {host, filename, subfolder, type}) and the
                   workflow it was last used with.
  kind "wildcard"  name + one option per line in body. `__name__` in a prompt picks one at
                   random when it is generated (the browser expands it per run), as does an
                   inline `{a|b|c}`.
Recent
  The last RECENT_MAX distinct prompts that were generated, newest first, so a prompt that
  worked can be starred into the bank after the fact.

Import merges: an entry with the same kind, name and body is kept once with tags combined;
nothing is deleted. Export is the same JSON shape.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/prompts", tags=["prompts"])

MAX_ENTRIES = 5000
MAX_BODY = 20000
RECENT_MAX = 100
NAME_RE = re.compile(r"^[^\x00-\x1f]{1,120}$")
WILDCARD_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
TAG_RE = re.compile(r"^[^\x00-\x1f,]{1,40}$")
KINDS = ("prompt", "wildcard")
_lock = threading.RLock()


class _Deps:
    path: Path | None = None
    atomic_write = None


DEPS = _Deps()


def setup(*, data_dir: Path, atomic_write=None):
    DEPS.path = Path(data_dir) / "image_prompts.json"
    DEPS.atomic_write = atomic_write


def _empty() -> dict:
    return {"version": 1, "entries": [], "recent": []}


def _load() -> dict:
    p = DEPS.path
    if not p or not p.is_file():
        return _empty()
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        # keep the unreadable file for a human; start clean rather than refuse to work
        try:
            p.rename(p.with_suffix(f".corrupt-{int(time.time())}.json"))
        except OSError:
            pass
        return _empty()
    d.setdefault("entries", [])
    d.setdefault("recent", [])
    return d


def _save(d: dict) -> None:
    p = DEPS.path
    if not p:
        raise HTTPException(500, "prompt bank is not set up")
    data = json.dumps(d, ensure_ascii=False, indent=1)
    if DEPS.atomic_write:
        DEPS.atomic_write(p, data)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(data)
        tmp.replace(p)


def _clean_tags(tags) -> list[str]:
    out = []
    for t in tags or []:
        t = str(t).strip().lower()
        if t and TAG_RE.match(t) and t not in out:
            out.append(t)
    return out[:20]


class Thumb(BaseModel):
    host: str = Field(max_length=64)
    filename: str = Field(max_length=255)
    subfolder: str = Field("", max_length=255)
    type: str = Field("output", max_length=16)


class EntryBody(BaseModel):
    kind: str = "prompt"
    name: str
    body: str = ""
    negative: str = ""
    tags: list[str] = []
    notes: str = ""
    starred: bool = False
    thumb: Thumb | None = None
    workflow: str = ""


class PatchBody(BaseModel):
    name: str | None = None
    body: str | None = None
    negative: str | None = None
    tags: list[str] | None = None
    notes: str | None = None
    starred: bool | None = None
    thumb: Thumb | None = None
    clear_thumb: bool = False
    workflow: str | None = None


class UseBody(BaseModel):
    workflow: str = ""


class RecentBody(BaseModel):
    body: str
    negative: str = ""
    workflow: str = ""
    host: str = ""


class ImportBody(BaseModel):
    entries: list[Any] = []           # anything: bad items are counted as skipped, not rejected
    recent: list[Any] | None = None


class BulkBody(BaseModel):
    ids: list[str]
    action: str                        # delete | star | unstar | tag | untag
    tag: str = ""


def _validate(e: dict) -> dict:
    kind = e.get("kind") or "prompt"
    if kind not in KINDS:
        raise HTTPException(400, f"kind must be one of {', '.join(KINDS)}")
    name = str(e.get("name") or "").strip()
    if not NAME_RE.match(name):
        raise HTTPException(400, "a name is required (up to 120 characters)")
    if kind == "wildcard" and not WILDCARD_RE.match(name):
        raise HTTPException(400, "wildcard names use letters, digits, _ . - only (used as __name__)")
    body = str(e.get("body") or "")
    neg = str(e.get("negative") or "")
    if len(body) > MAX_BODY or len(neg) > MAX_BODY or len(str(e.get("notes") or "")) > MAX_BODY:
        raise HTTPException(413, "prompt too long")
    if kind == "prompt" and not body.strip():
        raise HTTPException(400, "the prompt is empty")
    if kind == "wildcard" and not [x for x in body.splitlines() if x.strip() and not x.strip().startswith("#")]:
        raise HTTPException(400, "a wildcard needs at least one option (one per line)")
    return {"kind": kind, "name": name, "body": body, "negative": neg if kind == "prompt" else "",
            "tags": _clean_tags(e.get("tags")), "notes": str(e.get("notes") or ""),
            "starred": bool(e.get("starred")), "thumb": e.get("thumb") or None,
            "workflow": str(e.get("workflow") or "")[:300]}


def _find(d: dict, eid: str) -> dict:
    for e in d["entries"]:
        if e["id"] == eid:
            return e
    raise HTTPException(404, "no such prompt")


def _dup_name(d: dict, kind: str, name: str, skip: str = "") -> bool:
    return any(e["kind"] == kind and e["name"].lower() == name.lower() and e["id"] != skip for e in d["entries"])


@router.get("")
def api_list():
    with _lock:
        d = _load()
    tags: dict[str, int] = {}
    for e in d["entries"]:
        for t in e.get("tags") or []:
            tags[t] = tags.get(t, 0) + 1
    return {"entries": d["entries"], "recent": d["recent"],
            "tags": sorted(tags.items(), key=lambda x: (-x[1], x[0]))}


@router.post("")
def api_create(b: EntryBody):
    e = _validate(b.model_dump())
    with _lock:
        d = _load()
        if len(d["entries"]) >= MAX_ENTRIES:
            raise HTTPException(409, f"the bank is full ({MAX_ENTRIES} entries)")
        if e["kind"] == "wildcard" and _dup_name(d, "wildcard", e["name"]):
            raise HTTPException(409, f"a wildcard named __{e['name']}__ already exists")
        now = int(time.time() * 1000)
        e.update(id=uuid.uuid4().hex[:12], created=now, updated=now, uses=0, last_used=0)
        d["entries"].append(e)
        _save(d)
    return e


@router.put("/{eid}")
def api_update(eid: str, b: PatchBody):
    with _lock:
        d = _load()
        e = _find(d, eid)
        cur = dict(e)
        for k, v in b.model_dump(exclude_unset=True).items():
            if k in ("clear_thumb",):
                continue
            cur[k] = v
        if b.clear_thumb:
            cur["thumb"] = None
        new = _validate(cur)
        if new["kind"] == "wildcard" and _dup_name(d, "wildcard", new["name"], skip=eid):
            raise HTTPException(409, f"a wildcard named __{new['name']}__ already exists")
        e.update(new, updated=int(time.time() * 1000))
        _save(d)
        return e


@router.delete("/{eid}")
def api_delete(eid: str):
    with _lock:
        d = _load()
        _find(d, eid)
        d["entries"] = [e for e in d["entries"] if e["id"] != eid]
        _save(d)
    return {"ok": True}


@router.post("/bulk")
def api_bulk(b: BulkBody):
    ids = set(b.ids)
    if not ids:
        raise HTTPException(400, "nothing selected")
    tag = _clean_tags([b.tag])
    if b.action in ("tag", "untag") and not tag:
        raise HTTPException(400, "a tag is required")
    if b.action not in ("delete", "star", "unstar", "tag", "untag"):
        raise HTTPException(400, "unknown action")
    with _lock:
        d = _load()
        hit = [e for e in d["entries"] if e["id"] in ids]
        if b.action == "delete":
            d["entries"] = [e for e in d["entries"] if e["id"] not in ids]
        for e in hit:
            if b.action in ("star", "unstar"):
                e["starred"] = b.action == "star"
            elif b.action == "tag" and tag[0] not in e["tags"]:
                e["tags"] = (e["tags"] + tag)[:20]
            elif b.action == "untag":
                e["tags"] = [t for t in e["tags"] if t != tag[0]]
        _save(d)
    return {"ok": True, "count": len(hit)}


@router.post("/{eid}/use")
def api_use(eid: str, b: UseBody):
    with _lock:
        d = _load()
        e = _find(d, eid)
        e["uses"] = int(e.get("uses") or 0) + 1
        e["last_used"] = int(time.time() * 1000)
        if b.workflow:
            e["workflow"] = b.workflow[:300]
        _save(d)
        return e


@router.post("/recent")
def api_recent(b: RecentBody):
    body = b.body.strip()
    if not body:
        return {"ok": False}
    if len(body) > MAX_BODY or len(b.negative) > MAX_BODY:
        raise HTTPException(413, "prompt too long")
    with _lock:
        d = _load()
        rec = [r for r in d["recent"] if not (r["body"] == body and r.get("negative", "") == b.negative)]
        rec.insert(0, {"body": body, "negative": b.negative, "workflow": b.workflow[:300],
                       "host": b.host[:64], "ts": int(time.time() * 1000)})
        d["recent"] = rec[:RECENT_MAX]
        _save(d)
    return {"ok": True}


class RecentDeleteBody(BaseModel):
    ts: list[int]


@router.post("/recent/delete")
def api_recent_delete(b: RecentDeleteBody):
    """Remove the Recent items with these timestamps (their stable key in the list)."""
    want = set(b.ts)
    if not want:
        raise HTTPException(400, "nothing selected")
    with _lock:
        d = _load()
        before = len(d["recent"])
        d["recent"] = [r for r in d["recent"] if r.get("ts") not in want]
        _save(d)
    return {"ok": True, "count": before - len(d["recent"])}


@router.delete("/recent/all")
def api_recent_clear():
    with _lock:
        d = _load()
        d["recent"] = []
        _save(d)
    return {"ok": True}


@router.get("/export")
def api_export():
    with _lock:
        d = _load()
    data = json.dumps({"version": 1, "kind": "inference-console-prompt-bank", "entries": d["entries"],
                       "recent": d["recent"]}, ensure_ascii=False, indent=1)
    return Response(data, media_type="application/json",
                    headers={"Content-Disposition": f"attachment; filename=prompt-bank-{time.strftime('%Y%m%d')}.json"})


def _from_foreign(x: dict) -> dict | None:
    """Accept our own entries plus common shapes: {name, prompt|content|text, tags}."""
    if not isinstance(x, dict):
        return None
    body = x.get("body") or x.get("prompt") or x.get("content") or x.get("text") or x.get("positive") or ""
    tags = x.get("tags") or []
    if isinstance(tags, str):
        tags = [t for t in tags.split(",")]
    first = str(body).strip().splitlines()[0][:60] if str(body).strip() else ""
    name = x.get("name") or x.get("title") or first
    return {"kind": x.get("kind") or "prompt", "name": name, "body": body,
            "negative": x.get("negative") or x.get("negative_prompt") or "", "tags": tags,
            "notes": x.get("notes") or "", "starred": bool(x.get("starred")), "thumb": x.get("thumb"),
            "workflow": x.get("workflow") or ""}


@router.post("/import")
def api_import(b: ImportBody):
    added = merged = skipped = 0
    with _lock:
        d = _load()
        idx = {(e["kind"], e["name"].lower(), e["body"]): e for e in d["entries"]}
        now = int(time.time() * 1000)
        for raw in b.entries[:MAX_ENTRIES]:
            x = _from_foreign(raw)
            try:
                e = _validate(x) if x else None
            except HTTPException:
                e = None
            if not e:
                skipped += 1
                continue
            key = (e["kind"], e["name"].lower(), e["body"])
            if key in idx:
                cur = idx[key]
                cur["tags"] = _clean_tags(cur["tags"] + e["tags"])
                cur["starred"] = cur.get("starred") or e["starred"]
                merged += 1
                continue
            if e["kind"] == "wildcard" and _dup_name(d, "wildcard", e["name"]):
                skipped += 1
                continue
            if len(d["entries"]) >= MAX_ENTRIES:
                skipped += 1
                continue
            e.update(id=uuid.uuid4().hex[:12], created=now, updated=now,
                     uses=raw["uses"] if isinstance(raw.get("uses"), int) and raw["uses"] >= 0 else 0,
                     last_used=0)
            d["entries"].append(e)
            idx[key] = e
            added += 1
        for r in (b.recent or [])[:RECENT_MAX]:
            if isinstance(r, dict) and str(r.get("body") or "").strip() and \
                    not any(x["body"] == r["body"] for x in d["recent"]):
                d["recent"].append({"body": str(r["body"])[:MAX_BODY], "negative": str(r.get("negative") or "")[:MAX_BODY],
                                    "workflow": str(r.get("workflow") or "")[:300], "host": str(r.get("host") or "")[:64],
                                    "ts": int(r.get("ts") or 0)})
        d["recent"] = sorted(d["recent"], key=lambda r: -r.get("ts", 0))[:RECENT_MAX]
        _save(d)
    return {"added": added, "merged": merged, "skipped": skipped}
