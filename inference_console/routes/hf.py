"""Hugging Face search, file listing and resumable downloads.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import os, re, shutil, threading
from pathlib import Path

import httpx
from fastapi import HTTPException
from pydantic import BaseModel

from ..routing import RouteTable
from ..config import _read_json, _write_json, CFG
from ..library import _model_cache, human_size
from ..engines.llama import MGR
from ..engines.avalon import _avalon_target_invalidate

# Defined in modules that load after this one. panel.py binds them (_late_bind) as soon
# as they exist, so call sites resolve them at call time exactly as in the single file.
_LATE = ("notify",)
notify = None

router = RouteTable()

def _hf_headers():
    tok = CFG.get("hf_token") or os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {tok}"} if tok else {}

@router.get("/api/hf/search")
def api_hf_search(q: str):
    try:
        r = httpx.get("https://huggingface.co/api/models", params={"search": q, "limit": 20, "sort": "downloads", "direction": -1}, headers=_hf_headers(), timeout=15)
        r.raise_for_status()
        res = r.json()
    except httpx.HTTPError as e:
        raise HTTPException(502, f"HF search failed: {e}")
    if not isinstance(res, list):
        raise HTTPException(502, "HF search returned an unexpected shape")
    return [{"id": m["modelId"], "downloads": m.get("downloads", 0), "likes": m.get("likes", 0)}
            for m in res if m.get("modelId")]

@router.get("/api/hf/files")
def api_hf_files(repo: str, recursive: bool = False):
    r = httpx.get(f"https://huggingface.co/api/models/{repo}/tree/main", headers=_hf_headers(), timeout=15,
                  params={"recursive": "true"} if recursive else None)
    if r.status_code != 200:
        raise HTTPException(404, f"repo not found: {repo}")
    tree = r.json()
    if not isinstance(tree, list):
        raise HTTPException(502, "unexpected HF response")
    out = []
    for t in tree:
        pl = t["path"].lower()
        if not pl.endswith(".gguf") or pl.startswith("ggml-vocab"):
            continue
        size = (t.get("lfs") or {}).get("size") or t.get("size", 0)
        out.append({"path": t["path"], "size": size, "size_h": human_size(size)})
    return out

DOWNLOADS = {}
# FastAPI runs sync endpoints on a threadpool, so pull/cancel/resume/list can all touch
# DOWNLOADS concurrently: a bare `sorted(DOWNLOADS.values())` can raise "dictionary
# changed size during iteration" while a pull registers a job.
_dl_lock = threading.Lock()


def _dl_live(d: dict) -> bool:
    """True while the job's worker thread is still running. Status strings alone are
    not enough: a thread can die with status left at "downloading"."""
    t = d.get("_thread")
    return bool(t and t.is_alive())


def _content_range(h):
    """(start, total) from a Content-Range header; either may be None."""
    m = re.match(r"\s*bytes\s+(?:(\d+)-\d+|\*)/(\d+|\*)", h or "")
    if not m:
        return None, None
    start = int(m.group(1)) if m.group(1) is not None else None
    total = int(m.group(2)) if m.group(2) != "*" else None
    return start, total


def _dl_meta_path(tmp: Path) -> Path:
    return tmp.with_name(tmp.name + ".meta")


def _dl_discard(tmp: Path):
    for p in (tmp, _dl_meta_path(tmp)):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _download_once(d: dict, tmp: Path) -> str:
    """One HTTP pass. Returns "complete" when tmp holds the whole file as far as the
    server is concerned, or "restart" when the partial file cannot be trusted and must be
    fetched again from byte 0. A resume is only appended to when the server confirms the
    same object (If-Range on the stored ETag) and the range starts exactly where the
    partial file ends; otherwise a changed upstream file would be stitched into it."""
    meta_path = _dl_meta_path(tmp)
    resume_from = tmp.stat().st_size if tmp.exists() else 0
    meta = _read_json(meta_path, {}) if resume_from > 0 else {}
    if not isinstance(meta, dict):
        meta = {}
    d["done"] = resume_from
    headers = dict(_hf_headers())
    if resume_from > 0:
        headers["Range"] = f"bytes={resume_from}-"
        validator = str(meta.get("etag") or "")
        if validator and not validator.startswith("W/"):  # If-Range needs a strong validator
            headers["If-Range"] = validator
    with httpx.stream("GET", d["url"], headers=headers, follow_redirects=True,
                      timeout=httpx.Timeout(30, read=120)) as r:
        if r.status_code == 416:
            if d["cancel"]:
                raise RuntimeError("paused")
            _, total = _content_range(r.headers.get("content-range"))
            total = total or int(meta.get("total") or 0) or int(d.get("total") or 0)
            if resume_from > 0 and total and resume_from == total:
                d["total"] = total
                return "complete"
            return "restart"
        r.raise_for_status()
        etag = r.headers.get("etag") or ""
        linked = r.headers.get("x-linked-etag") or next(
            (h.headers.get("x-linked-etag") for h in (getattr(r, "history", None) or [])
             if h.headers.get("x-linked-etag")), "")
        cl = int(r.headers.get("content-length") or 0)
        if r.status_code == 206 and resume_from > 0:
            start, total = _content_range(r.headers.get("content-range"))
            if start != resume_from:
                return "restart"
            if total is None and cl:
                total = resume_from + cl
            known = int(meta.get("total") or 0)
            if known and total and known != total:
                return "restart"
            if meta.get("etag") and etag and etag != meta["etag"]:
                return "restart"
            if not meta and total and d.get("total") and int(d["total"]) != total:
                return "restart"  # legacy .part with no sidecar: at least the size must agree
            mode = "ab"
        else:
            if r.status_code == 206:
                start, total = _content_range(r.headers.get("content-range"))
                if start not in (None, 0):
                    return "restart"
            else:
                total = cl or None
            d["done"] = 0
            mode = "wb"
        d["total"] = total or d["total"]
        _write_json(meta_path, {"etag": etag or meta.get("etag", ""), "x_linked_etag": linked,
                                "total": int(d["total"] or 0), "url": d["url"]})
        with open(tmp, mode) as fh:
            for chunk in r.iter_bytes(1 << 20):
                if d["cancel"]:
                    raise RuntimeError("paused")
                fh.write(chunk)
                d["done"] = fh.tell()
    return "complete"


def _download_worker(did: str):
    with _dl_lock:
        d = DOWNLOADS.get(did)
    if d is None:          # cancelled and dropped before we got scheduled
        return
    d["status"] = "downloading"
    dest = Path(d["dest"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        for attempt in range(2):
            if _download_once(d, tmp) == "complete":
                break
            _dl_discard(tmp)   # upstream changed or the range was off: start over from 0
        else:
            raise RuntimeError("server range responses do not match the partial file; retry later")
        if d["cancel"]:
            # All chunks arrived before the cancel landed; don't publish a file the
            # user just cancelled.
            raise RuntimeError("paused")
        size = tmp.stat().st_size
        total = int(d.get("total") or 0)
        if total and size != total:
            if size > total:
                _dl_discard(tmp)
            raise RuntimeError(f"size mismatch: have {size} of {total} bytes; not publishing")
        os.replace(tmp, dest)
        _dl_discard(tmp)       # drops the .part.meta sidecar
        d["status"] = "done"
        _avalon_target_invalidate()
        _model_cache.clear()
        MGR.log(f"pulled {dest.name}")
        notify.send("download_done", "Download finished", f"{d.get('repo')}: {dest.name}")
    except Exception as e:
        cancelled = bool(d["cancel"])
        if cancelled:
            d["status"] = "paused"
            # A cancel that arrives while this thread holds the .part open is deferred
            # to here: unlinking from the request thread would leave the worker writing
            # to an unlinked inode and then failing its rename.
            if d.get("delete_part"):
                _dl_discard(tmp)
                with _dl_lock:
                    DOWNLOADS.pop(did, None)
        else:
            d["status"] = "error"
            d["error"] = str(e)[:300]
            notify.send("download_failed", "Download failed", f"{d.get('repo')}: {dest.name}: {d['error']}")

class PullBody(BaseModel):
    repo: str
    files: list[str]
    sizes: dict[str, int] = {}

def pull_dir(repo: str) -> Path:
    """Where files pulled from this repo go (subfolders are flattened)."""
    return Path(CFG["model_dirs"][0]).expanduser() / "hf-pulls" / re.sub(r"[^A-Za-z0-9._-]+", "_", repo)

@router.post("/api/hf/pull")
def api_hf_pull(b: PullBody):
    root_dir = Path(CFG["model_dirs"][0]).expanduser()
    root_dir.mkdir(parents=True, exist_ok=True)
    try:
        free_b = shutil.disk_usage(str(root_dir)).free
        need_b = sum(int(b.sizes.get(f, 0) or 0) for f in b.files)
        if need_b > 0 and need_b + 512 * 1024**2 > free_b:
            raise HTTPException(400, f"Insufficient disk space: {human_size(need_b)} required, only {human_size(free_b)} free on {root_dir}")
    except HTTPException:
        raise
    except Exception:
        pass
    started = []
    for f in b.files:
        fname = f.split("/")[-1]
        if not fname.lower().endswith(".gguf"):
            continue
        dest = pull_dir(b.repo) / fname
        did = f"{b.repo}:{fname}"
        part = dest.with_suffix(dest.suffix + ".part")
        done_b = part.stat().st_size if part.exists() else 0
        with _dl_lock:
            existing = DOWNLOADS.get(did)
            if existing and _dl_live(existing):
                # did is derived from repo+file, so one did is always one dest: attach to
                # the running job rather than racing a second writer onto the same .part.
                started.append(did)
                continue
            job = {"id": did, "repo": b.repo, "file": fname, "path": f,
                   "url": f"https://huggingface.co/{b.repo}/resolve/main/{f}",
                   "dest": str(dest), "done": done_b, "total": int(b.sizes.get(f, 0) or 0),
                   "status": "queued", "cancel": False, "delete_part": False, "error": ""}
            t = threading.Thread(target=_download_worker, args=(did,), daemon=True)
            job["_thread"] = t
            DOWNLOADS[did] = job
        t.start()
        started.append(did)
    if not started:
        raise HTTPException(400, "no .gguf files in selection")
    return {"started": started}

@router.get("/api/downloads")
def api_downloads():
    with _dl_lock:
        jobs = list(DOWNLOADS.values())
    # _thread is bookkeeping, not API surface (a Thread is not JSON-serialisable).
    return sorted(({k: v for k, v in d.items() if k != "_thread"} for d in jobs),
                  key=lambda d: d["id"])

class CancelBody(BaseModel):
    id: str
    delete_part: bool = False

@router.post("/api/downloads/cancel")
def api_cancel(b: CancelBody):
    with _dl_lock:
        d = DOWNLOADS.get(b.id)
        if not d:
            raise HTTPException(404)
        d["cancel"] = True
        d["delete_part"] = bool(b.delete_part)
        live = _dl_live(d)
        if b.delete_part and not live:
            # No worker holds the file open, so unlink and forget it here. A live worker
            # does that itself once its handle closes.
            _dl_discard(Path(d["dest"] + ".part"))
            DOWNLOADS.pop(b.id, None)
    return {"ok": True, "deferred_to_worker": live}

@router.post("/api/downloads/resume")
def api_resume(b: CancelBody):
    t = None
    with _dl_lock:
        d = DOWNLOADS.get(b.id)
        if not d:
            raise HTTPException(404)
        # Clear cancel first: a live worker re-reads it per chunk, so resuming a running
        # download is just that. The old code returned early on status=="downloading"
        # without clearing it, leaving the job stuck showing "downloading".
        d["cancel"] = False
        d["delete_part"] = False
        d["error"] = ""
        live = _dl_live(d)
        if not live:
            d["status"] = "queued"
            t = threading.Thread(target=_download_worker, args=(b.id,), daemon=True)
            d["_thread"] = t
    if t is not None:
        t.start()
    return {"ok": True, "resumed_live": live}
