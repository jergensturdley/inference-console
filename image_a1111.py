"""A1111-style image backends for the Images tab: AUTOMATIC1111, Forge (incl. Forge Neo/reForge)
and SD.Next, through their shared `/sdapi/v1` API.

There are no workflows on these servers, so the panel offers one built-in "Text to image"
form (prompt, negative, size, steps, CFG, sampler, scheduler, seed, batch, checkpoint and an
optional hires pass). The API is synchronous and the server runs one job at a time, so each
host gets a small panel-side queue: one worker thread posts `txt2img`, a second polls
`/sdapi/v1/progress` for step counts and the live preview while it runs. Finished images are
written under APP_DIR/image_outputs/<host id>/ and served from there.

Endpoints used (modules/api/api.py):
  GET  /sdapi/v1/options, /sd-models, /samplers, /schedulers (newer builds), /upscalers, /memory
  GET  /sdapi/v1/progress?skip_current_image=false
  POST /sdapi/v1/txt2img, /sdapi/v1/interrupt, /sdapi/v1/unload-checkpoint
Optional HTTP basic auth (`--api-auth user:pass`) via the host's `auth` setting.
"""
from __future__ import annotations

import base64
import binascii
import json
import re
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import httpx
from fastapi import HTTPException

KIND = "a1111"
LABEL = "A1111 / Forge / SD.Next"
PROBE_TIMEOUT = 3.0
API_TIMEOUT = 30.0
GEN_TIMEOUT = 3600.0
PROGRESS_EVERY = 1.0
KEEP_FILES = 400
KEEP_JOBS = 200
SEED_MAX_32 = 2**32 - 1
WORKFLOW_ID = "builtin:txt2img"
JOB_RE = re.compile(r"^a1-[0-9a-f]{12}$")
FILE_RE = re.compile(r"^a1-[0-9a-f]{12}_\d{1,3}\.png$")

# Test seam: an httpx transport for every request.
_transport: httpx.BaseTransport | None = None

_lock = threading.RLock()
_runners: dict[str, "Runner"] = {}
_data_dir: Path | None = None


def setup(data_dir: Path):
    global _data_dir
    _data_dir = Path(data_dir)


# ---------------------------------------------------------------- HTTP
def _auth(h: dict):
    a = h.get("auth") or ""
    if ":" in a:
        u, p = a.split(":", 1)
        return httpx.BasicAuth(u, p)
    return None


def _req(h: dict, method: str, path: str, *, timeout: float = API_TIMEOUT, **kw) -> httpx.Response:
    try:
        with httpx.Client(timeout=timeout, transport=_transport, follow_redirects=False, auth=_auth(h)) as c:
            return c.request(method, h["base_url"] + path, **kw)
    except httpx.TimeoutException as e:
        raise HTTPException(502, f"{h['name']}: timed out") from e
    except httpx.HTTPError as e:
        raise HTTPException(502, f"{h['name']}: {str(e)[:200] or type(e).__name__}") from e


def _json(h: dict, method: str, path: str, **kw):
    r = _req(h, method, path, **kw)
    if r.status_code == 401:
        raise HTTPException(502, f"{h['name']}: unauthorized (check the API user:password)")
    if r.status_code >= 400:
        raise HTTPException(502, f"{h['name']}: {method} {path} -> HTTP {r.status_code}: {r.text[:300]}")
    try:
        return r.json()
    except ValueError as e:
        raise HTTPException(502, f"{h['name']}: {path} returned non-JSON") from e


def probe(h: dict) -> dict:
    """Health snapshot (never raises): current checkpoint, VRAM, whether a job is running."""
    t0 = time.monotonic()
    out: dict = {"reachable": False}
    try:
        with httpx.Client(timeout=PROBE_TIMEOUT, transport=_transport, auth=_auth(h)) as c:
            r = c.get(h["base_url"] + "/sdapi/v1/options")
            out["latency_ms"] = int((time.monotonic() - t0) * 1000)
            if r.status_code == 401:
                out["error"] = "unauthorized (check the API user:password)"
                return out
            if r.status_code != 200:
                out["error"] = f"/sdapi/v1/options HTTP {r.status_code} (start the server with --api)"
                return out
            opts = r.json()
            out.update(reachable=True, version="sdapi", checkpoint=opts.get("sd_model_checkpoint"))
            try:
                mem = c.get(h["base_url"] + "/sdapi/v1/memory").json()
                cuda = (mem.get("cuda") or {}).get("system") or {}
                if cuda.get("total"):
                    out["devices"] = [{"name": "GPU", "vram_total": cuda.get("total"), "vram_free": cuda.get("free")}]
                ram = mem.get("ram") or {}
                out["ram_total"], out["ram_free"] = ram.get("total"), ram.get("free")
            except (httpx.HTTPError, ValueError, AttributeError):
                pass
            try:
                st = (c.get(h["base_url"] + "/sdapi/v1/progress?skip_current_image=true").json() or {}).get("state") or {}
                out["queue_running"] = 1 if st.get("job_count", 0) > 0 else 0
            except (httpx.HTTPError, ValueError, AttributeError):
                pass
    except (httpx.HTTPError, ValueError) as e:
        out["error"] = "timed out" if isinstance(e, httpx.TimeoutException) else (str(e)[:200] or type(e).__name__)
    r = runner(h, create=False)
    if r is not None and out.get("reachable"):
        out["queue_pending"] = r.pending_count()
    return out


# ---------------------------------------------------------------- form
def _names(items, key="name"):
    return [x.get(key) for x in items if isinstance(x, dict) and x.get(key)] if isinstance(items, list) else []


def form(h: dict) -> tuple[dict, list[dict]]:
    """(pseudo API prompt, fields) for the built-in txt2img form. The prompt is
    {"p": {"class_type": "txt2img", "inputs": {...}}} so the shared form code applies."""
    opts = _json(h, "GET", "/sdapi/v1/options")
    models = _names(_json(h, "GET", "/sdapi/v1/sd-models"), "title")
    samplers = _names(_json(h, "GET", "/sdapi/v1/samplers"))
    try:
        schedulers = _names(_json(h, "GET", "/sdapi/v1/schedulers"))
    except HTTPException:
        schedulers = []        # A1111 < 1.9
    try:
        upscalers = _names(_json(h, "GET", "/sdapi/v1/upscalers"))
    except HTTPException:
        upscalers = []
    ckpt = opts.get("sd_model_checkpoint") or (models[0] if models else "")
    sampler = next((s for s in ("Euler a", "DPM++ 2M", "Euler") if s in samplers), samplers[0] if samplers else "Euler a")
    inputs = {"prompt": "", "negative_prompt": "", "width": 1024, "height": 1024, "batch_size": 1,
              "steps": 25, "seed": -1, "cfg_scale": 6.0, "sampler_name": sampler,
              "checkpoint": ckpt, "enable_hr": False, "hr_scale": 1.5, "denoising_strength": 0.45}
    if schedulers:      # A1111 accepts the scheduler's name or label
        inputs["scheduler"] = next((x for x in schedulers if x.lower() == "automatic"), schedulers[0])
    if upscalers:
        inputs["hr_upscaler"] = "Latent" if "Latent" in upscalers else upscalers[0]
    api = {"p": {"class_type": "txt2img", "inputs": inputs, "_meta": {"title": "txt2img"}}}

    def f(name, typ, group, label, **kw):
        d = {"key": f"p.{name}", "node": "p", "input": name, "node_title": "txt2img", "class_type": "txt2img",
             "value": inputs[name], "type": typ, "group": group, "label": label}
        d.update(kw)
        return d
    flds = [
        f("prompt", "text", "prompt", "Prompt", role="positive"),
        f("negative_prompt", "text", "prompt", "Negative prompt", role="negative"),
        f("width", "int", "main", "Width", min=64, max=4096, step=8),
        f("height", "int", "main", "Height", min=64, max=4096, step=8),
        f("batch_size", "int", "main", "Batch size", min=1, max=8),
        f("steps", "int", "main", "Steps", min=1, max=150),
        f("seed", "int", "main", "Seed", role="seed", min=-1, max=SEED_MAX_32),
        f("checkpoint", "combo", "model", "Checkpoint", choices=models),
        f("cfg_scale", "float", "advanced", "CFG scale", min=1.0, max=30.0, step=0.5),
        f("sampler_name", "combo", "advanced", "Sampler", choices=samplers),
    ]
    if schedulers:
        flds.append(f("scheduler", "combo", "advanced", "Scheduler", choices=schedulers))
    flds += [
        f("enable_hr", "bool", "other", "Hires fix"),
        f("hr_scale", "float", "other", "Hires upscale by", min=1.0, max=4.0, step=0.05),
        f("denoising_strength", "float", "other", "Hires denoising strength", min=0.0, max=1.0, step=0.01),
    ]
    if upscalers:
        flds.append(f("hr_upscaler", "combo", "other", "Hires upscaler", choices=upscalers))
    return api, flds


def payload(inputs: dict) -> dict:
    p = {k: v for k, v in inputs.items() if k != "checkpoint"}
    if not p.get("enable_hr"):
        for k in ("hr_scale", "denoising_strength", "hr_upscaler"):
            p.pop(k, None)
    if inputs.get("checkpoint"):
        p["override_settings"] = {"sd_model_checkpoint": inputs["checkpoint"]}
        p["override_settings_restore_afterwards"] = False
    p.update(n_iter=1, send_images=True, save_images=False)
    return p


# ---------------------------------------------------------------- jobs
def _out_dir(h: dict) -> Path:
    d = (_data_dir or Path(".")) / "image_outputs" / h["id"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _decode_b64(s: str) -> bytes | None:
    if not isinstance(s, str) or not s:
        return None
    if s.startswith("data:"):
        s = s.split(",", 1)[-1]
    try:
        return base64.b64decode(s, validate=False)
    except (binascii.Error, ValueError):
        return None


def _sniff(b: bytes) -> str:
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if b[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "image/webp"
    return ""


class Runner:
    """One job at a time against one A1111-style server."""

    def __init__(self, h: dict):
        self.h = dict(h)
        self.lock = threading.RLock()
        self.queue: deque[str] = deque()
        self.jobs: dict[str, dict] = {}
        self.running: str | None = None
        self.thread: threading.Thread | None = None

    def pending_count(self) -> int:
        with self.lock:
            return len(self.queue)

    def submit(self, inputs: dict) -> str:
        jid = "a1-" + uuid.uuid4().hex[:12]
        with self.lock:
            self._prune()
            self.jobs[jid] = {"state": "queued", "payload": payload(inputs), "outputs": [], "error": None,
                              "t0": None, "t1": None, "step": 0, "steps": int(inputs.get("steps") or 0),
                              "preview": None, "mime": None, "seq": 0, "cancel": False, "seed": inputs.get("seed")}
            self.queue.append(jid)
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._work, daemon=True, name="a1111-jobs")
                self.thread.start()
        return jid

    def _prune(self):
        done = [k for k, j in self.jobs.items() if j["state"] in ("done", "error", "cancelled")]
        for k in done[:max(0, len(self.jobs) - KEEP_JOBS)]:
            del self.jobs[k]

    def _work(self):
        while True:
            with self.lock:
                if not self.queue:
                    self.running = None
                    return
                jid = self.queue.popleft()
                job = self.jobs[jid]
                self.running = jid
                job["state"], job["t0"] = "running", time.monotonic()
            stop = threading.Event()
            poller = threading.Thread(target=self._poll_progress, args=(jid, stop), daemon=True, name="a1111-progress")
            poller.start()
            try:
                self._run(jid, job)
            finally:
                stop.set()
                with self.lock:
                    job["t1"] = time.monotonic()
                    job["preview"] = None

    def _run(self, jid: str, job: dict):
        try:
            r = _req(self.h, "POST", "/sdapi/v1/txt2img", json=job["payload"], timeout=GEN_TIMEOUT)
            if r.status_code >= 400:
                try:
                    detail = r.json()
                    msg = detail.get("detail") or detail.get("error") or detail.get("errors") or r.text
                except ValueError:
                    msg = r.text
                raise HTTPException(502, f"txt2img HTTP {r.status_code}: {str(msg)[:400]}")
            body = r.json()
        except HTTPException as e:
            with self.lock:
                job["state"] = "cancelled" if job["cancel"] else "error"
                job["error"] = None if job["cancel"] else str(e.detail)
            return
        imgs = [b for b in (_decode_b64(x) for x in body.get("images") or []) if b]
        p = job["payload"]
        want = int(p.get("batch_size") or 1) * int(p.get("n_iter") or 1)
        if len(imgs) == want + 1 and want > 1:
            imgs = imgs[1:]          # opts.return_grid puts the grid first
        try:
            info = json.loads(body.get("info") or "{}")
        except (TypeError, ValueError):
            info = {}
        out_dir = _out_dir(self.h)
        files = []
        for i, b in enumerate(imgs):
            name = f"{jid}_{i}.png"
            (out_dir / name).write_bytes(b)
            files.append({"node": "p", "filename": name, "subfolder": "", "type": "local", "kind": "images"})
        _prune_files(out_dir)
        with self.lock:
            job["outputs"] = files
            job["seed"] = info.get("seed", job["seed"])
            if job["cancel"]:
                job["state"] = "cancelled"
            elif files:
                job["state"] = "done"
            else:
                job["state"], job["error"] = "error", "the server returned no images"

    def _poll_progress(self, jid: str, stop: threading.Event):
        while not stop.wait(PROGRESS_EVERY):
            try:
                d = _json(self.h, "GET", "/sdapi/v1/progress?skip_current_image=false", timeout=10.0)
            except HTTPException:
                continue
            st = d.get("state") or {}
            img = _decode_b64(d.get("current_image") or "")
            with self.lock:
                job = self.jobs.get(jid)
                if job is None or job["state"] != "running":
                    return
                if st.get("sampling_steps"):
                    job["step"], job["steps"] = int(st.get("sampling_step") or 0), int(st["sampling_steps"])
                job["eta"] = d.get("eta_relative")
                if img and _sniff(img):
                    job["preview"], job["mime"] = img, _sniff(img)
                    job["seq"] += 1

    def status(self, jid: str) -> dict:
        with self.lock:
            job = self.jobs.get(jid)
            if job is None:
                return {"state": "unknown", "outputs": []}
            out = {"state": job["state"], "outputs": list(job["outputs"])}
            if job["error"]:
                out["error"] = job["error"]
            if job["t0"] and job["t1"]:
                out["secs"] = round(job["t1"] - job["t0"], 1)
            if job["state"] == "queued":
                out["position"] = list(self.queue).index(jid) + 1 + (1 if self.running else 0)
            if job["state"] == "running":
                out["progress"] = {"step": job["step"], "steps": job["steps"], "node": "p", "node_class": "txt2img",
                                   "preview_seq": job["seq"], "live": True}
                if isinstance(job.get("eta"), (int, float)):
                    out["progress"]["eta"] = round(job["eta"], 1)
            return out

    def preview(self, jid: str):
        with self.lock:
            job = self.jobs.get(jid)
            return (job["preview"], job["mime"]) if job and job["preview"] else None

    def cancel(self, jid: str | None) -> bool:
        with self.lock:
            if jid and jid in self.queue:
                self.queue.remove(jid)
                self.jobs[jid]["state"] = "cancelled"
                return True
            target = jid or self.running
            if target is None or target != self.running:
                return False
            self.jobs[target]["cancel"] = True
        _req(self.h, "POST", "/sdapi/v1/interrupt")
        return True


def _prune_files(d: Path):
    files = sorted(d.glob("a1-*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files[KEEP_FILES:]:
        try:
            p.unlink()
        except OSError:
            pass


def runner(h: dict, create: bool = True) -> Runner | None:
    key = h["id"] + "|" + h["base_url"]
    with _lock:
        r = _runners.get(key)
        if r is None and create:
            r = _runners[key] = Runner(h)
        elif r is not None:
            r.h = dict(h)      # pick up auth/name edits
        return r


def submit(h: dict, api: dict) -> dict:
    r = runner(h)
    assert r is not None
    return {"prompt_id": r.submit(dict(api["p"]["inputs"])), "live": True}


def job_status(h: dict, jid: str) -> dict:
    r = runner(h, create=False)
    return r.status(jid) if r else {"state": "unknown", "outputs": []}


def preview(h: dict, jid: str):
    r = runner(h, create=False)
    return r.preview(jid) if r else None


def interrupt(h: dict, jid: str | None) -> bool:
    r = runner(h, create=False)
    if r is not None and r.cancel(jid):
        return True
    _req(h, "POST", "/sdapi/v1/interrupt")    # not ours (started in the web UI): interrupt anyway
    return True


def free(h: dict):
    r = _req(h, "POST", "/sdapi/v1/unload-checkpoint")
    if r.status_code >= 400:
        raise HTTPException(502, f"{h['name']}: unload-checkpoint HTTP {r.status_code}")


def models(h: dict) -> dict:
    return {"checkpoints": _names(_json(h, "GET", "/sdapi/v1/sd-models"), "title")}


def history(h: dict, limit: int) -> list[dict]:
    d = _out_dir(h)
    files = sorted(d.glob("a1-*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    items: dict[str, dict] = {}
    for p in files:
        jid = p.name.split("_", 1)[0]
        it = items.setdefault(jid, {"prompt_id": jid, "status": "success", "ts": int(p.stat().st_mtime * 1000), "outputs": []})
        it["outputs"].append({"node": "p", "filename": p.name, "subfolder": "", "type": "local", "kind": "images"})
        if len(items) > limit:
            items.pop(jid)
            break
    return list(items.values())[:limit]


def view(h: dict, filename: str) -> tuple[bytes, str]:
    if not FILE_RE.match(filename):
        raise HTTPException(400, "invalid file reference")
    p = _out_dir(h) / filename
    if not p.is_file():
        raise HTTPException(404, "not found")
    return p.read_bytes(), "image/png"
