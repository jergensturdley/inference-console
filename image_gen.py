"""Image generation over ComfyUI (Images tab).

Drives ComfyUI servers (local or over the tailnet) through their HTTP API: health and queue,
model lists, saved workflows, a form view of any workflow's key inputs, generation, output
proxying, cancel and VRAM release. Workflows are authored in ComfyUI; the panel lists them,
shows their inputs as a plain form, and runs them. "Open in ComfyUI" links out for editing.

Config lives in CFG["image_gen"] (config.json is 0600):

    {"hosts": [{"id", "name", "base_url", "enabled": bool}]}

Workflow sources:
  user:<path>    saved in ComfyUI (GET /api/userdata?dir=workflows), UI format
  panel:<name>   imported into the panel (APP_DIR/image_workflows/<name>.json),
                 UI format or ComfyUI "Export (API)" format

ComfyUI endpoints used (server.py):
  GET  /system_stats, /queue, /object_info, /models, /models/<folder>
  GET  /api/userdata?dir=workflows&recurse=true, /api/userdata/<url-encoded path>
  POST /prompt {prompt, client_id} -> {prompt_id, number, node_errors}
  GET  /history/<id>, /history?max_items=N, /view?filename=&subfolder=&type=
  POST /upload/image (multipart), /interrupt, /queue {delete:[ids]}, /free

The panel wires this module up with `setup(...)` and mounts `router`.
"""
from __future__ import annotations

import copy
import json
import random
import re
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

CFG_KEY = "image_gen"
PROBE_TIMEOUT = 3.0
API_TIMEOUT = 30.0
OBJECT_INFO_TTL = 300.0
MAX_UPLOAD = 32 * 1024 * 1024
MAX_IMPORT = 4 * 1024 * 1024
MAX_RUNS = 8
SEED_MAX = 2**50                       # ComfyUI accepts up to 2**64-1; keep it JS-number safe

ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.()+-]{0,95}$")
# ComfyUI file names and subfolders as they come back in /history outputs
FILE_RE = re.compile(r"^[^/\\\x00]{1,255}$")
SUBFOLDER_RE = re.compile(r"^(?!.*\.\.)[^\\\x00]{0,255}$")
VIEW_TYPES = ("output", "temp", "input")
MODEL_FOLDERS = ("checkpoints", "diffusion_models", "loras", "vae", "text_encoders")

# Frontend-only node types: never sent to the server.
VIRTUAL_NODES = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}
MODE_MUTED, MODE_BYPASS = 2, 4

# Test seam: an httpx transport for every ComfyUI request.
_transport: httpx.BaseTransport | None = None

_lock = threading.RLock()
_info_cache: dict[str, tuple[float, dict]] = {}


class _Deps:
    get_cfg = staticmethod(lambda: {})
    save_cfg = staticmethod(lambda: None)
    data_dir: Path | None = None
    atomic_write = None


DEPS = _Deps()


def setup(*, get_cfg, save_cfg, data_dir: Path, atomic_write=None):
    DEPS.get_cfg = get_cfg
    DEPS.save_cfg = save_cfg
    DEPS.data_dir = Path(data_dir)
    DEPS.atomic_write = atomic_write


# ---------------------------------------------------------------- config
def _section() -> dict:
    cfg = DEPS.get_cfg()
    sec = cfg.get(CFG_KEY)
    if not isinstance(sec, dict):
        sec = {}
    return sec


def _norm_host(h: dict) -> dict:
    return {
        "id": str(h.get("id") or ""),
        "name": str(h.get("name") or h.get("id") or ""),
        "base_url": str(h.get("base_url") or ""),
        "kind": "comfyui",
        "enabled": h.get("enabled", True) is not False,
    }


def hosts() -> list[dict]:
    raw = _section().get("hosts")
    return [_norm_host(h) for h in raw if isinstance(h, dict) and h.get("id")] if isinstance(raw, list) else []


def get_host(host_id: str) -> dict | None:
    return next((h for h in hosts() if h["id"] == host_id), None)


def _host_or_404(host_id: str) -> dict:
    h = get_host(host_id)
    if not h:
        raise HTTPException(404, "unknown image host")
    return h


def norm_base_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        raise HTTPException(400, "base_url is required")
    if "://" not in url:
        url = "http://" + url
    p = urlsplit(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise HTTPException(400, "base_url must be an http(s) URL with a host")
    if p.username or p.password:
        raise HTTPException(400, "base_url must not carry credentials")
    return urlunsplit((p.scheme, p.netloc, p.path.rstrip("/"), "", ""))


def _new_id(name: str, base_url: str) -> str:
    seed = re.sub(r"[^a-z0-9]+", "-", (name or urlsplit(base_url).hostname or "comfy").lower()).strip("-")[:30] or "comfy"
    taken = {h["id"] for h in hosts()}
    cand, n = seed, 2
    while cand in taken or not ID_RE.match(cand):
        cand = f"{seed}-{n}"[:40]
        n += 1
    return cand


def _store_hosts(items: list[dict]):
    cfg = DEPS.get_cfg()
    sec = cfg.get(CFG_KEY)
    if not isinstance(sec, dict):
        sec = {}
    sec["hosts"] = items
    cfg[CFG_KEY] = sec
    DEPS.save_cfg()


# ---------------------------------------------------------------- HTTP to ComfyUI
def _client(timeout: float = API_TIMEOUT) -> httpx.Client:
    return httpx.Client(timeout=timeout, transport=_transport, follow_redirects=False)


def _err(e: Exception) -> str:
    if isinstance(e, httpx.TimeoutException):
        return "timed out"
    if isinstance(e, httpx.ConnectError):
        return "connection refused or host unreachable"
    return str(e)[:300] or type(e).__name__


def _req(h: dict, method: str, path: str, *, timeout: float = API_TIMEOUT, **kw) -> httpx.Response:
    try:
        with _client(timeout) as c:
            return c.request(method, h["base_url"] + path, **kw)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"{h['name']}: {_err(e)}") from e


def _json(h: dict, method: str, path: str, **kw):
    r = _req(h, method, path, **kw)
    if r.status_code >= 400:
        raise HTTPException(502, f"{h['name']}: {method} {path.split('?')[0]} -> HTTP {r.status_code}: {r.text[:300]}")
    try:
        return r.json()
    except ValueError as e:
        raise HTTPException(502, f"{h['name']}: {path.split('?')[0]} returned non-JSON") from e


def probe(base_url: str) -> dict:
    """Health snapshot: version, devices (VRAM), queue depth. Never raises."""
    t0 = time.monotonic()
    out: dict = {"reachable": False}
    try:
        with _client(PROBE_TIMEOUT) as c:
            r = c.get(base_url + "/system_stats")
            out["latency_ms"] = int((time.monotonic() - t0) * 1000)
            if r.status_code != 200:
                out["error"] = f"/system_stats HTTP {r.status_code} (is this a ComfyUI server?)"
                return out
            st = r.json()
            sysinfo = st.get("system") or {}
            out.update(reachable=True, version=sysinfo.get("comfyui_version"),
                       python=sysinfo.get("python_version", "").split(" ")[0] or None,
                       torch=sysinfo.get("pytorch_version"),
                       ram_total=sysinfo.get("ram_total"), ram_free=sysinfo.get("ram_free"),
                       devices=[{"name": d.get("name"), "vram_total": d.get("vram_total"),
                                 "vram_free": d.get("vram_free")} for d in st.get("devices") or []])
            try:
                q = c.get(base_url + "/queue").json()
                out["queue_running"] = len(q.get("queue_running") or [])
                out["queue_pending"] = len(q.get("queue_pending") or [])
            except (httpx.HTTPError, ValueError, AttributeError):
                pass
    except (httpx.HTTPError, ValueError) as e:
        out["error"] = _err(e)
    return out


def object_info(h: dict, refresh: bool = False) -> dict:
    """Node schemas, cached per host (the payload is several MB)."""
    key = h["base_url"]
    with _lock:
        hit = _info_cache.get(key)
        if hit and not refresh and time.monotonic() - hit[0] < OBJECT_INFO_TTL:
            return hit[1]
    info = _json(h, "GET", "/object_info", timeout=60.0)
    if not isinstance(info, dict):
        raise HTTPException(502, f"{h['name']}: /object_info is not an object")
    with _lock:
        _info_cache[key] = (time.monotonic(), info)
    return info


# ---------------------------------------------------------------- UI graph -> API prompt
class ConvertError(ValueError):
    pass


def is_api_format(wf) -> bool:
    return isinstance(wf, dict) and bool(wf) and "nodes" not in wf and all(
        isinstance(v, dict) and "class_type" in v for v in wf.values())


def _spec_order(spec: dict) -> list[tuple[str, list]]:
    inp = spec.get("input") or {}
    order = spec.get("input_order") or {s: list((inp.get(s) or {}).keys()) for s in ("required", "optional")}
    out = []
    for sect in ("required", "optional"):
        for name in order.get(sect) or []:
            cfg = (inp.get(sect) or {}).get(name)
            if cfg is not None:
                out.append((name, cfg))
    return out


def _is_widget(cfg) -> bool:
    typ = cfg[0] if isinstance(cfg, (list, tuple)) and cfg else cfg
    return isinstance(typ, list) or typ in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")


def _opts(cfg) -> dict:
    return cfg[1] if isinstance(cfg, (list, tuple)) and len(cfg) > 1 and isinstance(cfg[1], dict) else {}


def ui_to_api(ui: dict, info: dict) -> dict:
    """Convert a ComfyUI UI-format workflow (the editor's save format) to an API prompt.

    Handles muted and bypassed nodes, Reroute chains, legacy PrimitiveNode widgets, notes and
    widgets converted to inputs. Subgraphs are refused with a clear message.
    """
    if not isinstance(ui, dict) or not isinstance(ui.get("nodes"), list):
        raise ConvertError("not a ComfyUI workflow (no nodes list)")
    subgraphs = {sg.get("id") for sg in (ui.get("definitions") or {}).get("subgraphs") or []}
    nodes = {n["id"]: n for n in ui["nodes"] if isinstance(n, dict) and "id" in n}
    if subgraphs and any(n.get("type") in subgraphs for n in nodes.values()):
        raise ConvertError("this workflow uses subgraphs, which the panel cannot flatten yet. "
                           "In ComfyUI use Workflow > Export (API) and import that file here.")
    links: dict = {}
    for l in ui.get("links") or []:
        if isinstance(l, list) and len(l) >= 5:
            links[l[0]] = (l[1], l[2])                       # id -> (src node, src slot)
        elif isinstance(l, dict) and "id" in l:
            links[l["id"]] = (l.get("origin_id"), l.get("origin_slot"))

    def resolve(link_id, depth=0):
        """(src node id, slot) after skipping reroutes and bypassed nodes; None = no source."""
        if link_id is None or depth > 64 or link_id not in links:
            return None
        src_id, slot = links[link_id]
        src = nodes.get(src_id)
        if src is None:
            return None
        if src.get("type") == "Reroute":
            ins = src.get("inputs") or []
            return resolve(ins[0].get("link") if ins else None, depth + 1)
        if src.get("type") == "PrimitiveNode":
            return "primitive"
        if src.get("mode") == MODE_BYPASS:
            outs = src.get("outputs") or []
            typ = outs[slot].get("type") if slot < len(outs) else None
            for i in src.get("inputs") or []:
                if i.get("type") == typ and i.get("link") is not None:
                    return resolve(i["link"], depth + 1)
            return None
        if src.get("mode") == MODE_MUTED:
            return None
        return (str(src_id), slot)

    api: dict = {}
    for nid, n in nodes.items():
        typ = n.get("type")
        if typ in VIRTUAL_NODES or n.get("mode") in (MODE_MUTED, MODE_BYPASS):
            continue
        spec = info.get(typ)
        if spec is None:
            raise ConvertError(f"node #{nid} '{typ}' is not installed on this ComfyUI server")
        linked = {i.get("name"): i.get("link") for i in n.get("inputs") or [] if i.get("link") is not None}
        wv = n.get("widgets_values")
        named = wv if isinstance(wv, dict) else None             # some custom nodes save a dict
        wv = [] if named is not None else list(wv or [])
        inputs: dict = {}
        for name, cfg in _spec_order(spec):
            widget = _is_widget(cfg)
            src = resolve(linked[name]) if name in linked else None
            if widget and named is None and wv:
                val = wv.pop(0)
                if _opts(cfg).get("control_after_generate") and wv and wv[0] in (
                        "fixed", "increment", "decrement", "randomize"):
                    wv.pop(0)
            elif named is not None and name in named:
                val = named[name]
            else:
                val = None
            if isinstance(src, tuple):
                inputs[name] = [src[0], src[1]]
            elif widget and val is not None:
                inputs[name] = val
        entry = {"class_type": typ, "inputs": inputs}
        if n.get("title"):
            entry["_meta"] = {"title": n["title"]}
        api[str(nid)] = entry
    if not api:
        raise ConvertError("the workflow has no runnable nodes")
    return api


# ---------------------------------------------------------------- form fields
SAMPLER_KEYS = ("seed", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")
SIZE_KEYS = ("width", "height", "batch_size")
MAIN_KEYS = {"seed", "noise_seed", "steps", "width", "height", "batch_size"}


def _neg_sources(api: dict) -> set[str]:
    """Node ids feeding any `negative` conditioning input (walks through conditioning nodes)."""
    out, stack = set(), []
    for node in api.values():
        v = node["inputs"].get("negative")
        if isinstance(v, list):
            stack.append(v[0])
    seen = set()
    while stack:
        nid = stack.pop()
        if nid in seen or nid not in api:
            continue
        seen.add(nid)
        out.add(nid)
        for k, v in api[nid]["inputs"].items():
            if isinstance(v, list) and k in ("conditioning", "conditioning_1", "conditioning_2", "text"):
                stack.append(v[0])
    return out


def _title(api: dict, nid: str) -> str:
    n = api[nid]
    return (n.get("_meta") or {}).get("title") or n["class_type"]


def fields(api: dict, info: dict) -> list[dict]:
    """Editable inputs of an API prompt, grouped for a plain form.

    group: prompt (text), main (seed/steps/size), model (model files and LoRA strengths),
    image (LoadImage), advanced (other sampler knobs), other (every remaining widget).
    """
    negs = _neg_sources(api)
    out: list[dict] = []
    for nid in sorted(api, key=lambda k: (int(k) if k.isdigit() else 10**9, k)):
        node = api[nid]
        spec = info.get(node["class_type"]) or {}
        specs = dict(_spec_order(spec))
        for name, val in node["inputs"].items():
            if isinstance(val, list):
                continue
            cfg = specs.get(name)
            if cfg is None:
                continue
            typ = cfg[0] if isinstance(cfg, (list, tuple)) and cfg else cfg
            o = _opts(cfg)
            f = {"key": f"{nid}.{name}", "node": nid, "input": name, "node_title": _title(api, nid),
                 "class_type": node["class_type"], "value": val}
            if isinstance(typ, list) or typ == "COMBO":
                f["type"] = "combo"
                f["choices"] = typ if isinstance(typ, list) else (o.get("options") or [])
            elif typ == "STRING":
                f["type"] = "text" if o.get("multiline") else "string"
            elif typ in ("INT", "FLOAT"):
                f["type"] = typ.lower()
                for k in ("min", "max", "step", "round"):
                    if k in o:
                        f[k] = o[k]
            elif typ == "BOOLEAN":
                f["type"] = "bool"
            else:
                continue
            if node["class_type"] == "LoadImage" and name == "image":
                f["group"], f["label"], f["type"] = "image", _title(api, nid), "image"
            elif f["type"] == "text":
                neg = nid in negs
                f["group"] = "prompt"
                f["role"] = "negative" if neg else "positive"
                f["label"] = ("Negative prompt" if neg else "Prompt") if _title(api, nid) == node["class_type"] \
                    else _title(api, nid)
            elif name in MAIN_KEYS:
                f["group"] = "main"
                f["label"] = "Seed" if name in ("seed", "noise_seed") else name.replace("_", " ").capitalize()
                if name in ("seed", "noise_seed"):
                    f["role"] = "seed"
            elif name in SAMPLER_KEYS or name in ("shift", "guidance"):
                f["group"] = "advanced"
                f["label"] = f"{name.replace('_', ' ')} ({_title(api, nid)})"
            elif (name.endswith("_name") and f["type"] == "combo") or name.startswith("strength_"):
                f["group"] = "model"
                f["label"] = f"{_title(api, nid)} · {name.replace('_', ' ')}"
            else:
                f["group"] = "other"
                f["label"] = f"{_title(api, nid)} · {name.replace('_', ' ')}"
            out.append(f)
    # Several prompts with default titles: number them so the form stays readable.
    pos = [f for f in out if f.get("role") == "positive" and f["label"] == "Prompt"]
    if len(pos) > 1:
        for i, f in enumerate(pos[1:], 2):
            f["label"] = f"Prompt {i}"
    # Multi-pass graphs (hires fix, refiners) repeat seed/steps: qualify every repeat with its node.
    seen: dict[str, int] = {}
    for f in out:
        if f["group"] == "main":
            seen[f["label"]] = seen.get(f["label"], 0) + 1
    for f in out:
        if f["group"] == "main" and seen[f["label"]] > 1:
            f["label"] = f"{f['label']} ({f['node_title']})"
    return out


def apply_values(api: dict, values: dict, flds: list[dict]) -> dict:
    """Write form values into a copy of the prompt. Keys are '<node>.<input>'."""
    api = copy.deepcopy(api)
    by_key = {f["key"]: f for f in flds}
    for key, val in (values or {}).items():
        f = by_key.get(key)
        if f is None:
            raise HTTPException(400, f"unknown field {key}")
        t = f["type"]
        try:
            if t == "int":
                val = int(val)
            elif t == "float":
                val = float(val)
            elif t == "bool":
                val = bool(val)
            elif t in ("text", "string", "image"):
                val = str(val)
            elif t == "combo":
                if f.get("choices") and val not in f["choices"]:
                    raise HTTPException(400, f"{f['label']}: '{val}' is not available on this server")
        except (TypeError, ValueError) as e:
            raise HTTPException(400, f"{f['label']}: {e}") from e
        if t in ("int", "float"):
            if "min" in f and val < f["min"]:
                raise HTTPException(400, f"{f['label']}: below minimum {f['min']}")
            if "max" in f and val > f["max"]:
                raise HTTPException(400, f"{f['label']}: above maximum {f['max']}")
        api[f["node"]]["inputs"][f["input"]] = val
    return api


def _strip_meta(api: dict) -> dict:
    return {k: {"class_type": v["class_type"], "inputs": v["inputs"]} for k, v in api.items()}


# ---------------------------------------------------------------- workflow sources
def _wf_dir() -> Path:
    d = (DEPS.data_dir or Path(".")) / "image_workflows"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _panel_path(name: str) -> Path:
    if not NAME_RE.match(name or "") or ".." in name:
        raise HTTPException(400, "invalid workflow name")
    return _wf_dir() / f"{name}.json"


def list_workflows(h: dict) -> dict:
    user, err = [], None
    try:
        raw = _json(h, "GET", "/api/userdata?dir=workflows&recurse=true&split=false")
        user = sorted(p for p in raw if isinstance(p, str) and p.endswith(".json"))
    except HTTPException as e:
        err = e.detail
    panel = sorted(p.stem for p in _wf_dir().glob("*.json"))
    return {"user": [{"id": "user:" + p, "name": p[:-5]} for p in user],
            "panel": [{"id": "panel:" + p, "name": p} for p in panel],
            "user_error": err}


def load_workflow(h: dict, wf_id: str):
    src, _, name = (wf_id or "").partition(":")
    if src == "user":
        if not name.endswith(".json") or ".." in name or name.startswith("/"):
            raise HTTPException(400, "invalid workflow path")
        return _json(h, "GET", "/api/userdata/" + quote("workflows/" + name, safe=""))
    if src == "panel":
        p = _panel_path(name)
        if not p.exists():
            raise HTTPException(404, "workflow not found")
        return json.loads(p.read_text())
    raise HTTPException(400, "workflow id must start with user: or panel:")


def to_api(h: dict, wf) -> tuple[dict, dict]:
    info = object_info(h)
    if is_api_format(wf):
        api = copy.deepcopy(wf)
        missing = sorted({v["class_type"] for v in api.values() if v["class_type"] not in info})
        if missing:
            raise HTTPException(422, f"nodes not installed on {h['name']}: {', '.join(missing)}")
        return api, info
    try:
        return ui_to_api(wf, info), info
    except ConvertError as e:
        raise HTTPException(422, str(e)) from e


# ---------------------------------------------------------------- jobs
def _outputs(entry: dict) -> list[dict]:
    files = []
    for nid, out in (entry.get("outputs") or {}).items():
        for kind in ("images", "gifs", "videos"):
            for im in out.get(kind) or []:
                if isinstance(im, dict) and im.get("filename"):
                    files.append({"node": nid, "filename": im["filename"], "subfolder": im.get("subfolder") or "",
                                  "type": im.get("type") or "output", "kind": kind})
    return files


def job_status(h: dict, prompt_id: str) -> dict:
    hist = _json(h, "GET", f"/history/{quote(prompt_id, safe='')}")
    if isinstance(hist, dict) and prompt_id in hist:
        e = hist[prompt_id]
        st = e.get("status") or {}
        msgs = st.get("messages") or []
        err = next((m[1] for m in msgs if isinstance(m, list) and len(m) > 1 and m[0] == "execution_error"), None)
        times = [m[1].get("timestamp") for m in msgs if isinstance(m, list) and len(m) > 1
                 and isinstance(m[1], dict) and m[0] in ("execution_start", "execution_success", "execution_error")]
        times = [t for t in times if isinstance(t, (int, float))]
        state = "done" if st.get("status_str") == "success" else "error" if st.get("status_str") == "error" \
            else "done" if st.get("completed") else "running"
        out = {"state": state, "outputs": _outputs(e)}
        if len(times) >= 2:
            out["secs"] = round((max(times) - min(times)) / 1000, 1)
        if err:
            out["error"] = (f"{err.get('node_type', '')} #{err.get('node_id', '')}: "
                            f"{err.get('exception_message', '')}").strip()[:600]
        if state == "error" and not err:
            if any(m[0] == "execution_interrupted" for m in msgs if isinstance(m, list) and m):
                out["state"] = "cancelled"
            else:
                out["error"] = "failed"
        return out
    q = _json(h, "GET", "/queue")
    running = [x for x in q.get("queue_running") or [] if isinstance(x, list) and len(x) > 1]
    pending = sorted((x for x in q.get("queue_pending") or [] if isinstance(x, list) and len(x) > 1),
                     key=lambda x: x[0])
    if any(x[1] == prompt_id for x in running):
        return {"state": "running", "outputs": []}
    for i, x in enumerate(pending):
        if x[1] == prompt_id:
            return {"state": "queued", "position": i + 1 + len(running), "outputs": []}
    return {"state": "unknown", "outputs": []}


def submit(h: dict, api: dict) -> dict:
    r = _req(h, "POST", "/prompt", json={"prompt": _strip_meta(api), "client_id": "inference-console-" + uuid.uuid4().hex[:8]})
    try:
        body = r.json()
    except ValueError:
        body = {}
    if r.status_code >= 400:
        err = body.get("error") or {}
        lines = [err.get("message") or f"HTTP {r.status_code}"]
        if err.get("details"):
            lines.append(str(err["details"]))
        for nid, ne in (body.get("node_errors") or {}).items():
            for e in ne.get("errors") or []:
                lines.append(f"#{nid} {ne.get('class_type', '')}: {e.get('message', '')} {e.get('details', '')}".strip())
        raise HTTPException(422, "; ".join(x for x in lines if x)[:1200])
    if not body.get("prompt_id"):
        raise HTTPException(502, f"{h['name']}: /prompt returned no prompt_id")
    return {"prompt_id": body["prompt_id"], "number": body.get("number")}


# ---------------------------------------------------------------- API
router = APIRouter(prefix="/api/images", tags=["images"])


class HostBody(BaseModel):
    name: str | None = None
    base_url: str | None = None
    enabled: bool | None = None


class TestBody(BaseModel):
    base_url: str


class GenerateBody(BaseModel):
    workflow: str | None = None        # user:<path> | panel:<name>
    api: dict | None = None            # or an inline API prompt
    values: dict = {}
    runs: int = 1                      # queue N prompts
    randomize_seed: bool = False       # fresh seed per run (else seed+i for runs > 1)


class ImportBody(BaseModel):
    name: str
    workflow: dict


class FreeBody(BaseModel):
    unload_models: bool = True
    free_memory: bool = True


def public_host(h: dict, status: dict | None = None) -> dict:
    return {**h, "status": status}


@router.get("")
def api_list(probe_hosts: bool = True):
    hs = hosts()
    if not probe_hosts:
        return {"hosts": [public_host(h) for h in hs]}
    return {"hosts": [public_host(h, probe(h["base_url"]) if h["enabled"] else {"reachable": False, "disabled": True})
                      for h in hs]}


@router.post("")
def api_add(b: HostBody):
    url = norm_base_url(b.base_url or "")
    if any(h["base_url"] == url for h in hosts()):
        raise HTTPException(409, "that ComfyUI server is already added")
    name = (b.name or "").strip()[:64] or (urlsplit(url).hostname or "ComfyUI")
    h = {"id": _new_id(name, url), "name": name, "base_url": url, "enabled": b.enabled is not False}
    raw = [x for x in (_section().get("hosts") or []) if isinstance(x, dict)]
    _store_hosts(raw + [h])
    return public_host(_norm_host(h))


@router.put("/{host_id}")
def api_edit(host_id: str, b: HostBody):
    raw = [x for x in (_section().get("hosts") or []) if isinstance(x, dict)]
    cur = next((x for x in raw if x.get("id") == host_id), None)
    if cur is None:
        raise HTTPException(404, "unknown image host")
    if b.base_url is not None:
        url = norm_base_url(b.base_url)
        if any(h["base_url"] == url and h["id"] != host_id for h in hosts()):
            raise HTTPException(409, "that ComfyUI server is already added")
        cur["base_url"] = url
    if b.name is not None:
        cur["name"] = b.name.strip()[:64] or cur.get("name") or host_id
    if b.enabled is not None:
        cur["enabled"] = b.enabled
    _store_hosts(raw)
    return public_host(_norm_host(cur))


@router.delete("/{host_id}")
def api_delete(host_id: str):
    raw = [x for x in (_section().get("hosts") or []) if isinstance(x, dict)]
    if not any(x.get("id") == host_id for x in raw):
        raise HTTPException(404, "unknown image host")
    _store_hosts([x for x in raw if x.get("id") != host_id])
    return {"ok": True}


@router.post("/test")
def api_test(b: TestBody):
    return probe(norm_base_url(b.base_url))


@router.get("/{host_id}/models")
def api_models(host_id: str):
    h = _host_or_404(host_id)
    folders = _json(h, "GET", "/models")
    out = {}
    for f in MODEL_FOLDERS:
        if isinstance(folders, list) and f in folders:
            try:
                out[f] = _json(h, "GET", f"/models/{f}")
            except HTTPException:
                out[f] = []
    return out


@router.get("/{host_id}/workflows")
def api_workflows(host_id: str):
    return list_workflows(_host_or_404(host_id))


@router.get("/{host_id}/form")
def api_form(host_id: str, workflow: str, refresh: bool = False):
    h = _host_or_404(host_id)
    if refresh:
        object_info(h, refresh=True)
    api, info = to_api(h, load_workflow(h, workflow))
    return {"workflow": workflow, "fields": fields(api, info),
            "outputs": [k for k, v in api.items() if (info.get(v["class_type"]) or {}).get("output_node")]}


@router.post("/{host_id}/generate")
def api_generate(host_id: str, b: GenerateBody):
    h = _host_or_404(host_id)
    if not h["enabled"]:
        raise HTTPException(409, f"{h['name']} is disabled")
    if b.api is not None:
        api, info = to_api(h, b.api)
    elif b.workflow:
        api, info = to_api(h, load_workflow(h, b.workflow))
    else:
        raise HTTPException(400, "pass a workflow id or an api prompt")
    if not any((info.get(v["class_type"]) or {}).get("output_node") for v in api.values()):
        raise HTTPException(422, "the workflow has no output node (add a Save Image or Preview Image node)")
    flds = fields(api, info)
    api = apply_values(api, b.values, flds)
    runs = max(1, min(MAX_RUNS, int(b.runs or 1)))
    seeds = [f for f in flds if f.get("role") == "seed"]
    jobs = []
    for i in range(runs):
        cur = copy.deepcopy(api)
        fresh: dict = {}    # seeds that shared a value (hires pass 1 + 2) stay equal
        for f in seeds:
            base = int(cur[f["node"]]["inputs"][f["input"]])
            hi = min(int(f.get("max", SEED_MAX)), SEED_MAX)
            if b.randomize_seed:
                val = fresh.setdefault(base, random.randint(0, hi))
            else:
                val = (base + i) % (hi + 1)
            cur[f["node"]]["inputs"][f["input"]] = val
        res = submit(h, cur)
        res["seeds"] = {f["key"]: cur[f["node"]]["inputs"][f["input"]] for f in seeds}
        jobs.append(res)
    return {"jobs": jobs}


@router.get("/{host_id}/jobs/{prompt_id}")
def api_job(host_id: str, prompt_id: str):
    if not re.match(r"^[A-Za-z0-9-]{1,64}$", prompt_id):
        raise HTTPException(400, "invalid prompt id")
    return job_status(_host_or_404(host_id), prompt_id)


@router.get("/{host_id}/history")
def api_history(host_id: str, limit: int = 24):
    h = _host_or_404(host_id)
    hist = _json(h, "GET", f"/history?max_items={max(1, min(200, limit))}")
    items = []
    for pid, e in (hist or {}).items():
        outs = [o for o in _outputs(e) if o["type"] == "output" and o["kind"] == "images"]
        if not outs:
            continue
        st = e.get("status") or {}
        ts = max((m[1].get("timestamp", 0) for m in st.get("messages") or []
                  if isinstance(m, list) and len(m) > 1 and isinstance(m[1], dict)), default=0)
        items.append({"prompt_id": pid, "status": st.get("status_str"), "ts": ts, "outputs": outs})
    items.sort(key=lambda x: x["ts"], reverse=True)
    return {"items": items[:limit]}


@router.get("/{host_id}/view")
def api_view(host_id: str, filename: str, subfolder: str = "", type: str = "output"):
    h = _host_or_404(host_id)
    if not FILE_RE.match(filename) or filename in (".", "..") or not SUBFOLDER_RE.match(subfolder) \
            or subfolder.startswith("/") or type not in VIEW_TYPES:
        raise HTTPException(400, "invalid file reference")
    r = _req(h, "GET", "/view", params={"filename": filename, "subfolder": subfolder, "type": type}, timeout=60.0)
    if r.status_code != 200:
        raise HTTPException(404 if r.status_code == 404 else 502, f"{h['name']}: /view HTTP {r.status_code}")
    ctype = r.headers.get("content-type", "application/octet-stream")
    if not ctype.startswith(("image/", "video/")):
        ctype = "application/octet-stream"
    return Response(r.content, media_type=ctype, headers={
        "Cache-Control": "private, max-age=86400",
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(filename)}",
        "X-Content-Type-Options": "nosniff"})


@router.post("/{host_id}/upload")
async def api_upload(host_id: str, request: Request, filename: str):
    """Raw image body -> ComfyUI input/ (for LoadImage). Returns the stored name."""
    h = _host_or_404(host_id)
    if not FILE_RE.match(filename) or not re.search(r"\.(png|jpe?g|webp|gif|bmp)$", filename, re.I):
        raise HTTPException(400, "filename must be a png/jpg/webp/gif/bmp file name")
    data = await request.body()
    if not data:
        raise HTTPException(400, "empty upload")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "image too large (32 MB max)")
    ctype = request.headers.get("content-type") or "application/octet-stream"
    r = _req(h, "POST", "/upload/image", files={"image": (filename, data, ctype)}, data={"type": "input"})
    if r.status_code != 200:
        raise HTTPException(502, f"{h['name']}: upload HTTP {r.status_code}: {r.text[:200]}")
    body = r.json()
    name = body.get("name") or filename
    return {"name": f"{body['subfolder']}/{name}" if body.get("subfolder") else name}


@router.post("/{host_id}/interrupt")
def api_interrupt(host_id: str, prompt_id: str | None = None):
    h = _host_or_404(host_id)
    if prompt_id:   # drop it from the pending queue too (no-op when it is already running)
        _req(h, "POST", "/queue", json={"delete": [prompt_id]})
    r = _req(h, "POST", "/interrupt", json={"prompt_id": prompt_id} if prompt_id else {})
    return {"ok": r.status_code < 400}


@router.post("/{host_id}/free")
def api_free(host_id: str, b: FreeBody):
    h = _host_or_404(host_id)
    r = _req(h, "POST", "/free", json={"unload_models": b.unload_models, "free_memory": b.free_memory})
    if r.status_code >= 400:
        raise HTTPException(502, f"{h['name']}: /free HTTP {r.status_code}")
    return {"ok": True}


@router.post("/{host_id}/import")
def api_import(host_id: str, b: ImportBody):
    """Store a workflow panel-side. Accepts UI format or Export (API) format; validated first."""
    h = _host_or_404(host_id)
    if len(json.dumps(b.workflow)) > MAX_IMPORT:
        raise HTTPException(413, "workflow too large")
    api, info = to_api(h, b.workflow)
    if not any((info.get(v["class_type"]) or {}).get("output_node") for v in api.values()):
        raise HTTPException(422, "the workflow has no output node (add a Save Image or Preview Image node)")
    p = _panel_path(b.name.strip())
    data = json.dumps(b.workflow, indent=1)
    if DEPS.atomic_write:
        DEPS.atomic_write(p, data)
    else:
        p.write_text(data)
    return {"id": "panel:" + p.stem, "fields": len(fields(api, info))}


@router.delete("/{host_id}/workflows/{name}")
def api_delete_workflow(host_id: str, name: str):
    _host_or_404(host_id)
    p = _panel_path(name)
    if not p.exists():
        raise HTTPException(404, "workflow not found")
    p.unlink()
    return {"ok": True}
