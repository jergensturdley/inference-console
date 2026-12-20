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
  POST /upload/image (multipart), /interrupt, /queue {delete:[ids]}, /free, /history {delete:[ids]}

Reference images: an image input can be filled from an upload, a paste, a URL (fetched by the
panel) or a recent output; all of them land in ComfyUI's input/ through /upload/image.
Deleting outputs: ComfyUI has no delete endpoint, so the panel removes the file itself when
ComfyUI runs on this machine (its output dir comes from /system_stats argv), and drops the run
from ComfyUI's history once none of its images are left. A remote ComfyUI only gets the
history entry removed: the file stays in its output folder.

The panel wires this module up with `setup(...)` and mounts `router`.
"""
from __future__ import annotations

import copy
import json
import os
import random
import re
import socket
import subprocess
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, HTTPException, Request

import comfy_gpu
import image_a1111
import image_progress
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
VIEW_TYPES = ("output", "temp", "input")      # ComfyUI; A1111 hosts serve "local" files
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
    image_a1111.setup(Path(data_dir))


KINDS = {"comfyui": "ComfyUI", image_a1111.KIND: image_a1111.LABEL}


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
        "kind": h.get("kind") if h.get("kind") in KINDS else "comfyui",
        "enabled": h.get("enabled", True) is not False,
        "previews": h.get("previews", True) is not False,
        "auth": str(h.get("auth") or ""),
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
        out["error"] = _err(e) + _url_hint(base_url)
    return out


def _url_hint(base_url: str) -> str:
    """Point at the usual address mistakes: ComfyUI serves plain http on 8188 by default."""
    p = urlsplit(base_url)
    tips = []
    if p.scheme == "https":
        tips.append("ComfyUI serves plain http unless you put TLS in front of it")
    if p.port != 8188:
        tips.append("ComfyUI's default port is 8188")
    return (" (" + "; ".join(tips) + ")") if tips else ""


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


DYNAMIC_COMBO = "COMFY_DYNAMICCOMBO_V3"


def _is_widget(cfg) -> bool:
    typ = cfg[0] if isinstance(cfg, (list, tuple)) and cfg else cfg
    if _opts(cfg).get("forceInput"):          # socket only, no widget slot
        return False
    return isinstance(typ, list) or typ in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", DYNAMIC_COMBO)


def _dyn_option(cfg, key) -> list[tuple[str, list]]:
    """Inputs a V3 dynamic combo adds for the selected option (required, then optional)."""
    for opt in _opts(cfg).get("options") or []:
        if isinstance(opt, dict) and opt.get("key") == key:
            ins = opt.get("inputs") or {}
            return [(k, v) for sect in ("required", "optional") for k, v in (ins.get(sect) or {}).items()]
    return []


def _spec_map(spec: dict, inputs: dict) -> dict:
    """Every input of a node by API name, dynamic combo children as 'parent.child' for the
    option currently selected in `inputs`."""
    out: dict = {}

    def walk(items, prefix):
        for name, cfg in items:
            full = prefix + name
            out[full] = cfg
            typ = cfg[0] if isinstance(cfg, (list, tuple)) and cfg else cfg
            if typ == DYNAMIC_COMBO and not isinstance(inputs.get(full), list):
                walk(_dyn_option(cfg, inputs.get(full)), full + ".")
    walk(_spec_order(spec), "")
    return out



def _opts(cfg) -> dict:
    return cfg[1] if isinstance(cfg, (list, tuple)) and len(cfg) > 1 and isinstance(cfg[1], dict) else {}


WIDGET_TYPES = ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")
CONTROL_VALUES = ("fixed", "increment", "decrement", "randomize")
SUBGRAPH_IN, SUBGRAPH_OUT = -10, -20
MAX_SUBGRAPH_DEPTH = 16


def _norm_link(l):
    """[id, origin, origin_slot, target, target_slot, type] from either serialisation."""
    if isinstance(l, list) and len(l) >= 5:
        return [l[0], l[1], l[2], l[3], l[4], l[5] if len(l) > 5 else None]
    if isinstance(l, dict) and "id" in l:
        return [l["id"], l.get("origin_id"), l.get("origin_slot"), l.get("target_id"), l.get("target_slot"), l.get("type")]
    return None


def _subgraph_defs(ui: dict) -> dict:
    out: dict = {}
    stack = [ui]
    while stack:
        g = stack.pop()
        for sg in (g.get("definitions") or {}).get("subgraphs") or []:
            if isinstance(sg, dict) and sg.get("id") and sg["id"] not in out:
                out[sg["id"]] = sg
                stack.append(sg)
    return out


def _instance_overrides(inst: dict, sg: dict) -> tuple[dict, dict]:
    """Values set on a subgraph instance: ({sg input index: value}, {(inner id, widget): value}).

    Two serialisations exist: newer frontends list `properties.proxyWidgets` ([inner id or
    "-1" for a subgraph input, widget name]) with matching `widgets_values`; others store one
    value per widget-typed subgraph input, in input order. Anything that does not line up
    exactly is ignored, so the inner widget values apply (what ComfyUI shows by default).
    """
    wv = inst.get("widgets_values")
    if not isinstance(wv, list) or not wv:
        return {}, {}
    sg_inputs = sg.get("inputs") or []
    by_name = {si.get("name"): i for i, si in enumerate(sg_inputs)}
    proxy = (inst.get("properties") or {}).get("proxyWidgets")
    if isinstance(proxy, list) and proxy:
        if len(proxy) != len(wv):
            return {}, {}
        to_input, to_inner = {}, {}
        for entry, val in zip(proxy, wv):
            if not (isinstance(entry, list) and len(entry) == 2) or entry[1] == "control_after_generate":
                continue
            src, name = str(entry[0]), entry[1]
            if src == "-1":
                if name in by_name:
                    to_input[by_name[name]] = val
            else:
                to_inner[(src, name)] = val
        return to_input, to_inner
    widget_idx = [i for i, si in enumerate(sg_inputs) if si.get("type") in WIDGET_TYPES or isinstance(si.get("type"), list)]
    vals = list(wv)
    if len(vals) != len(widget_idx):   # drop seed control values ("randomize") saved after INT inputs
        vals = [v for j, v in enumerate(vals) if not (v in CONTROL_VALUES and j and isinstance(vals[j - 1], int))]
    if len(vals) != len(widget_idx):
        return {}, {}
    return dict(zip(widget_idx, vals)), {}


def _expand_instance(inst: dict, sg: dict, nodes: dict, links: dict):
    """Replace one subgraph instance with its inner nodes (ids '<instance>:<inner>')."""
    iid = str(inst["id"])
    pre = iid + ":"
    sg_name = sg.get("name") or "subgraph"
    sg_inputs = sg.get("inputs") or []
    ov_in, ov_inner = _instance_overrides(inst, sg)
    inner_ids = set()
    for n in sg.get("nodes") or []:
        if not isinstance(n, dict) or "id" not in n:
            continue
        c = copy.deepcopy(n)
        c["id"] = pre + str(n["id"])
        c["_ic_sg"] = sg_name if not n.get("_ic_sg") else f"{sg_name} › {n['_ic_sg']}"
        for i in c.get("inputs") or []:
            if i.get("link") is not None:
                i["link"] = f"{iid}/{i['link']}"
        for o in c.get("outputs") or []:
            o["links"] = [f"{iid}/{x}" for x in (o.get("links") or [])]
        if inst.get("mode") == MODE_MUTED:
            c["mode"] = MODE_MUTED
        nodes[c["id"]] = c
        inner_ids.add(c["id"])
    for (src, name), val in ov_inner.items():
        tgt = nodes.get(pre + src)
        if tgt is not None:
            tgt.setdefault("_ic_overrides", {})[name] = val
            tgt.setdefault("_ic_exposed", {}).setdefault(name, None)
    proxy = (inst.get("properties") or {}).get("proxyWidgets") or []
    for entry in proxy if isinstance(proxy, list) else []:
        if isinstance(entry, list) and len(entry) == 2 and str(entry[0]) != "-1" and entry[1] != "control_after_generate":
            tgt = nodes.get(pre + str(entry[0]))
            if tgt is not None:
                tgt.setdefault("_ic_exposed", {}).setdefault(entry[1], None)
    inst_in = {i.get("name"): i for i in inst.get("inputs") or []}
    out_map: dict = {}
    for raw in sg.get("links") or []:
        l = _norm_link(raw)
        if l is None:
            continue
        lid = f"{iid}/{l[0]}"
        o, os_, t, ts, typ = l[1], l[2], l[3], l[4], l[5]
        if o == SUBGRAPH_IN:
            sgi = sg_inputs[os_] if isinstance(os_, int) and 0 <= os_ < len(sg_inputs) else None
            if t == SUBGRAPH_OUT:      # input wired straight through to an output
                pi = inst_in.get(sgi.get("name")) if sgi else None
                if pi and pi.get("link") in links:
                    out_map[ts] = (links[pi["link"]][1], links[pi["link"]][2])
                continue
            tgt = nodes.get(pre + str(t))
            if tgt is None or sgi is None:
                continue
            tins = tgt.get("inputs") or []
            tin = tins[ts] if isinstance(ts, int) and 0 <= ts < len(tins) else None
            name = tin.get("name") if tin else None
            pi = inst_in.get(sgi.get("name"))
            if pi and pi.get("link") is not None and pi["link"] in links:
                pl = links[pi["link"]]
                links[lid] = [lid, pl[1], pl[2], tgt["id"], ts, typ]
            else:
                if tin is not None:
                    tin["link"] = None
                if name and os_ in ov_in:
                    tgt.setdefault("_ic_overrides", {})[name] = ov_in[os_]
            if name:
                tgt.setdefault("_ic_exposed", {})[name] = sgi.get("label")
        elif t == SUBGRAPH_OUT:
            out_map[ts] = (pre + str(o), os_)
        else:
            links[lid] = [lid, pre + str(o), os_, pre + str(t), ts, typ]
    for i in inst.get("inputs") or []:
        if i.get("link") in links and links[i["link"]][3] == inst["id"]:
            del links[i["link"]]
    for k, pl in list(links.items()):
        if pl[1] == inst["id"]:
            m = out_map.get(pl[2])
            if m is None:
                del links[k]
            else:
                pl[1], pl[2] = m
    del nodes[inst["id"]]


def flatten_subgraphs(ui: dict) -> dict:
    """Inline every active subgraph instance (recursively). Muted instances drop out, bypassed
    instances stay as a bypassed node so their inputs pass through by type."""
    defs = _subgraph_defs(ui)
    if not defs or not any(isinstance(n, dict) and n.get("type") in defs for n in ui.get("nodes") or []):
        return ui
    nodes = {n["id"]: copy.deepcopy(n) for n in ui.get("nodes") or [] if isinstance(n, dict) and "id" in n}
    links = {}
    for raw in ui.get("links") or []:
        l = _norm_link(raw)
        if l is not None:
            links[l[0]] = l
    for _ in range(MAX_SUBGRAPH_DEPTH):
        todo = [n for n in nodes.values() if n.get("type") in defs and n.get("mode") not in (MODE_MUTED, MODE_BYPASS)]
        if not todo:
            break
        for n in todo:
            _expand_instance(n, defs[n["type"]], nodes, links)
    else:
        raise ConvertError("subgraphs are nested too deeply (or recursive)")
    for n in list(nodes.values()):     # inactive instances: keep for bypass routing, mark virtual
        if n.get("type") in defs:
            n["_ic_subgraph_instance"] = True
    return {"nodes": list(nodes.values()), "links": list(links.values())}


def ui_to_api(ui: dict, info: dict) -> dict:
    """Convert a ComfyUI UI-format workflow (the editor's save format) to an API prompt.

    Handles subgraphs (flattened first; ids become '<instance>:<inner>' like ComfyUI's own
    export), muted and bypassed nodes, Reroute chains, legacy PrimitiveNode widgets, notes and
    widgets converted to inputs.
    """
    if not isinstance(ui, dict) or not isinstance(ui.get("nodes"), list):
        raise ConvertError("not a ComfyUI workflow (no nodes list)")
    ui = flatten_subgraphs(ui)
    nodes = {n["id"]: n for n in ui["nodes"] if isinstance(n, dict) and "id" in n}
    links: dict = {}
    for raw in ui.get("links") or []:
        l = _norm_link(raw)
        if l is not None:
            links[l[0]] = (l[1], l[2])                       # id -> (src node, src slot)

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
        if typ in VIRTUAL_NODES or n.get("mode") in (MODE_MUTED, MODE_BYPASS) or n.get("_ic_subgraph_instance"):
            continue
        spec = info.get(typ)
        if spec is None:
            raise ConvertError(f"node #{nid} '{typ}' is not installed on this ComfyUI server")
        linked = {i.get("name"): i.get("link") for i in n.get("inputs") or [] if i.get("link") is not None}
        wv = n.get("widgets_values")
        named = wv if isinstance(wv, dict) else None             # some custom nodes save a dict
        wv = [] if named is not None else list(wv or [])
        inputs: dict = {}
        ov = n.get("_ic_overrides") or {}

        def walk(items, prefix, n=n, linked=linked, wv=wv, named=named, inputs=inputs, ov=ov, nid=nid):
            for name, cfg in items:
                full = prefix + name
                widget = _is_widget(cfg)
                src = resolve(linked[full]) if full in linked else None
                if widget and named is None and wv:
                    val = wv.pop(0)
                    if _opts(cfg).get("control_after_generate") and wv and wv[0] in CONTROL_VALUES:
                        wv.pop(0)
                elif named is not None and full in named:
                    val = named[full]
                else:
                    val = None
                if widget and full in ov and ov[full] is not None:
                    val = ov[full]
                if isinstance(src, tuple):
                    inputs[full] = [src[0], src[1]]
                elif widget and val is not None:
                    inputs[full] = val
                typ = cfg[0] if isinstance(cfg, (list, tuple)) and cfg else cfg
                if typ == DYNAMIC_COMBO and not isinstance(src, tuple):
                    walk(_dyn_option(cfg, val), full + ".")

        walk(_spec_order(spec), "")
        # Linked sockets the schema does not list up front (V3 autogrow inputs such as 'images.image0').
        for name, link in linked.items():
            if name not in inputs:
                src = resolve(link)
                if isinstance(src, tuple):
                    inputs[name] = [src[0], src[1]]
        entry = {"class_type": typ, "inputs": inputs}
        if n.get("title"):
            entry["_meta"] = {"title": n["title"]}
        if n.get("_ic_sg"):
            entry["_ic"] = {"sg": n["_ic_sg"], "exposed": dict(n.get("_ic_exposed") or {})}
        api[str(nid)] = entry
    if not api:
        raise ConvertError("the workflow has no runnable nodes")
    return api


# ---------------------------------------------------------------- form fields
SAMPLER_KEYS = ("seed", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")
SIZE_KEYS = ("width", "height", "batch_size")
MAIN_KEYS = {"seed", "noise_seed", "steps", "width", "height", "batch_size", "aspect_ratio", "megapixels"}
# video inputs (a file in ComfyUI's input/) and the knobs that set a clip's length and rate
VIDEO_INPUTS = {("LoadVideo", "file"), ("VHS_LoadVideo", "video"), ("VHS_LoadVideoFFmpeg", "video")}
VIDEO_KEYS = {"length", "num_frames", "frame_count", "fps", "frame_rate"}
PRIMITIVE_NODES = {"PrimitiveInt", "PrimitiveFloat", "PrimitiveString", "PrimitiveStringMultiline", "PrimitiveBoolean"}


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
        if api[nid]["class_type"] == "ConditioningZeroOut":     # zeroes whatever it is given
            continue
        out.add(nid)
        for k, v in api[nid]["inputs"].items():
            if isinstance(v, list) and k in ("conditioning", "conditioning_1", "conditioning_2", "text", "value"):
                stack.append(v[0])
    return out


def _title(api: dict, nid: str) -> str:
    n = api[nid]
    return (n.get("_meta") or {}).get("title") or n["class_type"]


def _consumer_names(api: dict) -> dict[str, set]:
    """node id -> set of input names its outputs feed (to name primitive nodes by their use)."""
    out: dict[str, set] = {}
    for node in api.values():
        for name, v in node["inputs"].items():
            if isinstance(v, list) and len(v) == 2:
                out.setdefault(str(v[0]), set()).add(name)
    return out


def _sort_key(k: str):
    parts = k.split(":")
    return (0, tuple(int(p) for p in parts)) if all(p.isdigit() for p in parts) else (1, (k,))


_ACRONYMS = {"llm": "LLM", "vae": "VAE", "cfg": "CFG", "lora": "LoRA", "clip": "CLIP", "mtp": "MTP", "id": "ID"}


def _pretty(name: str) -> str:
    name = name.rsplit(".", 1)[-1]
    words = re.sub(r"_\d+$", "", name).replace("_", " ").split()
    if not words:
        return name
    out = [_ACRONYMS.get(w.lower(), w) for w in words]
    if out[0] == words[0]:
        out[0] = out[0][:1].upper() + out[0][1:]
    return " ".join(out)


def fields(api: dict, info: dict) -> list[dict]:
    """Editable inputs of an API prompt, grouped for a plain form.

    group: prompt (text), image (LoadImage), main (seed/steps/size), options (inputs a subgraph
    author exposed that fit no other group), model (model files and LoRA strengths), advanced
    (other sampler knobs), other (every remaining top-level widget), internal (widgets inside a
    subgraph that its author did not expose).
    """
    negs = _neg_sources(api)
    consumers = _consumer_names(api)
    out: list[dict] = []
    for nid in sorted(api, key=_sort_key):
        node = api[nid]
        spec = info.get(node["class_type"]) or {}
        specs = _spec_map(spec, node["inputs"])
        ic = node.get("_ic") or {}
        exposed = ic.get("exposed") or {}
        inner = bool(ic.get("sg"))
        for name, val in node["inputs"].items():
            if isinstance(val, list):
                continue
            cfg = specs.get(name)
            if cfg is None:
                continue
            typ = cfg[0] if isinstance(cfg, (list, tuple)) and cfg else cfg
            if typ == DYNAMIC_COMBO:        # switching options changes the input set: keep as saved
                continue
            o = _opts(cfg)
            f = {"key": f"{nid}.{name}", "node": nid, "input": name, "node_title": _title(api, nid),
                 "class_type": node["class_type"], "value": val}
            if inner:
                f["subgraph"] = ic["sg"]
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
            # A primitive node is named after what it feeds (PrimitiveInt -> width).
            role_name = name
            if node["class_type"] in PRIMITIVE_NODES:
                used = consumers.get(nid) or set()
                if len(used) == 1:
                    role_name = next(iter(used))
                elif used and {re.sub(r"_\d+$", "", u) for u in used} & MAIN_KEYS and len({re.sub(r"_\d+$", "", u) for u in used}) == 1:
                    role_name = re.sub(r"_\d+$", "", next(iter(used)))
            if node["class_type"] in PRIMITIVE_NODES and f["type"] == "string" and role_name in ("text", "prompt"):
                f["type"] = "text"
            label_x = exposed.get(name)
            nice = _pretty(label_x) if label_x else None
            if inner and name not in exposed:
                f["group"] = "internal"
                f["label"] = f"{_title(api, nid)} · {name.replace('_', ' ')}"
            elif node["class_type"] == "LoadImage" and name == "image":
                f["group"], f["label"], f["type"] = "image", nice or _title(api, nid), "image"
            elif (node["class_type"], name) in VIDEO_INPUTS:
                f["group"], f["label"], f["type"] = "image", nice or _title(api, nid), "video"
            elif role_name in VIDEO_KEYS and f["type"] in ("int", "float"):
                f["group"] = "main"
                f["label"] = nice or {"length": "Frames", "num_frames": "Frames", "frame_count": "Frames",
                                      "fps": "FPS", "frame_rate": "FPS"}.get(role_name, _pretty(role_name))
            elif f["type"] == "text" and (node["class_type"] in PRIMITIVE_NODES or "TextEncode" in node["class_type"]
                                          or name in ("text", "prompt", "positive", "negative")):
                neg = nid in negs
                f["group"] = "prompt"
                f["role"] = "negative" if neg else "positive"
                default = "Negative prompt" if neg else "Prompt"
                f["label"] = _title(api, nid) if _title(api, nid) != node["class_type"] else (nice or default)
            elif role_name in MAIN_KEYS:
                f["group"] = "main"
                f["label"] = "Seed" if role_name in ("seed", "noise_seed") else (nice or _pretty(role_name))
                if role_name in ("seed", "noise_seed"):
                    f["role"] = "seed"
            elif role_name in SAMPLER_KEYS or role_name in ("shift", "guidance"):
                f["group"] = "advanced"
                f["label"] = f"{(nice or role_name).replace('_', ' ')} ({_title(api, nid)})"
            elif (role_name.endswith("_name") and f["type"] == "combo") or role_name.startswith("strength_"):
                f["group"] = "model"
                f["label"] = f"{_title(api, nid)} · {(nice or role_name).replace('_', ' ')}"
            elif inner:
                f["group"] = "options"
                f["label"] = nice or (_title(api, nid) if _title(api, nid) != node["class_type"] else _pretty(name))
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
            elif t in ("text", "string", "image", "video"):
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


def list_workflows(h: dict, refresh_templates: bool = False) -> dict:
    user, err = [], None
    try:
        raw = _json(h, "GET", "/api/userdata?dir=workflows&recurse=true&split=false")
        user = sorted(p for p in raw if isinstance(p, str) and p.endswith(".json"))
    except HTTPException as e:
        err = e.detail
    panel = sorted(p.stem for p in _wf_dir().glob("*.json"))
    tpl = templates(h, refresh=refresh_templates)
    return {"user": [{"id": "user:" + p, "name": p[:-5]} for p in user],
            "panel": [{"id": "panel:" + p, "name": p} for p in panel],
            "templates": [{"id": "template:" + t["name"], "name": t["title"], "ready": t.get("ready", False),
                           "status": t.get("status") or ("ready" if t.get("ready") else "download"),
                           "substitutes": t.get("substitutes") or {},
                           "category": t.get("category"), "description": t.get("description"),
                           "media": t.get("media") or "image",
                           "missing_models": t.get("missing_models") or [], "missing_nodes": t.get("missing_nodes") or []}
                          for t in tpl["items"]],
            "templates_state": tpl["state"], "templates_error": tpl["error"],
            "user_error": err}


TEMPLATE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
TEMPLATE_TTL = 600.0
MODELS_TTL = 60.0
_tpl_cache: dict[str, dict] = {}
_models_cache: dict[str, tuple[float, dict]] = {}


def _walk_nodes(ui: dict):
    """Active nodes of a UI workflow: skips muted/bypassed nodes and descends only into the
    subgraphs that active instances use (a template's bypassed alternative is not required)."""
    defs = _subgraph_defs(ui)
    stack, seen = [(ui.get("nodes") or [], 0)], set()
    while stack:
        nodes, depth = stack.pop()
        for n in nodes:
            if not isinstance(n, dict) or n.get("mode") in (MODE_MUTED, MODE_BYPASS):
                continue
            yield n
            t = n.get("type")
            if t in defs and depth < MAX_SUBGRAPH_DEPTH and (t, depth) not in seen:
                seen.add((t, depth))
                stack.append((defs[t].get("nodes") or [], depth + 1))


def required_models(ui) -> list[dict]:
    """Model files a UI workflow declares (node properties.models, as ComfyUI templates ship)."""
    out, seen = [], set()
    if not isinstance(ui, dict) or is_api_format(ui):
        return out
    for n in _walk_nodes(ui):
        for m in (n.get("properties") or {}).get("models") or []:
            if isinstance(m, dict) and m.get("name") and m.get("directory"):
                k = (m["directory"], m["name"])
                if k not in seen:
                    seen.add(k)
                    out.append({"name": m["name"], "directory": m["directory"], "url": m.get("url")})
    return out


def installed_models(h: dict, folders) -> dict[str, set]:
    key = h["base_url"]
    with _lock:
        hit = _models_cache.get(key)
        cache = dict(hit[1]) if hit and time.monotonic() - hit[0] < MODELS_TTL else {}
    for f in folders:
        if f not in cache:
            try:
                cache[f] = set(_json(h, "GET", f"/models/{quote(f, safe='')}"))
            except HTTPException:
                cache[f] = set()
    with _lock:
        _models_cache[key] = (time.monotonic(), cache)
    return cache


_PRECISION = re.compile(r"^(fp\d+|bf16|int\d+|nvfp4|mxfp4|e\dm\dfn|scaled|mixed|convrot|gguf|q\d.*|"
                        r"safetensors|ckpt|pt|pth|bin|gptq|w\d+a\d+|distilled)$")


def model_family(name: str) -> tuple:
    """Name tokens before the first precision/format token: 'krea2_turbo_fp8_scaled' -> (krea2, turbo)."""
    base = name.rsplit("/", 1)[-1].lower()
    base = re.sub(r"\.(safetensors|ckpt|pt|pth|bin|gguf|sft)$", "", base)
    out = []
    for t in re.split(r"[_\-.\s]+", base):
        if not t:
            continue
        if _PRECISION.match(t):
            break
        out.append(t)
    return tuple(out)


def model_alternative(name: str, installed) -> str | None:
    """An installed file of the same model family (another precision or format), if any."""
    fam = model_family(name)
    if len(fam) < 2:
        return None
    cands = sorted(x for x in installed if isinstance(x, str) and model_family(x) == fam)
    return cands[0] if cands else None


def missing_models(h: dict, ui) -> list[dict]:
    req = required_models(ui)
    if not req:
        return []
    have = installed_models(h, {m["directory"] for m in req})
    out = []
    for m in req:
        inst = have.get(m["directory"], set())
        if m["name"] not in inst:
            out.append({**m, "alternative": model_alternative(m["name"], inst)})
    return out


def _template_candidates(index) -> list[dict]:
    out, seen = [], set()
    for cat in index if isinstance(index, list) else []:
        if not isinstance(cat, dict) or cat.get("type") not in ("image", "video"):
            continue
        for t in cat.get("templates") or []:
            name = t.get("name") if isinstance(t, dict) else None
            if (not name or name in seen or not TEMPLATE_RE.match(name) or name.startswith("api_")
                    or t.get("openSource") is False or t.get("requiresCustomNodes")
                    or t.get("mediaType", "image") != "image"):
                continue
            seen.add(name)
            out.append({"name": name, "title": t.get("title") or name, "description": (t.get("description") or "")[:300],
                        "category": cat.get("title"), "media": cat.get("type")})
    return out


def _scan_templates(h: dict, entry: dict):
    try:
        index = _json(h, "GET", "/templates/index.json")
        info = object_info(h)
        cands = _template_candidates(index)

        def one(t):
            try:
                ui = _json(h, "GET", f"/templates/{t['name']}.json")
            except HTTPException as e:
                return {**t, "ready": False, "error": str(e.detail)[:200]}
            defs = _subgraph_defs(ui) if isinstance(ui, dict) else {}
            types = {n.get("type") for n in _walk_nodes(ui)} if isinstance(ui, dict) else set()
            missing_nodes = sorted(x for x in types if x and x not in info and x not in VIRTUAL_NODES and x not in defs)
            miss = missing_models(h, ui) if isinstance(ui, dict) else []
            status = "download" if missing_nodes or any(not m["alternative"] for m in miss) else "subs" if miss else "ready"
            return {**t, "ready": status == "ready", "status": status, "missing_nodes": missing_nodes,
                    "missing_models": [m["name"] for m in miss],
                    "substitutes": {m["name"]: m["alternative"] for m in miss if m["alternative"]}}

        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(max_workers=16) as ex:
            items = list(ex.map(one, cands))
        entry.update(items=items, state="done", at=time.monotonic(), error=None)
    except HTTPException as e:
        entry.update(state="error", error=str(e.detail), at=time.monotonic())
    except Exception as e:   # never let a scan thread die silently
        entry.update(state="error", error=f"{type(e).__name__}: {e}"[:300], at=time.monotonic())


def templates(h: dict, refresh: bool = False) -> dict:
    """Official ComfyUI image templates with a readiness check (models + nodes installed).

    Scans in the background (one request per template); callers get the last result plus
    state 'scanning' until it finishes."""
    key = h["base_url"]
    with _lock:
        entry = _tpl_cache.get(key)
        stale = entry is None or refresh or (entry["state"] != "scanning" and time.monotonic() - entry["at"] > TEMPLATE_TTL)
        if stale and not (entry and entry["state"] == "scanning"):
            entry = {"state": "scanning", "items": (entry or {}).get("items") or [], "at": time.monotonic(), "error": None}
            _tpl_cache[key] = entry
            threading.Thread(target=_scan_templates, args=(h, entry), daemon=True, name="image-templates").start()
        return {"state": entry["state"], "items": list(entry["items"]), "error": entry["error"]}


def load_workflow(h: dict, wf_id: str):
    src, _, name = (wf_id or "").partition(":")
    if src == "template":
        if not TEMPLATE_RE.match(name):
            raise HTTPException(400, "invalid template name")
        return _json(h, "GET", f"/templates/{name}.json")
    if src == "user":
        if not name.endswith(".json") or ".." in name or name.startswith("/"):
            raise HTTPException(400, "invalid workflow path")
        return _json(h, "GET", "/api/userdata/" + quote("workflows/" + name, safe=""))
    if src == "panel":
        p = _panel_path(name)
        if not p.exists():
            raise HTTPException(404, "workflow not found")
        return json.loads(p.read_text())
    raise HTTPException(400, "workflow id must start with user:, panel: or template:")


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
VIDEO_EXT_RE = re.compile(r"\.(mp4|webm|mov|mkv|m4v)$", re.I)
VIDEO_MAX_UPLOAD = 512 * 1024 * 1024


def media_of(filename: str) -> str:
    """'video' for a video file, else 'image' (animated webp/gif/png play in an <img>)."""
    return "video" if VIDEO_EXT_RE.search(filename or "") else "image"


def _outputs(entry: dict) -> list[dict]:
    """Every saved file of a run. SaveVideo reports videos under "images" (with "animated"),
    VideoHelperSuite under "gifs": `media` says what the file is, by its extension.
    `kind` stays "images" for anything viewable so callers that filter on it keep working."""
    files = []
    for nid, out in (entry.get("outputs") or {}).items():
        for kind in ("images", "gifs", "videos"):
            for im in out.get(kind) or []:
                if isinstance(im, dict) and im.get("filename"):
                    files.append({"node": nid, "filename": im["filename"], "subfolder": im.get("subfolder") or "",
                                  "type": im.get("type") or "output", "kind": "images",
                                  "media": media_of(im["filename"])})
    return files


LOST_GRACE_S = 20.0     # how long "left the queue, not in history yet" may last


def job_status(h: dict, prompt_id: str) -> dict:
    st = _job_status(h, prompt_id)
    w = watcher(h, create=False)
    snap = w.snapshot(prompt_id) if w else None
    if snap and st["state"] in ("running", "queued", "unknown"):
        # ComfyUI drops a prompt from /queue a moment before /history has it: the websocket
        # already knows it ran, so report it as still running instead of "unknown". Only for a
        # moment, though: a job ComfyUI lost (restart, crash) also started and never finished,
        # and must not show as running forever.
        recent = snap.get("seen_s") is not None and snap["seen_s"] < LOST_GRACE_S
        if st["state"] == "unknown" and (snap["finished"] or (snap["started"] and recent)):
            st["state"] = "running"
        st["progress"] = snap
    return st


def _job_status(h: dict, prompt_id: str) -> dict:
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
        base = local_output_dir(h)
        out = {"state": state, "outputs": [o for o in _outputs(e) if base is None or o["type"] != "output"
                                           or (base / o["subfolder"] / o["filename"]).is_file()]}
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


_watchers: dict[str, "image_progress.Watcher"] = {}


def watcher(h: dict, create: bool = True):
    """The websocket progress watcher for a ComfyUI host (None when unavailable)."""
    if not image_progress.available():
        return None
    key = h["id"] + "|" + h["base_url"]
    with _lock:
        w = _watchers.get(key)
        if w is None and create:
            w = _watchers[key] = image_progress.Watcher(h["base_url"])
        return w


def submit(h: dict, api: dict) -> dict:
    """POST /prompt. With a live websocket watcher the job is queued under its client id (so
    progress and previews reach the panel) and asks for latent previews."""
    w = watcher(h) if h.get("previews", True) else None
    live = bool(w and w.ensure())
    body = {"prompt": _strip_meta(api), "client_id": w.client_id if live else "inference-console-" + uuid.uuid4().hex[:8]}
    if live:
        body["extra_data"] = {"preview_method": "auto"}
    r = _req(h, "POST", "/prompt", json=body)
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
    if live:
        w.track(body["prompt_id"], api)
    return {"prompt_id": body["prompt_id"], "number": body.get("number"), "live": live}


# ---------------------------------------------------------------- API
router = APIRouter(prefix="/api/images", tags=["images"])


class HostBody(BaseModel):
    name: str | None = None
    base_url: str | None = None
    enabled: bool | None = None
    kind: str | None = None            # comfyui | a1111
    auth: str | None = None            # a1111 --api-auth "user:password"; None = keep, "" = clear
    previews: bool | None = None       # comfyui: live latent previews over the websocket


class TestBody(BaseModel):
    base_url: str
    kind: str = "comfyui"
    auth: str | None = None
    id: str | None = None              # reuse the stored auth when auth is omitted


class GenerateBody(BaseModel):
    workflow: str | None = None        # user:<path> | panel:<name> | template:<name> | builtin:txt2img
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


class RestartBody(BaseModel):
    force: bool = False               # restart even with jobs queued or running
    when_idle: bool = False           # wait for the queue to empty, then restart


def public_host(h: dict, status: dict | None = None) -> dict:
    out = {k: v for k, v in h.items() if k != "auth"}
    out["has_auth"] = bool(h.get("auth"))
    out["kind_label"] = KINDS.get(h.get("kind"), "ComfyUI")
    out["status"] = status
    return out


def _is_a1(h: dict) -> bool:
    return h.get("kind") == image_a1111.KIND


def _probe_host(h: dict) -> dict:
    if not h["enabled"]:
        return {"reachable": False, "disabled": True}
    return image_a1111.probe(h) if _is_a1(h) else probe(h["base_url"])


def _check_kind(kind: str | None) -> str:
    if kind not in KINDS:
        raise HTTPException(400, f"kind must be one of {', '.join(KINDS)}")
    return kind


def _check_auth(auth: str) -> str:
    auth = auth.strip()
    if auth and (":" not in auth or len(auth) > 256 or any(c in auth for c in "\r\n")):
        raise HTTPException(400, "auth must be user:password")
    return auth


@router.get("")
def api_list(probe_hosts: bool = True):
    hs = hosts()
    if not probe_hosts:
        return {"hosts": [public_host(h) for h in hs]}
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(max_workers=max(1, min(8, len(hs)))) as ex:
        sts = list(ex.map(_probe_host, hs))
    return {"hosts": [public_host(h, st) for h, st in zip(hs, sts)], "progress_available": image_progress.available()}


@router.post("")
def api_add(b: HostBody):
    url = norm_base_url(b.base_url or "")
    kind = _check_kind(b.kind or "comfyui")
    if any(h["base_url"] == url for h in hosts()):
        raise HTTPException(409, "that server is already added")
    name = (b.name or "").strip()[:64] or (urlsplit(url).hostname or KINDS[kind])
    h = {"id": _new_id(name, url), "name": name, "base_url": url, "enabled": b.enabled is not False, "kind": kind}
    if b.previews is not None:
        h["previews"] = b.previews
    if kind == image_a1111.KIND and b.auth:
        h["auth"] = _check_auth(b.auth)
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
            raise HTTPException(409, "that server is already added")
        cur["base_url"] = url
    if b.kind is not None:
        cur["kind"] = _check_kind(b.kind)
    if b.auth is not None:
        cur["auth"] = _check_auth(b.auth)
        if not cur["auth"]:
            cur.pop("auth")
    if b.previews is not None:
        cur["previews"] = b.previews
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
    url, kind = norm_base_url(b.base_url), _check_kind(b.kind)
    if kind == image_a1111.KIND:
        auth = _check_auth(b.auth) if b.auth is not None else ((get_host(b.id) or {}).get("auth", "") if b.id else "")
        return image_a1111.probe({"id": "_test", "name": url, "base_url": url, "auth": auth})
    return probe(url)


@router.get("/{host_id}/models")
def api_models(host_id: str):
    h = _host_or_404(host_id)
    if _is_a1(h):
        return image_a1111.models(h)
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
def api_workflows(host_id: str, refresh: bool = False):
    h = _host_or_404(host_id)
    if _is_a1(h):
        return {"builtin": [{"id": image_a1111.WORKFLOW_ID, "name": "Text to image"}], "user": [], "panel": [],
                "templates": [], "templates_state": "none", "templates_error": None, "user_error": None}
    return list_workflows(h, refresh_templates=refresh)


@router.get("/{host_id}/form")
def api_form(host_id: str, workflow: str, refresh: bool = False):
    h = _host_or_404(host_id)
    if _is_a1(h):
        if workflow != image_a1111.WORKFLOW_ID:
            raise HTTPException(400, f"{KINDS[h['kind']]} hosts only offer {image_a1111.WORKFLOW_ID}")
        _, flds = image_a1111.form(h)
        return {"workflow": workflow, "fields": flds, "outputs": ["p"], "missing_models": []}
    if refresh:
        object_info(h, refresh=True)
        with _lock:
            _models_cache.pop(h["base_url"], None)
    wf = load_workflow(h, workflow)
    api, info = to_api(h, wf)
    flds = fields(api, info)
    for f in flds:      # a model the workflow names but this server lacks: suggest the installed sibling
        if f["type"] == "combo" and f.get("choices") and f["value"] not in f["choices"] and isinstance(f["value"], str):
            alt = model_alternative(f["value"], f["choices"])
            if alt:
                f["suggested"] = alt
    return {"workflow": workflow, "fields": flds, "missing_models": missing_models(h, wf),
            "outputs": [k for k, v in api.items() if (info.get(v["class_type"]) or {}).get("output_node")]}


@router.post("/{host_id}/generate")
def api_generate(host_id: str, b: GenerateBody):
    h = _host_or_404(host_id)
    if not h["enabled"]:
        raise HTTPException(409, f"{h['name']} is disabled")
    if _is_a1(h):
        if b.api is not None or (b.workflow or image_a1111.WORKFLOW_ID) != image_a1111.WORKFLOW_ID:
            raise HTTPException(400, f"{KINDS[h['kind']]} hosts only offer {image_a1111.WORKFLOW_ID}")
        api, flds = image_a1111.form(h)
        do_submit = image_a1111.submit
    else:
        if b.api is not None:
            api, info = to_api(h, b.api)
        elif b.workflow:
            api, info = to_api(h, load_workflow(h, b.workflow))
        else:
            raise HTTPException(400, "pass a workflow id or an api prompt")
        if not any((info.get(v["class_type"]) or {}).get("output_node") for v in api.values()):
            raise HTTPException(422, "the workflow has no output node (add a Save Image or Preview Image node)")
        flds = fields(api, info)
        do_submit = submit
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
            if b.randomize_seed or base < 0:          # -1 = "random" on A1111
                val = fresh.setdefault(base, random.randint(0, hi))
            else:
                val = (base + i) % (hi + 1)
            cur[f["node"]]["inputs"][f["input"]] = val
        res = do_submit(h, cur)
        res["seeds"] = {f["key"]: cur[f["node"]]["inputs"][f["input"]] for f in seeds}
        jobs.append(res)
    return {"jobs": jobs}


@router.get("/{host_id}/jobs/{prompt_id}")
def api_job(host_id: str, prompt_id: str):
    if not re.match(r"^[A-Za-z0-9-]{1,64}$", prompt_id):
        raise HTTPException(400, "invalid prompt id")
    h = _host_or_404(host_id)
    return image_a1111.job_status(h, prompt_id) if _is_a1(h) else job_status(h, prompt_id)


@router.get("/{host_id}/jobs/{prompt_id}/prompt")
def api_job_prompt(host_id: str, prompt_id: str):
    """The prompt text a finished run used (from ComfyUI's history), for the prompt bank."""
    if not re.match(r"^[A-Za-z0-9-]{1,64}$", prompt_id):
        raise HTTPException(400, "invalid prompt id")
    h = _host_or_404(host_id)
    if _is_a1(h):
        raise HTTPException(404, "A1111-style servers keep no prompt history")
    e = (_json(h, "GET", f"/history/{prompt_id}") or {}).get(prompt_id)
    if not e:
        raise HTTPException(404, "that run is no longer in ComfyUI's history")
    api = (e.get("prompt") or [None, None, {}])[2] or {}
    negs = _neg_sources(api)
    pos, neg = [], []
    for nid, node in sorted(api.items(), key=lambda x: (len(x[0]), x[0])):
        if not isinstance(node, dict):
            continue
        ct = node.get("class_type", "")
        for k, v in (node.get("inputs") or {}).items():
            if not isinstance(v, str) or not v.strip():
                continue
            # any encoder's text input (CLIPTextEncode, Krea2EditGroundedEncode...) or a string primitive
            if not (k in ("text", "prompt", "text_g", "text_l", "positive_prompt", "negative_prompt")
                    or (ct in PRIMITIVE_NODES and ct.startswith("PrimitiveString"))):
                continue
            (neg if nid in negs or k == "negative_prompt" else pos).append(v)
    seen = set()
    dedup = lambda xs: [x for x in xs if not (x in seen or seen.add(x))]
    pos, neg = dedup(pos), dedup(neg)
    return {"positive": pos[0] if pos else "", "negative": neg[0] if neg else "",
            "all_positive": pos, "all_negative": neg}


@router.get("/{host_id}/jobs/{prompt_id}/preview")
def api_job_preview(host_id: str, prompt_id: str):
    """Newest latent preview of a running job (from the websocket watcher)."""
    h = _host_or_404(host_id)
    if _is_a1(h):
        pv = image_a1111.preview(h, prompt_id)
    else:
        w = watcher(h, create=False)
        pv = w.preview(prompt_id) if w else None
    if pv is None:
        raise HTTPException(404, "no preview yet")
    return Response(pv[0], media_type=pv[1], headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@router.get("/{host_id}/history")
def api_history(host_id: str, limit: int = 24):
    h = _host_or_404(host_id)
    if _is_a1(h):
        return {"items": image_a1111.history(h, max(1, min(200, limit)))}
    hist = _json(h, "GET", f"/history?max_items={max(1, min(200, limit))}")
    base = local_output_dir(h)
    items = []
    for pid, e in (hist or {}).items():
        outs = [o for o in _outputs(e) if o["type"] == "output"
                # a deleted image stays in ComfyUI's history while its run has other outputs
                and (base is None or (base / o["subfolder"] / o["filename"]).is_file())]
        if not outs:
            continue
        st = e.get("status") or {}
        ts = max((m[1].get("timestamp", 0) for m in st.get("messages") or []
                  if isinstance(m, list) and len(m) > 1 and isinstance(m[1], dict)), default=0)
        items.append({"prompt_id": pid, "status": st.get("status_str"), "ts": ts, "outputs": outs})
    items.sort(key=lambda x: x["ts"], reverse=True)
    return {"items": items[:limit]}


@router.get("/{host_id}/view")
def api_view(host_id: str, request: Request, filename: str, subfolder: str = "", type: str = "output",
             download: bool = False):
    h = _host_or_404(host_id)
    disp = f"{'attachment' if download else 'inline'}; filename*=UTF-8''{quote(filename)}"
    if _is_a1(h):
        if type != "local":
            raise HTTPException(400, "invalid file reference")
        data, ctype = image_a1111.view(h, filename)
        return Response(data, media_type=ctype, headers={"Cache-Control": "private, max-age=86400",
                                                         "Content-Disposition": disp,
                                                         "X-Content-Type-Options": "nosniff"})
    if not FILE_RE.match(filename) or filename in (".", "..") or not SUBFOLDER_RE.match(subfolder) \
            or subfolder.startswith("/") or type not in VIEW_TYPES:
        raise HTTPException(400, "invalid file reference")
    # videos: pass Range through so the browser can seek without fetching the whole file
    rng = request.headers.get("range") if media_of(filename) == "video" else None
    if rng and not re.fullmatch(r"bytes=\d*-\d*", rng):
        rng = None
    r = _req(h, "GET", "/view", params={"filename": filename, "subfolder": subfolder, "type": type}, timeout=120.0,
             headers={"Range": rng} if rng else None)
    if r.status_code not in (200, 206):
        raise HTTPException(404 if r.status_code == 404 else 502, f"{h['name']}: /view HTTP {r.status_code}")
    ctype = r.headers.get("content-type", "application/octet-stream")
    if not ctype.startswith(("image/", "video/")):
        ctype = "application/octet-stream"
    hdrs = {"Cache-Control": "private, max-age=86400", "Content-Disposition": disp,
            "X-Content-Type-Options": "nosniff"}
    if media_of(filename) == "video":
        hdrs["Accept-Ranges"] = "bytes"
        if r.status_code == 206 and r.headers.get("content-range"):
            hdrs["Content-Range"] = r.headers["content-range"]
    return Response(r.content, status_code=r.status_code, media_type=ctype, headers=hdrs)


def _upload_input(h: dict, filename: str, data: bytes, ctype: str) -> str:
    """Store image bytes in ComfyUI's input/ (for LoadImage). Returns the name to put in the input."""
    r = _req(h, "POST", "/upload/image", files={"image": (filename, data, ctype)}, data={"type": "input"})
    if r.status_code != 200:
        raise HTTPException(502, f"{h['name']}: upload HTTP {r.status_code}: {r.text[:200]}")
    body = r.json()
    name = body.get("name") or filename
    return f"{body['subfolder']}/{name}" if body.get("subfolder") else name


def _comfy_only(h: dict, what: str):
    if _is_a1(h):
        raise HTTPException(400, f"{what} are only supported on ComfyUI hosts")


@router.post("/{host_id}/upload")
async def api_upload(host_id: str, request: Request, filename: str):
    """Raw image body -> ComfyUI input/ (for LoadImage). Returns the stored name."""
    h = _host_or_404(host_id)
    _comfy_only(h, "image inputs")
    video = bool(VIDEO_EXT_RE.search(filename))
    if not FILE_RE.match(filename) or not (video or re.search(r"\.(png|jpe?g|webp|gif|bmp)$", filename, re.I)):
        raise HTTPException(400, "filename must be a png/jpg/webp/gif/bmp image or an mp4/webm/mov/mkv video")
    data = await request.body()
    if not data:
        raise HTTPException(400, "empty upload")
    if len(data) > (VIDEO_MAX_UPLOAD if video else MAX_UPLOAD):
        raise HTTPException(413, "video too large (512 MB max)" if video else "image too large (32 MB max)")
    if video and not sniff_video(data):
        raise HTTPException(415, "that file is not an MP4, MOV, WebM or MKV video")
    ctype = request.headers.get("content-type") or "application/octet-stream"
    return {"name": _upload_input(h, filename, data, ctype)}


IMAGE_MAGIC = ((b"\x89PNG\r\n\x1a\n", "png", "image/png"), (b"\xff\xd8\xff", "jpg", "image/jpeg"),
               (b"GIF87a", "gif", "image/gif"), (b"GIF89a", "gif", "image/gif"), (b"BM", "bmp", "image/bmp"))


def sniff_image(data: bytes) -> tuple[str, str] | None:
    """(extension, mime) from the file's own bytes; None when it is not an image ComfyUI loads."""
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp", "image/webp"
    for magic, ext, mime in IMAGE_MAGIC:
        if data.startswith(magic):
            return ext, mime
    return None


def sniff_video(data: bytes) -> tuple[str, str] | None:
    """(extension, mime) of an MP4/MOV (ftyp box) or WebM/MKV (EBML) file; None otherwise."""
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return ("mov", "video/quicktime") if data[8:10] == b"qt" else ("mp4", "video/mp4")
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return ("webm", "video/webm") if b"webm" in data[:64] else ("mkv", "video/x-matroska")
    return None


def _ref_name(stem: str, ext: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._")[:80] or "ref"
    stem = re.sub(r"\.(png|jpe?g|webp|gif|bmp|mp4|webm|mov|mkv|m4v)$", "", stem, flags=re.I) or "ref"
    return f"{stem}.{ext}"


_url_transport = None      # tests swap in an httpx.MockTransport


def fetch_url_image(url: str) -> tuple[bytes, str, str]:
    """Download an image for use as a reference: http(s) only, size-capped, content sniffed."""
    u = urlsplit(url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise HTTPException(400, "URL must start with http:// or https://")
    try:
        with httpx.Client(timeout=API_TIMEOUT, follow_redirects=True, max_redirects=5, transport=_url_transport,
                          headers={"User-Agent": "inference-console/1 (reference image)"}) as c:
            with c.stream("GET", url.strip()) as r:
                if r.status_code != 200:
                    raise HTTPException(502, f"URL returned HTTP {r.status_code}")
                if int(r.headers.get("content-length") or 0) > MAX_UPLOAD:
                    raise HTTPException(413, "image too large (32 MB max)")
                buf = bytearray()
                for chunk in r.iter_bytes():
                    buf += chunk
                    if len(buf) > MAX_UPLOAD:
                        raise HTTPException(413, "image too large (32 MB max)")
                final = str(r.url)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"could not fetch the URL: {_err(e)}")
    kind = sniff_image(bytes(buf))
    if not kind:
        raise HTTPException(415, "the URL is not a PNG, JPEG, WebP, GIF or BMP image")
    stem = Path(urlsplit(final).path).name or "ref"
    return bytes(buf), _ref_name(stem, kind[0]), kind[1]


class RefBody(BaseModel):
    url: str | None = None
    output: dict | None = None        # {filename, subfolder, type} of an image on this host


def _check_file_ref(o: dict, types=VIEW_TYPES) -> tuple[str, str, str]:
    fn, sub, typ = str(o.get("filename") or ""), str(o.get("subfolder") or ""), str(o.get("type") or "output")
    if not FILE_RE.match(fn) or fn in (".", "..") or not SUBFOLDER_RE.match(sub) or sub.startswith("/") \
            or typ not in types:
        raise HTTPException(400, "invalid file reference")
    return fn, sub, typ


@router.post("/{host_id}/ref")
def api_ref(host_id: str, b: RefBody):
    """Make a reference image available to LoadImage from a URL or from one of this host's outputs."""
    h = _host_or_404(host_id)
    _comfy_only(h, "image inputs")
    if bool(b.url) == bool(b.output):
        raise HTTPException(400, "pass either url or output")
    if b.url:
        data, name, ctype = fetch_url_image(b.url)
    else:
        fn, sub, typ = _check_file_ref(b.output)
        if typ == "input":                        # already loadable as is
            return {"name": f"{sub}/{fn}" if sub else fn}
        r = _req(h, "GET", "/view", params={"filename": fn, "subfolder": sub, "type": typ}, timeout=60.0)
        if r.status_code != 200:
            raise HTTPException(404 if r.status_code == 404 else 502, f"{h['name']}: /view HTTP {r.status_code}")
        data = r.content
        kind = sniff_image(data) or sniff_video(data)
        if not kind:
            raise HTTPException(415, "that output is not an image or a video")
        name, ctype = _ref_name(Path(fn).stem, kind[0]), kind[1]
    return {"name": _upload_input(h, name, data, ctype)}


# ---------------------------------------------------------------- deleting outputs
_OUTDIR_CACHE: dict[str, tuple[float, Path | None]] = {}
OUTDIR_TTL = 300.0


def _is_local_address(host: str) -> bool:
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    for a in addrs:
        if a.startswith("127.") or a == "::1":
            return True
        fam = socket.AF_INET6 if ":" in a else socket.AF_INET
        try:
            with socket.socket(fam, socket.SOCK_DGRAM) as s:
                s.bind((a, 0))                    # only binds when the address is on this machine
                return True
        except OSError:
            continue
    return False


def _output_dir_from_argv(argv: list) -> Path | None:
    argv = [str(a) for a in argv or []]
    for flag in ("--output-directory", "--base-directory"):
        for i, a in enumerate(argv):
            val = argv[i + 1] if a == flag and i + 1 < len(argv) else a.split("=", 1)[1] if a.startswith(flag + "=") else None
            if val:
                return Path(val) / ("output" if flag == "--base-directory" else "")
    main = next((a for a in argv if a.endswith("main.py")), None)
    return Path(main).resolve().parent / "output" if main else None


def local_output_dir(h: dict) -> Path | None:
    """ComfyUI's output folder when that ComfyUI runs on this machine, else None."""
    if _is_a1(h):
        return image_a1111._out_dir(h)
    hit = _OUTDIR_CACHE.get(h["id"])
    if hit and time.time() - hit[0] < OUTDIR_TTL:
        return hit[1]
    d = None
    try:
        if _is_local_address(urlsplit(h["base_url"]).hostname or ""):
            stats = _json(h, "GET", "/system_stats")
            cand = _output_dir_from_argv(((stats or {}).get("system") or {}).get("argv"))
            if cand and cand.is_dir() and os.access(cand, os.W_OK):
                d = cand.resolve()
    except HTTPException:
        d = None
    _OUTDIR_CACHE[h["id"]] = (time.time(), d)
    return d


class DeleteBody(BaseModel):
    items: list[dict]                 # [{filename, subfolder, type, prompt_id?}]


def _inside(base: Path, p: Path) -> bool:
    try:
        p.relative_to(base)
        return True
    except ValueError:
        return False


@router.get("/{host_id}/outputs/capabilities")
def api_output_caps(host_id: str):
    h = _host_or_404(host_id)
    return {"delete_files": local_output_dir(h) is not None}


@router.post("/{host_id}/outputs/delete")
def api_delete_outputs(host_id: str, b: DeleteBody):
    """Delete output images (wonky renders). Returns what was removed and what could not be."""
    h = _host_or_404(host_id)
    if not b.items or len(b.items) > 200:
        raise HTTPException(400, "pass 1-200 items")
    base = local_output_dir(h)
    deleted, kept, pids = [], [], set()
    for it in b.items:
        fn, sub, typ = _check_file_ref(it, ("local",) if _is_a1(h) else ("output", "temp"))
        pid = str(it.get("prompt_id") or "")
        if pid and re.match(r"^[A-Za-z0-9-]{1,64}$", pid):
            pids.add(pid)
        if base is None or typ == "temp":
            kept.append(fn)
            continue
        p = (base / sub / fn).resolve()
        if not _inside(base, p) or not p.is_file():
            kept.append(fn)
            continue
        p.unlink()
        deleted.append(fn)
    hidden = []
    if not _is_a1(h) and pids:
        for pid in pids:
            try:
                e = (_json(h, "GET", f"/history/{pid}") or {}).get(pid)
            except HTTPException:
                continue
            left = [o for o in _outputs(e or {}) if o["type"] == "output"
                    and (base is None or (base / o.get("subfolder", "") / o["filename"]).is_file())]
            if base is None or not left:          # remote: hiding the run is all ComfyUI allows
                if _req(h, "POST", "/history", json={"delete": [pid]}).status_code < 400:
                    hidden.append(pid)
    return {"deleted": deleted, "not_deleted": kept, "history_removed": hidden,
            "files_deletable": base is not None}


@router.post("/{host_id}/interrupt")
def api_interrupt(host_id: str, prompt_id: str | None = None):
    h = _host_or_404(host_id)
    if _is_a1(h):
        return {"ok": image_a1111.interrupt(h, prompt_id)}
    if prompt_id:   # drop it from the pending queue too (no-op when it is already running)
        _req(h, "POST", "/queue", json={"delete": [prompt_id]})
    r = _req(h, "POST", "/interrupt", json={"prompt_id": prompt_id} if prompt_id else {})
    return {"ok": r.status_code < 400}


# ---------------------------------------------------------------- releasing VRAM
# ComfyUI's POST /free only sets a flag its worker acts on (unload models, reset caches,
# torch empty_cache). On ROCm with comfy-aimdo loaded, several GB stay allocated outside
# PyTorch after that and only go back to the driver when the process exits. So Free VRAM
# measures what /free actually released and, when ComfyUI is a systemd user unit on this
# machine, offers a restart of that unit as the reliable release.
FREE_SETTLE_S = 4.0
_UNIT_CACHE: dict[str, tuple[float, str | None]] = {}


def _systemctl(*args, timeout=30):
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True,
                          timeout=timeout, stdin=subprocess.DEVNULL)


def _port_of(argv: list[str]) -> int:
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv) and argv[i + 1].isdigit():
            return int(argv[i + 1])
        if a.startswith("--port=") and a[7:].isdigit():
            return int(a[7:])
    return 8188


def comfy_unit(h: dict) -> str | None:
    """The systemd user unit running this ComfyUI, when it runs on the panel's machine."""
    if _is_a1(h):
        return None
    hit = _UNIT_CACHE.get(h["id"])
    if hit and time.time() - hit[0] < OUTDIR_TTL:
        return hit[1]
    unit = None
    u = urlsplit(h["base_url"])
    try:
        if _is_local_address(u.hostname or ""):
            want = u.port or 8188
            out = _systemctl("list-units", "--type=service", "--state=running", "--plain", "--no-legend").stdout
            for line in out.splitlines():
                name = line.split(None, 1)[0] if line.strip() else ""
                if not name.endswith(".service"):
                    continue
                pid = _systemctl("show", name, "-p", "MainPID", "--value").stdout.strip()
                if not pid.isdigit() or pid == "0":
                    continue
                try:
                    argv = [a for a in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0") if a]
                except OSError:
                    continue
                if any(a.endswith("main.py") for a in argv) and _port_of(argv) == want:
                    unit = name
                    break
            if unit is None:      # stopped: find it by its unit file
                for f in sorted(Path(os.path.expanduser("~/.config/systemd/user")).glob("*.service")):
                    try:
                        argv = comfy_gpu._exec_argv(f.read_text())
                    except OSError:
                        continue
                    if any(a.endswith("main.py") for a in argv) and _port_of(argv) == want:
                        unit = f.name
                        break
    except (OSError, subprocess.SubprocessError):
        unit = None
    _UNIT_CACHE[h["id"]] = (time.time(), unit)
    return unit


def _vram(h: dict) -> dict:
    """Free/total VRAM of the first device, in bytes ({} when the server does not say)."""
    try:
        d = ((_json(h, "GET", "/system_stats") or {}).get("devices") or [{}])[0]
        return {"free": int(d["vram_free"]), "total": int(d["vram_total"])}
    except (HTTPException, KeyError, TypeError, ValueError, IndexError):
        return {}


def _busy(h: dict) -> int:
    try:
        q = _json(h, "GET", "/queue") or {}
        return len(q.get("queue_running") or []) + len(q.get("queue_pending") or [])
    except HTTPException:
        return 0


@router.post("/{host_id}/free")
def api_free(host_id: str, b: FreeBody):
    h = _host_or_404(host_id)
    if _is_a1(h):
        image_a1111.free(h)
        return {"ok": True}
    before = _vram(h)
    r = _req(h, "POST", "/free", json={"unload_models": b.unload_models, "free_memory": b.free_memory})
    if r.status_code >= 400:
        raise HTTPException(502, f"{h['name']}: /free HTTP {r.status_code}")
    after = before
    if before:
        deadline = time.time() + FREE_SETTLE_S     # the worker acts on the flag asynchronously
        while time.time() < deadline:
            time.sleep(0.5)
            after = _vram(h) or after
            if after.get("free", 0) - before["free"] > 256 << 20:
                time.sleep(0.5)
                after = _vram(h) or after
                break
    out = {"ok": True, "unit": comfy_unit(h), "busy": _busy(h)}
    if before and after:
        out.update(freed=max(0, after["free"] - before["free"]), vram_free=after["free"],
                   vram_total=after["total"], vram_used=after["total"] - after["free"])
    return out


@router.post("/{host_id}/restart")
def api_restart(host_id: str, b: RestartBody):
    """Restart the ComfyUI systemd user unit on this machine: the only full VRAM release."""
    h = _host_or_404(host_id)
    unit = comfy_unit(h)
    if not unit:
        raise HTTPException(409, f"{h['name']} is not a systemd user service on this machine, so the panel cannot restart it")
    busy = _busy(h)
    if busy and b.when_idle:
        return _restart_when_idle(h, unit, busy)
    if busy and not b.force:
        raise HTTPException(409, f"{h['name']} has {busy} job(s) queued or running; restarting would drop them")
    return _restart_now(h, unit)


_PENDING_RESTART: dict[str, float] = {}     # host id -> when the deferred restart was asked for
PENDING_RESTART_MAX_S = 6 * 3600


def _restart_when_idle(h: dict, unit: str, busy: int) -> dict:
    """Restart once ComfyUI's queue is empty, so queued renders are not dropped."""
    with _lock:
        if h["id"] in _PENDING_RESTART:
            return {"ok": True, "scheduled": True, "unit": unit, "busy": busy}
        _PENDING_RESTART[h["id"]] = time.time()

    def run():
        try:
            idle = 0
            while time.time() - _PENDING_RESTART.get(h["id"], 0) < PENDING_RESTART_MAX_S:
                time.sleep(RESTART_POLL_S)
                if _busy(h) == 0:
                    idle += 1
                    if idle >= 2:          # two empty reads in a row: not between two submits
                        try:
                            _restart_now(h, unit)
                        except HTTPException:
                            pass
                        return
                else:
                    idle = 0
        finally:
            with _lock:
                _PENDING_RESTART.pop(h["id"], None)
    threading.Thread(target=run, daemon=True, name="comfy-restart-when-idle").start()
    return {"ok": True, "scheduled": True, "unit": unit, "busy": busy}


RESTART_POLL_S = 5.0


def _restart_now(h: dict, unit: str) -> dict:
    before = _vram(h)
    r = _systemctl("restart", unit, timeout=90)
    if r.returncode != 0:
        raise HTTPException(502, f"systemctl restart {unit}: {(r.stderr or r.stdout).strip()[:300]}")
    _info_cache.pop(h["id"], None)
    after = {}
    deadline = time.time() + 120
    while time.time() < deadline:
        time.sleep(1.0)
        after = _vram(h)
        if after:
            break
    if not after:
        raise HTTPException(504, f"{unit} restarted but ComfyUI did not answer within 2 minutes")
    out = {"ok": True, "unit": unit, "vram_free": after["free"], "vram_total": after["total"],
           "vram_used": after["total"] - after["free"]}
    if before:
        out["freed"] = max(0, after["free"] - before["free"])
    return out


# ---------------------------------------------------------------- which GPU ComfyUI runs on
DGPU_MIN_FREE = 6 << 30          # below this a discrete card is effectively taken


class GpuBody(BaseModel):
    index: int
    force: bool = False              # move even with jobs queued or the card nearly full


def _gpu_unit(h: dict) -> str:
    unit = comfy_unit(h)
    if not unit:
        raise HTTPException(409, f"{h['name']} is not a systemd user service on this machine, so the panel cannot move it")
    return unit


@router.get("/{host_id}/gpus")
def api_gpus(host_id: str):
    h = _host_or_404(host_id)
    unit = _gpu_unit(h)
    try:
        pl = comfy_gpu.placement(unit)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    active = _systemctl("is-active", unit).stdout.strip()
    return {**pl, "active": active, "gpus": comfy_gpu.gpus()}


@router.post("/{host_id}/gpu")
def api_gpu(host_id: str, b: GpuBody):
    """Move ComfyUI to another GPU (drop-in), then (re)start it there."""
    h = _host_or_404(host_id)
    unit = _gpu_unit(h)
    devs = comfy_gpu.gpus()
    dev = next((g for g in devs if g["index"] == b.index), None)
    if dev is None:
        raise HTTPException(400, f"no GPU with index {b.index}")
    pl = comfy_gpu.placement(unit)
    active = _systemctl("is-active", unit).stdout.strip() == "active"
    if active and not b.force:
        busy = _busy(h)
        if busy:
            raise HTTPException(409, f"{h['name']} has {busy} job(s) queued or running; moving it would drop them")
    if not dev["integrated"] and not b.force and dev.get("vram_total") and dev.get("vram_used") is not None:
        # ComfyUI's own usage frees up when it leaves, so only count it if it isn't already there
        free = dev["vram_total"] - dev["vram_used"]
        if (pl["current"] != b.index or not active) and free < DGPU_MIN_FREE:
            raise HTTPException(409, f"{dev['name']} only has {free / 2**30:.1f} GB free; something else (a chat model?) is "
                                     f"using {dev['vram_used'] / 2**30:.1f} GB. Stop it first, or move anyway.")
    try:
        pl = comfy_gpu.move(unit, b.index, devs)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(409, str(e))
    r = _systemctl("restart", unit, timeout=90)
    if r.returncode != 0:
        raise HTTPException(502, f"systemctl restart {unit}: {(r.stderr or r.stdout).strip()[:300]}")
    _info_cache.pop(h["id"], None)
    _UNIT_CACHE.pop(h["id"], None)
    deadline = time.time() + 150
    while time.time() < deadline:
        time.sleep(1.0)
        if _vram(h):
            break
    else:
        raise HTTPException(504, f"{unit} restarted on {dev['name']} but ComfyUI did not answer within 2.5 minutes")
    return {"ok": True, **pl, "gpu": dev["name"]}


@router.post("/{host_id}/import")
def api_import(host_id: str, b: ImportBody):
    """Store a workflow panel-side. Accepts UI format or Export (API) format; validated first."""
    h = _host_or_404(host_id)
    if _is_a1(h):
        raise HTTPException(400, "workflows can only be imported into ComfyUI hosts")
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
