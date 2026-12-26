"""Fit-ranked quants for the Hugging Face file list.

GET /api/hf/rank?repo=...&ctx=...&goal=... takes the same tree as /api/hf/files, groups
split GGUF shards into one pack, and labels every pack with the panel's own VRAM estimator
(estimate_vram) and its MoE expert-split logic:

    vram     "fits in VRAM"              (dense full offload fits the usable budget)
    hybrid   "hybrid (experts in RAM)"   (MoE only: attention on GPU, experts in RAM)
    too_big  "too big"

and stars the recommended quant per goal:

    quality       the largest quant that fits fully in VRAM at the chosen ctx
    speed         the largest quant that fits with headroom (estimate <= 85% of usable)
    long_context  the largest quant that fits fully at 128k ctx (q8_0 KV cache)

Architecture numbers (block count, KV heads, head size, expert count) come from a ranged
read of the first few MiB of one GGUF in the repo, since the HF tree only has sizes.
When that probe fails the estimator falls back to its defaults and `meta_source` says so.
"""
from __future__ import annotations

import re
import struct
import threading
import time
from pathlib import PurePosixPath
from typing import Any, Callable

import httpx
from fastapi import APIRouter, HTTPException

P: Any = None          # the panel module, set by bind()

QUANT_RE = re.compile(r"((?:IQ|TQ)\d_[0-9A-Z_]+|Q\d_[0-9A-Z_]+|MXFP4(?:_MOE)?|BF16|FP16|F16|F32)", re.I)
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})$")
MOE_RE = re.compile(r"\bA\d+B\b|\bA\d+x\d+B\b|[Mm]oe\b|[Mm]ixture")
LONG_CTX = 131072
HEADROOM = 0.85
PROBE_BYTES = 4 << 20
_META_CACHE: dict[str, tuple[float, dict]] = {}
_META_TTL = 6 * 3600
_META_LOCK = threading.Lock()

LABELS = {"vram": "fits in VRAM", "hybrid": "hybrid (experts in RAM)", "too_big": "too big"}


def bind(panel_module):
    global P
    P = panel_module


# ---------------------------------------------------------------- gguf header from bytes
_FMT = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
        6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


def parse_gguf_prefix(buf: bytes) -> dict:
    """Parse as many GGUF header KVs as `buf` holds. A truncated buffer (the normal case
    for a ranged read: tokenizer arrays come after the architecture keys) returns what
    was parsed so far instead of raising."""
    out: dict = {}
    per_layer: dict = {}
    if len(buf) < 24 or buf[:4] != b"GGUF":
        return out
    version = struct.unpack_from("<I", buf, 4)[0]
    if version < 2:
        return out
    kv_count = struct.unpack_from("<Q", buf, 16)[0]
    pos = 24

    def take(n):
        nonlocal pos
        if pos + n > len(buf):
            raise EOFError
        b = buf[pos:pos + n]
        pos += n
        return b

    def rstr():
        n = struct.unpack("<Q", take(8))[0]
        return take(n).decode("utf-8", "replace")

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et = struct.unpack("<I", take(4))[0]
            n = struct.unpack("<Q", take(8))[0]
            if et == 8:
                return [rstr() for _ in range(n)]
            fmt, sz = _FMT[et]
            if n > 512:           # long numeric arrays (token types): skip the payload
                take(sz * n)
                return []
            return [struct.unpack(fmt, take(sz))[0] for _ in range(n)]
        fmt, sz = _FMT[t]
        return struct.unpack(fmt, take(sz))[0]

    try:
        for _ in range(int(kv_count)):
            key = rstr()
            t = struct.unpack("<I", take(4))[0]
            if t not in _FMT and t not in (8, 9):
                break
            val = rval(t)
            arch = out.get("general.architecture")
            if key.startswith("general.") or (arch and key.startswith(arch + ".")):
                if isinstance(val, list):
                    if val and not isinstance(val[0], str):
                        out[key] = val[0]
                        if key.endswith((".attention.head_count_kv", ".attention.sliding_window_pattern")):
                            per_layer[key] = val
                else:
                    out[key] = val
            elif key.startswith("tokenizer."):
                break             # architecture keys are done; nothing more we need
    except (EOFError, struct.error, KeyError):
        pass
    if per_layer:
        out["per_layer"] = per_layer
    return out


def meta_from_header(md: dict) -> dict:
    arch = md.get("general.architecture") or ""
    if not arch:
        return {}
    embd = md.get(f"{arch}.embedding_length", 0) or 0
    n_head = md.get(f"{arch}.attention.head_count", 0) or 0
    n_kv = md.get(f"{arch}.attention.head_count_kv", n_head) or n_head
    k_len = md.get(f"{arch}.attention.key_length", (embd // n_head) if n_head else 128) or 128
    v_len = md.get(f"{arch}.attention.value_length", k_len) or k_len
    out = {"arch": arch, "blocks": md.get(f"{arch}.block_count", 0) or 0,
           "n_kv": n_kv, "k_len": k_len, "v_len": v_len,
           "experts": md.get(f"{arch}.expert_count", 0) or 0,
           "ctx_len": md.get(f"{arch}.context_length", 0) or 0}
    fai = md.get(f"{arch}.full_attention_interval", 0) or 0
    if fai > 1:
        out["attn_layers"] = out["blocks"] // fai
    layout = getattr(P, "kv_layout", None)
    if layout:
        out["kv_layout"] = layout({**md, **(md.get("per_layer") or {})})
    return {k: v for k, v in out.items() if v}


def _default_fetch(url: str, headers: dict) -> bytes:
    h = dict(headers)
    h["Range"] = f"bytes=0-{PROBE_BYTES - 1}"
    with httpx.stream("GET", url, headers=h, follow_redirects=True,
                      timeout=httpx.Timeout(10.0, read=20.0)) as r:
        if r.status_code not in (200, 206):
            return b""
        buf = bytearray()
        for chunk in r.iter_bytes(1 << 16):
            buf += chunk
            if len(buf) >= PROBE_BYTES:
                break
        return bytes(buf[:PROBE_BYTES])


FETCH: Callable[[str, dict], bytes] = _default_fetch


def probe_repo_meta(repo: str, path: str) -> dict:
    """Architecture numbers for one repo (all quants of a model share them). Cached."""
    now = time.time()
    with _META_LOCK:
        hit = _META_CACHE.get(repo)
        if hit and now - hit[0] < _META_TTL:
            return hit[1]
    try:
        hdrs = P._hf_headers() if P is not None else {}
        buf = FETCH(f"https://huggingface.co/{repo}/resolve/main/{path}", hdrs)
        meta = meta_from_header(parse_gguf_prefix(buf))
    except Exception:
        meta = {}
    with _META_LOCK:
        _META_CACHE[repo] = (now, meta)
        while len(_META_CACHE) > 64:
            _META_CACHE.pop(next(iter(_META_CACHE)))
    return meta


# ---------------------------------------------------------------- grouping & ranking
def quant_of(name: str) -> str:
    stem = PurePosixPath(name).stem
    stem = SPLIT_RE.sub("", stem)
    found = QUANT_RE.findall(stem)
    return found[-1].upper() if found else "?"


def group_files(files: list[dict]) -> list[dict]:
    """Collapse `X-00001-of-00003.gguf` shards into one pack. mmproj/MTP sidecars are kept
    as their own accessory groups (no fit label)."""
    groups: dict[str, dict] = {}
    order = []
    for f in files:
        path = f.get("path") or ""
        p = PurePosixPath(path)
        stem = p.stem
        m = SPLIT_RE.search(stem)
        base = stem[: m.start()] if m else stem
        key = str(p.parent / base)
        g = groups.get(key)
        if g is None:
            low = p.name.lower()
            g = {"key": key, "name": base, "quant": quant_of(p.name), "files": [], "size": 0,
                 "shards_expected": int(m.group(2)) if m else 1,
                 "accessory": ("mmproj" in low) or low.startswith("mtp-")}
            groups[key] = g
            order.append(key)
        g["files"].append(path)
        g["size"] += int(f.get("size") or 0)
    out = []
    for k in order:
        g = groups[k]
        g["files"].sort()
        g["shards"] = len(g["files"])
        g["complete"] = g["shards"] >= g["shards_expected"]
        out.append(g)
    return out


def rank(files: list[dict], *, ctx: int, meta: dict | None = None, name_hint: str = "",
         vit: dict | None = None, mem_total_mb: float | None = None) -> dict:
    """Label every pack and pick the recommended quant per goal. Pure apart from the
    panel's estimate_vram (stubbed in tests)."""
    meta = dict(meta or {})
    groups = group_files(files)
    moe_name = bool(MOE_RE.search(name_hint or "")) or any(MOE_RE.search(g["name"]) for g in groups)
    moe = bool(meta.get("experts")) or moe_name
    if vit is None:
        vit = P.vitals()
    if mem_total_mb is None:
        mem_total_mb = float(((vit or {}).get("mem") or {}).get("total_gb") or 0) * 1024
    est = P.estimate_vram
    for g in groups:
        g["fit"] = None
        g["label"] = ""
        if g["accessory"] or not g["size"]:
            continue
        mm = {**meta, "size": g["size"], "moe": moe, "path": "", "name": g["name"]}
        full = est(mm, ctx=ctx, ngl=99, preset="dense-gpu", vit=vit, srv_running=True)
        g["est_vram_mb"] = full.get("total_vram_mb")
        g["usable_mb"] = full.get("usable_mb")
        ratio = (full.get("total_vram_mb") or 0) / max(1, full.get("usable_mb") or 1)
        g["headroom_ok"] = ratio <= HEADROOM
        if full.get("status") in ("fit", "tight"):
            g["fit"] = "vram"
        else:
            split = est(mm, ctx=ctx, ngl=99, preset="moe-split", vit=vit, srv_running=True) if moe else None
            ram_ok = (not mem_total_mb) or (split or {}).get("total_ram_mb", 0) <= mem_total_mb * 0.85
            if split and split.get("status") in ("fit", "tight") and ram_ok:
                g["fit"] = "hybrid"
                g["est_vram_mb"] = split.get("total_vram_mb")
                g["est_ram_mb"] = split.get("total_ram_mb")
            else:
                g["fit"] = "too_big"
        lc = est(mm, ctx=LONG_CTX, ngl=99, ctk="q8_0", ctv="q8_0", preset="dense-gpu",
                 vit=vit, srv_running=True)
        g["fits_128k"] = lc.get("status") in ("fit", "tight")
        g["label"] = LABELS[g["fit"]]
    cands = [g for g in groups if g.get("fit") and g["complete"]]   # never star a partial pack

    def biggest(pred):
        pool = [g for g in cands if pred(g)]
        return max(pool, key=lambda g: g["size"])["key"] if pool else None

    rec = {
        "quality": biggest(lambda g: g["fit"] == "vram"),
        "speed": biggest(lambda g: g["fit"] == "vram" and g["headroom_ok"]),
        "long_context": biggest(lambda g: g.get("fits_128k")),
    }
    for g in groups:
        g["recommended"] = [goal for goal, k in rec.items() if k == g["key"]]
    return {"groups": groups, "recommended": rec, "moe": moe, "ctx": ctx}


# ---------------------------------------------------------------- api
router = APIRouter()


@router.get("/api/hf/rank")
def api_hf_rank(repo: str, ctx: int = 0, goal: str = "quality"):
    if goal not in ("quality", "speed", "long_context"):
        raise HTTPException(400, "goal must be quality, speed or long_context")
    files = P.api_hf_files(repo)
    ctx = int(ctx or P.CFG.get("ctx", 8192) or 8192)
    ctx = max(512, min(1048576, ctx))
    models = [g for g in group_files(files) if not g["accessory"] and g["size"]]
    meta: dict = {}
    if models:
        smallest = min(models, key=lambda g: g["size"])
        meta = probe_repo_meta(repo, smallest["files"][0])
    res = rank(files, ctx=ctx, meta=meta, name_hint=repo)
    by_file = {}
    for g in res["groups"]:
        for i, f in enumerate(g["files"]):
            by_file[f] = {"group": g["key"], "head": i == 0, "shard": i + 1, "shards": g["shards"],
                          "group_size": g["size"], "fit": g["fit"], "label": g["label"],
                          "recommended": g["recommended"], "est_vram_mb": g.get("est_vram_mb"),
                          "fits_128k": g.get("fits_128k"), "complete": g["complete"],
                          "quant": g["quant"]}
    return {"repo": repo, "ctx": ctx, "goal": goal, "moe": res["moe"],
            "meta_source": "gguf header" if meta else "defaults (header probe failed)",
            "meta": meta, "recommended": res["recommended"],
            "star": res["recommended"].get(goal), "groups": res["groups"], "files": by_file}
