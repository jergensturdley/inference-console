"""Quick setup: from a fresh download to a tuned, running model in one click.

GET  /api/quickstart?use=chat   this computer in plain words, the model to run on it, other good
                                choices, and the steps it takes to get there
POST /api/quickstart/start      do those steps: install the engine, download the model, work out the
                                settings, start it, check that it answers, optionally auto-tune
GET  /api/quickstart/job        progress
POST /api/quickstart/cancel     stop after the current step (downloads pause and can resume)

It owns no engine logic: installing, downloading, tuning and launching are the panel's own
functions, run in order. Nothing is downloaded or started without the POST.

Three engines: llama.cpp, which it installs, and Avalon and Keyhole where they are already there.
Avalon leads for Flash-Next, which it is tuned for; other models it runs like the llama.cpp it is a
fork of, so there it is the second choice. Keyhole leads for Qwen4 35B, which it writes two to three
times as fast, but not for long documents: Avalon reads those faster. It leads for Muse Glimmer 1.5 in both.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

import agent_plain as plain

router = APIRouter(prefix="/api/quickstart")
P = None                        # the panel module, bound at import (see panel.py)
GB = 1024 ** 3


def bind(panel_module):
    global P
    P = panel_module


# id -> label, agent goal, the conversation length to aim for
USES: dict[str, dict] = {
    "chat": {"label": "Everyday chat and writing", "goal": "balanced", "ctx": 16384},
    "coding": {"label": "Coding help", "goal": "balanced", "ctx": 32768},
    "docs": {"label": "Long documents", "goal": "max_context", "ctx": 65536},
    "vision": {"label": "Questions about images", "goal": "balanced", "ctx": 16384},
    "speed": {"label": "Fastest replies", "goal": "fastest", "ctx": 8192},
}

# Starter models: ungated GGUF repos whose architecture official llama.cpp releases support.
# files are (name, GB), smallest first; `good` is an editorial 0-10 suitability per use, 0 = not
# offered. active_b is what has to be computed per word, which decides speed on a processor.
# Checked against huggingface.co on 2026-12-26; anything else is one search away in Downloads.
# ponytail: a hand-kept list. If it goes stale, refresh it here; the job re-checks every file.
CATALOG: list[dict] = [
    {"id": "gemma4-e2b", "name": "Gemma 4 E2B", "repo": "unsloth/gemma-4-E2B-it-GGUF", "active_b": 2, "mmproj": ("mmproj-F16.gguf", 0.92),
     "files": [("gemma-4-E2B-it-Q4_K_M.gguf", 2.89)], "good": {"chat": 4, "coding": 2, "docs": 4, "vision": 4, "speed": 5},
     "blurb": "A small model from Google that runs on almost any computer.",
     "meta": {"arch": "gemma4", "blocks": 35, "n_kv": 1, "k_len": 512, "v_len": 512, "ctx_len": 131072,
              "kv_layout": {"window": 512, "k": 1536, "v": 1536, "k_swa": 3072, "v_swa": 3072}}},
    {"id": "gemma4-e4b", "name": "Gemma 4 E4B", "repo": "unsloth/gemma-4-E4B-it-GGUF", "active_b": 4, "mmproj": ("mmproj-F16.gguf", 0.92),
     "files": [("gemma-4-E4B-it-Q4_K_M.gguf", 4.64), ("gemma-4-E4B-it-Q8_0.gguf", 7.63)],
     "good": {"chat": 5.5, "coding": 3.5, "docs": 5, "vision": 5.5, "speed": 6},
     "blurb": "A compact all-rounder from Google that can also look at images.",
     "meta": {"arch": "gemma4", "blocks": 42, "n_kv": 2, "k_len": 512, "v_len": 512, "ctx_len": 131072,
              "kv_layout": {"window": 512, "k": 4096, "v": 4096, "k_swa": 10240, "v_swa": 10240}}},
    {"id": "qwen35-9b", "name": "Qwen3.5 9B", "repo": "unsloth/Qwen3.5-9B-GGUF", "active_b": 9, "mmproj": ("mmproj-F16.gguf", 0.86),
     "files": [("Qwen3.5-9B-Q4_K_M.gguf", 5.29), ("Qwen3.5-9B-Q6_K.gguf", 6.95), ("Qwen3.5-9B-Q8_0.gguf", 8.87)],
     "good": {"chat": 6.5, "coding": 6.3, "docs": 7, "vision": 6.5, "speed": 6},
     "blurb": "A mid-size model that needs little memory for long texts.",
     "meta": {"arch": "qwen35", "blocks": 32, "n_kv": 4, "k_len": 256, "v_len": 256, "ctx_len": 262144, "attn_layers": 8}},
    {"id": "gemma4-12b", "name": "Gemma 4 12B", "repo": "unsloth/gemma-4-12b-it-GGUF", "active_b": 12, "mmproj": ("mmproj-F16.gguf", 0.16),
     "files": [("gemma-4-12b-it-Q4_K_M.gguf", 6.63), ("gemma-4-12b-it-Q6_K.gguf", 9.11), ("gemma-4-12b-it-Q8_0.gguf", 11.8)],
     "good": {"chat": 7.2, "coding": 6, "docs": 6.8, "vision": 7.2, "speed": 5.5},
     "blurb": "A mid-size all-rounder from Google that can also look at images.",
     "meta": {"arch": "gemma4", "blocks": 48, "n_kv": 8, "k_len": 512, "v_len": 512, "ctx_len": 262144,
              "kv_layout": {"window": 1024, "k": 4096, "v": 4096, "k_swa": 81920, "v_swa": 81920}}},
    {"id": "gpt-oss-20b", "name": "gpt-oss 20B", "repo": "unsloth/gpt-oss-20b-GGUF", "active_b": 3.6, "mmproj": None,
     "files": [("gpt-oss-20b-Q8_0.gguf", 11.28)], "good": {"chat": 7, "coding": 7, "docs": 6.5, "vision": 0, "speed": 8},
     "blurb": "An open model from OpenAI. It uses a small part of itself per word, so it is quick for its size.",
     "meta": {"arch": "gpt-oss", "blocks": 24, "n_kv": 8, "k_len": 64, "v_len": 64, "experts": 32, "ctx_len": 131072,
              "kv_layout": {"window": 128, "k": 6144, "v": 6144, "k_swa": 6144, "v_swa": 6144}}},
    {"id": "gemma4-26b", "name": "Gemma 4 26B", "repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "active_b": 4, "mmproj": ("mmproj-F16.gguf", 1.11),
     "files": [("gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", 15.78), ("gemma-4-26B-A4B-it-UD-Q6_K.gguf", 21.58), ("gemma-4-26B-A4B-it-Q8_0.gguf", 25.02)],
     "good": {"chat": 8, "coding": 7, "docs": 7.5, "vision": 8, "speed": 8.5},
     "blurb": "A large all-rounder from Google that uses a small part of itself per word, so it stays quick.",
     "meta": {"arch": "gemma4", "blocks": 30, "n_kv": 8, "k_len": 512, "v_len": 512, "experts": 128, "ctx_len": 262144,
              "kv_layout": {"window": 1024, "k": 5120, "v": 5120, "k_swa": 51200, "v_swa": 51200}}},
    {"id": "qwen3-coder-30b", "name": "Qwen3 Coder 30B", "repo": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "active_b": 3, "mmproj": None,
     "files": [("Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", 17.28), ("Qwen3-Coder-30B-A3B-Instruct-Q6_K.gguf", 23.37),
               ("Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf", 30.25)],
     "good": {"chat": 6.3, "coding": 8, "docs": 6.8, "vision": 0, "speed": 7.5},
     "blurb": "Made for programming and coding agents, and quick for its size.",
     "meta": {"arch": "qwen3moe", "blocks": 48, "n_kv": 4, "k_len": 128, "v_len": 128, "experts": 128, "ctx_len": 262144}},
    {"id": "qwen38-27b", "name": "Qwen3.8 27B", "repo": "unsloth/Qwen3.8-27B-GGUF", "active_b": 27, "mmproj": ("mmproj-F16.gguf", 0.86),
     "files": [("Qwen3.8-27B-UD-Q4_K_M.gguf", 15.43), ("Qwen3.8-27B-UD-Q6_K.gguf", 20.47), ("Qwen3.8-27B-Q8_0.gguf", 27.05)],
     "good": {"chat": 8.7, "coding": 8.8, "docs": 8.7, "vision": 8.4, "speed": 4.5},
     "blurb": "A large model that uses all of itself for every word: thorough, but slower than the others here.",
     "meta": {"arch": "qwen35", "blocks": 65, "n_kv": 4, "k_len": 256, "v_len": 256, "ctx_len": 262144, "attn_layers": 16}},
    {"id": "qwen3-coder-next", "name": "Qwen3 Coder Next 80B", "repo": "unsloth/Qwen3-Coder-Next-GGUF", "active_b": 3, "mmproj": None,
     "files": [("Qwen3-Coder-Next-UD-Q4_K_M.gguf", 45.92)], "good": {"chat": 7.5, "coding": 9.2, "docs": 8.2, "vision": 0, "speed": 6.5},
     "blurb": "A very large coding model for computers with a lot of memory.",
     "meta": {"arch": "qwen3next", "blocks": 48, "n_kv": 2, "k_len": 256, "v_len": 256, "experts": 512, "ctx_len": 262144, "attn_layers": 12}},
    # Avalon's own build of it: stock llama.cpp does not read these quant types. The size is all 33 parts.
    {"id": "flash-next-avalon", "name": "Qwen3.8 Flash-Next 125B", "repo": "freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF", "active_b": 3,
     "mmproj": None, "engine": "avalon", "extra": [("MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf", 1.38)],
     "files": [("Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf", 88.33)],
     "good": {"chat": 9, "coding": 9.3, "docs": 9, "vision": 0, "speed": 6},
     "blurb": "A very large model that Avalon was made for: most of it stays in normal memory, the busiest parts on the graphics card.",
     "meta": {"arch": "qwen4exp", "blocks": 48, "experts": 512, "ctx_len": 262144}},
]
ENGINE_NAMES = {"llama": "llama.cpp", "avalon": "Avalon", "keyhole": "Keyhole"}


# ---------------------------------------------------------------- this computer
_hint: dict = {}


def _gpu_hint() -> str:
    """Name of a graphics chip the panel has no sensors for, before an engine can report it."""
    if "name" not in _hint:
        name = ""
        try:
            if sys.platform == "darwin":
                name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=3).stdout.strip()
            elif shutil.which("lspci"):
                out = subprocess.run(["lspci"], capture_output=True, text=True, timeout=3).stdout
                m = re.search(r"(?:VGA|3D|Display)[^:]*: (.+?)(?: \(rev \w+\))?$", out, re.M)
                name = m.group(1) if m else ""
        except (OSError, subprocess.SubprocessError):
            pass
        _hint["name"] = name
    return _hint["name"]


def _hardware() -> dict:
    """vitals() with the whole graphics memory counted as available: a setup plan is about what the
    computer can do, not about what happens to be open right now."""
    v = P.vitals() or {}
    g, mem = dict(v.get("gpu") or {}), v.get("mem") or {}
    if not g.get("total_mb") and sys.platform == "darwin" and platform.machine() == "arm64":
        ram = float(mem.get("total_gb") or 8)       # Metal's default share, until llama.cpp reports the real one
        g = {"name": _gpu_hint() or "Apple silicon", "total_mb": int(ram * 1024 * (0.75 if ram > 36 else 0.67)), "unified": True}
    if g.get("total_mb"):
        g.update(used_mb=0, source="plan")
        g.pop("procs", None)
        return {**v, "gpu": g}
    return {k: x for k, x in v.items() if k != "gpu"}


def _disk_free_gb() -> float | None:
    p = Path((P.CFG.get("model_dirs") or [str(Path.home())])[0]).expanduser()
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return round(shutil.disk_usage(p).free / GB, 1)
    except OSError:
        return None


def machine(vit: dict | None = None) -> dict:
    vit = vit or _hardware()
    g, mem = vit.get("gpu") or {}, vit.get("mem") or {}
    kind = "none" if not g.get("total_mb") else "unified" if g.get("unified") else "card"
    m = {"gpu_name": g.get("name") or "", "gpu_total_mb": g.get("total_mb") or 0, "gpu_kind": kind,
         "ram_total_gb": mem.get("total_gb"), "cpu_threads": (vit.get("cpu") or {}).get("cores") or os.cpu_count(),
         "disk_free_gb": _disk_free_gb(), "platform": f"{sys.platform}/{platform.machine()}"}
    size = float(m["gpu_total_mb"]) / 1024 if kind != "none" else 0
    m["sentence"] = plain.machine_sentence(m)
    if kind == "none":
        hint = _gpu_hint()
        m["means"] = "Small models work, but replies come slower than on a graphics card."
        if hint and not re.search(r"virtio|vmware|cirrus|aspeed|matrox", hint, re.I):
            m["means"] += f" Your graphics chip ({hint}) may still help: quick setup installs an engine that checks for it."
    else:
        m["means"] = ("Enough for small models: quick questions, short texts and summaries." if size < 5.5 else
                      "Enough for small and mid-size models: good for chat, writing and light coding help." if size < 11 else
                      "Enough for mid-size models: good at writing, coding help and long texts." if size < 20 else
                      "Enough for large models, which give clearly better answers." if size < 44 else
                      "Enough for very large models.")
    return m


# ---------------------------------------------------------------- choosing a model
def _fit(meta: dict, ctx: int, vit: dict) -> dict | None:
    """Best placement for a model of this size here: full | shared | cpu, or None if it won't run."""
    est = lambda preset: P.estimate_vram(meta, ctx=ctx, ngl=99, ctk="q8_0", ctv="q8_0", preset=preset,
                                         vit=vit, srv_running=True, own_pids=set())
    full = est("dense-gpu")
    need, have = full["total_vram_mb"], full["usable_mb"]
    gpu = bool((vit.get("gpu") or {}).get("total_mb"))
    if need <= 0.95 * have:                 # the desktop and browser need some of it too
        return {"place": "full" if gpu else "cpu", "tight": need > 0.85 * have, "need_mb": need, "have_mb": have, "outside": 0.0}
    ram = float((vit.get("mem") or {}).get("total_gb") or 0) * 1024
    if not gpu or vit["gpu"].get("unified"):
        return None                         # there is no second memory to spill into
    if meta.get("moe"):
        split = est("moe-split")
        if split["status"] in ("fit", "tight") and split["total_ram_mb"] <= 0.6 * ram:
            return {"place": "shared", "tight": False, "need_mb": split["total_vram_mb"], "have_mb": have, "outside": 0.0}
    elif need - have <= 0.4 * ram and need <= 2 * have:
        return {"place": "shared", "tight": False, "need_mb": need, "have_mb": have, "outside": 1 - have / need}
    return None

def _avalon_built() -> bool:
    return Path(P.AVALON_BIN).exists()


def _flash_fit(use: str, vit: dict) -> dict | None:
    """Flash-Next in Avalon, from its own measurements: the experts it cannot keep in memory are read from
    disk, so 16 GB of each is enough, and a 20 GB card holds the rest with the longest conversation."""
    vram, ram = float((vit.get("gpu") or {}).get("total_mb") or 0), float((vit.get("mem") or {}).get("total_gb") or 0)
    if vram < 15500 or ram < 15:
        return None
    return {"place": "shared", "tight": False, "need_mb": 15500, "have_mb": vram, "outside": 0.0, "ctx": USES[use]["ctx"], "avalon": True}


def _keyhole_fit(vit: dict, m: dict) -> dict | None:
    """Keyhole splits Qwen4 between the card and normal memory by itself. 16 GB of the first and 32 GB of
    the second is the smallest computer its makers recommend. Muse Glimmer has to fit on the card: each
    part of it in normal memory slows every word down."""
    vram, ram = float((vit.get("gpu") or {}).get("total_mb") or 0), float((vit.get("mem") or {}).get("total_gb") or 0)
    if m.get("arch") == "muse-glimmer":
        need = m["size"] / (1 << 20) + 1850     # measured: draft model and conversation, less the word table that stays on disk
        return {"place": "full", "tight": need > 0.9 * vram, "need_mb": need, "have_mb": vram, "outside": 0.0,
                "ctx": P.KEYHOLE_CTX, "keyhole": True} if need <= 0.95 * vram else None
    if vram < 15500 or ram < 30:
        return None
    return {"place": "shared", "tight": False, "need_mb": 15500, "have_mb": vram, "outside": 0.0, "ctx": P.KEYHOLE_CTX, "keyhole": True}


def _engines_for(meta: dict, use: str, vit: dict, flash: bool, avalon: bool) -> tuple[list[str], dict | None]:
    """(engines that can run it here, best first; how it fits in the first one)."""
    fit = _best_fit(meta, use, vit)
    llama = P.llama_loads(str(P.CFG.get("server_binary") or P.BIN), meta) is not False
    if flash and avalon:
        ff = _flash_fit(use, vit)
        if ff:
            return ["avalon"] + (["llama"] if llama and fit else []), ff
        avalon = False
    names = (["llama"] if llama else []) + (["avalon"] if avalon and (vit.get("gpu") or {}).get("total_mb") else [])
    return (names, fit) if fit else ([], None)


def _best_fit(meta: dict, use: str, vit: dict) -> dict | None:
    """_fit at the conversation length this use wants, or half of it if that is what fully fits."""
    want = min(USES[use]["ctx"], int(meta.get("ctx_len") or 1 << 20))
    first = _fit(meta, want, vit)
    if first and first["place"] != "shared" or want <= 16384:
        return first and {**first, "ctx": want}
    half = _fit(meta, want // 2, vit)
    if half and half["place"] != "shared":
        return {**half, "ctx": want // 2}
    return first and {**first, "ctx": want}


def _fit_text(fit: dict, unified: bool) -> str:
    use = f"uses about {plain.gb(fit['need_mb'])} of {plain.gb(fit['have_mb'])}"
    if fit["place"] == "full":
        return f"Fits {'in memory' if unified else 'fully on your graphics card'}{', but only just' if fit['tight'] else ''} ({use})"
    if fit.get("keyhole"):                      # Qwen4: Glimmer fits fully, which is said above
        return "Keyhole puts as much as fits on the graphics card and the rest in normal memory"
    if fit.get("avalon"):
        return "Too big for the graphics card alone. Avalon keeps the busiest parts on it and the rest in normal memory or on disk"
    if fit["place"] == "shared":
        return "Too big for the graphics card alone, so it shares normal memory. Works, but slower"
    return f"Runs on the processor ({use})"


def _speed(fit: dict, active_b: float) -> str:
    if fit.get("keyhole"):
        return "Fast"
    if fit["place"] == "cpu":
        return "Slow" if active_b > 5 else "Moderate"
    if fit["place"] == "shared":
        return "Moderate"
    return "Fast" if active_b <= 13 else "Good"


def _score(good: float, fit: dict, active_b: float, use: str) -> float:
    s = good - (0.7 if fit["tight"] else 0) - (0.5 if fit["ctx"] < USES[use]["ctx"] else 0)
    if fit["place"] == "shared" and not fit.get("keyhole"):
        s -= (3 if use == "speed" else 0.7 if fit.get("avalon") else 1.5) + fit["outside"] * active_b * 0.5
    if fit["place"] == "cpu":
        s -= max(0.0, active_b - 2) * 0.5      # every active billion is felt on a processor
    return s


_FAMILY_JUNK = re.compile(r"[^a-z0-9]+")


def _known(name: str) -> dict | None:
    """The catalog entry a local file is a copy of, by its name without quant or punctuation."""
    n = _FAMILY_JUNK.sub("", name.lower())
    return next((e for e in CATALOG if n.startswith(_FAMILY_JUNK.sub("", e["repo"].split("/")[1].removesuffix("-GGUF").lower()))), None)


def _local_choices(use: str, vit: dict) -> list[dict]:
    out = []
    unified = bool((vit.get("gpu") or {}).get("unified"))
    packs = {p["path"]: p for p in P._avalon_scan()} if _avalon_built() else {}
    keyhole = {k["path"]: k for k in P.keyhole_models()} if use != "vision" else {}
    for m in P.scan_models()["models"]:
        size = (m.get("size") or 0) / GB
        if m.get("adapter") or size < 0.4 or re.search(r"\b(embed|rerank|draft|mtp|dflash)", m["name"], re.I):
            continue
        if use == "vision" and not m.get("mmproj"):
            continue
        part = P.SPLIT_RE.search(Path(m["path"]).stem)
        if part and len(m.get("shards") or []) < int(part.group(2)):
            continue                            # still downloading
        pack = packs.get(m["path"])
        if pack and use == "vision" and pack["no_images"]:
            pack = None
        engines, fit = _engines_for(m, use, vit, bool(pack and pack["flash_next"]), bool(pack))
        k, kfit = keyhole.get(m["path"]), None
        if k:
            kfit = _keyhole_fit(vit, m)
        if kfit:
            if use == "docs" and engines and m["arch"] == "qwen4exp":     # Avalon reads long texts faster, but not Glimmer's
                engines = [*engines, "keyhole"]
            else:
                engines, fit = ["keyhole", *engines], kfit
        if not engines:
            continue
        e = _known(m["name"])
        num = re.search(r"A(\d+(?:\.\d+)?)B", m["name"]) or re.search(r"(\d+(?:\.\d+)?)B\b", m["name"], re.I)
        active = e["active_b"] if e else float(num.group(1)) if num else size * (0.2 if m.get("moe") else 1.7)
        good = e["good"].get(use, 0) if e else 3.5 + min(4.0, size / 5) + (1 if use == "coding" and re.search(r"code", m["name"], re.I) else 0)
        if not good:
            continue
        out.append({"id": m["path"], "local": True, "path": m["path"], "name": m["name"], "size_gb": round(size, 1),
                    "why": e["blurb"] if e else "One of the models you already have.",
                    "fit": fit["place"], "fit_text": _fit_text(fit, unified), "speed": _speed(fit, active), "ctx": fit["ctx"], "engines": engines,
                    "helper_gb": 1.9 if kfit and m["arch"] == "muse-glimmer" and not k["draft"] else 0,
                    # already here: a new download has to be clearly better to be worth it
                    "score": round(_score(good, fit, active, use) + 1.2, 2)})
    return out


def _pulled_gb(repo: str) -> float:
    """What an earlier, unfinished download of this repo already takes: it does not need that space twice."""
    try:
        return sum(f.stat().st_size for f in P.pull_dir(repo).glob("*") if f.is_file()) / GB
    except OSError:
        return 0.0


def _catalog_choices(use: str, vit: dict, disk: float | None) -> list[dict]:
    out = []
    unified = bool((vit.get("gpu") or {}).get("unified"))
    for e in CATALOG:
        good = e["good"].get(use, 0)
        if not good:
            continue
        only = e.get("engine")
        avalon = _avalon_built() and P.llama_knows_arch(P.AVALON_BIN, e["meta"]["arch"]) is not False
        if only == "avalon" and not avalon:
            continue
        mm = (e["mmproj"][1] if e["mmproj"] else 0) + sum(gb for _, gb in e.get("extra", []))
        best = None
        for fname, gb in e["files"][:1 if use == "speed" else None]:      # the largest version that still fits comfortably
            meta = {**e["meta"], "size": int((gb + mm) * GB), "moe": bool(e["meta"].get("experts")), "path": "", "name": fname}
            engines, fit = _engines_for(meta, use, vit, only == "avalon", avalon)
            if only:
                engines = [x for x in engines if x == only]
            if not engines or (disk is not None and gb + mm + 2 > disk + _pulled_gb(e["repo"])):
                continue
            if best is None or (fit["place"] == best[2]["place"] == "full" and not fit["tight"] and fit["ctx"] >= best[2]["ctx"]):
                best = (fname, gb, fit, engines)
        if best:
            fname, gb, fit, engines = best
            out.append({"id": e["id"], "local": False, "name": e["name"], "repo": e["repo"], "file": fname, "size_gb": round(gb + mm, 1),
                        "why": e["blurb"], "fit": fit["place"], "fit_text": _fit_text(fit, unified), "speed": _speed(fit, e["active_b"]), "ctx": fit["ctx"],
                        "engines": engines, # nobody should get a 90 GB download by pressing the default button
                        "score": round(_score(good, fit, e["active_b"], use) - (1.5 if only else 0), 2)})
    return out


def plan(use: str = "chat") -> dict:
    use = use if use in USES else "chat"
    vit = _hardware()
    disk = _disk_free_gb()
    have = _local_choices(use, vit)
    names = {(_known(c["name"]) or {}).get("id") for c in have}
    choices = sorted(have + [c for c in _catalog_choices(use, vit, disk) if c["id"] not in names], key=lambda c: -c["score"])
    caps = P.bin_caps(str(P.CFG.get("server_binary") or P.BIN))
    alts = choices[1:6]
    if _avalon_built() and not any(c["engines"][0] == "avalon" for c in choices[:6]):
        alts += [c for c in choices[6:] if c["engines"][0] == "avalon"][:1]     # what Avalon is for stays in view
    note = ""
    if not choices:
        note = ("There is not enough free disk space for any of the suggested models. Free some space and try again."
                if disk is not None and disk < 5 else
                "None of the suggested models fits this computer for that. Try “Everyday chat”, or search for a smaller model in Downloads.")
    return {"use": use, "use_label": USES[use]["label"], "uses": [{"id": k, "label": v["label"]} for k, v in USES.items()],
            "machine": machine(vit), "engine": {"installed": bool(caps.get("exists")), "version": caps.get("version") or "", "avalon": _avalon_built(), "keyhole": bool(P.keyhole_bin())},
            "engine_names": ENGINE_NAMES,
            "pick": choices[0] if choices else None, "alternatives": alts, "note": note,
            "models_count": len(P.scan_models()["models"])}


# ---------------------------------------------------------------- doing it
class _Stop(Exception):
    pass


_lock = threading.Lock()
JOB: dict = {"state": "idle"}
POLL_S = 1.0
START_TIMEOUT_S = 600.0
_STEPS = (("engine", "Install the engine"), ("model", "Download the model"), ("settings", "Work out the best settings"),
          ("start", "Start the model"), ("check", "Check that it answers"), ("tune", "Fine-tune the speed"))


def _set(step: str, state: str, detail: str = "", pct: int | None = None) -> None:
    for s in JOB["steps"]:
        if s["id"] == step:
            s.update(state=state, detail=detail or s.get("detail", ""), pct=pct)


def _check_stop() -> None:
    if JOB.get("cancel"):
        raise _Stop()


def _detail(e: Exception) -> str:
    return str(getattr(e, "detail", "") or e or type(e).__name__)


def _do_setup(name: str, fn, doing: str) -> str:
    """Runs one engine setup job to its end. Returns what went wrong, or nothing."""
    P._setup_start(name, fn)
    while P.SETUP_JOB["state"] == "running":
        time.sleep(POLL_S)
        line = next(iter(reversed(P.SETUP_JOB["log"])), "")
        _set("engine", "running", doing + (line.strip().removeprefix("…") if "…" in line else ""))
    return "" if P.SETUP_JOB["state"] == "done" else next(iter(reversed(P.SETUP_JOB["log"])), "").removeprefix("failed: ") or "It did not finish"


def _do_engine(engine: str = "llama", helper: bool = False) -> None:
    if engine == "avalon":
        if not _avalon_built():
            raise RuntimeError("Avalon is not built on this computer. Choose llama.cpp, or build Avalon in Settings.")
        return _set("engine", "done", "Avalon is already installed")
    if engine == "keyhole":
        bad = helper and _do_setup("Muse Glimmer draft model", P._install_glimmer_draft, "Downloading the helper that makes it write faster")
        return _set("engine", "done", "Keyhole is already installed" + (f". Without the helper it writes more slowly: {bad}" if bad else ""))
    if P.bin_caps(str(P.CFG.get("server_binary") or P.BIN)).get("exists"):
        return _set("engine", "done", "Already installed")
    _set("engine", "running", "Downloading llama.cpp for this computer")
    bad = _do_setup("llama.cpp (auto)", lambda: P._install_llama("auto"), "Downloading llama.cpp")
    if bad:
        raise RuntimeError("The engine could not be installed. " + bad)
    gpu = P.probe_engine_gpu()
    _set("engine", "done", f"Installed. It will use {gpu['name']}" if gpu else "Installed")


def _do_model(pick: dict) -> str:
    if pick.get("local"):
        _set("model", "done", "You already have it")
        return pick["path"]
    e = next(x for x in CATALOG if x["id"] == pick["id"])
    _set("model", "running", "Asking Hugging Face for the file")
    listed = {f["path"]: int(f["size"] or 0) for f in P.api_hf_files(e["repo"], recursive=bool(e.get("extra")))}
    split = P.SPLIT_RE.search(Path(pick["file"]).stem)
    parts = [pick["file"].replace(split.group(0), f"-{i:05d}-of-{split.group(2)}") for i in range(1, int(split.group(2)) + 1)] if split else [pick["file"]]
    gone = next((x for x in parts if x not in listed), None)
    if gone:
        raise RuntimeError(f"{gone} is no longer offered by {e['repo']}. Pick another model, or search for one in Downloads.")
    want = parts + [w for w in ([e["mmproj"][0]] if e["mmproj"] else []) + [f for f, _ in e.get("extra", [])] if w in listed]
    total = sum(listed[w] for w in want) or 1
    folder = P.pull_dir(e["repo"])

    def here(w: str) -> bool:               # finished by an earlier try: a finished file would start over
        f = folder / w.split("/")[-1]
        return listed[w] > 0 and f.is_file() and f.stat().st_size == listed[w]
    todo = [w for w in want if not here(w)]
    kept = total - sum(listed[w] for w in todo)
    ids: list[str] = []
    while True:
        jobs = [P.DOWNLOADS.get(i) or {} for i in ids]
        room = 4 - sum(j.get("status") in ("queued", "downloading") for j in jobs)      # not 33 connections at once
        if todo and room > 0 and not JOB.get("cancel") and not any(j.get("status") in ("error", "paused") for j in jobs):
            batch, todo = todo[:room], todo[room:]
            ids += P.api_hf_pull(P.PullBody(repo=e["repo"], files=batch, sizes={w: listed[w] for w in batch}))["started"]
            jobs = [P.DOWNLOADS.get(i) or {} for i in ids]
        done = kept + sum(int(j.get("done") or 0) for j in jobs)
        if JOB.get("cancel"):
            for i in ids:
                if (P.DOWNLOADS.get(i) or {}).get("status") == "done":
                    continue
                try:
                    P.api_cancel(P.CancelBody(id=i))
                except HTTPException:
                    pass
            raise _Stop()
        bad = next((j for j in jobs if j.get("status") in ("error", "paused")), None)
        if bad:
            raise RuntimeError("The download stopped: " + (bad.get("error") or "it was paused") + ". Press Try again to continue where it left off.")
        if not todo and all(j.get("status") == "done" for j in jobs):
            break
        _set("model", "running", f"{done / GB:.1f} of {total / GB:.1f} GB", min(99, round(100 * done / total)))
        time.sleep(POLL_S)
    _set("model", "done", f"{total / GB:.1f} GB downloaded", 100)
    return str(folder / pick["file"].split("/")[-1])


def _wait_ready(engine: str = "llama") -> str:
    """'' once the server answers, else why it did not."""
    t0 = time.time()
    while time.time() - t0 < START_TIMEOUT_S * (1.5 if engine == "avalon" else 1):      # tens of GB to read
        _check_stop()
        st = {"avalon": P.SMGR, "keyhole": P.KMGR}.get(engine, P.MGR).status()
        if st.get("ready") or st.get("state") == "ready":
            return ""
        if not st.get("running"):
            return "stopped"
        time.sleep(POLL_S)
    return "timeout"


def _crowded(fit: str, cfg: dict) -> str:
    """Why a model that fits this card would not go fully on it now: something else holds the memory."""
    g = (P.vitals() or {}).get("gpu") or {}
    used = float(g.get("used_mb") or 0)
    if fit != "full" or used < 2048 or any(x.status().get("running") for x in (P.MGR, P.SMGR, P.KMGR)):  # ours is replaced anyway
        return ""
    if plain.placement(cfg, P.OPT_AGENT._blocks_of(cfg))[0].startswith("Fully"):
        return ""
    return (f"Something else is using {plain.gb(used)} of graphics memory, so this model would run slowly. Close it (a game, "
            "browser or image generator, or an engine on the Engines page), then press Try again.")


def _clear_card(engine: str) -> None:
    """Stop what this start replaces; the page asked first. Strata and Maya are not quick setup's to stop."""
    for name, mgr in (("llama", P.MGR), ("avalon", P.SMGR), ("keyhole", P.KMGR)):
        if name != engine and mgr.status().get("running"):
            mgr.stop()
    busy = P._gpu_busy(engine)
    if busy:
        raise RuntimeError(f"{busy} is using the graphics card. Stop it on the Engines page, then press Try again.")


def _launch(engine: str, cfg: dict, use: str) -> dict:
    """Start it, and after a crash try the agent's fix, twice at most. Returns the settings that worked."""
    agent = P.OPT_AGENT
    _clear_card(engine)
    for attempt in range(3):
        _check_stop()
        _set("start", "running", "Loading the model. Large ones take a few minutes" if not attempt else "Trying again with lighter settings")
        agent.apply_config(engine=engine, config=cfg, launch=True, goal=USES[use]["goal"], checkpoint_label="Before quick setup")
        why = _wait_ready(engine)
        if not why:
            _set("start", "done", "Running")
            return cfg
        diag = agent.diagnose_failure(engine=engine, last_config=cfg, use_llm=False)
        if why == "timeout" or not diag.get("fix_config"):
            break
        cfg = diag["fix_config"]
    raise RuntimeError(f"The model did not start. {diag['plain']['what']}. {diag['plain']['todo']}.")


def _do_start_avalon(path: str, use: str, ctx: int) -> dict:
    """Avalon places the model itself, so its profiles are the settings. Flash-Next keeps what the person
    saved for it; other models get their own profile, so they never overwrite that."""
    flash = P._is_flash_next(path)
    prof = "compact" if flash else "everyday"
    saved = {k: v for k, v in P._clean_tune((P.CFG.get("avalon_tune") or {}).get(prof)).items() if k != "profile"}
    cfg = {"profile": prof, **P.AVALON_PROFILES[prof]["defaults"], **saved}
    if not flash:
        cfg["ctx"] = ctx
    before = P.CFG.get("avalon_model") or ""
    P._pin_avalon_model(path)
    try:
        cfg["ctx"] = min(int(cfg["ctx"]), P._avalon_target().get("ctx_len") or int(cfg["ctx"]))
        how = "Your saved Avalon settings" if flash and saved else "Avalon decides what goes on the graphics card"
        _set("settings", "done", how + (f". {P.NO_IMAGES}" if P._avalon_target().get("no_images") else ""))
        return _launch("avalon", cfg, use)
    except Exception:
        if before != path and (not before or Path(before).is_file()):
            P._pin_avalon_model(before)
        raise


def _do_start_keyhole(path: str) -> dict:
    """Nothing to work out: Keyhole places the model itself."""
    _set("settings", "done", "Keyhole decides what goes on the graphics card")
    _clear_card("keyhole")
    _set("start", "running", "Loading the model. This takes under a minute")
    for left in range(9, -1, -1):               # the engine before it may still be giving its memory back
        _check_stop()
        try:
            P.KMGR.start(path)
            break
        except HTTPException as e:
            if not left or not _detail(e).startswith("GPU memory is held"):
                raise
            time.sleep(POLL_S)
    if _wait_ready("keyhole"):
        end = P.KMGR.status().get("last_exit") or {}
        raise RuntimeError(f"The model did not start. {(end.get('tail') or ['It took too long'])[-1]} {end.get('note') or ''}".strip())
    _set("start", "done", "Running")
    st = P.KMGR.status()
    return {"ctx": st.get("ctx"), "draft": st.get("draft")}


def _do_start(path: str, use: str, ctx: int, fit: str = "") -> dict:
    agent = P.OPT_AGENT
    _set("settings", "running", "Measuring your hardware against the model")
    rec = agent.advise(engine="llama", goal=USES[use]["goal"], model=path, constraints={"min_ctx": ctx}, use_llm=False)
    if rec["plain"]["tone"] == "err":
        raise RuntimeError(rec["plain"]["verdict"] + ".")
    cfg = rec["config"]
    _set("settings", "done", rec["plain"]["verdict"])
    busy = P._gpu_busy("llama")
    if busy and busy not in ("Avalon", "Keyhole"):      # _launch replaces those
        raise RuntimeError(f"{busy} is using the graphics card. Stop it on the Engines page, then press Try again.")
    crowded = _crowded(fit, cfg)
    if crowded:
        raise RuntimeError(crowded)
    return _launch("llama", cfg, use)


def _do_check(engine: str = "llama") -> dict:
    _set("check", "running", "Asking it a short question")
    r = P.api_benchmark_run(P.BenchRunBody(prompt_key="short", max_tokens=64, engine=engine, warmup=True))
    _set("check", "done", f"{r['tok_s']:g} tokens per second, {plain.speed_feel(r['tok_s'])}")
    return r


def _do_tune(path: str, use: str, ctx: int, engine: str = "llama", profile: str = "flagship") -> None:
    _set("tune", "running", "Testing a few settings")
    P.OPT_AGENT.start_tune(engine=engine, goal=USES[use]["goal"], model=path, profile=profile,
                           constraints={"min_ctx" if engine == "llama" else "ctx": ctx},
                           max_trials=4, max_seconds=600)
    while True:
        st = P.OPT_AGENT.tune_status()
        s = st["session"]
        if not st["running"]:
            break
        if JOB.get("cancel"):
            P.OPT_AGENT.stop_tune()
            raise _Stop()
        _set("tune", "running", s.get("progress") or "")
        time.sleep(POLL_S)
    JOB["report"] = s["report"]
    _set("tune", "done" if s["state"] == "done" else "skipped", s["report"]["headline"])


def _run(pick: dict, use: str, tune: bool) -> None:
    step, engine = "engine", pick["engine"]
    try:
        _do_engine(engine, bool(pick.get("helper_gb")))
        _check_stop()
        step = "model"
        path = _do_model(pick)
        _check_stop()
        step = "settings"
        cfg = _do_start_keyhole(path) if engine == "keyhole" else _do_start_avalon(path, use, pick["ctx"]) if engine == "avalon" \
            else _do_start(path, use, pick["ctx"], pick["fit"])
        step = "check"
        bench = _do_check(engine)
        if tune and engine == "keyhole":
            _set("tune", "skipped", "Not needed: Keyhole sets itself up")
        elif tune:
            step = "tune"
            _check_stop()
            _do_tune(path, use, cfg["ctx"] if engine == "avalon" else pick["ctx"], engine, cfg.get("profile") or "flagship")
        tok = ((JOB.get("report") or {}).get("after") or {}).get("tok_s") or bench["tok_s"]
        if engine == "avalon" and not P._avalon_target().get("draft"):
            cfg = {**cfg, "draft_n": 0}             # the profile asks for a draft; this model has none
        JOB["result"] = {"name": pick["name"], "path": path, "tok_s": tok, "feel": plain.speed_feel(tok),
                         "settings": plain.explain_config(cfg, engine=engine, blocks=P.OPT_AGENT._blocks_of(cfg))}
        JOB["state"] = "done"
    except _Stop:
        JOB["state"] = "cancelled"
        JOB["error"] = "Stopped. Anything already downloaded is kept, so you can continue later."
    except Exception as e:
        JOB["state"] = "failed"
        JOB["error"] = _detail(e)[:600]
    finally:
        for s in JOB["steps"]:
            if s["state"] == "running" or (JOB["state"] == "failed" and s["id"] == step and s["state"] == "pending"):
                s["state"] = JOB["state"]
        JOB["finished"] = time.time()


def job() -> dict:
    return {k: v for k, v in JOB.items() if k != "thread"}


# ---------------------------------------------------------------- api
@router.get("")
def api_plan(use: str = "chat"):
    if JOB.get("state") != "running":
        P.probe_engine_gpu()
    return {**plan(use), "job": job(), "glossary": plain.GLOSSARY,
            "goals": [{"id": k, "label": a, "means": b} for k, (a, b) in plain.GOALS_PLAIN.items()]}


@router.get("/job")
def api_job():
    return job()


class StartBody(BaseModel):
    use: str = "chat"
    pick: str = ""             # catalog id or local model path; "" = the recommendation
    engine: str = ""           # one of the pick's engines; "" = its first
    tune: bool = False
    confirm: bool = False      # installs software and downloads gigabytes: the UI says how much first


@router.post("/start")
def api_start(b: StartBody):
    if not b.confirm:
        raise HTTPException(400, "quick setup requires confirm: true")
    pl = plan(b.use)
    options = [x for x in [pl["pick"], *pl["alternatives"]] if x]
    pick = next((x for x in options if not b.pick or x["id"] == b.pick), None)
    if pick is None:
        raise HTTPException(404, pl["note"] or "that model is not one of the suggestions for this computer")
    if b.engine and b.engine not in pick["engines"]:
        raise HTTPException(400, f"{ENGINE_NAMES.get(b.engine, b.engine)} cannot run {pick['name']} on this computer")
    pick = {**pick, "engine": b.engine or pick["engines"][0]}
    with _lock:
        if JOB.get("state") == "running":
            raise HTTPException(409, "quick setup is already running")
        if (P.OPT_AGENT.tune_status() or {}).get("running"):
            raise HTTPException(409, "auto-tune is running: wait for it or stop it first")
        JOB.clear()
        JOB.update(state="running", use=pl["use"], pick=pick, tune=b.tune, started=time.time(), error="", result=None, cancel=False,
                   report=None, steps=[{"id": i, "label": t, "state": "pending", "detail": "", "pct": None}
                                       for i, t in _STEPS if b.tune or i != "tune"])
        t = threading.Thread(target=_run, args=(pick, pl["use"], b.tune), daemon=True)
        JOB["thread"] = t
    t.start()
    return job()


@router.post("/cancel")
def api_cancel():
    if JOB.get("state") != "running":
        raise HTTPException(409, "quick setup is not running")
    JOB["cancel"] = True
    return {"ok": True}
