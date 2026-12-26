"""Quick setup: from a fresh download to a tuned, running model in one click.

GET  /api/quickstart?use=chat   this computer in plain words, the model to run on it, other good
                                choices, and the steps it takes to get there
POST /api/quickstart/start      do those steps: install llama.cpp, download the model, work out the
                                settings, start it, check that it answers, optionally auto-tune
GET  /api/quickstart/job        progress
POST /api/quickstart/cancel     stop after the current step (downloads pause and can resume)

It owns no engine logic: installing, downloading, tuning and launching are the panel's own
functions, run in order. Nothing is downloaded or started without the POST.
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
]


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
    if fit["place"] == "shared":
        return "Too big for the graphics card alone, so it shares normal memory. Works, but slower"
    return f"Runs on the processor ({use})"


def _speed(fit: dict, active_b: float) -> str:
    if fit["place"] == "cpu":
        return "Slow" if active_b > 5 else "Moderate"
    if fit["place"] == "shared":
        return "Moderate"
    return "Fast" if active_b <= 13 else "Good"


def _score(good: float, fit: dict, active_b: float, use: str) -> float:
    s = good - (0.7 if fit["tight"] else 0) - (0.5 if fit["ctx"] < USES[use]["ctx"] else 0)
    if fit["place"] == "shared":
        s -= (3 if use == "speed" else 1.5) + fit["outside"] * active_b * 0.5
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
    for m in P.scan_models()["models"]:
        size = (m.get("size") or 0) / GB
        if m.get("adapter") or size < 0.4 or re.search(r"\b(embed|rerank|draft|mtp)", m["name"], re.I):
            continue
        if use == "vision" and not m.get("mmproj"):
            continue
        if P.llama_knows_arch(str(P.CFG.get("server_binary") or P.BIN), m.get("arch") or "") is False:
            continue
        fit = _best_fit(m, use, vit)
        if not fit:
            continue
        e = _known(m["name"])
        num = re.search(r"A(\d+(?:\.\d+)?)B", m["name"]) or re.search(r"(\d+(?:\.\d+)?)B\b", m["name"], re.I)
        active = e["active_b"] if e else float(num.group(1)) if num else size * (0.2 if m.get("moe") else 1.7)
        good = e["good"].get(use, 0) if e else 3.5 + min(4.0, size / 5) + (1 if use == "coding" and re.search(r"code", m["name"], re.I) else 0)
        if not good:
            continue
        out.append({"id": m["path"], "local": True, "path": m["path"], "name": m["name"], "size_gb": round(size, 1),
                    "why": e["blurb"] if e else "One of the models you already have.",
                    "fit": fit["place"], "fit_text": _fit_text(fit, unified), "speed": _speed(fit, active), "ctx": fit["ctx"],
                    # already here: a new download has to be clearly better to be worth it
                    "score": round(_score(good, fit, active, use) + 1.2, 2)})
    return out


def _catalog_choices(use: str, vit: dict, disk: float | None) -> list[dict]:
    out = []
    unified = bool((vit.get("gpu") or {}).get("unified"))
    for e in CATALOG:
        good = e["good"].get(use, 0)
        if not good:
            continue
        mm = e["mmproj"][1] if e["mmproj"] else 0
        best = None
        for fname, gb in e["files"][:1 if use == "speed" else None]:      # the largest version that still fits comfortably
            meta = {**e["meta"], "size": int((gb + mm) * GB), "moe": bool(e["meta"].get("experts")), "path": "", "name": fname}
            fit = _best_fit(meta, use, vit)
            if not fit or (disk is not None and gb + mm + 2 > disk):
                continue
            if best is None or (fit["place"] == best[2]["place"] == "full" and not fit["tight"] and fit["ctx"] >= best[2]["ctx"]):
                best = (fname, gb, fit)
        if best:
            fname, gb, fit = best
            out.append({"id": e["id"], "local": False, "name": e["name"], "repo": e["repo"], "file": fname, "size_gb": round(gb + mm, 1),
                        "why": e["blurb"], "fit": fit["place"], "fit_text": _fit_text(fit, unified), "speed": _speed(fit, e["active_b"]), "ctx": fit["ctx"],
                        "score": round(_score(good, fit, e["active_b"], use), 2)})
    return out


def plan(use: str = "chat") -> dict:
    use = use if use in USES else "chat"
    vit = _hardware()
    disk = _disk_free_gb()
    have = _local_choices(use, vit)
    names = {(_known(c["name"]) or {}).get("id") for c in have}
    choices = sorted(have + [c for c in _catalog_choices(use, vit, disk) if c["id"] not in names], key=lambda c: -c["score"])
    caps = P.bin_caps(str(P.CFG.get("server_binary") or P.BIN))
    note = ""
    if not choices:
        note = ("There is not enough free disk space for any of the suggested models. Free some space and try again."
                if disk is not None and disk < 5 else
                "None of the suggested models fits this computer for that. Try “Everyday chat”, or search for a smaller model in Downloads.")
    return {"use": use, "use_label": USES[use]["label"], "uses": [{"id": k, "label": v["label"]} for k, v in USES.items()],
            "machine": machine(vit), "engine": {"installed": bool(caps.get("exists")), "version": caps.get("version") or ""},
            "pick": choices[0] if choices else None, "alternatives": choices[1:6], "note": note,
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


def _do_engine() -> None:
    if P.bin_caps(str(P.CFG.get("server_binary") or P.BIN)).get("exists"):
        return _set("engine", "done", "Already installed")
    _set("engine", "running", "Downloading llama.cpp for this computer")
    P._setup_start("llama.cpp (auto)", lambda: P._install_llama("auto"))
    while P.SETUP_JOB["state"] == "running":
        time.sleep(POLL_S)
        line = next(iter(reversed(P.SETUP_JOB["log"])), "")
        _set("engine", "running", "Downloading llama.cpp" + (line.strip().removeprefix("…") if "…" in line else ""))
    if P.SETUP_JOB["state"] != "done":
        raise RuntimeError("The engine could not be installed. " + next(iter(reversed(P.SETUP_JOB["log"])), "").removeprefix("failed: "))
    gpu = P.probe_engine_gpu()
    _set("engine", "done", f"Installed. It will use {gpu['name']}" if gpu else "Installed")


def _do_model(pick: dict) -> str:
    if pick.get("local"):
        _set("model", "done", "You already have it")
        return pick["path"]
    e = next(x for x in CATALOG if x["id"] == pick["id"])
    _set("model", "running", "Asking Hugging Face for the file")
    listed = {f["path"]: int(f["size"] or 0) for f in P.api_hf_files(e["repo"])}
    want = [pick["file"]] + ([e["mmproj"][0]] if e["mmproj"] else [])
    if want[0] not in listed:
        raise RuntimeError(f"{want[0]} is no longer offered by {e['repo']}. Pick another model, or search for one in Downloads.")
    want = [w for w in want if w in listed]
    ids = P.api_hf_pull(P.PullBody(repo=e["repo"], files=want, sizes={w: listed[w] for w in want}))["started"]
    total = sum(listed[w] for w in want) or 1
    while True:
        jobs = [P.DOWNLOADS.get(i) or {} for i in ids]
        done = sum(int(j.get("done") or 0) for j in jobs)
        if JOB.get("cancel"):
            for i in ids:
                try:
                    P.api_cancel(P.CancelBody(id=i))
                except HTTPException:
                    pass
            raise _Stop()
        bad = next((j for j in jobs if j.get("status") in ("error", "paused")), None)
        if bad:
            raise RuntimeError("The download stopped: " + (bad.get("error") or "it was paused") + ". Press Try again to continue where it left off.")
        if all(j.get("status") == "done" for j in jobs):
            break
        _set("model", "running", f"{done / GB:.1f} of {total / GB:.1f} GB", min(99, round(100 * done / total)))
        time.sleep(POLL_S)
    _set("model", "done", f"{total / GB:.1f} GB downloaded", 100)
    return P.DOWNLOADS[ids[0]]["dest"]


def _wait_ready() -> str:
    """'' once the server answers, else why it did not."""
    t0 = time.time()
    while time.time() - t0 < START_TIMEOUT_S:
        _check_stop()
        st = P.MGR.status()
        if st.get("ready"):
            return ""
        if not st.get("running"):
            return "stopped"
        time.sleep(POLL_S)
    return "timeout"


def _crowded(fit: str, cfg: dict) -> str:
    """Why a model that fits this card would not go fully on it now: something else holds the memory."""
    g = (P.vitals() or {}).get("gpu") or {}
    used = float(g.get("used_mb") or 0)
    if fit != "full" or used < 2048 or P.MGR.status().get("running"):      # our own model is replaced anyway
        return ""
    if plain.placement(cfg, P.OPT_AGENT._blocks_of(cfg))[0].startswith("Fully"):
        return ""
    return (f"Something else is using {plain.gb(used)} of graphics memory, so this model would run slowly. Close it (a game, "
            "browser or image generator, or an engine on the Engines page), then press Try again.")


def _do_start(path: str, use: str, ctx: int, fit: str = "") -> dict:
    agent = P.OPT_AGENT
    _set("settings", "running", "Measuring your hardware against the model")
    rec = agent.advise(engine="llama", goal=USES[use]["goal"], model=path, constraints={"min_ctx": ctx}, use_llm=False)
    if rec["plain"]["tone"] == "err":
        raise RuntimeError(rec["plain"]["verdict"] + ".")
    cfg = rec["config"]
    _set("settings", "done", rec["plain"]["verdict"])
    busy = P._gpu_busy("llama")
    if busy:
        raise RuntimeError(f"{busy} is using the graphics card. Stop it on the Engines page, then press Try again.")
    crowded = _crowded(fit, cfg)
    if crowded:
        raise RuntimeError(crowded)
    for attempt in range(3):
        _check_stop()
        _set("start", "running", "Loading the model. Large ones take a few minutes" if not attempt else "Trying again with lighter settings")
        agent.apply_config(engine="llama", config=cfg, launch=True, goal=USES[use]["goal"], checkpoint_label="Before quick setup")
        why = _wait_ready()
        if not why:
            _set("start", "done", "Running")
            return cfg
        diag = agent.diagnose_failure(engine="llama", last_config=cfg, use_llm=False)
        if why == "timeout" or not diag.get("fix_config"):
            break
        cfg = diag["fix_config"]
    raise RuntimeError(f"The model did not start. {diag['plain']['what']}. {diag['plain']['todo']}.")


def _do_check() -> dict:
    _set("check", "running", "Asking it a short question")
    r = P.api_benchmark_run(P.BenchRunBody(prompt_key="short", max_tokens=64, engine="llama", warmup=True))
    _set("check", "done", f"{r['tok_s']:g} tokens per second, {plain.speed_feel(r['tok_s'])}")
    return r


def _do_tune(path: str, use: str, ctx: int) -> None:
    _set("tune", "running", "Testing a few settings")
    P.OPT_AGENT.start_tune(engine="llama", goal=USES[use]["goal"], model=path, constraints={"min_ctx": ctx},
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
    step = "engine"
    try:
        _do_engine()
        _check_stop()
        step = "model"
        path = _do_model(pick)
        _check_stop()
        step = "settings"
        cfg = _do_start(path, use, pick["ctx"], pick["fit"])
        step = "check"
        bench = _do_check()
        if tune:
            step = "tune"
            _check_stop()
            _do_tune(path, use, pick["ctx"])
        tok = ((JOB.get("report") or {}).get("after") or {}).get("tok_s") or bench["tok_s"]
        JOB["result"] = {"name": pick["name"], "path": path, "tok_s": tok, "feel": plain.speed_feel(tok),
                         "settings": plain.explain_config(cfg, blocks=P.OPT_AGENT._blocks_of(cfg))}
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
