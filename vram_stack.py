"""VRAM stack: who holds each GPU's memory, and one-click eviction of what the panel manages.

GET  /api/vram          per-GPU segments: managed engines, ComfyUI, other processes, free
POST /api/vram/evict    stop one managed holder (llama | avalon | keyhole | maya | strata | comfy:<host id>)
POST /api/vram/reclaim  stop every managed holder, optionally only those on one GPU

Attribution:
  NVIDIA  nvidia-smi --query-compute-apps (per process, per GPU bus id)
  AMD     /proc/<pid>/fdinfo (drm-memory-vram, per DRM client) and KFD's
          /sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>, whichever is larger per process.
          Neither counts what ROCm keeps cached after a process frees it, so a GPU can show
          10 GB used with 0.7 GB attributed. When exactly one compute (KFD) process is on that
          GPU, the unattributed remainder is credited to it as `cached_mb`: restarting that
          process is what releases it. Otherwise the remainder is an "Other" segment.

Eviction never drops queued image renders: a busy ComfyUI is restarted once its queue empties.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api/vram")
P = None                       # the panel module, bound at import (see panel.py)

PROC = Path("/proc")
DRM = Path("/sys/class/drm")
KFD_PROC = Path("/sys/class/kfd/kfd/proc")
KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
MIN_GPU_MB = 2048              # skip iGPU carve-outs (a 780M reserves 1 GB for the desktop)
CACHED_MIN_MB = 256            # remainder below this is rounding noise, not ROCm cache
CACHE_TTL_S = 2.0
_cache: dict = {"ts": 0.0, "data": None}
_names: dict[str, str] = {}


def bind(panel_module):
    global P
    P = panel_module


# ---------------------------------------------------------------- process helpers
def _read(p: Path) -> str | None:
    try:
        return p.read_text()
    except OSError:
        return None


def _argv(pid: int, proc: Path = PROC) -> list[str]:
    try:
        return [a for a in (proc / str(pid) / "cmdline").read_bytes().decode("utf-8", "replace").split("\0") if a]
    except OSError:
        return []


def _ppid(pid: int, proc: Path = PROC) -> int:
    t = _read(proc / str(pid) / "stat") or ""
    # comm may contain spaces and parens: the fields after the last ")" are fixed
    rest = t.rsplit(")", 1)[-1].split()
    return int(rest[1]) if len(rest) > 1 and rest[1].isdigit() else 0


def _ancestors(pid: int, proc: Path = PROC, depth: int = 6) -> list[int]:
    out = [pid]
    for _ in range(depth):
        pp = _ppid(out[-1], proc)
        if pp <= 1:
            break
        out.append(pp)
    return out


def _unit_of(pid: int, proc: Path = PROC) -> str | None:
    t = _read(proc / str(pid) / "cgroup") or ""
    m = re.findall(r"/([^/\n]+\.service)(?:/|$)", t)
    return m[-1] if m else None


def _label(pid: int, proc: Path = PROC) -> str:
    argv = _argv(pid, proc)
    if not argv:
        return f"pid {pid}"
    exe = os.path.basename(argv[0])
    if exe.startswith("python") and len(argv) > 1:
        script = next((a for a in argv[1:] if a.endswith(".py")), None)
        if script:
            parent = os.path.basename(os.path.dirname(script))
            return f"{parent}/{os.path.basename(script)}" if parent else os.path.basename(script)
    comm = (_read(proc / str(pid) / "comm") or "").strip()
    return exe if not comm or exe.startswith(comm[:15]) else comm


# ---------------------------------------------------------------- AMD
def _pci(card_dev: Path) -> str:
    try:
        return os.path.basename(os.path.realpath(card_dev))
    except OSError:
        return ""


def _gpu_name(pci: str) -> str:
    if pci in _names:
        return _names[pci]
    name = ""
    try:                                   # comfy_gpu resolves the exact SKU (lspci lists the family)
        import comfy_gpu
        name = next((g["name"] for g in comfy_gpu.gpus() if g.get("pci") == pci), "")
    except Exception:
        name = ""
    if name:
        _names[pci] = name
        return name
    try:
        out = subprocess.run(["lspci", "-s", pci], capture_output=True, text=True, timeout=2).stdout
        # "03:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Navi 31
        #  [Radeon RX 7900 XT/7900 XTX] (rev cc)" -> the marketing name in brackets, else the chip
        desc = re.sub(r"\s*\(rev \w+\)\s*$", "", out.strip().split(": ", 1)[-1])
        m = re.search(r"\[((?:Radeon|GeForce|RTX|Arc)[^\]]*)\]", desc)
        name = m.group(1) if m else re.sub(r"^.*\[AMD/ATI\]\s*", "", desc)
    except (OSError, subprocess.SubprocessError):
        pass
    _names[pci] = name or pci
    return _names[pci]


def amd_gpus(drm: Path = DRM) -> list[dict]:
    out = []
    for card in sorted(drm.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        tot, used = _read(dev / "mem_info_vram_total"), _read(dev / "mem_info_vram_used")
        if not tot or not used:
            continue
        try:
            total_mb, used_mb = int(tot) // 1048576, int(used) // 1048576
        except ValueError:
            continue
        if total_mb < MIN_GPU_MB:
            continue
        pci = _pci(dev)
        out.append({"id": pci, "card": card.name, "total_mb": total_mb, "used_mb": used_mb})
    return out


def kfd_gpu_ids(nodes: Path = KFD_NODES) -> dict[str, str]:
    """KFD gpu_id -> PCI address ("0000:03:00.0"), from the topology's location_id (bus<<8|devfn)."""
    out = {}
    for n in nodes.glob("*"):
        gid = (_read(n / "gpu_id") or "").strip()
        props = _read(n / "properties") or ""
        loc = re.search(r"^location_id (\d+)", props, re.M)
        dom = re.search(r"^domain (\d+)", props, re.M)
        if not gid or gid == "0" or not loc:
            continue
        v = int(loc.group(1))
        out[gid] = "%04x:%02x:%02x.%x" % (int(dom.group(1)) if dom else 0, v >> 8, (v >> 3) & 0x1F, v & 7)
    return out


def amd_proc_vram(proc: Path = PROC, kfd: Path = KFD_PROC, nodes: Path = KFD_NODES) -> tuple[dict, set]:
    """({pci: {pid: mb}}, {(pci, pid) with KFD compute contexts}). Per process the larger of
    fdinfo (summed over distinct DRM clients) and KFD, since each misses some allocations."""
    fd: dict[str, dict[int, int]] = {}
    for d in (proc.iterdir() if proc.is_dir() else ()):        # no /proc on macOS
        if not d.name.isdigit():
            continue
        pid = int(d.name)
        try:
            fds = list((d / "fdinfo").iterdir())
        except OSError:
            continue                          # another user's process: not readable
        seen = set()
        for f in fds:
            t = _read(f)
            if not t or "drm-driver:\tamdgpu" not in t and "drm-driver: amdgpu" not in t:
                continue
            kv = dict(re.findall(r"^(drm-[\w-]+):\s*(.+?)\s*$", t, re.M))
            key = (kv.get("drm-pdev"), kv.get("drm-client-id"))
            if key in seen or not key[0]:
                continue
            seen.add(key)
            v = kv.get("drm-memory-vram") or kv.get("drm-resident-vram") or "0"
            try:
                kib = int(v.split()[0])
            except ValueError:
                continue
            fd.setdefault(key[0], {})
            fd[key[0]][pid] = fd[key[0]].get(pid, 0) + kib // 1024
    compute = set()
    ids = kfd_gpu_ids(nodes)
    for d in (kfd.iterdir() if kfd.is_dir() else []):
        if not d.name.isdigit():
            continue
        pid = int(d.name)
        for f in d.glob("vram_*"):
            pci = ids.get(f.name[5:])
            if not pci:
                continue
            try:
                mb = int((_read(f) or "0").strip()) // 1048576
            except ValueError:
                continue
            compute.add((pci, pid))
            cur = fd.setdefault(pci, {}).get(pid, 0)
            fd[pci][pid] = max(cur, mb)
    return fd, compute


# ---------------------------------------------------------------- NVIDIA
def nvidia_probe(run=None) -> list[dict] | None:
    run = run or (lambda a: subprocess.check_output(a, text=True, timeout=3))
    try:
        gq = run(["nvidia-smi", "--query-gpu=pci.bus_id,name,memory.total,memory.used",
                  "--format=csv,noheader,nounits"])
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = {}
    for line in gq.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4:
            continue
        try:
            gpus[p[0].lower()] = {"id": p[0].lower(), "name": p[1], "total_mb": int(float(p[2])),
                                  "used_mb": int(float(p[3])), "procs": {}}
        except ValueError:
            continue
    try:
        aq = run(["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_bus_id", "--format=csv,noheader,nounits"])
    except (OSError, subprocess.SubprocessError):
        aq = ""
    for line in aq.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 3 or not p[0].isdigit():
            continue
        g = gpus.get(p[2].lower())
        try:
            if g is not None:
                g["procs"][int(p[0])] = int(float(p[1]))
        except ValueError:
            pass                                  # "[N/A]" on WDDM
    return list(gpus.values())


# ---------------------------------------------------------------- owners
def owners() -> list[dict]:
    """What the panel can evict, with the pid each is rooted at. Best effort: an engine whose
    status call fails is just not listed."""
    out = []
    p = P
    if p is None:
        return out
    try:
        m = p.MGR.status()
        if m.get("running") and m.get("pid"):
            out.append({"target": "llama", "pid": int(m["pid"]), "kind": "engine",
                        "label": "llama.cpp", "detail": m.get("alias") or os.path.basename(str(m.get("model") or ""))})
    except Exception:
        pass
    try:
        s = p.SMGR.status()
        if s.get("running") and s.get("pid"):
            out.append({"target": "avalon", "pid": int(s["pid"]), "kind": "engine", "label": "Avalon",
                        "detail": os.path.basename(str(s.get("model") or ""))})
    except Exception:
        pass
    for target, label, fn in (("keyhole", "Keyhole", lambda: p.KMGR.status()), ("maya", "Maya", lambda: p.MAYA.status()), ("strata", "Strata", lambda: p.strata_status())):
        try:
            st = fn()
            if st.get("running"):
                out.append({"target": target, "pid": int(st.get("pid") or 0), "kind": "engine", "label": label,
                            "match": target, "detail": str(st.get("alias") or st.get("model") or "")})
        except Exception:
            pass
    try:
        import image_gen
        for h in image_gen.hosts():
            unit = image_gen.comfy_unit(h)
            if not unit:
                continue
            pid = image_gen._systemctl("show", unit, "-p", "MainPID", "--value").stdout.strip()
            if pid.isdigit() and pid != "0":
                out.append({"target": "comfy:" + h["id"], "pid": int(pid), "kind": "comfy",
                            "label": "ComfyUI", "detail": h.get("name") or unit, "unit": unit})
    except Exception:
        pass
    return out


def _owner_for(pid: int, own: list[dict], proc: Path = PROC) -> dict | None:
    chain = _ancestors(pid, proc)
    for o in own:
        if o["pid"] and o["pid"] in chain:
            return o
    argv = " ".join(_argv(pid, proc)).lower()
    for o in own:                       # Strata/Maya report no pid: match the binary name
        if not o["pid"] and o.get("match") and o["match"] in argv:
            return o
    return None


# ---------------------------------------------------------------- the stack
def build(own: list[dict] | None = None, proc: Path = PROC, drm: Path = DRM, kfd: Path = KFD_PROC,
          nodes: Path = KFD_NODES, nvidia=None) -> dict:
    own = owners() if own is None else own
    gpus = []
    nv = nvidia() if nvidia else nvidia_probe()
    if nv:
        for g in nv:
            gpus.append(dict(g, vendor="nvidia"))
    else:
        per, compute = amd_proc_vram(proc, kfd, nodes)
        for g in amd_gpus(drm):
            g.update(vendor="amd", name=_gpu_name(g["id"]), procs=per.get(g["id"], {}),
                     compute={pid for (pci, pid) in compute if pci == g["id"]})
            gpus.append(g)
    out = []
    for g in gpus:
        segs: dict[str, dict] = {}
        for pid, mb in sorted(g["procs"].items()):
            if mb <= 0:
                continue
            o = _owner_for(pid, own, proc)
            lab = None if o else _label(pid, proc)
            key = o["target"] if o else "proc:" + lab
            s = segs.get(key)
            if s is None:
                if o:
                    s = {"id": key, "kind": o["kind"], "label": o["label"], "detail": o.get("detail") or "",
                         "evict": o["target"], "pids": []}
                else:
                    unit = _unit_of(pid, proc)
                    s = {"id": key, "kind": "other", "label": lab, "detail": unit or "",
                         "evict": None, "pids": []}
                s["used_mb"] = 0
                segs[key] = s
            s["used_mb"] += mb
            s["pids"].append(pid)
        attributed = sum(s["used_mb"] for s in segs.values())
        rest = max(0, g["used_mb"] - attributed)
        compute = g.get("compute") or set()
        if rest >= CACHED_MIN_MB and len(compute) == 1:
            cpid = next(iter(compute))
            holder = next((s for s in segs.values() if cpid in s["pids"]), None)
            if holder is not None:
                holder["cached_mb"] = rest
                holder["used_mb"] += rest
                rest = 0
        if rest >= CACHED_MIN_MB:
            segs["other"] = {"id": "other", "kind": "unattributed", "label": "Not attributed",
                             "detail": "driver, other users' processes or freed memory a runtime keeps cached",
                             "evict": None, "pids": [], "used_mb": rest}
        order = {"engine": 0, "comfy": 1, "other": 2, "unattributed": 3}
        seg_list = sorted(segs.values(), key=lambda s: (order.get(s["kind"], 9), -s["used_mb"]))
        out.append({"id": g["id"], "name": g.get("name") or g["id"], "vendor": g["vendor"],
                    "total_mb": g["total_mb"], "used_mb": g["used_mb"],
                    "free_mb": max(0, g["total_mb"] - g["used_mb"]), "segments": seg_list,
                    "reclaimable_mb": sum(s["used_mb"] for s in seg_list if s["evict"])})
    out.sort(key=lambda g: -g["total_mb"])
    return {"gpus": out, "ts": time.time()}


def stack(refresh: bool = False) -> dict:
    now = time.time()
    if not refresh and _cache["data"] is not None and now - _cache["ts"] < CACHE_TTL_S:
        return _cache["data"]
    d = build()
    d["reserve_mb"] = _reserve_mb()
    _cache.update(ts=now, data=d)
    return d


# ---------------------------------------------------------------- swap to fit
def _reserve_mb() -> int:
    try:
        return int((P.CFG if P is not None else {}).get("vram_reserve_mb", 512) or 512)
    except (TypeError, ValueError):
        return 512


def fit_plan(need_mb: float, st: dict | None = None, reserve_mb: int | None = None) -> dict | None:
    """Whether a llama.cpp launch needing `need_mb` of VRAM fits on the main GPU right now.

    now    fits in free memory (plus the panel's current llama.cpp model, which a launch replaces)
    evict  fits once the listed holders are released (fewest first: largest first)
    no     does not fit even with everything the panel manages released
    None when there is no GPU reading."""
    st = st if st is not None else stack()
    gpus = st.get("gpus") or []
    if not gpus or need_mb <= 0:
        return None
    g = gpus[0]
    reserve = _reserve_mb() if reserve_mb is None else reserve_mb
    segs = g.get("segments") or []
    replaced = [s for s in segs if s.get("evict") == "llama"]
    avail = g["total_mb"] - reserve - g["used_mb"] + sum(s["used_mb"] for s in replaced)
    out = {"need_mb": round(need_mb), "avail_mb": max(0, round(avail)), "gpu": g["name"],
           "replaces": [s["detail"] or s["label"] for s in replaced]}
    if need_mb <= avail:
        return dict(out, status="now")
    pick, got = [], avail
    for s in sorted((s for s in segs if s.get("evict") and s["evict"] != "llama"), key=lambda s: -s["used_mb"]):
        if got >= need_mb:
            break
        pick.append({"target": s["evict"], "label": s["label"], "mb": s["used_mb"]})
        got += s["used_mb"]
    if got >= need_mb:
        return dict(out, status="evict", release=pick, short_mb=round(need_mb - avail))
    return dict(out, status="no", short_mb=round(need_mb - got), max_mb=max(0, round(got)))


# ---------------------------------------------------------------- eviction
def evict(target: str) -> dict:
    """Stop one managed VRAM holder. Returns {"target", "done": bool, "scheduled": bool, "note"}."""
    p = P
    if target == "llama":
        p.MGR.stop()
        return {"target": target, "done": True}
    if target == "avalon":
        p.SMGR.stop()
        return {"target": target, "done": True}
    if target == "keyhole":
        p.KMGR.stop()
        return {"target": target, "done": True}
    if target == "maya":
        p.MAYA.stop()
        return {"target": target, "done": True}
    if target == "strata":
        from inference_console.routes import strata as rs
        rs.api_strata_stop()
        return {"target": target, "done": True}
    if target.startswith("comfy:"):
        import image_gen
        h = image_gen.get_host(target[6:])
        if not h:
            raise HTTPException(404, "unknown image host")
        unit = image_gen.comfy_unit(h)
        if not unit:
            raise HTTPException(409, f"{h['name']} is not a systemd user service on this machine")
        busy = image_gen._busy(h)
        if busy:
            # never drop queued renders: restart once the queue is empty
            image_gen._restart_when_idle(h, unit, busy)
            return {"target": target, "done": False, "scheduled": True,
                    "note": f"{h['name']} has {busy} job(s) queued; it restarts when they finish"}
        image_gen._restart_now(h, unit)       # on ROCm only an exit releases its VRAM
        return {"target": target, "done": True}
    raise HTTPException(400, "unknown target")


class EvictBody(BaseModel):
    target: str


class ReclaimBody(BaseModel):
    gpu: str | None = None                # only holders on this GPU (its id from GET /api/vram)


@router.get("")
def api_stack(refresh: bool = False):
    return stack(refresh)


@router.get("/fit")
def api_fit(need_mb: float):
    """Live swap-to-fit verdict for a launch needing need_mb of VRAM (fresh reading)."""
    if not 0 < need_mb < 1 << 24:
        raise HTTPException(400, "need_mb out of range")
    return {"fit": fit_plan(need_mb, stack(True))}


def _gpu_used(st: dict, gpu: str | None) -> int:
    return sum(g["used_mb"] for g in st["gpus"] if gpu is None or g["id"] == gpu)


@router.post("/evict")
def api_evict(b: EvictBody):
    known = {s["evict"] for g in stack(True)["gpus"] for s in g["segments"] if s["evict"]}
    if b.target not in known:
        raise HTTPException(409, "that is not holding GPU memory the panel can release")
    before = _gpu_used(_cache["data"], None)
    r = evict(b.target)
    after = _gpu_used(stack(True), None)
    return dict(r, freed_mb=max(0, before - after))


@router.post("/reclaim")
def api_reclaim(b: ReclaimBody | None = None):
    gpu = b.gpu if b else None
    st = stack(True)
    targets = []
    for g in st["gpus"]:
        if gpu and g["id"] != gpu:
            continue
        for s in g["segments"]:
            if s["evict"] and s["evict"] not in targets:
                targets.append(s["evict"])
    before = _gpu_used(st, gpu)
    results = []
    for t in targets:
        try:
            results.append(evict(t))
        except HTTPException as e:
            results.append({"target": t, "done": False, "error": e.detail})
    after = _gpu_used(stack(True), gpu)
    return {"results": results, "freed_mb": max(0, before - after)}
