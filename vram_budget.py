"""Measured VRAM budget: what a new launch can really use on a shared GPU.

The fit estimator used to assume at most 1 GB of "other" usage (0 while the panel's own
engine ran), so a GPU where another llama-server held 3.8 GB of 6 GB still showed 5.6 GB
usable. This module measures instead:

- NVIDIA: `nvidia-smi --query-gpu=memory.total,memory.used` plus
  `--query-compute-apps=pid,used_memory`, attributing each process to the panel's own
  managed engines or to someone else.
- AMD: the sysfs mem_info_vram_used total, minus the panel's own engines' usage read from
  /proc/<pid>/fdinfo (thermal_guard.proc_vram_mb) where the kernel exposes it.

The panel's own engine VRAM is reclaimable (a relaunch replaces it); other processes' VRAM
never is, unless the caller names them in reclaim_pids (planning a replacement of exactly
that process). Everything here is pure except the two probe helpers, so tests feed it fake
nvidia-smi text.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


def parse_gpu_query(text: str) -> dict | None:
    """First GPU line of `--query-gpu=memory.total,memory.used[,...]` (csv, noheader, nounits)."""
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                return {"total_mb": int(float(parts[0])), "used_mb": int(float(parts[1]))}
            except ValueError:
                continue
    return None


def parse_compute_apps(text: str) -> list[dict]:
    """Rows of `--query-compute-apps=pid,used_memory`. used_mb is None for "[N/A]"
    (Windows/WDDM drivers do not report per-process usage)."""
    out: list[dict] = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        try:
            used = int(float(parts[-1]))
        except ValueError:
            used = None
        out.append({"pid": int(parts[0]), "used_mb": used})
    return out


def _proc_label(pid: int) -> tuple[str, str]:
    """(short process name, model path from -m/--model) for a pid, best effort."""
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        argv = [a.decode("utf-8", "replace") for a in argv if a]
    except OSError:
        return "", ""
    name = os.path.basename(argv[0]) if argv else ""
    model = ""
    for i, a in enumerate(argv[:-1]):
        if a in ("-m", "--model"):
            model = argv[i + 1]
            break
    return name, model


_probe_cache: dict = {"ts": 0.0, "data": None}
PROBE_TTL_S = 3.0


def probe_compute_apps(ttl: float = PROBE_TTL_S, runner=None) -> list[dict] | None:
    """[{pid, used_mb, name, model}] for every CUDA process, from
    `nvidia-smi --query-compute-apps=pid,used_memory`, cached for a few seconds so the
    per-model fit estimates on one page load don't fork nvidia-smi repeatedly.
    None when nvidia-smi is missing or fails."""
    now = time.time()
    if runner is None and _probe_cache["data"] is not None and now - _probe_cache["ts"] < ttl:
        return _probe_cache["data"]
    run = runner or (lambda args: subprocess.check_output(args, text=True, timeout=3))
    try:
        apps = parse_compute_apps(run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                       "--format=csv,noheader,nounits"]))
    except Exception:
        return None
    for a in apps:
        a["name"], a["model"] = _proc_label(a["pid"])
    if runner is None:
        _probe_cache.update(ts=now, data=apps)
    return apps


def _gb(mb: float) -> str:
    return f"{mb / 1024:.1f} GB"


def compute_budget(gpu: dict, own_pids=(), reclaim_pids=(), reserve_mb: int = 512,
                   reclaim_own: bool = True) -> dict | None:
    """Usable VRAM for a new launch from a measured GPU snapshot, or None when the snapshot
    has nothing to attribute (the caller then keeps its old heuristic).

    gpu: {total_mb, used_mb, procs:[{pid, used_mb, name, model}] (NVIDIA)} or
         {total_mb, used_mb, source:"amdgpu-sysfs", own_vram_mb: int|None} (AMD).
    """
    total = int(gpu.get("total_mb") or 0)
    used = int(gpu.get("used_mb") or 0)
    if total <= 0:
        return None
    if gpu.get("free_mb") is not None:
        # nvidia-smi's memory.used leaves out driver-reserved memory; total - free does not.
        used = max(used, total - int(gpu["free_mb"]))
    own_pids = {int(p) for p in own_pids or () if p}
    reclaim_pids = {int(p) for p in reclaim_pids or () if p} - own_pids
    procs = gpu.get("procs")
    own_mb = reclaim_ext_mb = 0
    others: list[dict] = []
    reclaimed: list[dict] = []
    if isinstance(procs, list):
        known = 0
        for p in procs:
            u = p.get("used_mb")
            if u is None:
                continue
            known += u
            if p["pid"] in own_pids:
                own_mb += u
            elif p["pid"] in reclaim_pids:
                reclaim_ext_mb += u
                reclaimed.append(p)
            else:
                others.append(p)
        # Whatever nvidia-smi does not attribute (driver reserve, display, N/A rows) is held too.
        unattributed = max(0, used - known)
        other_mb = sum(p["used_mb"] for p in others) + unattributed
        source = gpu.get("source") or "nvidia-smi"
    elif gpu.get("source") == "amdgpu-sysfs":
        own_known = gpu.get("own_vram_mb")
        if own_pids and own_known is None:
            return None     # own engine running but its share is unknown: old heuristic
        own_mb = int(own_known or 0)
        unattributed = max(0, used - own_mb)
        other_mb = unattributed
        source = "amdgpu sysfs"
    else:
        return None
    budget = max(0, total - other_mb - (0 if reclaim_own else own_mb))
    usable = max(0, budget - int(reserve_mb))
    held = []
    for p in sorted(others, key=lambda r: -(r.get("used_mb") or 0)):
        held.append(f"pid {p['pid']}" + (f" {p['name']}" if p.get("name") else ""))
    parts = [f"{_gb(total)} total"]
    if other_mb >= 64 or held:
        who = f" ({', '.join(held[:3])})" if held else ""
        if not held and unattributed:
            who = " (driver reserve/display)"
        parts.append(f"{_gb(other_mb)} held by other processes{who}")
    if own_mb:
        parts.append(f"{_gb(own_mb)} held by the panel's own engine"
                     + (" (reclaimable: a relaunch replaces it)" if reclaim_own else ""))
    if reclaim_ext_mb:
        names = ", ".join(f"pid {p['pid']}" + (f" {p['name']}" if p.get("name") else "") for p in reclaimed)
        parts.append(f"{_gb(reclaim_ext_mb)} held by {names}, counted as reclaimable because this plan replaces it")
    parts.append(f"{_gb(reserve_mb)} headroom")
    text = f"usable ~{_gb(usable)}: " + ", ".join(parts)
    return {
        "measured": True,
        "source": source,
        "total_mb": total,
        "used_mb": used,
        "free_mb": max(0, total - used),
        "other_mb": int(other_mb),
        "own_mb": int(own_mb),
        "reclaimed_external_mb": int(reclaim_ext_mb),
        "reclaimed_pids": sorted(p["pid"] for p in reclaimed),
        "other_procs": [{k: p.get(k) for k in ("pid", "name", "used_mb", "model")} for p in others],
        "unattributed_mb": int(unattributed),
        "reserve_mb": int(reserve_mb),
        "budget_mb": int(budget),
        "usable_mb": int(usable),
        "text": text,
    }
