"""Work Modes: one click to put this machine's GPUs in a known state.

A mode names a target state for some of this machine's inference services and leaves the rest
alone:

  unit:<name>.service   a systemd user unit running llama-server, Strata, Avalon or ComfyUI
                        -> "on" | "off"; ComfyUI units also take "gpu": <ROCm index>
  panel:<engine>        an engine the panel launched (llama, avalon, keyhole, maya) -> "off"

Applying a mode runs a background transition, one step at a time:
  1. refuse to start anything during a thermal lockout (checked again before every start)
  2. stop what must be off; ComfyUI is only stopped or moved once its queue is empty, so
     no queued render is lost
  3. move ComfyUI to its GPU when that changes
  4. start what must be on and wait until it answers (llama /health, ComfyUI /system_stats)
Before step 2 the current state of every service the mode touches is recorded; when a step
fails the transition stops there and offers to restore that state.

GET  /api/modes                  modes, services, current mode, the running/last transition
PUT  /api/modes                  save the mode list
GET  /api/modes/{id}/plan        what applying it would do
POST /api/modes/{id}/apply       start the transition
POST /api/modes/restore          apply the state recorded before the last transition
POST /api/modes/cancel           stop after the current step
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import threading
import time
import uuid
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/modes")
P = None                                   # the panel module (bound in panel.py)
UNIT_DIR = Path(os.path.expanduser("~/.config/systemd/user"))
CFG_KEY = "work_modes"
MAX_MODES = 12
START_TIMEOUT_S = 420.0                    # a 20 GB model off a slow disk can take minutes
STOP_TIMEOUT_S = 90
QUEUE_WAIT_MAX_S = 6 * 3600
POLL_S = 2.0
NAME_RE = re.compile(r"^[^\x00-\x1f<>]{1,40}$")
SID_RE = re.compile(r"^(unit:[A-Za-z0-9@_.:-]{1,120}\.service|panel:(llama|avalon|keyhole|maya))$")
_lock = threading.Lock()
JOB: dict = {}                             # the running or last transition
SNAPSHOT: dict = {}                        # services -> state recorded before it


def bind(panel_module):
    global P
    P = panel_module


def _systemctl(*args, timeout=30):
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True,
                          timeout=timeout, stdin=subprocess.DEVNULL)


# ---------------------------------------------------------------- services on this machine
def _unit_text(path: Path) -> str:
    try:
        return path.read_text()
    except OSError:
        return ""


def _exec_argv(text: str) -> list[str]:
    argv: list[str] = []
    for line in text.replace("\\\n", " ").splitlines():
        line = line.strip()
        if line.startswith("ExecStart=") and line[10:].strip():
            try:
                argv = shlex.split(line[10:].strip().lstrip("-@:+!"))
            except ValueError:
                argv = line[10:].split()
    return argv


def _desc(text: str) -> str:
    m = re.search(r"^Description=(.+)$", text, re.M)
    return m.group(1).strip() if m else ""


def _port(argv: list[str]) -> int | None:
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv) and argv[i + 1].isdigit():
            return int(argv[i + 1])
        if a.startswith("--port=") and a[7:].isdigit():
            return int(a[7:])
    return None


def classify(name: str, text: str) -> dict | None:
    """What an inference unit runs, or None for anything else (the panel itself, chat bots...)."""
    argv = _exec_argv(text)
    if not argv:
        return None
    exe = os.path.basename(argv[0])
    joined = " ".join(argv)
    if any(a.endswith("main.py") for a in argv) and "comfy" in joined.lower():
        kind = "comfy"
    elif exe.startswith("llama-server") or exe == "llama-server":
        kind = "avalon" if "avalon" in joined.lower() else "llama"
    elif "strata" in joined.lower() and ("serve" in joined or "server" in joined):
        kind = "strata"
    else:
        return None
    # CPU-only: no layers offloaded, or a "cpu" unit name or build directory (not flags like
    # --cpu-moe, which a GPU server uses to keep experts in RAM)
    where = (name[:-8] + " " + argv[0]).lower()
    cpu = kind != "comfy" and (bool(re.search(r"(?:^|\s)(?:-ngl|--n-gpu-layers|--gpu-layers)[= ]0(?:\s|$)", joined))
                               or "--device none" in joined or bool(re.search(r"(?:^|[-_/])cpu(?:[-_/.\s]|$)", where)))
    return {"kind": kind, "port": _port(argv) or (8188 if kind == "comfy" else None), "cpu": cpu}


def services(unit_dir: Path | None = None) -> list[dict]:
    """Inference units in ~/.config/systemd/user and the panel's own engines, with live state."""
    unit_dir = unit_dir or UNIT_DIR
    out = []
    for f in sorted(unit_dir.glob("*.service")) if unit_dir.is_dir() else []:
        text = _unit_text(f)
        c = classify(f.name, text)
        if c:
            out.append({"id": "unit:" + f.name, "unit": f.name, "label": f.name[:-8],
                        "description": _desc(text), **c})
    if out:
        st = _systemctl("is-active", *[s["unit"] for s in out]).stdout.split()
        for s, a in zip(out, st + ["unknown"] * len(out)):
            s["active"] = a in ("active", "activating", "reloading")
            s["state"] = a
    for s in out:
        if s["kind"] == "comfy":
            s["gpu"] = _comfy_gpu(str(s["unit"]))
    for eng in ("llama", "avalon", "keyhole", "maya"):
        run = _panel_running(eng)
        out.append({"id": "panel:" + eng, "label": {"llama": "llama.cpp (panel)", "avalon": "Avalon (panel)", "keyhole": "Keyhole (panel)",
                                                     "maya": "Maya (panel)"}[eng],
                    "kind": "panel", "engine": eng, "active": bool(run), "unit_of": (run or {}).get("unit"),
                    "detail": (run or {}).get("alias") or ""})
    return out


def _panel_running(eng: str) -> dict | None:
    p = P
    if p is None:
        return None
    try:
        st = {"llama": lambda: p.MGR.status(), "avalon": lambda: p.SMGR.status(), "keyhole": lambda: p.KMGR.status(), "maya": lambda: p.MAYA.status()}[eng]()
    except Exception:
        return None
    if not st.get("running"):
        return None
    info = getattr(p.MGR, "info", {}) if eng == "llama" else {}
    return {"alias": st.get("alias") or "", "unit": (info or {}).get("unit")}


def _comfy_gpu(unit: str) -> int | None:
    try:
        import comfy_gpu
        return comfy_gpu.placement(unit)["current"]
    except Exception:
        return None


def gpu_choices() -> list[dict]:
    try:
        import comfy_gpu
        return [{"index": g["index"], "name": g["name"], "integrated": g.get("integrated", False)}
                for g in comfy_gpu.gpus()]
    except Exception:
        return []


# ---------------------------------------------------------------- modes
def _cfg() -> dict:
    return P.CFG if P is not None else {}


def load() -> list[dict]:
    raw = _cfg().get(CFG_KEY)
    return [m for m in raw if isinstance(m, dict) and m.get("id")] if isinstance(raw, list) else []


def _norm_state(sid: str, v) -> dict | None:
    if not isinstance(v, dict):
        return None
    st = v.get("state")
    if st not in ("on", "off"):
        return None
    if sid.startswith("panel:") and st != "off":
        return None                      # panel engines can only be stopped by a mode
    out = {"state": st}
    if st == "on" and isinstance(v.get("gpu"), int) and 0 <= v["gpu"] < 16:
        out["gpu"] = v["gpu"]
    return out


class ModeIn(BaseModel):
    id: str | None = None
    name: str
    services: dict = Field(default_factory=dict)


class ModesBody(BaseModel):
    modes: list[ModeIn]


def validate(modes: list[ModeIn]) -> list[dict]:
    if len(modes) > MAX_MODES:
        raise HTTPException(400, f"at most {MAX_MODES} modes")
    out, names = [], set()
    for m in modes:
        name = m.name.strip()
        if not NAME_RE.match(name):
            raise HTTPException(400, f"bad mode name: {name[:40]!r}")
        if name.lower() in names:
            raise HTTPException(400, f"two modes are called {name}")
        names.add(name.lower())
        svc = {}
        for sid, v in (m.services or {}).items():
            if not SID_RE.match(str(sid)):
                raise HTTPException(400, f"unknown service {str(sid)[:60]!r}")
            n = _norm_state(sid, v)
            if n:
                svc[sid] = n
        mid = m.id if m.id and re.match(r"^[a-z0-9]{1,16}$", m.id) else uuid.uuid4().hex[:8]
        out.append({"id": mid, "name": name, "services": svc})
    return out


def _units_wanted(target: dict, state: str) -> set[str]:
    return {sid[5:] for sid, w in target.items() if w["state"] == state and sid.startswith("unit:")}


def matches(mode: dict, svcs: dict[str, dict]) -> bool:
    keep = _units_wanted(mode["services"], "on")
    for sid, want in mode["services"].items():
        s = svcs.get(sid)
        if s is None:
            return False                  # a unit that no longer exists
        if s["kind"] == "panel" and want["state"] == "off" and s.get("unit_of") in keep:
            continue                      # the panel adopted a unit this mode runs
        if (want["state"] == "on") != bool(s.get("active")):
            return False
        if want["state"] == "on" and "gpu" in want and s.get("gpu") is not None and s["gpu"] != want["gpu"]:
            return False
    return bool(mode["services"])


def current(modes: list[dict], svcs: dict[str, dict]) -> str | None:
    hit = [m for m in modes if matches(m, svcs)]
    # the most specific match wins (a mode that pins more services)
    return max(hit, key=lambda m: len(m["services"]))["id"] if hit else None


# ---------------------------------------------------------------- planning
def plan(target: dict, svcs: dict[str, dict]) -> list[dict]:
    """Ordered steps: stops, then ComfyUI moves, then starts. Services already in the wanted
    state produce no step."""
    stops, moves, starts = [], [], []
    keep_units, stop_units = _units_wanted(target, "on"), _units_wanted(target, "off")
    for sid, want in target.items():
        s = svcs.get(sid)
        if s is None:
            stops.append({"op": "missing", "sid": sid, "label": sid.split(":", 1)[1]})
            continue
        on = bool(s.get("active"))
        if want["state"] == "off" and on:
            if s["kind"] == "panel" and s.get("unit_of") and (s["unit_of"] in keep_units or s["unit_of"] in stop_units):
                continue                  # an adopted unit: the mode's own unit entry decides
            stops.append({"op": "stop", "sid": sid, "label": s["label"], "kind": s["kind"]})
        elif want["state"] == "on":
            gpu = want.get("gpu")
            if s["kind"] == "comfy" and gpu is not None and gpu != s.get("gpu"):
                moves.append({"op": "move", "sid": sid, "label": s["label"], "kind": "comfy", "gpu": gpu,
                              "was_on": on})
            elif not on:
                starts.append({"op": "start", "sid": sid, "label": s["label"], "kind": s["kind"],
                               "port": s.get("port")})
    stops.sort(key=lambda x: x.get("kind") == "comfy")      # engines first, ComfyUI (may wait) last
    return stops + moves + starts


def describe(step: dict, gpus: list[dict]) -> str:
    if step["op"] == "missing":
        return f"{step['label']} no longer exists on this machine"
    if step["op"] == "stop":
        return f"Stop {step['label']}" + (" (after its queue empties)" if step.get("kind") == "comfy" else "")
    if step["op"] == "move":
        name = next((g["name"] for g in gpus if g["index"] == step["gpu"]), f"GPU {step['gpu']}")
        return f"Move {step['label']} to {name}" + (" (after its queue empties)" if step.get("was_on") else "")
    return f"Start {step['label']}"


# ---------------------------------------------------------------- execution
class Cancelled(Exception):
    pass


def _thermal() -> str | None:
    try:
        from inference_console.routes import agent
        opt = agent.OPT_AGENT
    except Exception:
        return None
    if getattr(opt, "thermal_lockout", False):
        return getattr(opt, "_thermal_lockout_reason", "") or "the thermal guard locked out new launches"
    return None


def _comfy_host(unit: str) -> dict | None:
    try:
        import image_gen
        return next((h for h in image_gen.hosts() if image_gen.comfy_unit(h) == unit), None)
    except Exception:
        return None


def _wait_queue(job: dict, step: dict, unit: str):
    import image_gen
    h = _comfy_host(unit)
    if h is None:
        return
    t0 = time.time()
    while time.time() - t0 < QUEUE_WAIT_MAX_S:
        n = image_gen._busy(h)
        if n == 0:
            step["note"] = ""
            return
        step["note"] = f"waiting for {n} queued render{'s' if n > 1 else ''} to finish"
        _sleep(job, POLL_S * 2)
    raise RuntimeError("ComfyUI's queue did not empty within 6 hours")


def _sleep(job: dict, s: float):
    end = time.time() + s
    while time.time() < end:
        if job.get("cancel"):
            raise Cancelled()
        time.sleep(min(0.25, end - time.time()) if end > time.time() else 0)


def _wait_ready(job: dict, step: dict, unit: str, kind: str, port: int | None):
    """Until the unit answers, fails, or crash-loops."""
    t0 = time.time()
    r0 = _restarts(unit)
    while time.time() - t0 < START_TIMEOUT_S:
        st = _systemctl("show", unit, "-p", "ActiveState", "--value").stdout.strip()
        if st in ("failed", "inactive") and time.time() - t0 > 3:
            raise RuntimeError(f"{unit} {st}: {_last_log(unit)}")
        if _restarts(unit) - r0 >= 2:
            raise RuntimeError(f"{unit} keeps restarting: {_last_log(unit)}")
        if st == "active":
            if port is None:
                if time.time() - t0 > 5:
                    return
            elif _healthy(kind, port):
                return
        step["note"] = f"loading… {int(time.time() - t0)}s"
        _sleep(job, POLL_S)
    raise RuntimeError(f"{unit} did not answer within {int(START_TIMEOUT_S // 60)} minutes")


def _restarts(unit: str) -> int:
    v = _systemctl("show", unit, "-p", "NRestarts", "--value").stdout.strip()
    return int(v) if v.isdigit() else 0


def _last_log(unit: str) -> str:
    try:
        out = subprocess.run(["journalctl", "--user", "-u", unit, "-n", "6", "-o", "cat", "--no-pager"],
                             capture_output=True, text=True, timeout=10).stdout
        lines = [x.strip() for x in out.splitlines() if x.strip()]
        return (lines[-1] if lines else "no log")[:240]
    except (OSError, subprocess.SubprocessError):
        return "no log"


def _healthy(kind: str, port: int) -> bool:
    path = "/system_stats" if kind == "comfy" else "/health"
    try:
        return httpx.get(f"http://127.0.0.1:{port}{path}", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def _run_step(job: dict, step: dict):
    op, sid = step["op"], step["sid"]
    if op == "missing":
        raise RuntimeError(step["text"])
    if op == "start":
        why = _thermal()
        if why:
            raise RuntimeError(f"thermal lockout: {why}")
    if sid.startswith("panel:"):
        import vram_stack
        vram_stack.evict(sid[6:])
        return
    unit = sid[5:]
    if op == "stop":
        if step.get("kind") == "comfy":
            _wait_queue(job, step, unit)
        r = _systemctl("stop", unit, timeout=STOP_TIMEOUT_S)
        if r.returncode != 0:
            raise RuntimeError(f"systemctl stop {unit}: {(r.stderr or r.stdout).strip()[:240]}")
    elif op == "move":
        import comfy_gpu
        if step.get("was_on"):
            _wait_queue(job, step, unit)
        why = _thermal()
        if why:
            raise RuntimeError(f"thermal lockout: {why}")
        comfy_gpu.move(unit, step["gpu"])
        r = _systemctl("restart", unit, timeout=STOP_TIMEOUT_S)
        if r.returncode != 0:
            raise RuntimeError(f"systemctl restart {unit}: {(r.stderr or r.stdout).strip()[:240]}")
        _forget_comfy_caches(unit)
        _wait_ready(job, step, unit, "comfy", (_svc(unit) or {}).get("port") or 8188)
    else:
        r = _systemctl("start", unit, timeout=STOP_TIMEOUT_S)
        if r.returncode != 0:
            raise RuntimeError(f"systemctl start {unit}: {(r.stderr or r.stdout).strip()[:240]}")
        _wait_ready(job, step, unit, step.get("kind") or "llama", step.get("port"))


def _svc(unit: str) -> dict | None:
    return classify(unit, _unit_text(UNIT_DIR / unit))


def _forget_comfy_caches(unit: str):
    try:
        import image_gen
        h = _comfy_host(unit)
        if h:
            image_gen._info_cache.pop(h["id"], None)
            image_gen._UNIT_CACHE.pop(h["id"], None)
    except Exception:
        pass


def _snapshot(target: dict, svcs: dict[str, dict]) -> dict:
    snap = {}
    for sid in target:
        s = svcs.get(sid)
        if s is None or s["kind"] == "panel":
            continue                      # a stopped panel engine is restarted from its own tab
        snap[sid] = {"state": "on" if s.get("active") else "off"}
        if s["kind"] == "comfy" and s.get("gpu") is not None:
            snap[sid]["gpu"] = s["gpu"]
    return snap


def start(target: dict, name: str, mode_id: str | None, record: bool = True) -> dict:
    with _lock:
        if JOB.get("running"):
            raise HTTPException(409, f"switching to {JOB['name']} is still in progress")
        svcs = {s["id"]: s for s in services()}
        if any(w["state"] == "on" for w in target.values()):
            why = _thermal()
            if why:
                raise HTTPException(409, f"thermal lockout: {why}")
        steps = plan(target, svcs)
        gpus = gpu_choices()
        for s in steps:
            s.update(text=describe(s, gpus), status="pending", note="")
        if record:
            SNAPSHOT.clear()
            SNAPSHOT.update(services=_snapshot(target, svcs), name="the state before " + name, ts=time.time())
        JOB.clear()
        JOB.update(id=uuid.uuid4().hex[:8], mode=mode_id, name=name, steps=steps, running=True,
                   ok=None, error=None, started=time.time(), finished=None, cancel=False)
        job = JOB
    threading.Thread(target=_run, args=(job,), daemon=True, name="work-mode").start()
    return public_job()


def _run(job: dict):
    try:
        for step in job["steps"]:
            if job.get("cancel"):
                raise Cancelled()
            step["status"] = "running"
            step["t0"] = time.time()
            try:
                _run_step(job, step)
            except Cancelled:
                step["status"] = "cancelled"
                raise
            except HTTPException as e:
                step["status"], step["note"] = "failed", str(e.detail)[:300]
                raise RuntimeError(step["note"])
            except Exception as e:
                step["status"], step["note"] = "failed", str(e)[:300]
                raise
            step["status"], step["secs"] = "done", round(time.time() - step["t0"], 1)
            step["note"] = ""
        job["ok"] = True
    except Cancelled:
        job["ok"], job["error"] = False, "cancelled"
    except Exception as e:
        job["ok"], job["error"] = False, str(e)[:300]
    finally:
        for s in job["steps"]:
            if s["status"] == "pending":
                s["status"] = "skipped"
        job["running"], job["finished"] = False, time.time()
        try:
            import vram_stack
            vram_stack._cache["data"] = None
        except Exception:
            pass


def public_job() -> dict | None:
    if not JOB:
        return None
    return {k: v for k, v in JOB.items() if k != "cancel"} | {
        "steps": [{k: v for k, v in s.items() if k != "t0"} for s in JOB["steps"]],
        "can_restore": bool(SNAPSHOT.get("services")) and not JOB.get("running") and JOB.get("ok") is False}


# ---------------------------------------------------------------- api
@router.get("")
def api_modes():
    svcs = services()
    modes = load()
    by = {s["id"]: s for s in svcs}
    return {"modes": modes, "services": svcs, "gpus": gpu_choices(), "current": current(modes, by),
            "job": public_job(), "systemd": UNIT_DIR.is_dir()}


@router.put("")
def api_save(b: ModesBody):
    modes = validate(b.modes)
    P.CFG[CFG_KEY] = modes
    P._save_config_secure()
    return {"modes": modes}


def _mode_or_404(mode_id: str) -> dict:
    m = next((m for m in load() if m["id"] == mode_id), None)
    if m is None:
        raise HTTPException(404, "unknown mode")
    return m


@router.get("/{mode_id}/plan")
def api_plan(mode_id: str):
    m = _mode_or_404(mode_id)
    svcs = {s["id"]: s for s in services()}
    gpus = gpu_choices()
    steps = plan(m["services"], svcs)
    busy = 0
    for s in steps:
        s["text"] = describe(s, gpus)
        if s.get("kind") == "comfy" and s["op"] in ("stop", "move"):
            try:
                import image_gen
                h = _comfy_host(s["sid"][5:])
                busy = image_gen._busy(h) if h else 0
            except Exception:
                pass
    return {"mode": m, "steps": steps, "comfy_busy": busy, "thermal": _thermal()}


@router.post("/{mode_id}/apply")
def api_apply(mode_id: str):
    m = _mode_or_404(mode_id)
    return start(m["services"], m["name"], m["id"])


@router.post("/restore")
def api_restore():
    if not SNAPSHOT.get("services"):
        raise HTTPException(409, "nothing to restore")
    return start(dict(SNAPSHOT["services"]), SNAPSHOT["name"], None, record=False)


class UnitBody(BaseModel):
    unit: str
    action: str


@router.post("/unit")
def api_unit(b: UnitBody):
    """Start or stop one inference unit from the Engines table. Only units the discovery
    classified are accepted; ComfyUI is stopped after its queue (never dropping renders)."""
    if b.action not in ("start", "stop"):
        raise HTTPException(400, "action must be start or stop")
    svc = next((s for s in services() if s.get("unit") == b.unit), None)
    if svc is None:
        raise HTTPException(404, "not an inference unit on this machine")
    if JOB.get("running"):
        raise HTTPException(409, f"switching to {JOB['name']} is in progress")
    if b.action == "start":
        why = _thermal()
        if why:
            raise HTTPException(409, f"thermal lockout: {why}")
        r = _systemctl("start", b.unit, timeout=STOP_TIMEOUT_S)
    else:
        if svc["kind"] == "comfy":
            h = _comfy_host(b.unit)
            if h is not None:
                import image_gen
                n = image_gen._busy(h)
                if n:
                    raise HTTPException(409, f"ComfyUI has {n} render{'s' if n > 1 else ''} queued; stop it once "
                                             "they finish, or use a work mode, which waits for the queue")
        r = _systemctl("stop", b.unit, timeout=STOP_TIMEOUT_S)
    if r.returncode != 0:
        raise HTTPException(502, f"systemctl {b.action} {b.unit}: {(r.stderr or r.stdout).strip()[:240]}")
    return {"ok": True, "unit": b.unit, "action": b.action}


@router.post("/cancel")
def api_cancel():
    if not JOB.get("running"):
        raise HTTPException(409, "no mode switch in progress")
    JOB["cancel"] = True
    return {"ok": True}
