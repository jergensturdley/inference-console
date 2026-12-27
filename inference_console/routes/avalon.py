"""Avalon routes: targets, profiles, tune, snapshots and LAN access.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import secrets, shlex, time, uuid
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel

from ..routing import RouteTable
from ..config import _save_config_secure, CFG
from ..procs import _engine_locked, _lan_ip, _redact_cmd, unit_log_for_port
from ..library import SPLIT_RE
from ..engines.avalon import (_avalon_scan, _clean_tune, _avalon_target, _is_flash_next, _pin_avalon_model, AVALON_BIN,
                              AVALON_PORT, AVALON_PROFILES, NO_IMAGES, SMGR)

BIG_PROFILE = ("Made for Flash-Next. Its long context takes graphics memory away from the model, which can make it "
               "much slower (Gemma 4 26B on a 20 GB card: 35 tokens/s instead of 101).")

router = RouteTable()
access_router = RouteTable()

# ---------------------------------------------------------------- avalon api
@router.get("/api/avalon/targets")
def api_avalon_targets():
    packs = _avalon_scan()
    pinned = CFG.get("avalon_model") or ""
    known = {p["path"] for p in packs}
    out = [{"path": "", "base": "Auto · newest Flash-Next model", "size_h": "", "shards": 0, "draft": None, "current": not pinned}]
    for p in packs:
        out.append({"path": p["path"], "base": p["base"], "size_h": p["size_h"], "shards": p["shards"],
                    "draft": p["draft"], "current": pinned == p["path"]})
    if pinned and pinned not in known:
        bp = Path(pinned)
        out.append({"path": pinned, "base": SPLIT_RE.sub("", bp.stem) + " (pinned)", "size_h": "", "shards": 0,
                    "draft": None, "current": True})
    tgt = _avalon_target()
    return {"targets": out, "has_draft": bool(tgt.get("draft")), "note": NO_IMAGES if tgt.get("no_images") else ""}

class AvalonTargetBody(BaseModel):
    model: str  # "" = back to auto

@router.post("/api/avalon/target")
def api_avalon_target_set(b: AvalonTargetBody):
    if b.model:
        p = Path(b.model).expanduser()
        if not p.is_file():
            raise HTTPException(404, f"model not found: {b.model}")
        _pin_avalon_model(str(p))
    else:
        _pin_avalon_model("")
    tgt = _avalon_target()
    return {"ok": True, "model": CFG["avalon_model"], "base": tgt["base"],
            "has_draft": bool(tgt.get("draft"))}

@router.get("/api/avalon/profiles")
def api_avalon_profiles():
    out = []
    saved_all = CFG.get("avalon_tune") or {}
    tgt = _avalon_target()
    tgt_label = tgt["base"] if tgt["model"] else "no model selected"
    other = bool(tgt["model"]) and not _is_flash_next(tgt["model"])
    for key, p in AVALON_PROFILES.items():
        defs = dict(p.get("defaults", {}))
        saved = _clean_tune(saved_all.get(key)) if isinstance(saved_all.get(key), dict) else {}
        defs.update(saved)
        cmd_str = shlex.join(SMGR.build_args(key))
        out.append({
            "key": key, "label": p["label"],
            "desc": p["desc"].replace("125B MoE IQ3KS", tgt_label),
            "speed": p["speed"], "exclusive": p["exclusive"],
            # everyday is sized for any model, the others for Flash-Next
            "suggested": key == ("everyday" if other else "flagship"),
            "warning": BIG_PROFILE if other and key != "everyday" else "",
            "draft": p.get("draft", False) and bool(tgt.get("draft")),
            "model": tgt_label, "has_draft": bool(tgt.get("draft")),
            "defaults": defs,
            # What the user explicitly saved (empty = inherit profile defaults) — the tune
            # form restores this, not `defaults`, so unset fields stay unset.
            "saved": saved,
            "cmd": _redact_cmd(cmd_str),
            "cmd_preview": _redact_cmd(cmd_str),
            "available": Path(AVALON_BIN).exists() and bool(tgt.get("model")) and tgt["model"].exists(),
        })
    return out

@router.get("/api/avalon/status")
def api_avalon_status():
    return SMGR.status()

@router.get("/api/avalon/log")
def api_avalon_log():
    """Panel-launched Avalon logs to logbuf. One started outside the panel (a systemd
    unit on AVALON_PORT) logs to its unit's journal; read that instead of showing nothing."""
    buf = list(SMGR.logbuf)[-200:]
    if not (SMGR.info or {}).get("pid"):
        src = unit_log_for_port(AVALON_PORT, max_lines=200)
        if src.get("lines"):
            text = "\n".join(src["lines"])
            key = str(CFG.get("avalon_api_key") or "")
            if key and len(key) >= 6:
                text = text.replace(key, "***")
            if buf:
                text += "\n--- panel events ---\n" + "\n".join(buf)
            return {"log": text, "source": f"journal: {src['unit']}"}
    return {"log": "\n".join(buf), "source": "panel" if buf else ""}

class AvalonStartBody(BaseModel):
    profile: str
    tune: dict | None = None
    model: str | None = None     # select this pack for the launch (absent = the current one)

@_engine_locked
def _start_with_model(model: str | None, profile: str, tune: dict | None):
    """Select `model` and start it. If it cannot start, or dies while loading, the selection goes back."""
    if not model or str(_avalon_target()["model"] or "") == model:
        return SMGR.start(profile, tune)
    previous = CFG.get("avalon_model") or ""
    api_avalon_target_set(AvalonTargetBody(model=model))
    try:
        return SMGR.start(profile, tune, previous=previous)
    except Exception:
        _pin_avalon_model(previous)
        raise

@router.post("/api/avalon/start")
def api_avalon_start(b: AvalonStartBody):
    return _start_with_model(b.model, b.profile, b.tune)

class AvalonTuneBody(BaseModel):
    profile: str = "flagship"
    tune: dict | None = None
    ctx: int | None = None
    batch: int | None = None
    ubatch: int | None = None
    ctk: str | None = None
    ctv: str | None = None
    draft_n: int | None = None
    ubd: int | None = None
    parallel: int | None = None
    device: str | None = None
    ngl: int | None = None       # unset (absent) = auto-fit (-fit on); set = -ngl N -fit off
    n_cmoe: int | None = None
    fa: str | None = None
    threads: int | None = None
    mlock: bool | None = None
    preview: bool = False

@router.post("/api/avalon/tune")
def api_avalon_tune(b: AvalonTuneBody):
    if b.profile not in AVALON_PROFILES:
        raise HTTPException(400, "unknown profile")
    # The select-backed fields use 0 to mean "profile default"; draft_n/ubd are free number
    # inputs where an empty box is unset and a typed 0 means "drafting off" — so 0 is a value.
    tune_dict = _clean_tune({**(b.tune or {}), **_clean_tune({k: getattr(b, k) for k in (
        "ctx", "batch", "ubatch", "ctk", "ctv", "draft_n", "ubd", "parallel",
        "device", "ngl", "n_cmoe", "fa", "threads", "mlock")})})
    cmd_str = shlex.join(SMGR.build_args(b.profile, tune_dict))
    if not b.preview:
        CFG.setdefault("avalon_tune", {})[b.profile] = tune_dict
        _save_config_secure()
    return {"ok": True, "cmd": _redact_cmd(cmd_str), "cmd_preview": _redact_cmd(cmd_str),
            "tune": tune_dict, "preview": b.preview}

@router.post("/api/avalon/stop")
def api_avalon_stop():
    return SMGR.stop()

# ---------------------------------------------------------------- avalon snapshots
# A snapshot freezes one resolved launch (profile + exact tune) for one-click
# restarts. Launch replays the stored tune through build_args, so the command is
# byte-identical as long as the Avalon binary and model stay the same.

class AvalonSnapBody(BaseModel):
    name: str
    profile: str | None = None
    tune: dict | None = None

class AvalonSnapLaunchBody(BaseModel):
    id: str

def _snap_list() -> list:
    return CFG.setdefault("avalon_snapshots", [])

@router.get("/api/avalon/snapshots")
def api_avalon_snapshots():
    return {"snapshots": _snap_list()}

@router.post("/api/avalon/snapshots")
def api_avalon_snapshot_save(b: AvalonSnapBody):
    prof = b.profile or SMGR.status().get("profile") or "flagship"
    if prof not in AVALON_PROFILES:
        raise HTTPException(400, f"unknown avalon profile: {prof}")
    tune = b.tune if b.tune is not None else (CFG.get("avalon_tune") or {}).get(prof)
    cmd_str = shlex.join(SMGR.build_args(prof, tune))
    snap = {"id": uuid.uuid4().hex[:8], "name": (b.name or "").strip()[:80] or f"{prof} snapshot",
            "profile": prof, "tune": tune, "created": int(time.time()),
            "model": str(_avalon_target()["model"] or ""),
            "cmd": _redact_cmd(cmd_str)}
    snaps = _snap_list()
    snaps.insert(0, snap)
    CFG["avalon_snapshots"] = snaps[:20]
    _save_config_secure()
    return snap

@router.post("/api/avalon/snapshots/launch")
def api_avalon_snapshot_launch(b: AvalonSnapLaunchBody):
    snap = next((s for s in _snap_list() if s.get("id") == b.id), None)
    if not snap:
        raise HTTPException(404, "snapshot not found")
    # "model" is absent in snapshots saved before the pack was recorded
    return _start_with_model(snap.get("model"), snap["profile"], snap.get("tune"))

@router.delete("/api/avalon/snapshots/{sid}")
def api_avalon_snapshot_delete(sid: str):
    snaps = _snap_list()
    kept = [s for s in snaps if s.get("id") != sid]
    if len(kept) == len(snaps):
        raise HTTPException(404, "snapshot not found")
    CFG["avalon_snapshots"] = kept
    _save_config_secure()
    return {"ok": True}

@_engine_locked
def _apply_avalon_access():
    st = SMGR.status()
    if st.get("running") and st.get("profile"):
        SMGR.stop()
        SMGR.start(st["profile"])
    return {"lan": bool(CFG.get("avalon_lan")), "api_key": CFG.get("avalon_api_key", ""),
            "ip": _lan_ip(), "port": AVALON_PORT, "status": SMGR.status()}

class AvalonAccessBody(BaseModel):
    lan: bool

@access_router.get("/api/avalon/access")
def api_avalon_access_get():
    return {"lan": bool(CFG.get("avalon_lan")), "api_key": CFG.get("avalon_api_key", ""),
            "ip": _lan_ip(), "port": AVALON_PORT}

@access_router.post("/api/avalon/access")
def api_avalon_access_set(b: AvalonAccessBody):
    if b.lan and not CFG.get("avalon_api_key"):
        CFG["avalon_api_key"] = secrets.token_urlsafe(24)
    CFG["avalon_lan"] = bool(b.lan)
    _save_config_secure()
    return _apply_avalon_access()

@access_router.post("/api/avalon/access/regenerate")
def api_avalon_access_regen():
    CFG["avalon_api_key"] = secrets.token_urlsafe(24)
    _save_config_secure()
    return _apply_avalon_access()
