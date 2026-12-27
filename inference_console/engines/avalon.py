"""Avalon engine: target discovery, profiles, eGPU detection, AvalonManager and SMGR.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import json, os, re, shlex, signal, socket, subprocess, sys, threading, time
from collections import deque
from pathlib import Path

import httpx
from fastapi import HTTPException

from ..config import _atomic_write, _save_config_secure, APP_DIR, CFG, HOME
from ..procs import (_engine_locked, _exit_tail, _follow_engine_log, _host_from_cmd, _identity_ok,
                     _open_engine_log, _pid_alive, _proc_identity, _reap, _REAPED, _redact_cmd,
                     _signal_group, _stop_popen, _tail_file_lines, AVALON_LOG_PATH)
from ..library import _build_names, find_mmproj, human_size, llama_knows_projector, llama_loads, mmproj_projector, scan_models, SPLIT_RE

# Defined in modules that load after this one. panel.py binds them (_late_bind) as soon
# as they exist, so call sites resolve them at call time exactly as in the single file.
_LATE = ("OPT_AGENT", "_gpu_busy")
OPT_AGENT = _gpu_busy = None

# ---------------------------------------------------------------- avalon
AVALON_BIN = str(HOME / "avalon/build/bin/llama-server")

# ---------------------------------------------------------------- avalon target detection
# Avalon is a llama.cpp fork tuned for Flash-Next, and it runs any GGUF whose architecture
# its build knows. With nothing selected the tab takes the newest complete Flash-Next pack
# (split packs must have all shards), so a fresh download enters it on its own. Any other
# model is selected by hand: avalon_model / avalon_draft in config.json hold the choice.
_AVALON_TTL = 60.0
_AVALON_FLASH_NEXT_RE = re.compile(r"flash[-_.]?next", re.I)
_avalon_cache: dict = {"at": 0.0, "target": None}

def _avalon_target_invalidate():
    _avalon_cache["at"] = 0.0

def _pin_avalon_model(model: str):
    """Select the pack Avalon runs ("" = auto)."""
    CFG["avalon_model"] = model
    _save_config_secure()
    _avalon_target_invalidate()

def _is_flash_next(path) -> bool:
    p = Path(path)
    return bool(_AVALON_FLASH_NEXT_RE.search(p.name) or _AVALON_FLASH_NEXT_RE.search(p.parent.name))

def _avalon_drafts(model: Path) -> list:
    """MTP files beside a model, closest name first. Only Flash-Next takes one whose name does not
    match: in a folder with several models it belongs to another one."""
    flat = lambda n: re.sub(r"[^a-z0-9]", "", n.lower().removeprefix("mtp-"))
    near = lambda d: len(os.path.commonprefix([flat(model.stem), flat(d.stem)]))
    found = sorted((d for d in model.parent.glob("mtp-*.gguf") if d.is_file()), key=lambda d: (-near(d), d.name))
    return [d for d in found if _is_flash_next(model) or near(d) >= 8]     # gemma412b, not just gemma4

NO_IMAGES = "Text only: this Avalon build is too old for the model's image file"

def _avalon_mmproj(model: Path) -> tuple[str | None, bool]:
    """(the image file to load, whether there is one this build cannot read)."""
    try:
        mm = find_mmproj(str(model))
    except Exception:
        return None, False
    if mm and llama_knows_projector(AVALON_BIN, mm) is False:
        return None, True
    return mm, False

def _avalon_scan() -> list:
    """Every complete model in the model dirs that this Avalon build can load, newest first.
    Complete = split packs have every -of-N shard; partial packs are invisible. Without a build
    that can be asked, only Flash-Next is certain."""
    groups: dict = {}  # (dir, base) -> pack accumulator
    for d in CFG["model_dirs"]:
        p = Path(d).expanduser()
        if not p.is_dir():
            continue
        for f in sorted(p.rglob("*.gguf")):
            nl = f.name.lower()
            if "mmproj" in nl or nl.startswith("mtp-"):
                continue
            try:
                st = f.stat()
            except OSError:
                continue
            if st.st_size < 1_000_000:
                continue
            sm = SPLIT_RE.search(f.stem)
            if sm:
                base = f.stem[: sm.start()]
                expected = int(sm.group(2))
                key = (str(f.parent), base)
                g = groups.get(key)
                if g is None:
                    g = groups[key] = {"mtime": 0.0, "head": f, "n": expected, "shards": 0, "size": 0}
                g["mtime"] = max(g["mtime"], st.st_mtime)
                g["shards"] += 1
                g["size"] += st.st_size
            else:
                groups[(str(f.parent), f.stem)] = {"mtime": st.st_mtime, "head": f, "n": 1, "shards": 1, "size": st.st_size}
    out = []
    lib = {m["path"]: m for m in scan_models()["models"]}
    for g in groups.values():
        if g["shards"] != g["n"]:
            continue
        head = g["head"]
        meta, flash = lib.get(str(head)) or {}, _is_flash_next(head)
        knows = llama_loads(AVALON_BIN, meta)
        if meta.get("adapter") or not (flash if knows is None else knows):
            continue
        drafts = _avalon_drafts(head)
        mmproj, no_images = _avalon_mmproj(head)
        out.append({
            "path": str(head), "base": SPLIT_RE.sub("", head.stem),
            "mtime": g["mtime"], "size": g["size"], "size_h": human_size(g["size"]),
            "shards": g["shards"], "flash_next": flash,
            "draft": str(drafts[0]) if drafts else None, "mmproj": mmproj, "no_images": no_images,
        })
    out.sort(key=lambda x: (x["mtime"], x["size"]), reverse=True)
    return out

def _avalon_target() -> dict:
    """Returns {'model': Path|None, 'draft': Path|None, 'mmproj': str|None, 'base': str,
    'ctx_len': int}."""
    now = time.time()
    if _avalon_cache["at"] and now - _avalon_cache["at"] < _AVALON_TTL:
        return _avalon_cache["target"]
    tgt = {"model": None, "draft": None, "mmproj": None, "base": ""}
    pinned = CFG.get("avalon_model")
    if pinned:
        tgt["model"] = Path(pinned).expanduser()
        tgt["base"] = SPLIT_RE.sub("", tgt["model"].stem)
    else:
        packs = [p for p in _avalon_scan() if p["flash_next"]]
        if packs:
            p0 = packs[0]
            tgt["model"] = Path(p0["path"])
            tgt["base"] = p0["base"]
            tgt["draft"] = Path(p0["draft"]) if p0["draft"] else None
            tgt["mmproj"] = p0["mmproj"]
    # avalon_draft is an override, so it wins in both modes; the pinned branch used to be the
    # only one that honoured it, which silently ignored the setting whenever the tab was on auto.
    if CFG.get("avalon_draft"):
        tgt["draft"] = Path(CFG["avalon_draft"]).expanduser()
    elif tgt["draft"] is None and tgt["model"]:
        tgt["draft"] = next(iter(_avalon_drafts(tgt["model"])), None)
    if tgt["model"]:
        tgt["mmproj"], tgt["no_images"] = _avalon_mmproj(tgt["model"])
    meta = next((m for m in scan_models()["models"] if m["path"] == str(tgt["model"])), {}) if tgt["model"] else {}
    tgt["ctx_len"] = int(meta.get("ctx_len") or 0)
    _avalon_cache["at"] = now
    _avalon_cache["target"] = tgt
    return tgt
AVALON_STATE_PATH = APP_DIR / "avalon-state.json"
AVALON_PORT = 8086
OTHER_UBATCH_MAX = 1024     # largest micro-batch for models other than Flash-Next
AVALON_PROFILES = {
    "flagship": {
        "label": "Flash-Next 262k (flagship)",
        "desc": "125B MoE IQ3KS · 262k context · MTP drafting on",
        "speed": "auto-fit: attention + KV on the eGPU, experts stream from RAM · ≈98 tok/s gen · needs the llama.cpp server stopped (VRAM)",
        "exclusive": True,
        "draft": True,
        "defaults": {"ctx": 262144, "batch": 9536, "ubatch": 9536, "ctk": "q8_0", "ctv": "q4_0", "draft_n": 2, "ubd": 256, "parallel": 1},
    },
    "prefast": {
        "label": "Fast ingestion",
        "desc": "125B MoE IQ3KS · 262k context · drafting off · prompt reading ≈2× faster",
        "speed": "needs the llama.cpp server stopped (VRAM)",
        "exclusive": True,
        "draft": False,
        "defaults": {"ctx": 262144, "batch": 9536, "ubatch": 9536, "ctk": "q8_0", "ctv": "q4_0", "draft_n": 0, "ubd": 256, "parallel": 1},
    },
    "compact": {
        "label": "Balanced 65k + MTP",
        "desc": "125B MoE IQ3KS · 65k context · MTP drafting on · ~7.5 GB less KV VRAM",
        "speed": "Fastest startup & generous headroom on 24–32 GB GPUs",
        "exclusive": True,
        "draft": True,
        "defaults": {"ctx": 65536, "batch": 4096, "ubatch": 4096, "ctk": "q8_0", "ctv": "q8_0", "draft_n": 2, "ubd": 256, "parallel": 1},
    },
    "everyday": {
        "label": "Everyday 32k (any model)",
        "desc": "125B MoE IQ3KS · 32k context · small batches",
        "speed": "For models other than Flash-Next: the profiles above reserve far more memory than those need",
        "exclusive": True,
        # Drafting off: Qwen4 35B on an RX 7900 XT wrote 115 tokens/s without its MTP file and 85 with it.
        "draft": False,
        "defaults": {"ctx": 32768, "batch": 2048, "ubatch": 512, "ctk": "q8_0", "ctv": "q8_0", "draft_n": 0, "ubd": 256, "parallel": 1},
    },
}

_SYS_DRM = "/sys/class/drm"
_SYS_PCI = "/sys/bus/pci/devices"
_EGPU_TTL = 300.0
_egpu_cache: dict = {"at": 0.0, "dev": None, "warning": None}

def _egpu_device() -> Path | None:
    """sysfs device dir of the eGPU the VRAM guard watches. CFG['egpu_pci'] (e.g.
    "0000:03:00.0") wins; otherwise the amdgpu card with the largest mem_info_vram_total,
    since the iGPU only has its BIOS carve-out. That heuristic is unverified on hardware:
    if the carve-out ever exceeds the eGPU's VRAM, set egpu_pci. Cached for _EGPU_TTL."""
    now = time.time()
    if _egpu_cache["at"] and now - _egpu_cache["at"] < _EGPU_TTL:
        return _egpu_cache["dev"]
    dev, warning = None, None
    pin = str(CFG.get("egpu_pci") or "").strip()
    if pin:
        cand = Path(_SYS_PCI, pin)
        if (cand / "mem_info_vram_used").exists():
            dev = cand
        else:
            warning = f"egpu_pci {pin} has no mem_info_vram_used; VRAM conflict guard is off"
    else:
        best = -1
        for total in sorted(Path(_SYS_DRM).glob("card*/device/mem_info_vram_total")):
            try:
                n = int(total.read_text().strip())
            except (OSError, ValueError):
                continue
            if n > best:
                best, dev = n, total.parent
        if dev is not None:
            try:
                dev = dev.resolve()
            except OSError:
                pass
        else:
            warning = "no amdgpu card with mem_info_vram_total found; VRAM conflict guard is off"
    if warning and warning != _egpu_cache.get("warning"):
        print(f"panel: {warning}", flush=True)
    _egpu_cache.update(at=now, dev=dev, warning=warning)
    return dev

def _egpu_warning() -> str | None:
    _egpu_device()
    return _egpu_cache.get("warning")

def _clean_tune(tune: dict | None) -> dict:
    """The fields a tune really sets. The form sends blanks for "profile default" (None, "", and 0
    where 0 cannot be meant), and older configs and snapshots may have those saved."""
    return {k: v for k, v in (tune or {}).items()
            if v is not None and v != "" and not (v == 0 and k in ("ctx", "parallel", "n_cmoe", "threads"))}

def vram_held_message() -> str:
    """Who holds the GPU when none of the panel's engines does (ComfyUI, a desktop app)."""
    try:
        import vram_stack
        segs = [s for g in vram_stack.stack(refresh=True)["gpus"][:1] for s in g["segments"] if s["used_mb"] >= 512]
        held = ", ".join(f"{s['label']} ({s['used_mb'] / 1024:.1f} GB)" for s in sorted(segs, key=lambda s: -s["used_mb"])[:3])
    except Exception:
        held = ""
    return f"GPU memory is held by {held or 'another program'} — release it first."

def _load_progress(pid: int | None, model: str) -> int | None:
    """Percent of the model file a loading server has read so far (Linux only), 99 at most: the rest is setup."""
    try:
        head = Path(model)
        base = SPLIT_RE.sub("", head.stem)
        parts = [p for p in head.parent.glob("*.gguf") if SPLIT_RE.sub("", p.stem) == base]
        io = dict(ln.split(": ") for ln in Path(f"/proc/{pid}/io").read_text().splitlines())
        # rchar counts plain reads, read_bytes also the pages of a mapped file
        return min(99, max(int(io["rchar"]), int(io["read_bytes"])) * 100 // sum(p.stat().st_size for p in parts))
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        return None

class AvalonManager:
    """Runs the Avalon llama-server on port 8086."""

    def __init__(self):
        self.proc = None
        self.info = {}   # profile, pid, started_at, adopted, cmd
        self.logbuf = deque(maxlen=400)
        self.last_exit = None
        self._log_gen = 0
        self._stop_pid = None
        self._load_state()

    def _load_state(self):
        if not AVALON_STATE_PATH.exists():
            return
        try:
            st = json.loads(AVALON_STATE_PATH.read_text())
            pid = st.get("pid")
            if pid and _identity_ok(st, st.get("cmd_marker") or AVALON_BIN):
                self.proc = None
                self.info = {**st, "adopted": True}
                self.log(f"adopted running avalon pid={pid} profile={st.get('profile')}")
                lp = st.get("log")
                if lp and Path(lp).exists():
                    self._start_follower(Path(lp), max(0, os.path.getsize(lp) - 65536), None, pid)
            else:
                self.log(f"discarding stale avalon state: pid {pid} is gone or not the server that wrote it")
                AVALON_STATE_PATH.unlink(missing_ok=True)
        except Exception:
            pass

    def _start_follower(self, path: Path, offset: int, proc, pid):
        self._log_gen += 1
        gen = self._log_gen
        alive = (lambda: proc.poll() is None) if proc is not None else (lambda: _pid_alive(pid))
        threading.Thread(target=_follow_engine_log, daemon=True,
                         args=(path, offset, lambda ln: self.logbuf.append(_redact_cmd(ln.rstrip())),
                               lambda: self._log_gen == gen and alive())).start()

    def log(self, line):
        self.logbuf.append(f"[{time.strftime('%H:%M:%S')}] {_redact_cmd(line)}")

    def _health(self, timeout=1.5):
        """Returns 'down' | 'loading' | 'ready' plus detail dict."""
        try:
            r = httpx.get(f"http://127.0.0.1:{AVALON_PORT}/health", timeout=timeout)
            if r.status_code == 200:
                try:
                    return "ready", r.json()
                except Exception:
                    return "ready", {}
            if r.status_code == 503:
                return "loading", {}
            return "down", {}
        except Exception:
            return "down", {}

    def status(self):
        st = self.info
        if st:
            pid = st.get("pid")
            alive = (self.proc and self.proc.poll() is None) or _pid_alive(pid)
            if not alive:
                self.log(f"avalon pid {pid} exited")
                if pid != self._stop_pid:
                    rc = self.proc.returncode if (self.proc is not None and self.proc.pid == pid) else None
                    if _REAPED.get(pid) is not None:
                        rc = _REAPED[pid]
                    lp = st.get("log")
                    lines = _tail_file_lines(Path(lp), 200) if lp and Path(lp).exists() else list(self.logbuf)
                    self.last_exit = {"rc": rc, "ts": time.time(), "model": st.get("model") or "",
                                      "profile": st.get("profile"), "tail": _exit_tail(lines)}
                    # Never became ready: undo the selection this launch made, unless it changed since.
                    if st.get("previous") is not None and not st.get("ready") and CFG.get("avalon_model") == st.get("model"):
                        _pin_avalon_model(st["previous"])
                        self.last_exit["reselected"] = _avalon_target()["base"]
                        self.log(f"load failed: selected {self.last_exit['reselected'] or 'auto'} again")
                self.proc, self.info = None, {}
                AVALON_STATE_PATH.unlink(missing_ok=True)
                st = {}
        state, detail = self._health(timeout=1.0)
        warn = _egpu_warning()
        if state == "down" and not st:
            out: dict = {"running": False}
            if self.last_exit:
                out["last_exit"] = self.last_exit
                out["profile"] = self.last_exit.get("profile")
            if warn:
                out["gpu_warning"] = warn
            return out
        if st and state == "ready":
            st["ready"] = True
        elif st and state == "down" and not st.get("ready"):
            state = "loading"       # the port is not open yet; "down" is a server that has stopped answering
        out = {
            "running": True, "state": state,
            "pid": st.get("pid"), "profile": st.get("profile"), "port": AVALON_PORT,
            "host": st.get("host") or _host_from_cmd(st.get("cmd", "")),
            "uptime": int(time.time() - st.get("started_at", time.time())),
            # this server's /health names no model, so say which one was started
            "model": detail.get("model") or (SPLIT_RE.sub("", Path(st["model"]).stem) if st.get("model") else None),
            "model_path": st.get("model") or "", "max_context": detail.get("max_context"),
            "cmd": st.get("cmd", ""),
            "adopted": st.get("adopted", False),
        }
        if state == "loading":
            out["progress"] = _load_progress(st.get("pid"), st.get("model") or "")
        if warn:
            out["gpu_warning"] = warn
        return out

    def build_args(self, profile: str, tune_override: dict | None = None, target: dict | None = None) -> list[str]:
        p = AVALON_PROFILES.get(profile) or AVALON_PROFILES["flagship"]
        tgt = target or _avalon_target()
        defs = dict(p.get("defaults", {}))
        saved_tune = (CFG.get("avalon_tune") or {}).get(profile, {})
        defs.update(_clean_tune(saved_tune))
        defs.update(_clean_tune(tune_override))
        ctx = int(defs.get("ctx", 262144))
        if tgt.get("ctx_len"):
            ctx = min(ctx, tgt["ctx_len"])      # more than the model was trained for only wastes memory
        batch = int(defs.get("batch", 9536))
        ubatch = int(defs.get("ubatch", batch))
        ctk = str(defs.get("ctk", "q8_0"))
        ctv = str(defs.get("ctv", "q4_0"))
        other = bool(tgt.get("model")) and not _is_flash_next(tgt["model"])
        if other:
            # Avalon's expert layers take extra GPU memory per prompt token in a micro-batch. Qwen4 35B on a
            # 20 GB card: 2048 and up ran out of memory on the first 4k prompt, 1024 read 34k at 3,700 tokens/s.
            ubatch = min(ubatch, OTHER_UBATCH_MAX)
        parallel = int(defs.get("parallel", 1))
        draft_n = int(defs.get("draft_n", 2 if p.get("draft") else 0))
        ubd = int(defs.get("ubd", 256))
        # Offload placement. Default is the fork's -fit: llama.cpp counts the model's
        # dense weights, KV cache and buffers against each --device's memory and sizes
        # the GPU-side layer count itself. This 88 GiB pack (40 GiB dense + 48 GiB
        # experts + ~10 GiB KV at 262k) cannot fully offload to the 20 GB eGPU, so
        # hardcoded -ngl 99 -fit off aborted every launch; see device hints in the UI.
        device = str(defs.get("device") or "ROCm0")
        ngl = defs.get("ngl")
        fa = str(defs.get("fa") or "on")
        mlock = bool(defs.get("mlock", False))

        args = [AVALON_BIN, "-m", str(tgt["model"]), "--device", device]
        if tgt.get("mmproj"):
            args += ["--mmproj", tgt["mmproj"]]
            if mmproj_projector(tgt["mmproj"]) == "qwen2.5vl_merger" and \
                    _build_names(AVALON_BIN, "muse-glimmer-1.5", "*mtmd*", ("gemma3", "pixtral")) is False:
                # Builds from before Dec 25, 2026 (no Muse Glimmer 1.5 yet) encode this one to nothing on ROCm,
                # and the model says it sees no picture. On the processor they get it right.
                args += ["--no-mmproj-offload"]
        if other and _build_names(AVALON_BIN, "LLAMA_ARG_LOAD_MODE", "*llama*", ("LLAMA_ARG_CTX_SIZE",)):
            # The default maps the file with read-ahead off for the experts, meant for the ones that stay in RAM.
            # Those that fit on the card then load page by page: 31 GB took 5 minutes, and 10 s this way.
            args += ["-lm", "none"]
        if ngl is None:
            args += ["-fit", "on"]
        else:
            args += ["-ngl", str(int(ngl)), "-fit", "off"]
        args += ["-fa", fa, "-ctk", ctk, "-ctv", ctv,
                 "-b", str(batch), "-ub", str(ubatch), "-c", str(ctx),
                 "--parallel", str(parallel), "--jinja", "--temp", "0.6",
                 "--metrics", "--port", str(AVALON_PORT)]
        n_cmoe = defs.get("n_cmoe")
        if n_cmoe is not None:
            args += ["--n-cpu-moe", str(int(n_cmoe))]
        threads = defs.get("threads")
        if threads is not None:
            args += ["-t", str(int(threads))]
        if mlock:
            args += ["--mlock"]
        if draft_n > 0 and tgt.get("draft") and tgt["draft"].exists():
            args += ["-md", str(tgt["draft"]), "--spec-type", "draft-mtp",
                     "--spec-draft-n-max", str(draft_n), "-ubd", str(ubd), "-ctkd", "q8_0", "-ctvd", "q8_0"]
        if CFG.get("avalon_lan"):
            args += ["--host", "0.0.0.0"]
            if CFG.get("avalon_api_key"):
                args += ["--api-key", CFG["avalon_api_key"]]
        return args

    @_engine_locked
    def start(self, profile: str, tune: dict | None = None, previous: str | None = None):
        """`previous`: the selection to go back to if this load dies before it is ready (None = keep)."""
        opt = globals().get("OPT_AGENT")
        if opt is not None and getattr(opt, "thermal_lockout", False):
            raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
        p = AVALON_PROFILES.get(profile)
        if not p:
            raise HTTPException(400, f"unknown avalon profile: {profile}")
        tgt = _avalon_target()
        if not Path(AVALON_BIN).exists():
            raise HTTPException(503, "Avalon build not found — build ~/avalon first (cmake --build build --target llama-server).")
        if not tgt["model"] or not tgt["model"].exists():
            raise HTTPException(404, "no model for Avalon yet: choose one on the Avalon page, or press Load in Avalon on the Models page.")
        if p["exclusive"]:
            busy = _gpu_busy("avalon")
            if busy:
                raise HTTPException(409, f"Stop {busy} first — Avalon needs its GPU VRAM.")
        if p["exclusive"] and not self.status().get("running") and self._gpu_conflict() is True:
            raise HTTPException(409, vram_held_message())
        if self.status()["running"] or not self._port_free():
            self.stop()
        if self.proc is not None and self.proc.poll() is None:
            _stop_popen(self.proc, group=True)   # never orphan a child the panel still owns
        self.proc = None
        for _ in range(150):
            if self._port_free():
                break
            time.sleep(0.1)
        else:
            raise HTTPException(503, f"port {AVALON_PORT} is still busy — stop the running Avalon server first.")
        if tune is not None:
            tune = {k: v for k, v in _clean_tune(tune).items() if k != "profile"}
            CFG.setdefault("avalon_tune", {})[profile] = tune
            _save_config_secure()
        args = self.build_args(profile, tune, target=tgt)
        cmd_str = shlex.join(args)
        self.log(f"starting profile {profile}{' [lan]' if CFG.get('avalon_lan') else ''}: {cmd_str}")
        log_fh = _open_engine_log(AVALON_LOG_PATH)
        try:
            self.proc = subprocess.Popen(
                args, stdin=subprocess.DEVNULL,
                stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            log_fh.close()
        if sys.platform == "linux":
            # No core dump: the system reads all of the server's memory for one, and for those 90 seconds
            # a crashed Avalon is a live process that does not answer.
            import resource
            try:
                resource.prlimit(self.proc.pid, resource.RLIMIT_CORE, (0, 0))
            except OSError:
                pass
        self.last_exit = None
        self._start_follower(AVALON_LOG_PATH, 0, self.proc, self.proc.pid)
        self.info = {"profile": profile, "pid": self.proc.pid, "cmd": _redact_cmd(cmd_str),
                     "host": _host_from_cmd(cmd_str), "model": str(tgt["model"]),
                     "log": str(AVALON_LOG_PATH), "previous": previous,
                     "started_at": time.time(), "adopted": False}
        self._save_state()
        return self.status()

    @_engine_locked
    def stop(self):
        st = self.info
        pid = st.get("pid")
        self._stop_pid = pid
        self.last_exit = None
        killed = False
        if pid and self.proc is not None and self.proc.pid == pid:
            _stop_popen(self.proc, timeout=10.0, group=True)
        if pid and _pid_alive(pid):
            _signal_group(pid, signal.SIGTERM)
            for _ in range(100):
                if not (_pid_alive(pid) and not self._port_free()):
                    killed = True
                    break
                time.sleep(0.1)
            if not killed:
                _signal_group(pid, signal.SIGKILL)
            _reap(pid)
            killed = True
        elif pid and self.proc is not None and self.proc.pid == pid:
            killed = True
        self.log(f"stopped avalon (pid {pid})" if killed else "avalon not running")
        self.proc, self.info = None, {}
        AVALON_STATE_PATH.unlink(missing_ok=True)
        if not self._port_free():          # untracked instance still holding the port
            self._kill_orphans()
        stopped = self._port_free()
        self.log("stopped avalon" if stopped else f"stop failed: port {AVALON_PORT} still busy")
        return {"stopped": stopped}

    @staticmethod
    def _kill_orphans():
        """Kill any avalon serve/engine processes the panel didn't spawn."""
        if not Path("/proc").is_dir():
            return False
        victims = []
        for d in Path("/proc").iterdir():
            if not d.name.isdigit():
                continue
            try:
                cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except Exception:
                continue
            if "inference-console" in cmd or "panel.py" in cmd:
                continue
            if "avalon/build/bin/llama-server" in cmd:
                victims.append(int(d.name))
        for v in victims:
            try: os.kill(v, signal.SIGTERM)
            except (ProcessLookupError, PermissionError): pass
        for _ in range(50):
            if AvalonManager._port_free():
                break
            time.sleep(0.1)
        for v in victims:
            if _pid_alive(v):
                try: os.kill(v, signal.SIGKILL)
                except (ProcessLookupError, PermissionError): pass
        for _ in range(30):
            if AvalonManager._port_free():
                break
            time.sleep(0.1)
        return bool(victims)

    @staticmethod
    def _gpu_conflict():
        """True if the eGPU holds a meaningful VRAM reservation (another server resident),
        False if not, "unknown" if the eGPU could not be found or read. Callers treat
        "unknown" as no conflict (compare with `is True`) and surface _egpu_warning()."""
        dev = _egpu_device()
        if dev is None:
            return "unknown"
        try:
            used = int((dev / "mem_info_vram_used").read_text())
        except Exception:
            _egpu_cache["at"] = 0.0      # card may have been re-enumerated: rediscover next time
            _egpu_cache["warning"] = f"eGPU VRAM unreadable at {dev}; VRAM conflict guard is off"
            return "unknown"
        return used > 3 * 1024**3

    @staticmethod
    def _port_free():
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", AVALON_PORT)) != 0

    def _save_state(self):
        st = dict(self.info)
        if st.get("pid") and "boot_id" not in st:
            ident = _proc_identity(st["pid"], AVALON_BIN)
            if ident["starttime"]:
                st.update(ident)
                self.info.update(ident)
        _atomic_write(AVALON_STATE_PATH, json.dumps(st))

SMGR = AvalonManager()
