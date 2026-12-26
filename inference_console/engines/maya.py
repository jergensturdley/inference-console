"""Maya engine: log parsing, MayaMgr and its singleton MAYA.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import json, os, re, shlex, signal, socket, subprocess, time
from collections import deque
from pathlib import Path

import httpx
from fastapi import HTTPException

from ..config import _atomic_write, APP_DIR, CFG, HOME
from ..procs import (_engine_locked, _identity_ok, _pid_alive, _proc_identity, _reap, _redact_cmd,
                     _signal_group, _stop_popen, _tail_file_lines, unit_log_for_port)
from ..library import human_size
from ..engines.avalon import _egpu_warning, AvalonManager, vram_held_message

# Defined in modules that load after this one. panel.py binds them (_late_bind) as soon
# as they exist, so call sites resolve them at call time exactly as in the single file.
_LATE = ("OPT_AGENT", "_gpu_busy")
OPT_AGENT = _gpu_busy = None

# ---------------------------------------------------------------- maya (Project Maya)
MAYA_DIR = HOME / "project-maya"
MAYA_ROCM_PATH = HOME / "maya-rocm"
MAYA_STATE_PATH = APP_DIR / "maya-state.json"
MAYA_LOG_PATH = APP_DIR / "maya-runtime.log"
_MAYA_STATUS_TTL = 2.0

_MAYA_RE_LOAD = re.compile(r"\bloaded in\s+([\d.]+)\s*s\b", re.I)
_MAYA_RE_WARMUP = re.compile(r"\bwarmed up in\s+([\d.]+)\s*s\b", re.I)
_MAYA_RE_VRAM = re.compile(r"([\d.]+)\s*GB\s+of\s+VRAM", re.I)
_MAYA_RE_CTX = re.compile(r"\bcontext\s+(\d+)\b", re.I)
_MAYA_RE_EXPERTS = re.compile(r"(\d+)\s+of\s+(\d+)\s+routed experts in VRAM\s*\(([\d.]+)%\)", re.I)
_MAYA_RE_READY = re.compile(r"\bready:\s*https?://", re.I)
_MAYA_RE_HY4_SERVE = re.compile(
    r"prompt\s+\d+\s+tokens[^()]*\(([\d.]+)\s*tok/s\)[^()]*?generated\s+in\s+[\d.]+\s*ms\s*\(([\d.]+)\s*tok/s\)",
    re.I,
)
_MAYA_RE_ANSWERING = re.compile(r"\[maya\]\s+answering:\s*(\d+)\s+of\s+max\s+\d+\s+tokens,\s*([\d.]+)\s*tok/s", re.I)
_MAYA_RE_DONE = re.compile(r"\[maya\]\s+done:\s*(\d+)\s+tokens\s+in\s+[\d.]+\s*s\s*\(([\d.]+)\s*tok/s\)", re.I)
_MAYA_RE_GLM_PREFILL = re.compile(r"glm\s+prefill:.*?([\d.]+)\s*tok/s", re.I)
_MAYA_RE_GLM_STAT = re.compile(r"glm\s+stat:.*?([\d.]+)\s*tok/s", re.I)
_MAYA_RE_QUANT = re.compile(r"(maya-xs|iq\d+_[a-z0-9]+|q\d+_[a-z0-9_]+|fp16|bf16|f16|mxfp4)", re.I)


def _mask_secret(key: str) -> str:
    if not key:
        return ""
    return (key[:4] + "…" + key[-4:]) if len(key) >= 8 else "(short key)"


def parse_maya_log(lines: list[str]) -> dict:
    """Extract live telemetry from Project Maya engine log lines (Hy4 and GLM)."""
    out = {
        "decode_tps": None,
        "prefill_tps": None,
        "vram_gb": None,
        "experts_vram": None,
        "experts_total": None,
        "experts_vram_pct": None,
        "context": None,
        "load_s": None,
        "warmup_s": None,
        "ready_seen": False,
        "active": False,
        "last_tokens": None,
    }
    for ln in lines:
        if not ln:
            continue
        m = _MAYA_RE_VRAM.search(ln)
        if m:
            out["vram_gb"] = float(m.group(1))
        m = _MAYA_RE_CTX.search(ln)
        if m:
            out["context"] = int(m.group(1))
        m = _MAYA_RE_LOAD.search(ln)
        if m:
            out["load_s"] = float(m.group(1))
        m = _MAYA_RE_WARMUP.search(ln)
        if m:
            out["warmup_s"] = float(m.group(1))
        m = _MAYA_RE_EXPERTS.search(ln)
        if m:
            out["experts_vram"] = int(m.group(1))
            out["experts_total"] = int(m.group(2))
            out["experts_vram_pct"] = float(m.group(3))
        if _MAYA_RE_READY.search(ln):
            out["ready_seen"] = True
        m = _MAYA_RE_HY4_SERVE.search(ln)
        if m:
            out["prefill_tps"] = round(float(m.group(1)), 2)
            out["decode_tps"] = round(float(m.group(2)), 2)
            continue
        m = _MAYA_RE_ANSWERING.search(ln)
        if m:
            out["last_tokens"] = int(m.group(1))
            out["decode_tps"] = round(float(m.group(2)), 2)
            out["active"] = True
            continue
        m = _MAYA_RE_DONE.search(ln)
        if m:
            out["last_tokens"] = int(m.group(1))
            out["decode_tps"] = round(float(m.group(2)), 2)
            out["active"] = False
            continue
        m = _MAYA_RE_GLM_PREFILL.search(ln)
        if m:
            out["prefill_tps"] = round(float(m.group(1)), 2)
            continue
        m = _MAYA_RE_GLM_STAT.search(ln)
        if m:
            out["decode_tps"] = round(float(m.group(1)), 2)
    return out



def _maya_ablate_info(raw: dict, args) -> dict:
    """Refusal ablation for a config: whether it loads a direction file, and the default for requests that leave
    `ablate` out (Maya: cfg["ablate"]["default"] or sampling.ablate; per request `ablate: true|false` wins)."""
    a = raw.get("ablate") if isinstance(raw.get("ablate"), dict) else {}
    f = a.get("file") or _maya_flag_value(args, "--ablate")
    has = bool(f) and Path(str(f)).expanduser().is_file()
    default = a.get("default") is True or (raw.get("sampling") or {}).get("ablate") is True
    return {"available": has, "default": bool(has and default), "file": str(f or "")}


def _maya_set_ablate_default(raw: dict, on: bool) -> dict:
    """The config with its ablation default set the way Maya's own Models page writes it."""
    out = json.loads(json.dumps(raw))
    a = out.get("ablate") if isinstance(out.get("ablate"), dict) else None
    if on:
        if a is None:
            a = out["ablate"] = {}
        a["default"] = True
    else:
        if a is not None:
            a.pop("default", None)
        if isinstance(out.get("sampling"), dict):
            out["sampling"].pop("ablate", None)
    return out


def _maya_load_note(lines) -> str:
    """The launcher's latest progress line while loading (e.g. "still starting (120 s)")."""
    for ln in reversed(list(lines or [])):
        s = re.sub(r"^\d\d:\d\d:\d\d\s*", "", str(ln).strip())
        if s.startswith("[maya]") and ("start" in s or "load" in s or "reading" in s or "warm" in s):
            return s.replace("[maya] ", "", 1)[:160]
    return ""


def _maya_exit_reason(lines) -> str:
    """Last error-looking line of the engine log, for a start that died."""
    pick = ""
    for ln in lines or []:
        s = str(ln).strip()
        if re.search(r"\berror\b|exited before|out of memory|hipErrorOutOfMemory|failed|Traceback", s, re.I):
            pick = s
    if "stopping (SIGTERM)" in " ".join(map(str, (lines or [])[-3:])) and not pick:
        pick = "stopped (SIGTERM) before it became ready"
    return pick[:300]


def _memory_pressure_note() -> str:
    """Say so when the box is swapping: a 100B-class load then takes minutes longer."""
    try:
        swap_kb = 0
        for ln in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = ln.partition(":")
            if k == "SwapTotal":
                tot = int(v.split()[0])
            elif k == "SwapFree":
                swap_kb = tot - int(v.split()[0])
        some = 0.0
        p = Path("/proc/pressure/memory")
        if p.exists():
            m = re.search(r"some avg10=([0-9.]+)", p.read_text())
            some = float(m.group(1)) if m else 0.0
    except (OSError, ValueError, UnboundLocalError):
        return ""
    if swap_kb > 2 * 1024 * 1024 and some >= 5.0:
        return (f"The system is swapping ({swap_kb / 1048576:.1f} GB in swap, memory stalls {some:.0f}%), "
                "so loading takes several minutes. Close other memory users or lower the model's RAM use.")
    return ""


def _maya_flag_value(args, flag: str):
    """Value after `flag` (or `flag=value`) in a Maya argv list, else None."""
    args = [str(a) for a in args or []]
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args) and not args[i + 1].startswith("--"):
            return args[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def _maya_drafting_on(args) -> bool:
    """Speculative drafting is on unless `--drafting off` (Maya: auto|on|off|mtp|lookup|mtp+lookup).
    A config with neither flag drafts with the model's built-in MTP head (`auto`)."""
    mode = _maya_flag_value(args, "--drafting")
    if mode is not None:
        return mode.lower() != "off"
    return True

class MayaMgr:
    """Manages the local Project Maya server (Hy4-Flash, GLM-5.3-Flash, etc.)."""

    def __init__(self):
        self.proc = None
        self.info = {}
        self.logbuf = deque(maxlen=400)
        self._cache = {"at": 0.0, "val": None}
        self._load_state()

    @staticmethod
    def _maya_dir() -> Path:
        raw = CFG.get("maya_dir") or ""
        return Path(raw).expanduser() if raw else MAYA_DIR

    @staticmethod
    def _rocm_path() -> str:
        raw = CFG.get("maya_rocm_path") or ""
        return str(Path(raw).expanduser()) if raw else str(MAYA_ROCM_PATH)

    def _invalidate(self):
        self._cache["at"] = 0.0

    def _load_state(self):
        if not MAYA_STATE_PATH.exists():
            return
        try:
            st = json.loads(MAYA_STATE_PATH.read_text())
            pid = st.get("pid")
            if pid and _identity_ok(st, st.get("cmd_marker") or "maya.py"):
                self.proc = None
                self.info = {**st, "adopted": True}
                self.log(f"adopted running maya pid={pid} config={st.get('config_id')}")
            elif pid:
                self.log(f"discarding stale maya state: pid {pid} is gone or not the server that wrote it")
                MAYA_STATE_PATH.unlink(missing_ok=True)
        except Exception:
            pass

    def log(self, line: str):
        self.logbuf.append(f"[{time.strftime('%H:%M:%S')}] {_redact_cmd(line)}")

    @staticmethod
    def _read_config_raw(path: Path) -> dict | None:
        try:
            data = json.loads(path.read_text())
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    @staticmethod
    def _extract_ctx(raw: dict) -> int:
        args = raw.get("args") or []
        if isinstance(args, list):
            for i, tok in enumerate(args):
                s = str(tok)
                if s in ("--max-context", "--ctx-size", "-c") and i + 1 < len(args):
                    try:
                        return int(args[i + 1])
                    except ValueError:
                        pass
                if s.startswith("--max-context="):
                    try:
                        return int(s.split("=", 1)[1])
                    except ValueError:
                        pass
        for k in ("max_context", "ctx", "context"):
            if raw.get(k):
                try:
                    return int(raw[k])
                except (TypeError, ValueError):
                    pass
        return 131072

    @staticmethod
    def _extract_model_size(raw: dict, base_dir: Path) -> int:
        """Compute total byte size of the model file or directory referenced in config args."""
        args = raw.get("args") or []
        candidates = []
        if isinstance(args, list):
            for i, tok in enumerate(args):
                s = str(tok)
                if s in ("-m", "--model", "--model-dir") and i + 1 < len(args):
                    candidates.append(str(args[i + 1]))
                elif s.startswith("--model="):
                    candidates.append(s.split("=", 1)[1])
                elif not s.startswith("-") and ("/" in s or s.endswith((".gguf", ".safetensors", ".bin"))):
                    candidates.append(s)
        for cand in candidates:
            p = Path(cand).expanduser()
            if not p.is_absolute():
                p = base_dir / p
            if not p.exists():
                continue
            try:
                if p.is_file():
                    return p.stat().st_size
                if p.is_dir():
                    total = 0
                    for f in p.rglob("*"):
                        if f.is_file():
                            try:
                                total += f.stat().st_size
                            except OSError:
                                pass
                    if total > 0:
                        return total
            except OSError:
                continue
        return 0

    def _resolve_log_path(self, raw: dict, cfg_path: Path) -> Path:
        base_dir = self._maya_dir()
        lp = raw.get("log")
        if lp:
            p = Path(str(lp)).expanduser()
            return p if p.is_absolute() else (base_dir / p)
        return base_dir / f"{cfg_path.stem}.log"

    def _public_config(self, cfg_path: Path, raw: dict) -> dict:
        base_dir = self._maya_dir()
        exe = str(raw.get("exe") or "")
        exe_path = Path(exe).expanduser()
        if exe and not exe_path.is_absolute():
            exe_path = base_dir / exe_path
        args = raw.get("args") or []
        args_str = " ".join(str(a) for a in args) if isinstance(args, list) else str(args)
        engine = "hy4" if "hy4" in exe.lower() or "hy4" in cfg_path.stem.lower() else "glm"
        # Never default a Maya config to 8080 (latency-speedtest owns 8080).
        port = int(raw.get("port") or 8098)
        quant_m = _MAYA_RE_QUANT.search(cfg_path.stem) or _MAYA_RE_QUANT.search(args_str)
        quant = quant_m.group(1) if quant_m else ""
        size_b = self._extract_model_size(raw, base_dir)
        key = str(raw.get("api_key") or "")
        log_path = self._resolve_log_path(raw, cfg_path)
        return {
            "id": cfg_path.stem,
            "filename": cfg_path.name,
            "path": str(cfg_path),
            "model_name": str(raw.get("model_name") or cfg_path.stem),
            "engine": engine,
            "exe": exe,
            "quant": quant,
            "ctx": self._extract_ctx(raw),
            "mtp": _maya_drafting_on(args if isinstance(args, list) else args_str.split()),
            "mtp_file": _maya_flag_value(args if isinstance(args, list) else args_str.split(), "--mtp"),
            "port": port,
            "host": str(raw.get("host") or "127.0.0.1"),
            "log": str(log_path),
            "sampling": raw.get("sampling") if isinstance(raw.get("sampling"), dict) else {},
            "reasoning_effort": raw.get("reasoning_effort"),
            "thinking_budget": raw.get("thinking_budget"),
            "key_set": bool(key),
            "key_masked": _mask_secret(key),
            "dir_size_bytes": size_b,
            "dir_size_h": human_size(size_b) if size_b else "",
            "ablate": _maya_ablate_info(raw, args if isinstance(args, list) else args_str.split()),
            "available": bool(exe) and exe_path.exists(),
            "missing": "" if (bool(exe) and exe_path.exists()) else (str(exe_path) if exe else "no \"exe\" in the config"),
            "concurrency_note": "1 request at a time" if engine == "hy4" else "",
        }

    def discover_configs(self) -> list[dict]:
        """Discover Project Maya JSON configs in MAYA_DIR, excluding *.panel-orig.json backups."""
        base_dir = self._maya_dir()
        if not base_dir.is_dir():
            return []
        out = []
        for p in sorted(base_dir.glob("*.json")):
            name = p.name
            if name.endswith(".panel-orig.json") or name.endswith(".orig.json") or name.endswith(".bak.json"):
                continue
            raw = self._read_config_raw(p)
            if not raw:
                continue
            if not (raw.get("exe") or raw.get("model_name")):
                continue
            out.append(self._public_config(p, raw))
        return out

    def _find_config(self, ref: str) -> tuple[Path, dict, dict] | None:
        """Resolve a config by full path, filename, or stem id. Returns (path, raw, public)."""
        ref_s = str(ref or "").strip()
        if not ref_s:
            return None
        base_dir = self._maya_dir()
        for pub in self.discover_configs():
            if ref_s in (pub["path"], pub["id"], pub["filename"]):
                p = Path(pub["path"])
                raw = self._read_config_raw(p)
                if raw:
                    return p, raw, pub
        # Allow an explicit path inside base_dir if valid
        cand = Path(ref_s).expanduser()
        if not cand.is_absolute():
            cand = base_dir / cand
        if cand.is_file() and not cand.name.endswith(".panel-orig.json"):
            raw = self._read_config_raw(cand)
            if raw and (raw.get("exe") or raw.get("model_name")):
                return cand, raw, self._public_config(cand, raw)
        return None

    @staticmethod
    def _port_open(port: int, timeout: float = 0.15) -> bool:
        try:
            with socket.socket() as s:
                s.settimeout(timeout)
                return s.connect_ex(("127.0.0.1", int(port))) == 0
        except Exception:
            return False

    @staticmethod
    def _live_ablate(port: int, api_key: str) -> dict | None:
        """{"available", "default"} as the running engine reports it on /health, or None."""
        try:
            h = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            a = httpx.get(f"http://127.0.0.1:{port}/health", headers=h, timeout=0.8).json().get("ablate")
            return {"available": bool(a.get("available")), "default": bool(a.get("default"))} if isinstance(a, dict) else None
        except Exception:
            return None

    @staticmethod
    def _probe_models(port: int, api_key: str, timeout: float = 0.8) -> tuple[bool, str | None]:
        """Key-authed GET /v1/models probe. Returns (ready, alias)."""
        if not port or not MayaMgr._port_open(port):
            return False, None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/v1/models", headers=headers, timeout=timeout)
            if r.status_code == 200:
                alias = None
                try:
                    data = r.json().get("data") or []
                    if isinstance(data, list) and data and isinstance(data[0], dict):
                        alias = data[0].get("id")
                except Exception:
                    pass
                return True, alias
            return False, None
        except Exception:
            return False, None

    @staticmethod
    def _find_proc_pid(port: int | None = None) -> int | None:
        """Best-effort PID lookup on Linux /proc for adopted Maya processes."""
        if not Path("/proc").is_dir():
            return None
        fallback = None
        for d in Path("/proc").iterdir():
            if not d.name.isdigit():
                continue
            try:
                cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except Exception:
                continue
            if "inference-console" in cmd or "panel.py" in cmd:
                continue
            if "maya.py" in cmd or "build-hip/maya" in cmd:
                pid = int(d.name)
                if port and str(port) in cmd:
                    return pid
                if fallback is None:
                    fallback = pid
        return fallback

    def _status_now(self) -> dict:
        st = self.info
        if st:
            pid = st.get("pid")
            alive = (self.proc is not None and self.proc.poll() is None) or _pid_alive(pid)
            port = int(st.get("port") or 0)
            cfg_path = Path(st["config_path"]) if st.get("config_path") else None
            raw = self._read_config_raw(cfg_path) if cfg_path and cfg_path.exists() else {}
            raw = raw or {}
            key = str(raw.get("api_key") or "")
            ready, alias = self._probe_models(port, key)
            if alive or ready:
                log_path = Path(st.get("log") or "") if st.get("log") else None
                lines = _tail_file_lines(log_path, 200) if (log_path and log_path.exists()) else []
                tel = parse_maya_log(lines)
                extra = {} if ready else {"load_note": _maya_load_note(lines), "memory_note": _memory_pressure_note()}
                if ready:
                    extra["ablate"] = self._live_ablate(port, key)
                return {
                    **extra,
                    "running": True,
                    "state": "ready" if ready else "loading",
                    "pid": pid if alive else self._find_proc_pid(port),
                    "config_id": st.get("config_id"),
                    "config_path": st.get("config_path"),
                    "model_name": st.get("model_name"),
                    "alias": alias or st.get("model_name") or "maya",
                    "engine": st.get("engine") or "hy4",
                    "port": port,
                    "host": str(raw.get("host") or st.get("host") or "127.0.0.1"),
                    "ctx": int(st.get("ctx") or self._extract_ctx(raw)),
                    "log": st.get("log") or "",
                    "key_set": bool(key),
                    "key_masked": _mask_secret(key),
                    "uptime": int(time.time() - st.get("started_at", time.time())),
                    "cmd": st.get("cmd", ""),
                    "adopted": bool(st.get("adopted", False)),
                    "telemetry": tel,
                }
            # Tracked process died and port is closed: keep why, so a failed start is not silent
            log_path = Path(st.get("log") or "") if st.get("log") else None
            lines = _tail_file_lines(log_path, 60) if (log_path and log_path.exists()) else []
            self.last_exit = {"model_name": st.get("model_name"), "config_id": st.get("config_id"),
                              "at": time.time(),
                              "error": _maya_exit_reason(lines) or _maya_exit_reason(self._launcher_lines(st)),
                              "uptime": int(time.time() - st.get("started_at", time.time()))}
            self.proc = None
            self.info = {}
            MAYA_STATE_PATH.unlink(missing_ok=True)

        # Port-probe adoption: check discovered configs for an already-running Maya server.
        for pub in self.discover_configs():
            cfg_path = Path(pub["path"])
            raw = self._read_config_raw(cfg_path) or {}
            key = str(raw.get("api_key") or "")
            ready, alias = self._probe_models(pub["port"], key)
            if ready:
                pid = self._find_proc_pid(pub["port"])
                log_path = Path(pub["log"])
                tel = parse_maya_log(_tail_file_lines(log_path, 200)) if log_path.exists() else parse_maya_log([])
                self.info = {
                    "pid": pid,
                    "config_id": pub["id"],
                    "config_path": pub["path"],
                    "model_name": pub["model_name"],
                    "engine": pub["engine"],
                    "port": pub["port"],
                    "host": pub["host"],
                    "ctx": pub["ctx"],
                    "log": pub["log"],
                    "started_at": time.time(),
                    "adopted": True,
                    "cmd": "",
                }
                return {
                    "running": True,
                    "state": "ready",
                    "pid": pid,
                    "config_id": pub["id"],
                    "config_path": pub["path"],
                    "model_name": pub["model_name"],
                    "alias": alias or pub["model_name"],
                    "engine": pub["engine"],
                    "port": pub["port"],
                    "host": pub["host"],
                    "ctx": pub["ctx"],
                    "log": pub["log"],
                    "key_set": pub["key_set"],
                    "key_masked": pub["key_masked"],
                    "uptime": 0,
                    "cmd": "",
                    "adopted": True,
                    "telemetry": tel,
                }
        out = {"running": False, "state": "stopped", "telemetry": parse_maya_log([])}
        le = getattr(self, "last_exit", None)
        if le and time.time() - le["at"] < 3600:
            out["last_exit"] = le
        return out

    @staticmethod
    def _launcher_lines(st: dict) -> list[str]:
        """What maya.py itself printed in this run (it fails there before the engine opens its own log).
        The file is shared by every run, so only the part after this start counts."""
        try:
            with open(MAYA_LOG_PATH, "rb") as f:
                f.seek(int(st["launcher_log_from"]))
                return f.read(262144).decode(errors="replace").splitlines()
        except (OSError, KeyError, TypeError, ValueError):
            return []

    def status(self, refresh: bool = False) -> dict:
        now = time.time()
        if not refresh and self._cache["val"] is not None and (now - self._cache["at"]) < _MAYA_STATUS_TTL:
            return self._cache["val"]
        val = self._status_now()
        warn = _egpu_warning()
        if warn:
            val["gpu_warning"] = warn
        self._cache["val"] = val
        self._cache["at"] = now
        return val

    def active_api_key(self, config_ref: str | None = None) -> str:
        """Server-side only: return raw api_key for the active or specified Maya config."""
        ref = config_ref or self.info.get("config_path")
        if not ref:
            st = self.status()
            ref = st.get("config_path")
        if not ref:
            return ""
        found = self._find_config(ref)
        if not found:
            return ""
        return str(found[1].get("api_key") or "")

    @staticmethod
    def _gpu_conflict() -> bool:
        return AvalonManager._gpu_conflict()

    def build_start_spec(self, cfg_path: Path, pub: dict) -> tuple[list[str], dict, Path]:
        base_dir = self._maya_dir()
        venv_py = base_dir / ".venv/bin/python"
        launcher = base_dir / "maya.py"
        argv = [str(venv_py), str(launcher), "--config", str(cfg_path), "--port", str(pub["port"])]
        env = dict(os.environ)
        env["ROCM_PATH"] = self._rocm_path()
        return argv, env, base_dir

    def set_ablate(self, config_ref: str, on: bool) -> dict:
        """Turn the refusal-ablation default on or off for a config. The config file is written first; a running,
        ready Maya is then told through its own Models API, which updates the live default. Because the file already
        holds the value, Maya sees no change to save and does not restart (maya.py runs it with
        MAYA_RESTART_ON_UPDATE, which restarts on any saved change). Requests can still pass `ablate: true|false`."""
        found = self._find_config(config_ref)
        if not found:
            raise HTTPException(404, f"Maya config not found: {config_ref}")
        cfg_path, raw, pub = found
        info = pub.get("ablate") or {}
        if on and not info.get("available"):
            raise HTTPException(409, "this config has no refusal direction file, so ablation cannot be turned on"
                                + (f" ({info['file']} is missing)" if info.get("file") else ""))
        st = self.status(refresh=True)
        live = bool(st.get("running") and st.get("state") == "ready" and st.get("config_path")
                    and Path(st["config_path"]).resolve() == cfg_path.resolve())
        new_raw = _maya_set_ablate_default(raw, bool(on))
        if live:
            key = str(raw.get("api_key") or "").split(",")[0].strip()
            hdr = {"Authorization": f"Bearer {key}"} if key else {}
            url = f"http://127.0.0.1:{st['port']}/api/models/settings"
            body = {"file": cfg_path.name, "settings": {"ablate": bool(on)}}
            # Maya restarts (MAYA_RESTART_ON_UPDATE, set by maya.py) when a save changes the engine's command; its own
            # save can tidy args (e.g. "3.0" -> "3"). Ask for the command first and go live only if it is unchanged.
            try:
                dry = httpx.post(url, json=dict(body, dry_run=True), headers=hdr, timeout=15)
                cmd = (dry.json().get("command") or {}) if dry.status_code < 400 else {}
            except (httpx.HTTPError, ValueError):
                cmd = {}
            if [str(x) for x in (cmd.get("args") or [])] != [str(x) for x in (raw.get("args") or [])]:
                live = False
        _atomic_write(cfg_path, json.dumps(new_raw, indent=2) + "\n")
        if live:
            try:
                r = httpx.post(url, json=body, headers=hdr, timeout=15)
            except httpx.HTTPError as e:
                raise HTTPException(502, f"saved for Maya's next start, but the running model did not take it: {e}")
            if r.status_code >= 400:
                try:
                    msg = (r.json().get("error") or {}).get("message") or r.text
                except ValueError:
                    msg = r.text
                raise HTTPException(502, f"saved for Maya's next start, but the running model refused it: {str(msg)[:240]}")
        self._invalidate()
        return {"ok": True, "config_id": pub["id"], "ablate": bool(on), "live": live,
                "note": "applies now" if live else ("applies from the next start" + (
                    " (applying it now would restart Maya)" if st.get("running") else ""))}

    def set_think_budget(self, config_ref: str, budget: int) -> dict:
        """Thinking budget (tokens; 0 = no limit): a reasoning block that reaches it is closed and the model answers.
        The running, ready Maya takes it live through its /api/thinking-budget (no restart; Maya saves it into the
        config itself); otherwise the config file is edited and it applies from the next start."""
        budget = int(budget)
        if budget and not 256 <= budget <= 262144:
            raise HTTPException(400, "thinking budget: 0 (no limit) or 256 to 262144 tokens")
        found = self._find_config(config_ref)
        if not found:
            raise HTTPException(404, f"Maya config not found: {config_ref}")
        cfg_path, raw, pub = found
        st = self.status(refresh=True)
        live = bool(st.get("running") and st.get("state") == "ready" and st.get("config_path")
                    and Path(st["config_path"]).resolve() == cfg_path.resolve())
        if live:
            key = str(raw.get("api_key") or "").split(",")[0].strip()
            try:
                r = httpx.post(f"http://127.0.0.1:{st['port']}/api/thinking-budget", json={"budget": budget},
                               headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=15)
            except httpx.HTTPError as e:
                raise HTTPException(502, f"Maya did not take the thinking budget: {e}")
            if r.status_code >= 400:
                try:
                    msg = (r.json().get("error") or {}).get("message") or r.text
                except ValueError:
                    msg = r.text
                raise HTTPException(502, f"Maya refused the thinking budget: {str(msg)[:240]}")
        else:
            new = json.loads(json.dumps(raw))
            new["thinking_budget"] = budget
            new.setdefault("installer", {})["thinking_budget_set"] = True
            _atomic_write(cfg_path, json.dumps(new, indent=2) + "\n")
        self._invalidate()
        return {"ok": True, "config_id": pub["id"], "thinking_budget": budget, "live": live,
                "note": "applies to the next request" if live else "applies from the next start"}

    @_engine_locked
    def start(self, config_ref: str) -> dict:
        opt = globals().get("OPT_AGENT")
        if opt is not None and getattr(opt, "thermal_lockout", False):
            raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
        found = self._find_config(config_ref)
        if not found:
            raise HTTPException(404, f"Maya config not found: {config_ref}")
        cfg_path, raw, pub = found
        if pub["port"] == 8080:
            raise HTTPException(400, "Refusing port 8080 — reserved by latency-speedtest. Edit the config port to 8098/8099.")

        # Exclusivity: refuse a second Maya config while one serves.
        cur = self.status(refresh=True)
        if cur.get("running"):
            raise HTTPException(
                409,
                f"Maya is already running ({cur.get('model_name')} on :{cur.get('port')}) — stop it or use Switch.",
            )

        # GPU-conflict guard against other engines & VRAM.
        busy = _gpu_busy("maya")
        if busy:
            raise HTTPException(409, f"Stop {busy} first — Maya needs the GPU VRAM.")
        if self._gpu_conflict() is True:
            raise HTTPException(409, vram_held_message())
        if self.proc is not None and self.proc.poll() is None:
            _stop_popen(self.proc, group=True)   # never orphan a child the panel still owns
        self.proc = None

        argv, env, base_dir = self.build_start_spec(cfg_path, pub)
        if not Path(argv[0]).exists():
            raise HTTPException(503, f"Maya virtualenv python not found: {argv[0]}")
        if not Path(argv[1]).exists():
            raise HTTPException(503, f"Maya launcher not found: {argv[1]}")

        cmd_str = _redact_cmd(shlex.join(argv))
        self.log(f"starting maya {pub['model_name']} ({pub['id']}) on :{pub['port']}: {cmd_str}")
        MAYA_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(MAYA_LOG_PATH, "a", encoding="utf-8", errors="replace")
        log_from = os.fstat(log_fh.fileno()).st_size
        try:
            self.proc = subprocess.Popen(
                argv,
                cwd=str(base_dir),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_fh.close()

        self.last_exit = None
        self.info = {
            "pid": self.proc.pid,
            "config_id": pub["id"],
            "config_path": str(cfg_path),
            "model_name": pub["model_name"],
            "engine": pub["engine"],
            "port": pub["port"],
            "host": pub["host"],
            "ctx": pub["ctx"],
            "log": pub["log"],
            "started_at": time.time(),
            "adopted": False,
            "launcher_log_from": log_from,
            "cmd": cmd_str,
        }
        self._save_state()
        self._invalidate()
        return self.status(refresh=True)

    @staticmethod
    def _kill_orphans(port: int | None = None) -> bool:
        """Terminate any untracked Maya python/engine processes on Linux /proc."""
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
            if "maya.py" in cmd or "build-hip/maya" in cmd:
                victims.append(int(d.name))
        for v in victims:
            _signal_group(v, signal.SIGTERM)
        for _ in range(80):
            port_free = (not port) or (not MayaMgr._port_open(port))
            if port_free and not any(_pid_alive(v) for v in victims):
                break
            time.sleep(0.1)
        for v in victims:
            if _pid_alive(v):
                try:
                    os.kill(v, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        for _ in range(30):
            if (not port) or (not MayaMgr._port_open(port)):
                break
            time.sleep(0.1)
        return bool(victims)

    @_engine_locked
    def stop(self) -> dict:
        cur = self.status(refresh=True)
        st = self.info
        pid = st.get("pid") or cur.get("pid")
        port = st.get("port") or cur.get("port")
        killed = False
        if pid and self.proc is not None and self.proc.pid == pid:
            _stop_popen(self.proc, timeout=10.0, group=True)
            killed = True
        if pid and _pid_alive(pid):
            _signal_group(pid, signal.SIGTERM)
            for _ in range(100):
                port_free = (not port) or (not self._port_open(port))
                if not _pid_alive(pid) and port_free and self._gpu_conflict() is not True:
                    killed = True
                    break
                time.sleep(0.1)
            if _pid_alive(pid):
                _signal_group(pid, signal.SIGKILL)
            _reap(pid)
            killed = True
        if port and self._port_open(port):
            if self._kill_orphans(port):
                killed = True
        self.proc = None
        self.info = {}
        MAYA_STATE_PATH.unlink(missing_ok=True)
        self._invalidate()
        stopped = (not port) or (not self._port_open(port))
        self.log(f"stopped maya (pid {pid})" if killed else ("maya not running" if stopped else f"stop failed: port {port} still busy"))
        return {"stopped": stopped}

    @_engine_locked
    def switch(self, config_ref: str) -> dict:
        found = self._find_config(config_ref)
        if not found:
            raise HTTPException(404, f"Maya config not found: {config_ref}")
        if self.status(refresh=True).get("running"):
            res = self.stop()
            if not res.get("stopped"):
                raise HTTPException(503, "Failed to stop running Maya server before switching.")
        return self.start(str(found[0]))

    def tail_log(self, max_lines: int = 250) -> dict:
        st = self.status()
        log_path_s = st.get("log") or self.info.get("log") or ""
        lines: list[str] = []
        source_path = ""
        if log_path_s:
            lp = Path(log_path_s)
            if lp.exists():
                lines = _tail_file_lines(lp, max_lines=max_lines)
                source_path = str(lp)
        if not lines and MAYA_LOG_PATH.exists():
            lines = _tail_file_lines(MAYA_LOG_PATH, max_lines=max_lines)
            source_path = str(MAYA_LOG_PATH)
        if not lines and not self.info.get("pid") and st.get("port"):
            # Started outside the panel (a systemd unit): its output is in the journal.
            src = unit_log_for_port(st.get("port"), max_lines=max_lines)
            if src.get("lines"):
                lines = src["lines"]
                source_path = f"journal: {src['unit']}"
        if not lines and self.logbuf:
            lines = list(self.logbuf)[-max_lines:]
        key = self.active_api_key()
        text = "\n".join(lines)
        if key and len(key) >= 6:
            text = text.replace(key, _mask_secret(key))
        return {"log": _redact_cmd(text), "path": source_path}

    def _save_state(self):
        st = dict(self.info)
        if st.get("pid") and "boot_id" not in st:
            ident = _proc_identity(st["pid"], str(self._maya_dir() / "maya.py"))
            if ident["starttime"]:
                st.update(ident)
                self.info.update(ident)
        _atomic_write(MAYA_STATE_PATH, json.dumps(st))


MAYA = MayaMgr()
