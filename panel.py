#!/usr/bin/env python3
"""Inference Console — local model library, llama-server control, system vitals, chat.

Single-file FastAPI app. Dependencies: fastapi, uvicorn, httpx.
Config: ~/.config/inference-console/config.json (created with defaults on first run).
"""
import json, os, re, secrets, shutil, signal, socket, struct, subprocess, sys, tarfile, threading, time, uuid, zipfile, platform
import hashlib
import shlex
from collections import deque
from functools import wraps
from pathlib import Path
import tempfile

import httpx
import yaml
import remote_engines
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, RedirectResponse, Response
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

import launch_knobs
import gguf_tensors
import vram_budget

HOME = Path.home()
APP_DIR = HOME / ".local/share/inference-console"
CONFIG_PATH = HOME / ".config/inference-console/config.json"
STATE_PATH = APP_DIR / "state.json"
BIN = str(APP_DIR / "bin/llama-server")
PORT = int(os.environ.get("INFER_CONSOLE_PORT") or os.environ.get("LFM_PANEL_PORT") or "8817")
CHILD_PORTS = list(range(8830, 8840))

DEFAULT_CONFIG = {
    "model_dirs": [str(HOME / "models/lfm3")],
    "server_binary": BIN,
    "ctx": 8192,
    "port_base": 8830,
    "bind_host": "0.0.0.0",      # the admin API can launch arbitrary binaries — use 127.0.0.1 for local-only
    "model_server_host": "127.0.0.1",  # 127.0.0.1 (local) or 0.0.0.0 (LAN) for model servers
    "avalon_lan": False,
    "avalon_api_key": "",
    "idle_unload_min": 0,        # 0 = never auto-unload the panel's llama-server
    "hf_token": "",              # falls back to $HF_TOKEN
    "vram_reserve_mb": 512,      # headroom kept free by the fit estimator / optimizer
    "avalon_tune": {},           # overrides for the Avalon launch line (see AVALON_TUNE_DEFAULTS)
    "avalon_snapshots": [],      # saved one-click launch profiles (exact tune per snapshot)
    "avalon_model": "",          # pin the Avalon tab to one pack path (empty = auto: newest complete Flash-Next)
    "avalon_draft": "",          # MTP draft override (empty = first mtp-*.gguf next to the detected pack)
    # Strata (github.com/Niko1221/Strata). strata_bin empty means "find it on PATH".
    # strata_api_key is only used if you set it deliberately; Strata owns its own key.
    "strata_bin": "",
    "strata_port": 0,            # 0 = take the address the launch reported
    "strata_alias": "",          # model name to advertise to coding agents
    "strata_ctx": 8192,
    "strata_api_key": "",
    "strata_last": {},           # address/model reported by the last successful launch
    # Optional LLM provider for the Optimization Agent (empty = deterministic + local fallback)
    "agent_llm_provider": "custom",
    "agent_llm_url": "",
    "agent_llm_key": "",
    "agent_llm_model": "",
    "agent_llm_headers": "",
    "agent_llm_fallback_local": True,
    # Fallback commentary from the served model is skipped below this size (params from the
    # GGUF size label, else file size): small models hallucinate launch advice.
    "agent_llm_local_min_params_b": 7,
    "agent_llm_local_min_file_gb": 4,
    "thermal_guard": {},         # graduated GPU thermal & VRAM pressure guard settings
    # Private coding eval (eval_bench.py): real repo tasks graded by their own test command.
    "eval_tasks": "",            # manifest path; empty = ~/.local/share/inference-console/evals/tasks.json
    "eval_max_turns": 4,         # fix attempts per task before the run is scored a fail
    "eval_verifier_timeout": 900,
    # Project Maya (~/project-maya). Empty means use MAYA_DIR / MAYA_ROCM_PATH defaults.
    "maya_dir": "",
    "maya_rocm_path": "",
}

# ---------------------------------------------------------------- config
LEGACY_APP_DIR = HOME / ".local/share/lfm-panel"
LEGACY_CONFIG = HOME / ".config/lfm-panel/config.json"

def _migrate_legacy_paths():
    """One-time rename from the old lfm-panel install layout. Only moves when the new
    location is absent, so it is a no-op after the first run and never clobbers."""
    try:
        if not CONFIG_PATH.exists() and LEGACY_CONFIG.exists():
            CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(LEGACY_CONFIG), str(CONFIG_PATH))
        if not APP_DIR.exists() and LEGACY_APP_DIR.exists():
            shutil.move(str(LEGACY_APP_DIR), str(APP_DIR))
    except OSError:
        pass  # a failed migration must not brick the panel; it just starts with defaults

def _atomic_write(path, data, mode=None, backup=False):
    """Crash-safe replace of `path` with `data` (str or bytes).

    Writes the real target when `path` is a symlink (so dotfile managers keep their link),
    optionally copies the original to `<name>.bak` first, creates the temp file with the
    final permissions (`mode`, else the existing file's mode, else 0o644) so a secret file is
    never briefly world-readable, fsyncs it, renames it over the target and fsyncs the
    directory best-effort. Returns the path actually written."""
    real = Path(os.path.realpath(Path(path).expanduser()))
    real.parent.mkdir(parents=True, exist_ok=True)
    try:
        cur_mode = os.stat(real).st_mode & 0o7777
    except FileNotFoundError:
        cur_mode = None
    if backup and cur_mode is not None:
        shutil.copy2(real, real.with_name(real.name + ".bak"))
    perm = mode if mode is not None else (cur_mode if cur_mode is not None else 0o644)
    buf = data.encode() if isinstance(data, str) else bytes(data)
    tmp = real.with_name(f".{real.name}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC | os.O_EXCL, perm)
    try:
        try:
            os.fchmod(fd, perm)  # umask may have narrowed the create mode
        except (AttributeError, OSError):
            pass
        view = memoryview(buf)
        while view:
            n = os.write(fd, view)
            view = view[n:]
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.close(fd)
    try:
        os.replace(tmp, real)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:
        dfd = os.open(real.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
    return real

def load_config():
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CONFIG_PATH.exists():
        _atomic_write(CONFIG_PATH, json.dumps(DEFAULT_CONFIG, indent=2), mode=0o600)
    try:
        cfg = json.loads(CONFIG_PATH.read_text())
        if not isinstance(cfg, dict):
            raise ValueError("config root is not a JSON object")
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
        # A torn or hand-broken config must not crash-loop the unit under systemd: park it
        # next to the original for inspection and start from defaults.
        bad = CONFIG_PATH.with_name(f"{CONFIG_PATH.name}.corrupt-{int(time.time())}")
        try:
            os.replace(CONFIG_PATH, bad)
        except OSError:
            bad = None
        print(f"config: {CONFIG_PATH} is unreadable ({e}); moved to {bad}, using defaults",
              file=sys.stderr, flush=True)
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        try:
            _atomic_write(CONFIG_PATH, json.dumps(cfg, indent=2), mode=0o600)
        except OSError:
            pass
    for k, v in DEFAULT_CONFIG.items():
        cfg.setdefault(k, v)
    return cfg

_migrate_legacy_paths()
CFG = load_config()
APP_DIR.mkdir(parents=True, exist_ok=True)

def _normalize_model_host(val) -> str:
    if isinstance(val, bool):
        return "0.0.0.0" if val else "127.0.0.1"
    s = str(val or "").strip().lower()
    if s in ("0.0.0.0", "lan", "all", "*", "true", "1", "yes", "on"):
        return "0.0.0.0"
    if s in ("127.0.0.1", "localhost", "local", "false", "0", "no", "off", ""):
        return "127.0.0.1"
    raise HTTPException(400, f"invalid model_server_host: {val!r} (expected '0.0.0.0' or '127.0.0.1')")

def model_server_host() -> str:
    return "0.0.0.0" if str(CFG.get("model_server_host") or "").strip() == "0.0.0.0" else "127.0.0.1"

def _host_from_cmd(cmd: str) -> str:
    m = re.search(r"--host(?:=|\s+)(\S+)", cmd or "")
    return m.group(1) if m else "127.0.0.1"

_PROC_ROOT = "/proc"     # tests point this at a fake tree; Linux-only probes fall back without it
_REAPED: dict = {}       # pid -> exit code, for former children reaped by _reap() (adopted after re-exec)

def _proc_stat_fields(pid) -> list | None:
    """Fields of /proc/<pid>/stat after the ')' of comm: [state, ppid, pgrp, ...], so
    field N of proc(5) is index N-3 (starttime, field 22, is index 19). None if unreadable."""
    try:
        data = Path(_PROC_ROOT, str(int(pid)), "stat").read_text()
        return data.rsplit(")", 1)[1].split()
    except (OSError, ValueError, IndexError, TypeError):
        return None

def _reap(pid) -> int | None:
    """waitpid(WNOHANG) a former child. After an execv the panel is still the parent of the
    engines it launched, so an exited one stays a zombie until reaped here. Returns the exit
    code if it was reaped now, else None (still running, or not our child)."""
    try:
        got, status = os.waitpid(int(pid), os.WNOHANG)
    except (ChildProcessError, OSError, ValueError, TypeError):
        return None
    if got == 0:
        return None
    try:
        rc = os.waitstatus_to_exitcode(status)
    except (AttributeError, ValueError):
        rc = None
    _REAPED[int(pid)] = rc
    return rc

def _pid_alive(pid) -> bool:
    """True if the process exists and is not a zombie. The zombie check needs /proc; without
    it (non-Linux) this falls back to the signal-0 probe."""
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False
    fields = _proc_stat_fields(pid)
    if fields and fields[0] in ("Z", "X"):
        _reap(pid)
        return False
    return True

def _boot_id() -> str:
    try:
        return Path(_PROC_ROOT, "sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""

def _proc_starttime(pid) -> str:
    f = _proc_stat_fields(pid)
    return f[19] if f and len(f) > 19 else ""

def _proc_cmdline(pid) -> str | None:
    try:
        return Path(_PROC_ROOT, str(int(pid)), "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, ValueError, TypeError):
        return None

def _llama_ports() -> set:
    """Ports a llama-server from another build may be adopted on: port_base (where the panel
    launches its own server) plus the optional llama_port setting. Never Avalon's port."""
    ports = set()
    for key, dflt in (("port_base", 8830), ("llama_port", 0)):
        try:
            v = int(CFG.get(key, dflt) or dflt)
        except (TypeError, ValueError):
            continue
        if v > 0:
            ports.add(v)
    ports.discard(8086)   # AVALON_PORT (defined later in this module)
    return ports

def _proc_identity(pid, marker: str) -> dict:
    """What a state file stores so a later load can tell its process from a reused PID."""
    return {"boot_id": _boot_id(), "starttime": _proc_starttime(pid), "cmd_marker": marker}

def _identity_ok(st: dict, marker: str) -> bool:
    """True if the PID in a state file is still the process that wrote it: same boot, same
    start time, and a cmdline carrying the expected marker. Without /proc (non-Linux) only
    liveness can be checked. A legacy state file (no boot_id) is accepted on the cmdline
    marker alone, so upgrading the panel does not drop a running engine."""
    pid = st.get("pid")
    if not _pid_alive(pid):
        return False
    if not Path(_PROC_ROOT).is_dir():
        return True
    cmd = _proc_cmdline(pid)
    if cmd is None or (marker and marker not in cmd):
        return False
    if "boot_id" not in st:
        return True
    return st.get("boot_id") == _boot_id() and str(st.get("starttime")) == _proc_starttime(pid)

def _signal_group(pid, sig) -> None:
    """killpg only when pid leads its own group (the session start_new_session created);
    otherwise signal just the pid, so a stray PID never takes an unrelated group down."""
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, sig)
            return
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass

def _stop_popen(proc, timeout: float = 5.0, group: bool = False) -> int | None:
    """Terminate an owned Popen and wait for it, escalating to SIGKILL. Returns its rc."""
    if proc is None:
        return None
    if proc.poll() is None:
        if group:
            _signal_group(proc.pid, signal.SIGTERM)
        else:
            try: proc.terminate()
            except (ProcessLookupError, OSError): pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if group:
                _signal_group(proc.pid, signal.SIGKILL)
            else:
                try: proc.kill()
                except (ProcessLookupError, OSError): pass
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass
    return proc.returncode

# One lock serialises every engine start/stop/switch (llama.cpp, Avalon, Maya, Strata and the
# idle watchdog), so two requests cannot both pick the same port or both pass a GPU check.
ENGINE_LOCK = threading.RLock()

def _engine_locked(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        with ENGINE_LOCK:
            return fn(*a, **kw)
    return wrapper

# ---------------------------------------------------------------- engine log files
# Engines write straight to a file (never a pipe), so a panel execv or systemd restart
# with KillMode=process cannot SIGPIPE them; the panel tails the file into logbuf.
ENGINE_LOG_CAP = 64 * 1024 * 1024
LLAMA_LOG_PATH = APP_DIR / "llama-server.log"
AVALON_LOG_PATH = APP_DIR / "avalon-server.log"
_LOG_ERR_RE = re.compile(r"error|fail|abort|exception|fatal|terminate|out of memory|\boom\b|"
                         r"cannot|unable|segmentation|core dumped|panic|what\(\)", re.I)

def _open_engine_log(path: Path):
    """Rotate the previous run's log to <name>.1 and open a fresh one for the child."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.exists() and path.stat().st_size > 0:
            path.replace(path.with_name(path.name + ".1"))
    except OSError:
        pass
    return open(path, "ab")

def _follow_engine_log(path: Path, offset: int, on_line, keep_going, poll: float = 0.5,
                       cap: int = ENGINE_LOG_CAP):
    """Feed lines appended to `path` (from byte `offset`) to on_line until keep_going()
    is False, then drain once more. Truncates the file in place past `cap`; the child
    opened it O_APPEND, so its next write lands at the new end."""
    partial = b""
    def drain() -> bool:
        nonlocal offset, partial
        try:
            size = os.path.getsize(path)
        except OSError:
            return False
        if size < offset:
            offset, partial = 0, b""
        if size == offset:
            return False
        try:
            with open(path, "rb") as fh:
                fh.seek(offset)
                data = fh.read(min(size - offset, 1 << 20))
        except OSError:
            return False
        offset += len(data)
        chunks = (partial + data).split(b"\n")
        partial = chunks.pop()
        for c in chunks:
            on_line(c.decode("utf-8", errors="replace").rstrip("\r"))
        if offset > cap:
            try:
                os.truncate(path, 0)
                offset, partial = 0, b""
            except OSError:
                pass
        return True
    while True:
        if drain():
            continue
        if not keep_going():
            drain()
            if partial:
                on_line(partial.decode("utf-8", errors="replace"))
            return
        time.sleep(poll)

def _exit_tail(lines: list, n: int = 8) -> list:
    """Last n error-looking lines, else the last n lines."""
    lines = [ln for ln in lines if ln and ln.strip()]
    errs = [ln for ln in lines if _LOG_ERR_RE.search(ln)]
    return [_redact_cmd(ln) for ln in (errs or lines)[-n:]]

def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default

def _write_json(path: Path, data):
    _atomic_write(path, json.dumps(data, indent=1))

# ---------------------------------------------------------------- llama-server capabilities
_caps_cache: dict = {}

def bin_caps(binary: str) -> dict:
    """Parse `llama-server --help` once per binary build so the panel only emits flags it understands."""
    try:
        st = os.stat(binary)
    except OSError:
        return {"exists": False}
    key = (binary, st.st_mtime_ns)
    if key in _caps_cache:
        return _caps_cache[key]
    help_txt, ver = "", ""
    try:
        help_txt = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        pass
    try:
        r = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10)
        m = re.search(r"version:\s*(.+)", (r.stdout or "") + (r.stderr or ""))
        ver = m.group(1).strip() if m else ""
    except Exception:
        pass

    def _flag_live(flag: str) -> bool:
        """Advertised in --help and not marked removed/deprecated on its help entry."""
        lines = help_txt.splitlines()
        for i, ln in enumerate(lines):
            # only the flag-name column counts, not "use --x instead" in another entry's text
            head = re.split(r"\s{2,}", ln.strip(), maxsplit=1)[0]
            if re.search(r"(?:^|[\s,])" + re.escape(flag) + r"(?![\w-])", head):
                entry = ln
                if i + 1 < len(lines) and not lines[i + 1].lstrip().startswith("-"):
                    entry += " " + lines[i + 1]   # wrapped description line
                return not re.search(r"\b(removed|deprecated)\b", entry, re.I)
        return False

    caps = {
        "exists": True, "version": ver,
        "fa_value": bool(re.search(r"--flash-attn \[on\|off", help_txt)),
        "ncmoe": "--n-cpu-moe" in help_txt,
        "metrics": "--metrics" in help_txt,
        "fit": bool(re.search(r"--fit \[on\|off\]", help_txt)),
        "ctk": "--cache-type-k" in help_txt,
        "mlock": "--mlock" in help_txt,
        "no_mmap": "--no-mmap" in help_txt,
        "parallel": "--parallel" in help_txt,
        "draft": ("--model-draft" in help_txt) or ("--spec-type" in help_txt),
        # llama.cpp removed --draft-max/--draft-min but still lists them (marked removed)
        # in --help, so a plain substring check would pass and the launch would fail.
        "draft_max": _flag_live("--draft-max"),
        "spec_draft_n_max": _flag_live("--spec-draft-n-max"),
        "spec_draft_n_min": _flag_live("--spec-draft-n-min"),
        "ot": "--override-tensor" in help_txt,
        "tensor_split": "--tensor-split" in help_txt,
        "tbatch": "--threads-batch" in help_txt,
        "keep": bool(re.search(r"--keep\s", help_txt)),
        "jinja": "--jinja" in help_txt,
        "rpc": _flag_live("--rpc"),
    }
    if not help_txt:   # unknown build: assume a modern llama.cpp
        caps.update(fa_value=True, ncmoe=True, metrics=True, ctk=True, mlock=True, no_mmap=True,
                    parallel=True, draft=True, draft_max=False, spec_draft_n_max=True,
                    spec_draft_n_min=True, ot=True, tensor_split=True,
                    tbatch=True, keep=True, jinja=True)
    _caps_cache.clear()
    _caps_cache[key] = caps
    return caps

# ---------------------------------------------------------------- gguf parsing
GTYPES = {0:1,1:1,2:1,3:1,4:4,5:4,6:4,7:1,8:None,9:None,10:8,11:8,12:8}  # value sizes; None=var
NAMES = {0:"u8",1:"i8",2:"u16",3:"i16",4:"u32",5:"i32",6:"f32",7:"bool",8:"str",9:"arr",10:"u64",11:"i64",12:"f64"}
FMT = {0:("<B",1),1:("<b",1),2:("<H",2),3:("<h",2),4:("<I",4),5:("<i",4),6:("<f",4),7:("<?",1),10:("<Q",8),11:("<q",8),12:("<d",8)}
WANT_GENERIC = {"general.architecture","general.name","general.file_type","general.size_label","general.quantization_imatrix"}

def gguf_metadata(path: Path, limit_mb: int = 64):
    """Parse GGUF header KVs. Returns dict of interesting keys. Raises on bad magic."""
    out = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF")
        version, = struct.unpack("<I", f.read(4))
        if version < 2:
            raise ValueError(f"gguf v{version} unsupported")
        f.seek(8)
        tensor_count, kv_count = struct.unpack("<QQ", f.read(16))

        def read_str():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def read_val(t):
            if t == 8:
                return read_str()
            if t == 9:
                et, = struct.unpack("<I", f.read(4))
                n, = struct.unpack("<Q", f.read(8))
                if et == 8:
                    vals = [read_str() for _ in range(n)]
                else:
                    fmt, sz = FMT[et]
                    vals = [struct.unpack(fmt, f.read(sz))[0] for _ in range(n)]
                return vals
            fmt, sz = FMT[t]
            return struct.unpack(fmt, f.read(sz))[0]

        for _ in range(kv_count):
            key = read_str()
            t, = struct.unpack("<I", f.read(4))
            val = read_val(t)
            arch = out.get("general.architecture")
            if key in WANT_GENERIC or (arch and key.startswith(arch + ".")):
                # head_count_kv / key_length / value_length are ARRAY-typed in GGUF. Every
                # converter emits a single element, so collapse numeric arrays to element 0 —
                # dropping them made GQA models look like MHA and inflated the KV estimate.
                if isinstance(val, list):
                    # Hybrid recurrent/attention stacks (Qwen3-Next style) flag each layer;
                    # only the attention layers hold a KV cache, so keep that count.
                    if key.endswith(".attention.recurrent_layers") and val:
                        out[arch + ".attention_layer_count"] = sum(1 for x in val if not x)
                    if val and not isinstance(val[0], str):
                        out[key] = val[0]
                else:
                    out[key] = val
            if f.tell() > limit_mb << 20:
                break
    return out

QUANT_END_RE = re.compile(r"((?:IQ|TQ)\d_[0-9A-Z_]+|Q\d_[0-9A-Z_]+|MXFP4|BF16|FP16|F16|F32)$")
QUANT_ANY_RE = re.compile(r"((?:IQ|TQ)\d_[0-9A-Z_]+|Q\d_[0-9A-Z_]+|MXFP4|BF16|FP16|F16|F32)")
# llama.cpp split files: <base>-00001-of-00033.gguf — the library groups these into one entry
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})$")
MOE_RE = re.compile(r"\bA\d+B\b|\bA\d+x\d+B\b|[Mm]oe\b|[Mm]ixture")
_TOKEN_DROP = re.compile(r"^(i1|mmproj|[0-9.]+[bmk]?|[a-z])$", re.I)

def _tokens(name):
    out = set()
    for t in re.split(r"[-_. ]", name.lower()):
        if t and not _TOKEN_DROP.match(t) and not QUANT_ANY_RE.fullmatch(t.upper()):
            out.add(t)
    return out

def find_mmproj(model_path: str):
    p = Path(model_path)
    want = _tokens(p.stem)
    best = None
    for sib in p.parent.glob("*mmproj*.gguf"):
        toks = _tokens(sib.stem.replace("mmproj", ""))
        overlap = len(want & toks) / max(1, len(want | toks))
        sl = sib.stem.lower()
        pref = 2 if "q4" in sl else 1 if "q8" in sl else 0
        cand = (round(overlap, 3), pref, sib)
        if best is None or cand[:2] > best[:2]:
            best = cand
    return str(best[2]) if best and best[0] > 0 else None

def find_draft(model_path: str):
    """Locate a speculative-decoding draft beside the weights: an MTP shared-expert file
    (`mtp-…`) or a classic draft GGUF (`…-draft…`). Prefers the token-overlap closest match,
    skips mmproj files and the model itself."""
    p = Path(model_path)
    want = _tokens(p.stem)
    best = None
    for sib in p.parent.glob("*.gguf"):
        if sib == p:
            continue
        sl = sib.stem.lower()
        if "mmproj" in sl or not ("mtp" in sl or "draft" in sl):
            continue
        toks = _tokens(sl.replace("mtp", "").replace("draft", ""))
        overlap = len(want & toks) / max(1, len(want | toks))
        cand = (round(overlap, 3), sib)
        if best is None or cand[0] > best[0]:
            best = cand
    return str(best[1]) if best else None

def human_size(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f} {u}" if u != "B" else f"{int(n)} B"
        n /= 1024

# general.file_type -> quant label. Values are the gguf LlamaFileType names with the
# MOSTLY_/ALL_ prefixes stripped; ids 4-6 and 33-35 are unassigned upstream, and 1024
# (GUESSED) is a sentinel rather than a quant, so it stays absent and renders "?".
# Kept as a literal rather than imported from gguf.constants: gguf pulls in numpy,
# requests and tqdm and is not a declared dependency, so an import-with-fallback would
# silently serve this table on any venv that lacks it. tests/test_panel_metrics.py
# asserts this table against a pinned spec fixture, and against gguf.constants when it
# happens to be importable, so drift fails loudly instead of quietly.
def _build_file_type_map():
    """Authoritative int→quant-name map (gguf-py LlamaFileType); static table = fallback."""
    try:
        from gguf.constants import LlamaFileType
        out = {}
        for m in LlamaFileType:
            if m.name == "GUESSED":
                continue
            out[int(m.value)] = m.name.replace("MOSTLY_", "").replace("ALL_F32", "F32")
        if out:
            return out
    except Exception:
        pass
    return {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",7:"Q8_0",8:"Q5_0",9:"Q5_1",10:"Q2_K",11:"Q3_K_S",12:"Q3_K_M",13:"Q3_K_L",14:"Q4_K_S",15:"Q4_K_M",16:"Q5_K_S",17:"Q5_K_M",18:"Q6_K",19:"IQ2_XXS",20:"IQ2_XS",21:"Q2_K_S",22:"IQ3_XS",23:"IQ3_XXS",24:"IQ1_S",25:"IQ4_NL",26:"IQ3_S",27:"IQ3_M",28:"IQ2_S",29:"IQ2_M",30:"IQ4_XS",31:"IQ1_M",32:"BF16",36:"TQ1_0",37:"TQ2_0",38:"MXFP4_MOE",39:"NVFP4",40:"Q1_0"}
_file_type = _build_file_type_map()

_model_cache = {}

def scan_models():
    models, accessories = [], []
    seen, _dupe_seen = set(), set()
    split_groups: dict = {}  # (dir, base-stem) -> head entry for a multi-shard pack
    for d in CFG["model_dirs"]:
        p = Path(d).expanduser()
        if not p.is_dir():
            continue
        for f in sorted(p.rglob("*.gguf")):
            try:
                rp = f.resolve(strict=True)
            except OSError:
                continue
            if rp in seen:
                continue
            seen.add(rp)
            name_l = f.name.lower()
            if name_l.startswith("ggml-vocab"):
                continue
            st = rp.stat()
            if st.st_size < 1_000_000:  # LFS pointers / corrupt stubs
                continue
            key = (str(rp), st.st_mtime_ns, st.st_size)
            if "mmproj" in name_l or name_l.startswith("mtp-"):
                accessories.append({"path": str(f), "size": st.st_size})
                continue
            sm = SPLIT_RE.search(f.stem)
            if sm:
                gkey = (str(f.parent), f.stem[: sm.start()])
                g = split_groups.get(gkey)
                if g is not None:
                    g["shards"].append({"path": str(f), "size": st.st_size, "name": f.name})
                    continue
            if key in _model_cache:
                head = _model_cache[key]
                if sm:
                    head["shards"] = [{"path": str(f), "size": st.st_size, "name": f.name}]
                    split_groups[gkey] = head
                models.append(head)
                continue
            dupe_key = (f.stem, st.st_size)
            if dupe_key in _dupe_seen:
                continue
            _dupe_seen.add(dupe_key)
            try:
                md = gguf_metadata(f)
            except Exception as e:
                md = {"error": str(e)}
            arch = md.get("general.architecture", "?")
            stem = f.stem
            disp_name = stem[: sm.start()] if sm else stem
            qm = QUANT_END_RE.search(stem) or QUANT_ANY_RE.search(stem)
            quant = qm.group(1) if qm else _file_type.get(md.get("general.file_type", -1), "?")
            expert_count = md.get(f"{arch}.expert_count", 0) or 0
            expert_used = md.get(f"{arch}.expert_used_count", 0) or 0
            moe = bool(expert_count) or bool(MOE_RE.search(stem))
            name_label = md.get("general.size_label", "")
            embd = md.get(f"{arch}.embedding_length", 0) or 0
            n_head = md.get(f"{arch}.attention.head_count", 0) or 0
            n_kv = md.get(f"{arch}.attention.head_count_kv", n_head) or n_head
            k_len = md.get(f"{arch}.attention.key_length", (embd // n_head) if n_head else 128) or 128
            v_len = md.get(f"{arch}.attention.value_length", k_len) or k_len
            blocks = md.get(f"{arch}.block_count", 0) or 0
            attn_layers = md.get(f"{arch}.attention_layer_count", 0) or 0
            fai = md.get(f"{arch}.full_attention_interval", 0) or 0
            if not attn_layers and fai and blocks and fai > 1:
                attn_layers = blocks // fai
            mmproj = find_mmproj(str(f))
            m = {
                "path": str(f), "name": disp_name, "arch": arch,
                "quant": quant, "size": st.st_size, "size_h": human_size(st.st_size),
                "moe": moe, "vl": bool(VL_NAME_RE.search(stem)),
                "params": name_label, "ctx_len": md.get(f"{arch}.context_length", 0),
                "blocks": blocks, "embd": embd, "n_head": n_head, "n_kv": n_kv,
                "k_len": k_len, "v_len": v_len,
                "attn_layers": attn_layers,
                "experts": expert_count, "experts_used": expert_used,
                "imatrix": bool(md.get("general.quantization_imatrix", False)),
                "mmproj": mmproj,
            }
            if sm:
                m["shards"] = [{"path": str(f), "size": st.st_size, "name": f.name}]
                split_groups[(str(f.parent), disp_name)] = m
            _model_cache[key] = m
            models.append(m)
    models.sort(key=lambda m: m["name"].lower())
    # Group totals: one entry per pack shows the sum of its shard sizes.
    for m in models:
        if m.get("shards"):
            m["size"] = sum(s["size"] for s in m["shards"])
            m["size_h"] = human_size(m["size"])
    # Cache keys carry mtime+size, so every re-download or re-quant adds an entry that a
    # scan never drops on its own. Forget entries for files that are gone.
    live_paths = {m["path"] for m in models}
    for stale in [k for k in _model_cache if k[0] not in live_paths]:
        _model_cache.pop(stale, None)
    return {"models": models, "mmproj": accessories}

# ---------------------------------------------------------------- VRAM fit & launch profiles
LAUNCH_PROFILES_PATH = APP_DIR / "launch-profiles.json"
MODEL_META_PATH = APP_DIR / "model-meta.json"
BENCHMARKS_PATH = APP_DIR / "benchmarks.json"

KV_TYPE_BYTES = {
    "f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 1.0625,
    "q5_1": 0.75, "q5_0": 0.6875, "q4_1": 0.625, "q4_0": 0.5625, "iq4_nl": 0.5625,
}

# Vision-language name markers. Substring matching is kept for the glued families
# (InternVL, Qwen3-VL without a separator) that word-boundary matching would miss, but
# `omni`/`vl` must not run straight into more letters, which is what made a bare
# `"vl" in stem` / `"omni" in stem` test flag OmniDocBench-style names.
# A paired mmproj sidecar is deliberately NOT used as a vl signal: find_mmproj() matches
# on token overlap, and in a flat library where files share a name prefix that overlap is
# non-zero for unrelated models, so it would tag every model VL (and flip the `auto`
# preset to vision). The name is the reliable signal here.
VL_NAME_RE = re.compile(
    r"(?i)(?:vlm|internvl|llava|pixtral|molmo|minicpm-v|vision|visual"
    r"|omni(?![a-z])|vl(?![a-z]))")

_own_pids_cache: dict = {"ts": 0.0, "pids": None}
_own_vram_cache: dict = {"ts": 0.0, "key": None, "mb": None}

def _own_engine_pids(ttl: float = 3.0) -> set:
    """Pids of engines this panel manages (llama.cpp incl. adopted, Avalon, Maya) plus their
    direct children; their VRAM is reclaimable because a relaunch replaces them. Cached for a
    few seconds: status() probes /health, and the Models tab estimates once per model."""
    now = time.time()
    if _own_pids_cache["pids"] is not None and now - _own_pids_cache["ts"] < ttl:
        return set(_own_pids_cache["pids"])
    pids: set = set()
    for getter in (lambda: MGR.status(), lambda: SMGR.status(),
                   lambda: globals()["MAYA"].status() if "MAYA" in globals() else {}):
        try:
            st = getter() or {}
        except Exception:
            continue
        if st.get("running") and st.get("pid"):
            pids.add(int(st["pid"]))
    for pid in list(pids):
        try:
            for task in Path(f"/proc/{pid}/task").iterdir():
                pids.update(int(k) for k in (task / "children").read_text().split() if k.isdigit())
        except OSError:
            pass
    _own_pids_cache.update(ts=now, pids=set(pids))
    return pids

def _own_amd_vram_mb(pids: set) -> int | None:
    """VRAM the panel's own engines hold on amdgpu (fdinfo), cached a few seconds."""
    key = tuple(sorted(pids))
    now = time.time()
    if _own_vram_cache["key"] == key and now - _own_vram_cache["ts"] < 3.0:
        return _own_vram_cache["mb"]
    try:
        from thermal_guard import proc_vram_mb
        mb = proc_vram_mb(list(pids))
    except Exception:
        mb = None
    mb = None if mb is None else int(mb)
    _own_vram_cache.update(ts=now, key=key, mb=mb)
    return mb

def _weight_split_for(model_meta: dict) -> dict | None:
    """Expert vs hot-path byte split from the GGUF tensor table (cached by file stat).
    None for models without a readable file, which keeps the file-size heuristics."""
    if "weight_split" in model_meta:
        return model_meta.get("weight_split") or None
    paths = [sh["path"] for sh in (model_meta.get("shards") or []) if sh.get("path")]
    if not paths and model_meta.get("path"):
        paths = [model_meta["path"]]
    if not paths or not all(Path(p).is_file() for p in paths):
        return None
    ws = gguf_tensors.weight_split(paths)
    if not ws or (ws.get("hot_bytes", 0) + ws.get("expert_bytes", 0)) <= 0:
        return None
    return ws

def estimate_vram(model_meta: dict, ctx: int = 8192, ngl: int = 99,
                  ctk: str = "f16", ctv: str = "f16", parallel: int = 1,
                  preset: str = "auto", ncmoe: int = 0,
                  vit: dict | None = None, srv_running: bool | None = None,
                  no_kv_offload: bool = False, ubatch: int = 512,
                  own_pids: set | None = None, reclaim_pids=()) -> dict:
    """Estimate VRAM & RAM footprint in MB for loading `model_meta` with given launch settings.

    Weights: from the GGUF tensor table when the file is readable (routed experts vs the
    hot path, input embeddings on the host), else from file-size fractions.
    Budget: measured per process when the GPU reports it (vram_budget), else the old
    heuristic. own_pids' VRAM is reclaimable; reclaim_pids adds other processes the caller
    plans to replace."""
    MB = 1048576.0
    size_mb = (model_meta.get("size", 0) or 0) / MB
    blocks = int(model_meta.get("blocks") or 32)
    n_kv = int(model_meta.get("n_kv") or 8)
    k_len = int(model_meta.get("k_len") or 128)
    v_len = int(model_meta.get("v_len") or 128)
    attn_layers = int(model_meta.get("attn_layers") or 0) or blocks
    moe = bool(model_meta.get("moe"))
    if preset in ("auto", ""):
        preset = "moe-split" if moe else ("vision" if (model_meta.get("vl") and model_meta.get("mmproj")) else "dense-gpu")

    eff_ngl = min(blocks, max(0, int(ngl))) if blocks > 0 else 32
    layer_frac = (eff_ngl / blocks) if blocks > 0 else 1.0
    ws = _weight_split_for(model_meta)
    staging_mb = 0.0
    cpu_expert_layers = 0

    if ws:
        hot_mb = ws["hot_bytes"] / MB
        per_layer_exp = [b / MB for b in ws.get("per_layer_expert_bytes") or []]
        if moe and per_layer_exp:
            n_exp_layers = len(per_layer_exp)
            if preset == "moe-split" and not (ncmoe and ncmoe > 0):
                cpu_expert_layers = n_exp_layers          # -ot ".ffn_.*_exps.=CPU"
            elif ncmoe and ncmoe > 0:
                cpu_expert_layers = min(n_exp_layers, int(ncmoe))   # first N layers' experts
            gpu_exp_mb = sum(per_layer_exp[cpu_expert_layers:])
            if cpu_expert_layers and eff_ngl > 0:
                # Prompt batches run the CPU experts' matmuls on the GPU (op offload), copying
                # one layer's expert weights at a time into the compute buffer.
                staging_mb = max(per_layer_exp[:cpu_expert_layers])
        else:
            gpu_exp_mb = ws.get("expert_bytes", 0) / MB
        weights_vram_mb = (hot_mb + gpu_exp_mb) * layer_frac
        weights_ram_mb = max(0.0, size_mb - weights_vram_mb)
    # MoE expert split or --n-cpu-moe keeps expert FFN weights (~75% of MoE file) on CPU RAM
    elif preset == "moe-split" and moe:
        weights_vram_mb = size_mb * 0.24 * layer_frac
        weights_ram_mb = size_mb - weights_vram_mb
    elif ncmoe and ncmoe > 0 and moe and blocks > 0:
        cpu_moe_frac = min(1.0, ncmoe / blocks)
        gpu_weights = size_mb * (1.0 - 0.75 * cpu_moe_frac) * layer_frac
        weights_vram_mb = gpu_weights
        weights_ram_mb = size_mb - weights_vram_mb
    else:
        weights_vram_mb = size_mb * layer_frac
        weights_ram_mb = size_mb * (1.0 - layer_frac)

    # Vision projector overhead if present
    mm_mb = 0.0
    if model_meta.get("mmproj") and (preset in ("vision", "igpu-vision") or model_meta.get("vl")):
        try:
            mm_mb = Path(model_meta["mmproj"]).stat().st_size / MB
        except OSError:
            mm_mb = 600.0

    kb = KV_TYPE_BYTES.get((ctk or "f16").lower(), 2.0)
    vb = KV_TYPE_BYTES.get((ctv or "f16").lower(), 2.0)
    # KV cache scales with total context across slots (llama.cpp -c is total context across slots unless divided,
    # but users often scale -c with parallel; we compute KV for the configured -c plus a small slot overhead).
    # Only attention layers hold KV: hybrid recurrent stacks report fewer than block_count.
    kv_per_tok_bytes = attn_layers * n_kv * (k_len * kb + v_len * vb)
    kv_total_mb = (kv_per_tok_bytes * max(512, int(ctx))) / MB
    if no_kv_offload:
        kv_vram_mb, kv_ram_mb = 0.0, kv_total_mb      # --no-kv-offload: KV stays in system RAM
    else:
        kv_vram_mb = kv_total_mb * layer_frac
        kv_ram_mb = kv_total_mb * (1.0 - layer_frac)

    compute_mb = 280.0 + (120.0 if int(ctx) >= 32768 else 0.0) + (60.0 * max(0, int(parallel) - 1))
    if ws:
        ub = max(32, int(ubatch or 512))
        if ws.get("n_vocab"):
            compute_mb += ws["n_vocab"] * ub * 4 / MB          # f32 logits for one ubatch
        if not no_kv_offload and eff_ngl > 0:
            compute_mb += max(512, int(ctx)) * ub * 2 / MB      # f16 KQ mask over the context
        compute_mb += staging_mb
    total_vram_mb = round(weights_vram_mb + mm_mb + kv_vram_mb + (compute_mb if eff_ngl > 0 else 0))
    total_ram_mb = round(weights_ram_mb + kv_ram_mb + 250.0)

    # Compare against available device memory
    if vit is None:
        vit = vitals()
    igpu = preset.startswith("igpu")
    reserve_mb = int(CFG.get("vram_reserve_mb", 512) or 512)
    bud = None
    if igpu:
        _, free_mib = igpu_device()
        budget_mb = free_mib or int(vit.get("mem", {}).get("total_gb", 16) * 1024 * 0.6)
        device_label = "iGPU (780M)"
    elif "gpu" in vit and vit["gpu"].get("total_mb"):
        g = vit["gpu"]
        device_label = g.get("name", "dGPU VRAM")
        measurable = isinstance(g.get("procs"), list) or g.get("source") == "amdgpu-sysfs"
        if measurable:
            if own_pids is None:
                own_pids = set() if srv_running is False else _own_engine_pids()
            if g.get("source") == "amdgpu-sysfs":
                g = {**g, "own_vram_mb": _own_amd_vram_mb(set(own_pids)) if own_pids else 0}
            bud = vram_budget.compute_budget(g, own_pids, reclaim_pids, reserve_mb)
        if bud:
            budget_mb = bud["budget_mb"]
        else:
            # Nothing attributable: our own managed server's VRAM is reclaimable on reload,
            # and anything else is assumed to be at most 1 GB.
            if srv_running is None:
                srv_running = MGR.status().get("running") or SMGR.status().get("running")
            used_other = 0 if srv_running else min(g.get("used_mb", 0), 1024)
            budget_mb = max(0, g["total_mb"] - used_other)
    else:
        budget_mb = int(vit.get("mem", {}).get("total_gb", 16) * 1024 * 0.75)
        device_label = "Unified / System RAM"

    usable_mb = bud["usable_mb"] if bud else max(512, budget_mb - reserve_mb)
    ratio = total_vram_mb / usable_mb if usable_mb > 0 else 99.0
    if ratio <= 0.85:
        status, badge = "fit", "Comfortably fits"
    elif ratio <= 1.0:
        status, badge = "tight", "Tight fit"
    else:
        status, badge = "overflow", "Exceeds memory"

    return {
        "weights_vram_mb": round(weights_vram_mb + mm_mb),
        "kv_vram_mb": round(kv_vram_mb),
        "kv_total_mb": round(kv_total_mb),
        "kv_ram_mb": round(kv_ram_mb),
        "kv_offloaded": not no_kv_offload,
        "compute_vram_mb": round(compute_mb if eff_ngl > 0 else 0),
        "compute_mb": round(compute_mb if eff_ngl > 0 else 0),
        "expert_staging_mb": round(staging_mb),
        "cpu_expert_layers": cpu_expert_layers,
        "weights_source": "gguf tensor table" if ws else "file size",
        "total_vram_mb": total_vram_mb,
        "vram_used_mb": total_vram_mb,
        "total_ram_mb": total_ram_mb,
        "ram_offload_mb": total_ram_mb,
        "budget_mb": round(budget_mb),
        "usable_mb": round(usable_mb),
        "device": device_label,
        "budget_source": device_label,
        "vram_budget": bud,
        "budget_breakdown": bud["text"] if bud else None,
        # Same denominator as `status`/`badge` above: the reserve is what the verdict is
        # measured against, so a "Tight fit" badge can't sit next to a smaller percentage.
        "pct": min(999, round(100 * total_vram_mb / max(1, usable_mb))),
        "status": status,
        "badge": badge,
        "label": badge,
        "preset_resolved": preset,
        "eff_ngl": eff_ngl,
        "blocks": blocks,
    }

def recommend_model_config(model_meta: dict, target: str = "balanced") -> dict:
    """Config optimization helper: computes optimal launch flags for a model given host hardware & goal."""
    blocks = int(model_meta.get("blocks") or 32)
    moe = bool(model_meta.get("moe"))
    vl = bool(model_meta.get("vl") and model_meta.get("mmproj"))
    native_ctx = int(model_meta.get("ctx_len") or 32768)
    cores = os.cpu_count() or 8
    phys_threads = max(4, min(16, cores // 2 if cores >= 12 else cores))
    # Snapshot hardware state once: the overflow search below calls estimate_vram dozens
    # of times, and each call would otherwise fork nvidia-smi and probe both /health.
    vit = vitals()
    srv_running = bool(MGR.status().get("running") or SMGR.status().get("running"))

    # Determine optimal preset & KV quantization by target goal:
    # target in ("speed", "balanced", "max_ctx", "low_vram")
    if target == "speed":
        ctk, ctv = "q8_0", "q8_0"
        ctx = min(native_ctx or 16384, 16384)
        parallel = 1
    elif target == "max_ctx":
        ctk, ctv = "q8_0", "q4_0"
        ctx = min(native_ctx or 131072, 65536)
        parallel = 1
    elif target == "low_vram":
        ctk, ctv = "q4_0", "q4_0"
        ctx = min(native_ctx or 8192, 8192)
        parallel = 1
    else:  # balanced
        ctk, ctv = "q8_0", "q8_0"
        ctx = min(native_ctx or 32768, 32768 if model_meta.get("size", 0) < 16 * 1024**3 else 16384)
        parallel = 2 if model_meta.get("size", 0) < 12 * 1024**3 else 1

    preset = "vision" if vl else ("moe-split" if moe else "dense-gpu")
    ngl = 99
    ncmoe = 0
    fit = estimate_vram(model_meta, ctx=ctx, ngl=ngl, ctk=ctk, ctv=ctv, parallel=parallel, preset="dense-gpu" if not vl else "vision", vit=vit, srv_running=srv_running)

    notes = []
    if not moe and fit["status"] == "fit":
        preset = "vision" if vl else "dense-gpu"
        notes.append(f"Full GPU offload (-ngl 99) fits in {fit['device']} ({fit['total_vram_mb']} / {fit['budget_mb']} MB).")
    elif moe:
        dense_fit = estimate_vram(model_meta, ctx=ctx, ngl=99, ctk=ctk, ctv=ctv, parallel=parallel, preset="dense-gpu", vit=vit, srv_running=srv_running)
        if dense_fit["status"] == "fit" and target == "speed":
            preset = "dense-gpu"
            notes.append("All MoE experts fit in VRAM — using full GPU offload for maximum token generation speed.")
        else:
            preset = "moe-split"
            phys_threads = max(8, min(24, cores - 2))
            notes.append("MoE architecture detected — keeping attention & router on GPU and offloading FFN experts to CPU RAM.")
    elif fit["status"] == "overflow":
        # Binary search highest ngl or ctx that fits
        if ctk != "q8_0" or ctv != "q4_0":
            ctk, ctv = "q8_0", "q4_0"
            fit = estimate_vram(model_meta, ctx=ctx, ngl=ngl, ctk=ctk, ctv=ctv, parallel=parallel, preset=preset, vit=vit, srv_running=srv_running)
            notes.append("Enabled Q8_0 / Q4_0 KV cache quantization to halve KV memory footprint.")
        if fit["status"] == "overflow" and ctx > 8192:
            while ctx > 4096 and estimate_vram(model_meta, ctx=ctx, ngl=ngl, ctk=ctk, ctv=ctv, parallel=parallel, preset=preset, vit=vit, srv_running=srv_running)["status"] == "overflow":
                ctx //= 2
            notes.append(f"Scaled context window to {ctx:,} tokens to fit available VRAM.")
        fit = estimate_vram(model_meta, ctx=ctx, ngl=ngl, ctk=ctk, ctv=ctv, parallel=parallel, preset=preset, vit=vit, srv_running=srv_running)
        if fit["status"] == "overflow" and blocks > 0:
            best_ngl = 0
            for cand in range(blocks, -1, -1):
                if estimate_vram(model_meta, ctx=ctx, ngl=cand, ctk=ctk, ctv=ctv, parallel=parallel, preset=preset, vit=vit, srv_running=srv_running)["status"] != "overflow":
                    best_ngl = cand
                    break
            ngl = best_ngl
            notes.append(f"Partial layer offload: {ngl}/{blocks} layers on GPU, remaining {blocks - ngl} in system RAM.")
            fit = estimate_vram(model_meta, ctx=ctx, ngl=ngl, ctk=ctk, ctv=ctv, parallel=parallel, preset=preset, vit=vit, srv_running=srv_running)

    notes.append("Flash Attention enabled (-fa on) for faster prefill and reduced KV overhead.")
    draft = ""
    if target == "speed" and model_meta.get("path"):
        d = find_draft(model_meta["path"])
        if d:
            draft = d
            notes.append("Draft/MTP file found beside the weights — speculative decoding "
                         "enabled (--model-draft --spec-draft-n-max 16).")
    return {
        "preset": preset, "ctx": ctx, "ngl": ngl, "threads": phys_threads,
        "fa": "on", "ctk": ctk, "ctv": ctv, "parallel": parallel,
        "batch": 2048, "ubatch": 512, "ncmoe": ncmoe, "extra_args": "",
        "draft": draft, "draft_max": 16, "jinja": "on",
        "fit": fit, "notes": notes,
    }

_igpu_cache = {"checked": 0.0, "tag": None, "free": 0}

def igpu_device(refresh=False):
    """Resolve the 780M iGPU's Vulkan device tag + free MiB via llama-server --list-devices."""
    now = time.time()
    if not refresh and _igpu_cache["tag"] and now - _igpu_cache["checked"] < 30:
        return _igpu_cache["tag"], _igpu_cache["free"]
    tag, free = None, 0
    try:
        out = subprocess.run([CFG["server_binary"], "--list-devices"],
                             capture_output=True, text=True, timeout=20).stdout
        for ln in out.splitlines():
            m = re.match(r"\s*(Vulkan\d+):", ln)
            if not m:
                continue
            mi = re.search(r"\((\d+) MiB, (\d+) MiB free\)", ln)
            if ("780M" in ln or "PHOENIX" in ln.upper()) and mi:
                tag, free = m.group(1), int(mi.group(2))
                break
    except Exception:
        pass
    _igpu_cache.update(checked=now, tag=tag, free=free)
    return tag, free

# llama.cpp counter names differ between builds, so match the family rather than one
# suffix, and record what a build actually exposed: an unrecognised counter then shows up
# in /api/server/telemetry's metric_keys instead of needing a hand scrape of /metrics.
_METRIC_TOK_TOTAL_RE = re.compile(r"^(?:llama[:_])?tokens_(predicted|prompted)_total$")
_METRIC_KEYS: dict = {}    # port -> counter names that build emitted (first scrape wins)

_SECRET_ARG_RE = re.compile(r"(--api-key[ =])(\S+)")

def _redact_cmd(text: str) -> str:
    """Mask launch secrets before a command string reaches the UI, the log buffer, or the
    state file. The real argv still carries the key: on Linux /proc/<pid>/cmdline is
    world-readable, so this only stops the panel from re-publishing it. Nothing parses
    these strings, so masking is safe at every exposure point."""
    return _SECRET_ARG_RE.sub(r"\1***", text)

import router_mode   # noqa: E402  F3 router mode (multi-model llama-server)

class ServerManager:
    def __init__(self):
        self.proc = None
        self.info = {}     # alias, model, port, preset, started_at, pid, extra, ctx, cmd
        self.logbuf = deque(maxlen=600)
        self.last_active = time.time()
        self.last_tok_s = 0.0
        self.last_prompt_s = 0.0
        self.last_exit = None   # {rc, ts, model, tail} of the last exit the panel didn't ask for
        self._log_gen = 0       # bumps per launch so an old log follower stops
        self._idle_tok = None   # token counters at the last watchdog tick
        self._load_state()
        threading.Thread(target=self._idle_watchdog, daemon=True).start()

    def touch(self):
        self.last_active = time.time()

    def _idle_tick(self):
        mins = int(CFG.get("idle_unload_min", 0) or 0)
        if mins <= 0 or not self.info:
            self._idle_tok = None
            return
        if self.info.get("mode") == "router":   # the router unloads models itself (LRU)
            return
        if self.info.get("external"):   # another build's server: only an explicit Stop ends it
            return
        st = self.status()
        if not st.get("running"):
            return
        # Agents talk to :883x directly, bypassing the panel's touch(); the server's own
        # token counters are the only sign of that traffic.
        tel = self.telemetry(st["port"])
        tok = int(tel.get("tokens_predicted_total") or 0) + int(tel.get("tokens_prompted_total") or 0)
        if self._idle_tok is not None and tok > self._idle_tok:
            self.touch()
        self._idle_tok = tok
        if time.time() - self.last_active < mins * 60:
            return
        # Don't unload if a slot is currently processing
        if tel.get("active_slots", 0) > 0:
            self.touch()
            return
        with ENGINE_LOCK:
            # Re-check under the lock: a start/stop may have run since the probe above.
            if not self.info or self.info.get("pid") != st.get("pid") \
                    or time.time() - self.last_active < mins * 60:
                return
            self.log(f"idle watchdog: unloading {st.get('alias')} after {mins}m of inactivity")
            self.stop()

    def _idle_watchdog(self):
        while True:
            time.sleep(15)
            try:
                self._idle_tick()
            except Exception:
                pass

    def _load_state(self):
        if STATE_PATH.exists():
            try:
                st = json.loads(STATE_PATH.read_text())
                pid, port = st.get("pid"), st.get("port")
                if pid and "boot_id" in st and not _identity_ok(st, st.get("cmd_marker") or ""):
                    self.log("discarding stale state: pid %s is not the server that wrote it" % pid)
                    STATE_PATH.unlink(missing_ok=True)
                elif pid and port and self._health(port, timeout=1.0):
                    self.proc = None
                    self.info = {**st, "adopted": True}
                    self.last_active = time.time()
                    self.log("adopted running server pid=%s port=%s" % (pid, port))
                    self._follow_adopted()
                elif pid and not _pid_alive(pid):
                    self.log("discarding stale state: pid %s is gone" % pid)
                    STATE_PATH.unlink(missing_ok=True)
            except Exception:
                pass

    def _follow_adopted(self):
        """After a panel restart, keep the adopted server's log flowing into logbuf."""
        lp = self.info.get("log")
        if not lp or not Path(lp).exists():
            return
        # Replay the recent tail (logbuf is bounded), then keep following from there.
        self._start_follower(Path(lp), max(0, os.path.getsize(lp) - 65536), None, self.info.get("pid"))

    def _start_follower(self, path: Path, offset: int, proc, pid):
        self._log_gen += 1
        gen = self._log_gen
        alive = (lambda: proc.poll() is None) if proc is not None else (lambda: _pid_alive(pid))
        threading.Thread(target=_follow_engine_log, daemon=True,
                         args=(path, offset, self._ingest_line,
                               lambda: self._log_gen == gen and alive())).start()

    @staticmethod
    def _discover_running():
        """Find every running llama-server process via /proc; parse model, port, preset.
        A process counts if it is the configured server binary, or if it is some other
        llama-server build listening on a llama port (port_base or the optional
        llama_port setting), e.g. a systemd unit started from another llama.cpp
        build. Never Avalon's port or Avalon's build: Avalon's fork is also named
        llama-server, and adopting it here let llama.cpp Stop kill Avalon."""
        if not Path(_PROC_ROOT).is_dir():
            return []
        want_bin = os.path.realpath(str(CFG.get("server_binary") or BIN))
        avalon_bin = os.path.realpath(AVALON_BIN)
        llama_ports = _llama_ports()
        clk = os.sysconf("SC_CLK_TCK") or 100
        btime = 0
        try:
            with open(os.path.join(_PROC_ROOT, "stat")) as f:
                for ln in f:
                    if ln.startswith("btime"):
                        btime = int(ln.split()[1]); break
        except OSError:
            pass
        out = []
        for pdir in Path(_PROC_ROOT).iterdir():
            if not pdir.name.isdigit():
                continue
            try:
                argv = [a.decode(errors="replace")
                        for a in pdir.joinpath("cmdline").read_bytes().split(b"\0") if a]
            except OSError:
                continue
            if not argv or os.path.basename(argv[0]) != "llama-server":
                continue
            model = port = mmproj = ngl = dev = None
            host = "127.0.0.1"
            ot = False
            i = 1
            while i < len(argv):
                a = argv[i]
                if a in ("-m", "--mmproj", "-ngl", "--device", "--host") and i + 1 < len(argv):
                    v = argv[i + 1]; i += 1
                    if a == "-m": model = v
                    elif a == "--mmproj": mmproj = v
                    elif a == "--device": dev = v
                    elif a == "--host": host = v
                    else: ngl = v
                elif a == "--port" and i + 1 < len(argv):
                    try: port = int(argv[i + 1])
                    except ValueError: pass
                    i += 1
                elif a == "-ot":
                    ot = True
                i += 1
            if not (model and port) or port == AVALON_PORT:
                continue
            try:
                exe = os.readlink(pdir / "exe").removesuffix(" (deleted)")
            except OSError:
                exe = ""
            a0 = argv[0] if os.path.isabs(argv[0]) else ""
            bins = {os.path.realpath(p) for p in (exe, a0) if p}
            external = False
            if want_bin not in bins:
                # Another llama.cpp build: only on a llama port, and never Avalon's build.
                if port not in llama_ports or avalon_bin in bins:
                    continue
                external = True
            if ot:
                preset = "moe-split"
            elif mmproj:
                preset = "vision"
            elif ngl not in (None, "0"):
                preset = "dense-gpu"
            else:
                preset = "external"
            if dev and dev == igpu_device()[0] and preset != "external":
                preset = "igpu-vision" if mmproj else "igpu-full"
            started_at = time.time()
            try:
                with open(pdir / "stat") as f:
                    starttime = float(f.read().split(")", 1)[1].split()[19])
                if btime:
                    started_at = btime + starttime / clk
            except Exception:
                pass
            out.append({"pid": int(pdir.name), "port": port, "model": model,
                        "alias": Path(model).stem, "preset": preset, "host": host,
                        "started_at": started_at, "external": external})
        return out

    def log(self, line):
        self.logbuf.append(f"[{time.strftime('%H:%M:%S')}] {_redact_cmd(line)}")

    @staticmethod
    def _health(port, timeout=1.5):
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=timeout)
            return r.status_code == 200
        except Exception:
            return False

    def telemetry(self, port=None, api_key: str = "") -> dict:
        """Fetch live slots & metrics from a running llama-server."""
        if port is None:
            st = self.status()
            if not st.get("running") or not st.get("ready"):
                return {"ready": False}
            port = st["port"]
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # F3 router mode: the router proxies /slots and /metrics to one child, named by ?model=
        rmodel = router_mode.model_for(port)
        params = {"model": rmodel} if rmodel else None
        out = {
            "ready": True, "port": port,
            "active_slots": 0, "total_slots": 0,
            "kv_used_tokens": 0, "kv_total_tokens": 0, "kv_pct": 0.0,
            "tok_s": round(self.last_tok_s, 1),
            "prompt_s": round(self.last_prompt_s, 1),
            "requests_processing": 0, "requests_deferred": 0,
            "tokens_predicted_total": 0, "tokens_prompted_total": 0,
            "metric_keys": list(_METRIC_KEYS.get(port, [])),
            "slots": [],
        }
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/slots", headers=headers, params=params, timeout=1.2)
            if r.status_code == 200 and isinstance(r.json(), list):
                slots = r.json()
                out["total_slots"] = len(slots)
                used_tok = 0
                tot_tok = 0
                slim = []
                for s in slots:
                    proc = bool(s.get("is_processing") or s.get("state", 0) != 0)
                    if proc:
                        out["active_slots"] += 1
                    n_ctx = int(s.get("n_ctx") or 0)
                    # Different llama.cpp builds report KV position in n_past or next_token[0].n_decoded
                    nt = s.get("next_token")
                    if isinstance(nt, list) and nt:
                        nt = nt[0]
                    n_past = int(s.get("n_past") or (nt.get("n_decoded", 0) if isinstance(nt, dict) else 0) or 0)
                    used_tok += max(0, n_past)
                    tot_tok += max(0, n_ctx)
                    slim.append({
                        "id": s.get("id", 0),
                        "busy": proc,
                        "n_ctx": n_ctx,
                        "n_past": max(0, n_past),
                    })
                out["slots"] = slim
                out["kv_used_tokens"] = used_tok
                out["kv_total_tokens"] = tot_tok
                if tot_tok > 0:
                    out["kv_pct"] = round(100.0 * used_tok / tot_tok, 1)
        except Exception:
            pass
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/metrics", headers=headers, params=params, timeout=1.2)
            if r.status_code == 200:
                seen = set()
                for ln in r.text.splitlines():
                    if ln.startswith("#") or not ln.strip():
                        continue
                    parts = ln.split()
                    if len(parts) < 2:
                        continue
                    k, v = parts[0], parts[-1]
                    try:
                        fv = float(v)
                    except ValueError:
                        continue
                    if k.startswith("llama") or "token" in k:
                        seen.add(k)
                    tok_total = _METRIC_TOK_TOTAL_RE.match(k)
                    if "predicted_seconds_total" in k or k.endswith("predicted_tokens_seconds"):
                        if fv > 0:
                            out["tok_s"] = round(fv, 1)
                            self.last_tok_s = fv
                    elif "prompted_seconds_total" in k or "prompt_tokens_seconds" in k:
                        if fv > 0:
                            out["prompt_s"] = round(fv, 1)
                            self.last_prompt_s = fv
                    elif tok_total:
                        if tok_total.group(1) == "predicted":
                            out["tokens_predicted_total"] = int(fv)
                        else:
                            out["tokens_prompted_total"] = int(fv)
                    elif "kv_cache_usage_ratio" in k:
                        out["kv_pct"] = max(out["kv_pct"], round(fv * 100.0, 1))
                    elif "requests_processing" in k:
                        out["requests_processing"] = int(fv)
                    elif "requests_deferred" in k:
                        out["requests_deferred"] = int(fv)
                if seen:
                    _METRIC_KEYS[port] = sorted(seen)[:80]
                out["metric_keys"] = _METRIC_KEYS.get(port, [])
        except Exception:
            pass
        if out["active_slots"] > 0 or out["requests_processing"] > 0:
            self.touch()
        out["running"] = True
        out["gen_tps"] = out["tok_s"]
        out["prompt_tps"] = out["prompt_s"]
        out["kv_used"] = out["kv_used_tokens"]
        out["kv_max"] = out["kv_total_tokens"]
        out["slots_busy"] = out["active_slots"]
        out["slots_total"] = out["total_slots"]
        return out

    def status(self):
        i = self.info
        idle_min = int(CFG.get("idle_unload_min", 0) or 0)
        if i:
            pid = i.get("pid")
            alive = (self.proc and self.proc.poll() is None) or _pid_alive(pid)
            if alive:
                idle_sec = int(max(0, time.time() - self.last_active))
                return router_mode.annotate_status(i, {
                    "running": True, "pid": pid, "alias": i.get("alias"), "model": i.get("model"),
                    "port": i.get("port"), "preset": i.get("preset"), "ctx": i.get("ctx"),
                    "host": i.get("host") or _host_from_cmd(i.get("cmd", "")),
                    "configured_host": model_server_host(),
                    "cmd": i.get("cmd", ""),
                    "uptime": int(time.time() - i.get("started_at", time.time())),
                    "idle_sec": idle_sec,
                    "idle_unload_in": max(0, idle_min * 60 - idle_sec) if idle_min > 0 else None,
                    "idle_unload_min": idle_min,
                    "idle_remaining_s": max(0, idle_min * 60 - idle_sec) if idle_min > 0 else None,
                    "ready": self._health(i["port"], timeout=1.0), "adopted": i.get("adopted", False),
                })
            self.log("server pid %s exited" % pid)
            self._record_exit(i)
            self.info = {}
            STATE_PATH.unlink(missing_ok=True)
            i = {}
        # Nothing tracked: reflect any llama-server actually running on this host.
        for cand in self._discover_running():
            if self._health(cand["port"], timeout=1.0):
                self.proc = None
                self.info = {"pid": cand["pid"], "port": cand["port"],
                             "alias": cand["alias"], "model": cand["model"],
                             "preset": cand["preset"], "host": cand.get("host", "127.0.0.1"),
                             "started_at": cand["started_at"],
                             "adopted": True}
                if cand.get("external"):
                    # Started outside the panel from another build: only an explicit Stop
                    # ends it (the idle watchdog leaves it alone).
                    self.info["external"] = True
                self.last_active = time.time()
                self._save_state()
                self.log("adopted running server pid=%s port=%s model=%s (discovered)"
                         % (cand["pid"], cand["port"], cand["alias"]))
                i = self.info
                break
        if not i:
            out = {"running": False, "configured_host": model_server_host()}
            if self.last_exit:
                out["last_exit"] = self.last_exit
            return out
        idle_sec = int(max(0, time.time() - self.last_active))
        return router_mode.annotate_status(i, {
            "running": True, "pid": i.get("pid"), "alias": i.get("alias"), "model": i.get("model"),
            "port": i.get("port"), "preset": i.get("preset"), "ctx": i.get("ctx"),
            "host": i.get("host") or _host_from_cmd(i.get("cmd", "")),
            "configured_host": model_server_host(),
            "cmd": i.get("cmd", ""),
            "uptime": int(time.time() - i.get("started_at", time.time())),
            "idle_sec": idle_sec,
            "idle_unload_in": max(0, idle_min * 60 - idle_sec) if idle_min > 0 else None,
            "idle_unload_min": idle_min,
            "idle_remaining_s": max(0, idle_min * 60 - idle_sec) if idle_min > 0 else None,
            "ready": self._health(i["port"], timeout=1.0), "adopted": i.get("adopted", False),
        })

    def build_args(self, model: str, preset: str = "auto", extra_args: str = "",
                   ctx: int | None = None, ngl: int | None = None, threads: int | None = None,
                   fa: str = "auto", ctk: str = "", ctv: str = "", parallel: int | None = None,
                   batch: int | None = None, ubatch: int | None = None,
                   ncmoe: int | None = None, mlock: bool = False, no_mmap: bool = False,
                   draft: str = "", draft_max: int = 16, draft_min: int = 0,
                   ot: str = "", tensor_split: str = "", tbatch: int | None = None,
                   keep: int | None = None, jinja: str = "on",
                   port: int | None = None, host: str | None = None, knobs: dict | None = None, rpc: str | bool = ""):
        mp = Path(model)
        meta = next((m for m in scan_models()["models"] if m["path"] == model), None)
        igpu = preset.startswith("igpu")
        dev = None
        if igpu:
            dev, free_mib = igpu_device()
            if not dev:
                raise HTTPException(400, "iGPU (AMD 780M) not found via llama-server --list-devices — Vulkan backend missing?")
            if free_mib and mp.stat().st_size + 4*1024*1024*1024 > free_mib*1024*1024:
                raise HTTPException(400,
                    f"model ({human_size(mp.stat().st_size)}) does not fully fit in iGPU memory "
                    f"({free_mib} MiB free, KV needs headroom) — use a dGPU preset instead")
        if preset in ("auto", ""):
            preset = "moe-split" if (meta and meta["moe"]) else ("vision" if (meta and meta["vl"] and find_mmproj(model)) else "dense-gpu")

        preset_defaults = {
            "dense-gpu": {"ngl": 99, "t": 8, "ot": None},
            "moe-split": {"ngl": 99, "t": 16, "ot": ".ffn_.*_exps.=CPU"},
            "vision":    {"ngl": 12, "t": 8, "ot": None},
            "cpu-only":  {"ngl": 0,  "t": max(4, (os.cpu_count() or 8)), "ot": None},
        }
        if igpu:
            preset_defaults["igpu-full"] = {"ngl": 99, "t": 8, "ot": None, "dev": dev}
            preset_defaults["igpu-vision"] = {"ngl": 99, "t": 8, "ot": None, "dev": dev}
        if preset not in preset_defaults:
            raise HTTPException(400, f"unknown preset {preset}")
        pd = preset_defaults[preset]
        eff_ctx = int(ctx or CFG.get("ctx", 8192) or 8192)
        eff_ngl = pd["ngl"] if ngl is None else int(ngl)
        # The UI's -t field is labelled "0 = auto", so 0 means "use the preset default".
        eff_t = int(threads) if threads else pd["t"]

        binary = CFG.get("server_binary", BIN)
        caps = bin_caps(binary)
        eff_host = _normalize_model_host(host) if host is not None else model_server_host()

        args = [binary, "-m", model, "--host", eff_host,
                "-c", str(eff_ctx), "--alias", mp.stem,
                "-ngl", str(eff_ngl), "-t", str(eff_t)]
        if jinja in ("on", "auto") and caps.get("jinja"):
            args += ["--jinja"]
        if pd.get("dev"):
            args += ["--device", pd["dev"]]
        # -ot: an explicit override wins over the preset default; the preset's own expert
        # split stays in play only when the user left the field blank and isn't using ncmoe.
        ot_val = [t for t in re.split(r"\s+", (ot or "").strip()) if t]
        if ot_val and caps.get("ot"):
            args += ["-ot"] + ot_val
        elif pd.get("ot") and not (ncmoe and ncmoe > 0) and caps.get("ot"):
            args += ["-ot", pd["ot"]]
        if ncmoe and int(ncmoe) > 0 and caps.get("ncmoe"):
            args += ["--n-cpu-moe", str(int(ncmoe))]
        if fa and fa in ("on", "off"):
            if caps.get("fa_value"):
                args += ["-fa", fa]
            elif fa == "on":
                args += ["-fa"]
        if ctk and ctk != "f16" and caps.get("ctk"):
            args += ["-ctk", ctk]
        if ctv and ctv != "f16" and caps.get("ctk"):
            args += ["-ctv", ctv]
        if parallel and int(parallel) > 1 and caps.get("parallel"):
            args += ["--parallel", str(int(parallel))]
        if batch and int(batch) > 0:
            args += ["-b", str(int(batch))]
        if ubatch and int(ubatch) > 0:
            args += ["-ub", str(int(ubatch))]
        # llama.cpp takes these as repeatable/positional argv values, so "0 1" or "0,1"
        # must be split into separate args rather than passed as one string.
        ts_vals = [t for t in re.split(r"[,\s]+", tensor_split.strip()) if t] if tensor_split else []
        if ts_vals and caps.get("tensor_split"):
            args += ["--tensor-split"] + ts_vals
        if tbatch and int(tbatch) > 0 and caps.get("tbatch"):
            args += ["--threads-batch", str(int(tbatch))]
        if keep and int(keep) > 0 and caps.get("keep"):
            args += ["--keep", str(int(keep))]
        if mlock and caps.get("mlock"):
            args += ["--mlock"]
        if no_mmap and caps.get("no_mmap"):
            args += ["--no-mmap"]
        if caps.get("metrics"):
            args += ["--metrics"]
        # Speculative decoding: an MTP shared-expert or classic draft file beside the weights.
        # Only emitted when the binary actually advertises a draft flag (--model-draft or the
        # newer --spec-type), so an old build never gets a flag it rejects.
        if draft and draft.strip():
            dp = Path(draft.strip()).expanduser()
            if not dp.exists():
                raise HTTPException(400, f"draft model not found: {dp}")
            if caps.get("draft"):
                args += ["--model-draft", str(dp)]
                if caps.get("spec_draft_n_max"):
                    args += ["--spec-draft-n-max", str(max(1, int(draft_max)))]
                    if caps.get("spec_draft_n_min"):
                        args += ["--spec-draft-n-min", str(max(0, int(draft_min)))]
                elif caps.get("draft_max"):
                    args += ["--draft-max", str(max(1, int(draft_max))),
                             "--draft-min", str(max(0, int(draft_min)))]
        mm = find_mmproj(model)
        if preset in ("vision", "igpu-vision") and not mm:
            raise HTTPException(400, "vision preset needs an mmproj file next to the model")
        if mm:
            args += ["--mmproj", mm]
        args += launch_knobs.extra_args({"draft": draft, "knobs": knobs or {}},
                                        launch_knobs.knob_caps(binary, caps))
        if extra_args:
            args += extra_args.split()
        if rpc is True:   # saved profiles / launch_opts keep the checkbox; resolve hosts now
            rpc = remote_engines.rpc_endpoints()
        args += remote_engines.rpc_args(rpc if isinstance(rpc, str) else "", caps)   # EXPERIMENTAL (F4)
        if port is not None:
            args += ["--port", str(port)]
        return args, preset, eff_ctx

    @_engine_locked
    def start(self, model, preset="auto", extra_args="", ctx=None, ngl=None, threads=None,
              fa="auto", ctk="", ctv="", parallel=None, batch=None, ubatch=None,
              ncmoe=None, mlock=False, no_mmap=False, draft="", draft_max=16, draft_min=0,
              ot="", tensor_split="", tbatch=None, keep=None, jinja="on", save_profile=True,
              knobs=None, router=False, rpc=""):
        opt = globals().get("OPT_AGENT")
        if opt is not None and getattr(opt, "thermal_lockout", False):
            raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
        if router:   # F3: llama-server --models-preset instead of -m
            return self._start_router(model, save_profile, dict(
                preset=preset, extra_args=extra_args, ctx=ctx, ngl=ngl, threads=threads, fa=fa,
                ctk=ctk, ctv=ctv, parallel=parallel, batch=batch, ubatch=ubatch, ncmoe=ncmoe,
                mlock=mlock, no_mmap=no_mmap, draft=draft, draft_max=draft_max,
                draft_min=draft_min, ot=ot, tensor_split=tensor_split, tbatch=tbatch, keep=keep,
                jinja=jinja, knobs=knobs))
        if preset not in ("cpu-only",) and not str(preset).startswith("igpu"):
            busy = _gpu_busy("llama")
            if busy:
                raise HTTPException(409, f"Stop {busy} first — this model needs its GPU VRAM.")
        if self.status()["running"]:
            self.stop()
        if self.proc is not None and self.proc.poll() is None:
            _stop_popen(self.proc)   # never orphan a child the panel still owns
        self.proc = None
        mp = Path(model)
        if not mp.exists():
            raise HTTPException(404, f"model not found: {model}")
        base_port = int(CFG.get("port_base", 8830) or 8830)
        ports = list(range(base_port, base_port + 10))
        for port in ports:
            if not self._port_busy(port):
                break
        else:
            raise HTTPException(500, "no free child port")
        args, resolved_preset, eff_ctx = self.build_args(
            model, preset=preset, extra_args=extra_args, ctx=ctx, ngl=ngl, threads=threads,
            fa=fa, ctk=ctk, ctv=ctv, parallel=parallel, batch=batch, ubatch=ubatch,
            ncmoe=ncmoe, mlock=mlock, no_mmap=no_mmap, draft=draft, draft_max=draft_max,
            draft_min=draft_min, ot=ot, tensor_split=tensor_split, tbatch=tbatch, keep=keep,
            jinja=jinja, port=port, knobs=knobs, rpc=rpc,
        )
        if save_profile:
            profs = _read_json(LAUNCH_PROFILES_PATH, {})
            profs[model] = {
                "preset": preset, "ctx": eff_ctx, "ngl": ngl, "threads": threads,
                "fa": fa, "ctk": ctk, "ctv": ctv, "parallel": parallel,
                "batch": batch, "ubatch": ubatch, "ncmoe": ncmoe,
                "mlock": mlock, "no_mmap": no_mmap, "extra_args": extra_args,
                "draft": draft, "draft_max": draft_max, "draft_min": draft_min,
                "ot": ot, "tensor_split": tensor_split, "tbatch": tbatch, "keep": keep,
                "jinja": jinja, "knobs": knobs or {}, "rpc": bool(rpc),
                "updated_at": time.time(),
            }
            _write_json(LAUNCH_PROFILES_PATH, profs)
        # Track recent launches in model-meta
        mmeta = _read_json(MODEL_META_PATH, {"pins": [], "recents": {}})
        mmeta.setdefault("recents", {})[model] = time.time()
        _write_json(MODEL_META_PATH, mmeta)

        cmd_str = shlex.join(args)
        self.log("starting: " + cmd_str)
        log_fh = _open_engine_log(LLAMA_LOG_PATH)
        try:
            self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log_fh,
                                         stderr=subprocess.STDOUT, start_new_session=True)
        except FileNotFoundError:
            raise HTTPException(503, f"llama-server binary not found at {args[0]} — check Settings")
        finally:
            log_fh.close()
        self.last_exit = None
        self._idle_tok = None
        self.last_active = time.time()
        self.last_tok_s = 0.0
        self.last_prompt_s = 0.0
        self._start_follower(LLAMA_LOG_PATH, 0, self.proc, self.proc.pid)
        eff_host = _host_from_cmd(cmd_str)
        launch_opts = {
            "preset": preset, "extra_args": extra_args, "ctx": eff_ctx, "ngl": ngl,
            "threads": threads, "fa": fa, "ctk": ctk, "ctv": ctv, "parallel": parallel,
            "batch": batch, "ubatch": ubatch, "ncmoe": ncmoe, "mlock": mlock,
            "no_mmap": no_mmap, "draft": draft, "draft_max": draft_max,
            "draft_min": draft_min, "ot": ot, "tensor_split": tensor_split,
            "tbatch": tbatch, "keep": keep, "jinja": jinja, "knobs": knobs or {},
            "rpc": bool(rpc),
        }
        self.info = {"pid": self.proc.pid, "port": port, "alias": mp.stem, "model": model,
                     "preset": resolved_preset, "ctx": eff_ctx, "host": eff_host,
                     "cmd": _redact_cmd(cmd_str), "launch_opts": launch_opts,
                     "log": str(LLAMA_LOG_PATH),
                     "started_at": time.time(), "adopted": False}
        self._save_state()
        return self.status()

    @_engine_locked
    def _start_router(self, model: str = "", save_profile: bool = True, opts: dict | None = None):
        """Router mode launch (F3): same lock, GPU and thermal guards as start(); `model`, if
        given, gets its profile saved and load-on-startup in the generated preset."""
        opt = globals().get("OPT_AGENT")
        if opt is not None and getattr(opt, "thermal_lockout", False):
            raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
        busy = _gpu_busy("llama")
        if busy:
            raise HTTPException(409, f"Stop {busy} first — this model needs its GPU VRAM.")
        if model and not Path(model).exists():
            raise HTTPException(404, f"model not found: {model}")
        if self.status()["running"]:
            self.stop()
        if self.proc is not None and self.proc.poll() is None:
            _stop_popen(self.proc)
        self.proc = None
        if model:
            if save_profile and opts:
                profs = _read_json(LAUNCH_PROFILES_PATH, {})
                profs[model] = {**opts, "updated_at": time.time()}
                _write_json(LAUNCH_PROFILES_PATH, profs)
            mmeta = _read_json(MODEL_META_PATH, {"pins": [], "recents": {}})
            mmeta.setdefault("recents", {})[model] = time.time()
            _write_json(MODEL_META_PATH, mmeta)
        base_port = int(CFG.get("port_base", 8830) or 8830)
        port = next((p for p in range(base_port, base_port + 10) if not self._port_busy(p)), None)
        if port is None:
            raise HTTPException(500, "no free child port")
        binary = CFG.get("server_binary", BIN)
        args = router_mode.prepare_launch(binary, port, model_server_host(), model)
        cmd_str = shlex.join(args)
        self.log("starting router: " + cmd_str)
        log_fh = _open_engine_log(LLAMA_LOG_PATH)
        try:
            self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log_fh,
                                         stderr=subprocess.STDOUT, start_new_session=True)
        except FileNotFoundError:
            raise HTTPException(503, f"llama-server binary not found at {args[0]} — check Settings")
        finally:
            log_fh.close()
        self.last_exit = None
        self._idle_tok = None
        self.last_active = time.time()
        self.last_tok_s = self.last_prompt_s = 0.0
        self._start_follower(LLAMA_LOG_PATH, 0, self.proc, self.proc.pid)
        self.info = {"pid": self.proc.pid, "port": port, "alias": "router", "model": "",
                     "mode": "router", "preset": "router", "ctx": None,
                     "preset_file": str(router_mode.preset_path()),
                     "host": _host_from_cmd(cmd_str), "cmd": _redact_cmd(cmd_str),
                     "log": str(LLAMA_LOG_PATH), "started_at": time.time(), "adopted": False}
        self._save_state()
        return self.status()

    @_engine_locked
    def restart(self):
        if self.info.get("mode") == "router":
            self.stop()
            return {"restarted": True, "status": self.start("", router=True)}
        st = self.status()
        if not st.get("running") or not st.get("model"):
            return {"restarted": False, "reason": "not running"}
        model = st["model"]
        if not Path(model).exists():
            return {"restarted": False, "reason": f"model not found: {model}"}
        opts = dict(self.info.get("launch_opts") or {})
        if not opts:
            profs = _read_json(LAUNCH_PROFILES_PATH, {})
            saved = profs.get(model) or {}
            opts = {k: saved[k] for k in (
                "preset", "extra_args", "ctx", "ngl", "threads", "fa", "ctk", "ctv",
                "parallel", "batch", "ubatch", "ncmoe", "mlock", "no_mmap", "draft",
                "draft_max", "draft_min", "ot", "tensor_split", "tbatch", "keep", "jinja", "knobs", "rpc",
            ) if k in saved}
            if "preset" not in opts and st.get("preset") and st["preset"] != "external":
                opts["preset"] = st["preset"]
        self.stop()
        new_st = self.start(model, save_profile=False, **opts)
        return {"restarted": True, "status": new_st}

    @staticmethod
    def _port_busy(port):
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) == 0

    def _ingest_line(self, line):
        s = _redact_cmd(line.rstrip())
        self.logbuf.append(s)
        # Parse tok/s from llama-server log lines when /metrics isn't scraped yet
        # llama.cpp prints "( 2.00 ms per token, 42.50 tokens per second)"
        m = re.search(r"eval time\s*=.*?[(,]\s*([0-9.]+)\s*tokens per second\)", s)
        if m:
            try:
                v = float(m.group(1))
                if "prompt eval" in s:
                    self.last_prompt_s = v
                else:
                    self.last_tok_s = v
            except ValueError:
                pass

    def _record_exit(self, i: dict):
        """Remember why a tracked server went away (crash during load, OOM, ...) for the UI.
        Panel-initiated stops never land here as a 'last_exit'."""
        pid = i.get("pid")
        if not pid or pid == getattr(self, "_stop_pid", None):
            return
        rc = None
        if self.proc is not None and self.proc.pid == pid:
            rc = self.proc.returncode
        if pid in _REAPED:
            rc = _REAPED[pid] if _REAPED[pid] is not None else rc
        lp = i.get("log")
        lines = _tail_file_lines(Path(lp), 200) if lp and Path(lp).exists() else list(self.logbuf)
        self.last_exit = {"rc": rc, "ts": time.time(), "model": i.get("model") or "",
                          "tail": _exit_tail(lines)}

    @_engine_locked
    def stop(self):
        i = self.info
        if not i:
            return {"stopped": False}
        pid = i.get("pid")
        self._stop_pid = pid
        self.last_exit = None
        if self.proc is not None and pid == self.proc.pid:
            _stop_popen(self.proc)
        if pid and _pid_alive(pid):
            try: os.kill(pid, signal.SIGTERM)
            except ProcessLookupError: pass
            except PermissionError:
                # Adopted server owned by another user: stop tracking it rather than
                # failing the request, so the panel never believes it owns the process.
                self.log(f"pid {pid} is owned by another user — cannot signal it")
                self.proc, self.info = None, {}
                STATE_PATH.unlink(missing_ok=True)
                raise HTTPException(403, f"pid {pid} is owned by another user; stop it outside the panel")
            for _ in range(50):
                if not _pid_alive(pid): break
                time.sleep(0.1)
            else:
                try: os.kill(pid, signal.SIGKILL)
                except ProcessLookupError: pass
                except PermissionError:
                    self.log(f"pid {pid} survived SIGTERM and cannot be SIGKILLed (foreign owner)")
            _reap(pid)
        self.log(f"stopped {i.get('alias')} (pid {pid})")
        self.proc, self.info = None, {}
        self.last_exit = None
        STATE_PATH.unlink(missing_ok=True)
        return {"stopped": True}

    def _save_state(self):
        st = dict(self.info)
        if st.get("pid") and "boot_id" not in st:
            st.update(_proc_identity(st["pid"], os.path.basename(str(CFG.get("server_binary") or BIN))))
            if st.get("starttime"):
                self.info.update({k: st[k] for k in ("boot_id", "starttime", "cmd_marker")})
            else:   # no /proc: nothing to verify against later
                for k in ("boot_id", "starttime", "cmd_marker"):
                    st.pop(k, None)
        _atomic_write(STATE_PATH, json.dumps(st))

MGR = ServerManager()

# ---------------------------------------------------------------- avalon
AVALON_BIN = str(HOME / "avalon/build/bin/llama-server")

# ---------------------------------------------------------------- avalon target detection
# The Avalon tab runs one Flash-Next pack. Which pack is resolved automatically:
# newest complete Flash-Next GGUF (split packs must have all shards) in the model
# dirs, so a fresh download enters the tab on its own. avalon_model / avalon_draft
# in config.json pin a specific pack and skip detection.
_AVALON_TTL = 60.0
_AVALON_FLASH_NEXT_RE = re.compile(r"flash[-_.]?next", re.I)
_avalon_cache: dict = {"at": 0.0, "target": None}

def _avalon_target_invalidate():
    _avalon_cache["at"] = 0.0

def _avalon_scan() -> list:
    """All complete Flash-Next packs in the model dirs, newest first.
    Complete = split packs have every -of-N shard; partial packs are invisible."""
    groups: dict = {}  # (dir, base) -> pack accumulator
    for d in CFG["model_dirs"]:
        p = Path(d).expanduser()
        if not p.is_dir():
            continue
        for f in sorted(p.rglob("*.gguf")):
            nl = f.name.lower()
            if "mmproj" in nl or nl.startswith("mtp-"):
                continue
            if not _AVALON_FLASH_NEXT_RE.search(f.name) and not _AVALON_FLASH_NEXT_RE.search(str(f.parent.name)):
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
    for g in groups.values():
        if g["shards"] != g["n"]:
            continue
        head = g["head"]
        drafts = sorted(d for d in head.parent.glob("mtp-*.gguf") if d.is_file())
        try:
            mmproj = find_mmproj(str(head))
        except Exception:
            mmproj = None
        out.append({
            "path": str(head), "base": SPLIT_RE.sub("", head.stem),
            "mtime": g["mtime"], "size": g["size"], "size_h": human_size(g["size"]),
            "shards": g["shards"],
            "draft": str(drafts[0]) if drafts else None, "mmproj": mmproj,
        })
    out.sort(key=lambda x: (x["mtime"], x["size"]), reverse=True)
    return out

def _avalon_target() -> dict:
    """Returns {'model': Path|None, 'draft': Path|None, 'mmproj': str|None, 'base': str}."""
    now = time.time()
    if _avalon_cache["at"] and now - _avalon_cache["at"] < _AVALON_TTL:
        return _avalon_cache["target"]
    tgt = {"model": None, "draft": None, "mmproj": None, "base": ""}
    pinned = CFG.get("avalon_model")
    if pinned:
        tgt["model"] = Path(pinned).expanduser()
        tgt["base"] = SPLIT_RE.sub("", tgt["model"].stem)
    else:
        packs = _avalon_scan()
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
        drafts = sorted(d for d in tgt["model"].parent.glob("mtp-*.gguf") if d.is_file())
        tgt["draft"] = drafts[0] if drafts else None
    if tgt["model"] and not tgt.get("mmproj"):
        try:
            tgt["mmproj"] = find_mmproj(str(tgt["model"]))
        except Exception:
            tgt["mmproj"] = None
    _avalon_cache["at"] = now
    _avalon_cache["target"] = tgt
    return tgt
AVALON_STATE_PATH = APP_DIR / "avalon-state.json"
AVALON_PORT = 8086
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

class AvalonManager:
    """Runs the Avalon llama-server (Qwen3.8-Flash-Next 125B) on port 8086."""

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
        out = {
            "running": True, "state": state,
            "pid": st.get("pid"), "profile": st.get("profile"), "port": AVALON_PORT,
            "host": st.get("host") or _host_from_cmd(st.get("cmd", "")),
            "uptime": int(time.time() - st.get("started_at", time.time())),
            "model": detail.get("model"), "max_context": detail.get("max_context"),
            "cmd": st.get("cmd", ""),
            "adopted": st.get("adopted", False),
        }
        if warn:
            out["gpu_warning"] = warn
        return out

    def build_args(self, profile: str, tune_override: dict | None = None, target: dict | None = None) -> list[str]:
        p = AVALON_PROFILES.get(profile) or AVALON_PROFILES["flagship"]
        tgt = target or _avalon_target()
        defs = dict(p.get("defaults", {}))
        saved_tune = (CFG.get("avalon_tune") or {}).get(profile, {})
        if saved_tune:
            defs.update({k: v for k, v in saved_tune.items() if v is not None})
        if tune_override:
            defs.update({k: v for k, v in tune_override.items() if v is not None})
        ctx = int(defs.get("ctx", 262144))
        batch = int(defs.get("batch", 9536))
        ubatch = int(defs.get("ubatch", batch))
        ctk = str(defs.get("ctk", "q8_0"))
        ctv = str(defs.get("ctv", "q4_0"))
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
    def start(self, profile: str, tune: dict | None = None):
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
            raise HTTPException(404, "no Flash-Next pack detected in the model dirs — finish a download first or set avalon_model in config.json.")
        if p["exclusive"]:
            busy = _gpu_busy("avalon")
            if busy:
                raise HTTPException(409, f"Stop {busy} first — Avalon needs its GPU VRAM.")
        if p["exclusive"] and not self.status().get("running") and self._gpu_conflict() is True:
            raise HTTPException(409, "Stop the llama.cpp server first — this profile needs its VRAM.")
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
        if tune:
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
        self.last_exit = None
        self._start_follower(AVALON_LOG_PATH, 0, self.proc, self.proc.pid)
        self.info = {"profile": profile, "pid": self.proc.pid, "cmd": _redact_cmd(cmd_str),
                     "host": _host_from_cmd(cmd_str), "model": str(tgt["model"]),
                     "log": str(AVALON_LOG_PATH),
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


def _tail_file_lines(path: Path, max_lines: int = 250, max_bytes: int = 131072) -> list[str]:
    """Read up to the last `max_lines` lines from `path` without loading huge logs."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            data = fh.read().decode("utf-8", errors="replace")
        lines = data.splitlines()
        return lines[-max_lines:]
    except OSError:
        return []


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
            "mtp": "--mtp" in args if isinstance(args, list) else ("--mtp" in args_str),
            "port": port,
            "host": str(raw.get("host") or "127.0.0.1"),
            "log": str(log_path),
            "sampling": raw.get("sampling") if isinstance(raw.get("sampling"), dict) else {},
            "reasoning_effort": raw.get("reasoning_effort"),
            "key_set": bool(key),
            "key_masked": _mask_secret(key),
            "dir_size_bytes": size_b,
            "dir_size_h": human_size(size_b) if size_b else "",
            "available": bool(exe) and exe_path.exists(),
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
                tel = parse_maya_log(_tail_file_lines(log_path, 200)) if (log_path and log_path.exists()) else parse_maya_log([])
                return {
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
            # Tracked process died and port is closed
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
        return {"running": False, "state": "stopped", "telemetry": parse_maya_log([])}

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
            raise HTTPException(409, "Another engine is holding GPU VRAM — stop it first.")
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

def _gpu_busy(except_engine: str = "") -> str | None:
    """Name of another engine currently holding the eGPU, else None. Every GPU start path
    (llama.cpp, Avalon, Maya, Strata) asks this same question so they refuse each other
    consistently. A llama.cpp server on a CPU or iGPU preset doesn't count."""
    if except_engine != "llama":
        m = MGR.status()
        pr = str(m.get("preset") or "")
        if m.get("running") and m.get("port") != AVALON_PORT and pr != "cpu-only" and not pr.startswith("igpu"):
            return "the llama.cpp server"
    if except_engine != "avalon" and SMGR.status().get("running"):
        return "Avalon"
    if except_engine != "maya" and MAYA.status(refresh=True).get("running"):
        return "Maya"
    if except_engine != "strata" and strata_status().get("running"):
        return "Strata"
    return None

# ---------------------------------------------------------------- vitals
_prev_cpu = None
_gpu_last = {"g": None, "ts": 0.0}

def _read_amdgpu(hp):
    dev = hp / "device"
    def rd(rel):
        last = None
        for _ in range(3):
            try:
                return (dev / rel).read_text().strip()
            except Exception as e:
                last = e; time.sleep(0.03)
        raise OSError(f"{rel}: {last}")
    g = dict(_gpu_last["g"]) if _gpu_last["g"] else {}
    vram_t, vram_u = int(rd("mem_info_vram_total")), int(rd("mem_info_vram_used"))
    if vram_t <= 0:
        raise OSError("no vram")
    g["total_mb"] = vram_t // 1048576
    # temps/fan/power/clocks live on the hwmon dir; util/mem_info on the device dir
    hw = lambda rel: (lambda f: f.read_text().strip())(hp / rel)
    failures = 0
    for key, rel, div in (("temp", "temp2_input", 1000), ("temp_mem", "temp3_input", 1000),
                          ("temp_edge", "temp1_input", 1000),
                          ("power_w", "power1_average", 1_000_000),
                          ("fan_rpm", "fan1_input", 1), ("sclk_mhz", "freq1_input", 1e6),
                          ("mclk_mhz", "freq2_input", 1e6)):
        try:
            val = int(hw(rel))
            g[key] = round(val / div) if div > 1 else val
        except Exception:
            failures += 1  # keep last-known for this field
    used_mb = vram_u // 1048576
    if failures >= 3 and used_mb < g.get("used_mb", used_mb) // 4:
        used_mb = g["used_mb"]  # asleep: VRAM counter resets; keep last-known usage
    g["used_mb"] = used_mb
    try:
        g["util"] = int(rd("gpu_busy_percent"))
    except Exception:
        pass
    if "temp" not in g:
        raise OSError("no base fields")
    return g

def _discrete_gpu_candidates():
    """Yield amdgpu hwmon paths for discrete GPUs; attrs may be EBUSY while the card sleeps."""
    for hp in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        try:
            nm = (hp / "name").read_text().strip()
        except FileNotFoundError:
            continue
        except Exception:
            nm = "amdgpu"  # asleep: assume candidate, let the read fail later
        if nm != "amdgpu":
            continue
        try:
            (hp / "fan1_input").read_text()
            yield hp                       # awake discrete GPU (has a fan)
        except FileNotFoundError:
            continue                       # iGPU: no fan attr at all
        except Exception:
            yield hp                       # asleep discrete GPU: attrs EBUSY

def _gpu_prime():
    import threading
    def work():
        while not _gpu_last["g"]:
            try:
                for hp in _discrete_gpu_candidates():
                    _gpu_last["g"] = _read_amdgpu(hp)
                    _gpu_last["ts"] = time.time()
                    return
            except Exception:
                pass
            time.sleep(15)  # sensors are EBUSY while the card sleeps; wait for it to wake
    threading.Thread(target=work, daemon=True).start()
_gpu_prime()

_VITALS_TTL = 1.0
_vitals_cache = {"ts": 0.0, "data": None}

def vitals(refresh: bool = False) -> dict:
    """Memoized vitals(): every miss forks nvidia-smi, and estimate_vram() runs per model,
    so without this a single /api/models page load forks one subprocess per model."""
    now = time.time()
    if not refresh and _vitals_cache["data"] is not None and now - _vitals_cache["ts"] < _VITALS_TTL:
        return _vitals_cache["data"]
    v = _vitals_now()
    _vitals_cache["ts"] = now
    _vitals_cache["data"] = v
    return v

def _vitals_now():
    global _prev_cpu, _gpu_last
    v = {}
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,memory.free,name",
                                       "--format=csv,noheader,nounits"], text=True, timeout=2)
        mu, mt, util, temp, mf, *name = [x.strip() for x in out.splitlines()[0].split(",")]
        v["gpu"] = {"used_mb": int(mu), "total_mb": int(mt), "util": int(util), "temp": int(temp),
                    "source": "nvidia-smi"}
        try:
            # memory.free excludes what the driver reserves, which memory.used does not count.
            v["gpu"]["free_mb"] = int(mf)
        except ValueError:
            v["gpu"]["free_mb"] = max(0, int(mt) - int(mu))
        if name and name[0]:
            v["gpu"]["name"] = ", ".join(name)
        # Per-process usage, so the fit estimator can tell the panel's own engine from
        # everything else holding VRAM (cached separately for a few seconds).
        procs = vram_budget.probe_compute_apps()
        if procs is not None:
            v["gpu"]["procs"] = procs
    except Exception:
        pass
    if "gpu" not in v:
        last_err = None
        for hp in _discrete_gpu_candidates():
            try:
                v["gpu"] = _read_amdgpu(hp)
                v["gpu"]["source"] = "amdgpu-sysfs"
                _gpu_last = {"g": v["gpu"], "ts": time.time()}
                break
            except Exception as e:
                last_err = e
        if "gpu" not in v and last_err is not None and _gpu_last["g"]:
            # card asleep (attrs EBUSY): serve last-known reading, flagged
            g = dict(_gpu_last["g"])
            g["stale"] = time.time() - _gpu_last["ts"] > 60
            v["gpu"] = g
    if Path("/proc/meminfo").exists():
        mi = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, val = line.partition(":")
            mi[k] = int(val.split()[0])
        total, avail = mi["MemTotal"], mi["MemAvailable"]
        v["mem"] = {"used_gb": round((total - avail) / 1048576, 1), "total_gb": round(total / 1048576, 1)}
    else:
        try:
            tot_b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip())
            vm_out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
            ps_m = re.search(r"page size of (\d+) bytes", vm_out)
            pg = int(ps_m.group(1)) if ps_m else 16384
            free_p = 0
            for k in ("Pages free", "Pages speculative"):
                m = re.search(rf"{k}:\s+(\d+)", vm_out)
                if m:
                    free_p += int(m.group(1))
            used_gb = max(0.5, (tot_b - free_p * pg) / (1024**3))
            v["mem"] = {"used_gb": round(used_gb, 1), "total_gb": round(tot_b / (1024**3), 1)}
        except Exception:
            v["mem"] = {"used_gb": 8.0, "total_gb": 16.0}
    if Path("/proc/stat").exists():
        cpu_now = Path("/proc/stat").read_text().splitlines()[0].split()[1:8]
        cur = list(map(int, cpu_now))
        if _prev_cpu:
            d = [c - p for c, p in zip(cur, _prev_cpu)]
            tot = sum(d)
            v["cpu"] = {"percent": round(100 * d[0] / tot) if tot else 0, "cores": os.cpu_count()}
        else:
            # first sample after start: no delta window yet — report honest idle
            v["cpu"] = {"percent": 0, "cores": os.cpu_count()}
        _prev_cpu = cur
    else:
        try:
            la = os.getloadavg()[0]
            cores = os.cpu_count() or 8
            v["cpu"] = {"percent": min(100, round(100 * la / cores)), "cores": cores}
        except Exception:
            v["cpu"] = {"percent": 0, "cores": os.cpu_count() or 8}
    for name, path in (("home", str(HOME)), ("root", "/")):
        try:
            u = shutil.disk_usage(path)
            v.setdefault("disk", {})[name] = {
                "used_gb": round(u.used / 2**30, 1),
                "total_gb": round(u.total / 2**30, 1),
                "free_gb": round(u.free / 2**30, 1),
            }
        except Exception:
            pass
    return v

# ---------------------------------------------------------------- hf search & pull
# ---------------------------------------------------------------- chat persistence
CHATS_DIR = APP_DIR / "chats"
_CID_RE = re.compile(r"^[0-9a-f]{8,64}$")

def _chat_file(cid: str) -> Path:
    if not _CID_RE.match(cid):
        raise HTTPException(400, "bad chat id")
    return CHATS_DIR / f"{cid}.json"

app = FastAPI(title="Inference Console")

# ---------------------------------------------------------------- auth (sudo password)
# Password is validated live against sudo (same credential as terminal sudo).
# Every failed check counts toward PAM faillock (deny=10, unlock=120s), so the
# web limiter below must trip first: 5 failures / 5 min per IP.
SESSION_COOKIE = "ic_sid"
SESSION_TTL = 7 * 24 * 3600
_sessions: dict = {}   # token -> expiry (unix time)
_fails: dict = {}      # ip -> deque(attempt unix times; reserved before sudo runs)
_sess_lock = threading.Lock()
# Login limiter. Attempts are reserved under _login_lock *before* sudo runs, so a burst of
# concurrent requests cannot all pass the check. On top of the per-IP cap, a global cap
# keeps every client together below PAM faillock's deny=10, and only one sudo check runs
# at a time.
_login_lock = threading.Lock()
_sudo_sem = threading.BoundedSemaphore(1)
_global_fails: deque = deque()
LOGIN_WINDOW = 900   # matches pam_faillock's default fail_interval
LOGIN_MAX_PER_IP = 5
LOGIN_MAX_GLOBAL = 8

SESSIONS_PATH = APP_DIR / "sessions.json"

def _load_sessions():
    """Sessions are memory-only, so an in-place restart would sign the operator out.
    Mirror them to a 0600 file and reload on boot; expired tokens are dropped."""
    now = time.time()
    raw = _read_json(SESSIONS_PATH, {})
    if not isinstance(raw, dict):
        return {}
    out = {}
    for tok, exp in raw.items():
        try:
            if float(exp) > now:
                out[str(tok)] = float(exp)
        except (TypeError, ValueError):
            continue
    return out

def _save_sessions():
    try:
        with _sess_lock:
            now = time.time()
            for k in [k for k, v in _sessions.items() if v <= now]:
                _sessions.pop(k, None)
            snap = dict(_sessions)
            _atomic_write(SESSIONS_PATH, json.dumps(snap), mode=0o600)
    except Exception as e:
        # a session mirror that cannot be written must not break sign-in
        print(f"sessions: could not persist ({e!r})", flush=True)

_sessions.update(_load_sessions())

# The UI lives in web/ next to this file: page shells in web/*.html, CSS and JS in
# web/static/. A shell names its assets as {{asset:NAME}} placeholders. HTML and LOGIN_HTML
# keep the old single-document form (assets inlined) for tests and tooling; INDEX_PAGE and
# LOGIN_PAGE are what the browser gets, with /static/NAME?v=<content hash> links.
WEB_DIR = Path(__file__).resolve().parent / "web"
STATIC_DIR = WEB_DIR / "static"
STATIC_ASSETS: dict = {}   # name -> (bytes, version), read once at import
_ASSET_TAG = re.compile(r'<link rel="stylesheet" href="\{\{asset:([\w.-]+\.css)\}\}">'
                        r'|<script src="\{\{asset:([\w.-]+\.js)\}\}"></script>')

def _static_asset(name: str):
    if name not in STATIC_ASSETS:
        data = (STATIC_DIR / name).read_bytes()
        STATIC_ASSETS[name] = (data, hashlib.sha256(data).hexdigest()[:12])
    return STATIC_ASSETS[name]

def _web_page(name: str):
    """(inlined document, served document) for the page shell web/<name>."""
    shell = (WEB_DIR / name).read_text(encoding="utf-8")
    def inline(m):
        text = _static_asset(m.group(1) or m.group(2))[0].decode("utf-8")
        return f"<style>\n{text}</style>" if m.group(1) else f"<script>\n{text}</script>"
    def link(m):
        a = m.group(1) or m.group(2)
        url = f"/static/{a}?v={_static_asset(a)[1]}"
        return f'<link rel="stylesheet" href="{url}">' if m.group(1) else f'<script src="{url}"></script>'
    return _ASSET_TAG.sub(inline, shell), _ASSET_TAG.sub(link, shell)

LOGIN_HTML, LOGIN_PAGE = _web_page("login.html")

def _sudo_ok(pw: str) -> bool:
    if not pw:
        # Under NOPASSWD sudo, `sudo -S -k -v` never reads stdin and exits 0 for any input,
        # so an empty password must never open the panel.
        return False
    if sys.platform == "darwin":
        # macOS sudo tries Touch ID first (pam_tid) and blocks until timeout instead of
        # reading stdin, so check the account password through PAM's chkpasswd service.
        try:
            import pam_check
            ok = pam_check.pam_authenticate(pw)
            if not ok:
                print("password auth failed (pam chkpasswd)", flush=True)
            return ok
        except Exception as e:
            print(f"pam auth error: {e!r}", flush=True)
            return False
    try:
        r = subprocess.run(["sudo", "-S", "-k", "-v"], input=pw + "\n",
                           capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            detail = (r.stderr or "").strip().splitlines()
            print(f"sudo auth failed rc={r.returncode}: {detail[-1][:200] if detail else '(no output)'}",
                  flush=True)
        return r.returncode == 0
    except Exception as e:
        print(f"sudo auth error: {e!r}", flush=True)
        return False

class LoginBody(BaseModel):
    password: str

def _safe_next(n) -> str:
    """Only same-origin relative paths survive a ?next= round trip: no scheme, no host,
    no protocol-relative `//` or `/\\` tricks, no control characters."""
    n = str(n or "")
    if (not n.startswith("/") or n.startswith("//") or n.startswith("/\\")
            or any(ord(c) < 32 for c in n) or n.startswith("/login")):
        return "/"
    return n

@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    tok = request.cookies.get(SESSION_COOKIE)
    if tok and _sessions.get(tok, 0) > time.time():
        return RedirectResponse(_safe_next(request.query_params.get("next")), status_code=302)
    return HTMLResponse(content=LOGIN_PAGE, headers={"Cache-Control": "no-store"})

# The sign-in page's own CSS/JS must load while signed out; every other asset stays behind
# the session like the page that uses it.
PUBLIC_ASSETS = frozenset({"/static/login.css", "/static/login.js"})
_ASSET_TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}

@app.get("/static/{name}")
def static_asset(name: str, request: Request):
    if name not in STATIC_ASSETS:   # only files a page shell links; no directory lookups
        raise HTTPException(404, "not found")
    data, ver = STATIC_ASSETS[name]
    etag = f'"{ver}"'
    # A ?v= that matches the content hash never changes, so it can be cached for good;
    # anything else revalidates against the ETag.
    cache = ("private, max-age=31536000, immutable" if request.query_params.get("v") == ver
             else "no-cache")
    headers = {"Cache-Control": cache, "ETag": etag, "X-Content-Type-Options": "nosniff"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(content=data, media_type=_ASSET_TYPES[Path(name).suffix], headers=headers)

@app.post("/api/login")
def api_login(b: LoginBody, request: Request):
    ip = request.client.host if request.client else "?"
    now = time.time()
    with _login_lock:
        q = _fails.setdefault(ip, deque())
        for dq in (q, _global_fails):
            while dq and now - dq[0] > LOGIN_WINDOW:
                dq.popleft()
        if len(q) >= LOGIN_MAX_PER_IP or len(_global_fails) >= LOGIN_MAX_GLOBAL:
            raise HTTPException(429, "too many attempts; wait 5 minutes")
        q.append(now)              # reserve the slot before sudo can count a failure
        _global_fails.append(now)

    def release():
        with _login_lock:
            for dq in (q, _global_fails):
                try:
                    dq.remove(now)
                except ValueError:
                    pass

    if not _sudo_sem.acquire(timeout=30):
        release()
        raise HTTPException(429, "another sign-in is being checked; try again")
    try:
        ok = _sudo_ok(b.password)
    finally:
        _sudo_sem.release()
    if not ok:
        raise HTTPException(401, "wrong password")  # reservation stays as the failure
    release()
    with _login_lock:
        q.clear()
    tok = secrets.token_urlsafe(32)
    with _sess_lock:
        _sessions[tok] = now + SESSION_TTL
    _save_sessions()
    resp = JSONResponse({"ok": True})
    resp.set_cookie(SESSION_COOKIE, tok, max_age=SESSION_TTL, httponly=True,
                    samesite="lax", path="/")
    return resp

@app.post("/api/logout")
def api_logout(request: Request):
    with _sess_lock:
        _sessions.pop(request.cookies.get(SESSION_COOKIE, ""), None)
    _save_sessions()
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp

_CSRF_SAFE_METHODS = ("GET", "HEAD", "OPTIONS")

def _csrf_ok(request: Request) -> bool:
    """State-changing /api/* calls must come from the console itself: either the UI's
    `X-IC: 1` header (a cross-site form or no-cors fetch cannot set it) or an Origin equal
    to the host the request was sent to. Host:port is compared rather than the scheme so a
    TLS-terminating reverse proxy in front of the panel keeps working; a different port on
    the same host (e.g. llama-server's web UI) is a different origin and is refused."""
    if request.method in _CSRF_SAFE_METHODS or not request.url.path.startswith("/api/"):
        return True
    if request.headers.get("x-ic") == "1":
        return True
    origin = (request.headers.get("origin") or "").strip()
    host = (request.headers.get("host") or "").strip().lower()
    if not origin or origin == "null" or not host:
        return False
    from urllib.parse import urlsplit
    try:
        o = urlsplit(origin)
    except ValueError:
        return False
    if o.scheme not in ("http", "https") or not o.netloc:
        return False
    netloc = o.netloc.lower()
    default = {"http": ":80", "https": ":443"}[o.scheme]
    return netloc == host or netloc + default == host or netloc == host + default

@app.middleware("http")
async def _auth_gate(request: Request, call_next):
    if not _csrf_ok(request):
        return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
    tok = request.cookies.get(SESSION_COOKIE)
    ok = tok is not None and _sessions.get(tok, 0) > time.time()
    if ok or request.url.path in ("/login", "/api/login") or request.url.path in PUBLIC_ASSETS:
        return await call_next(request)
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "unauthorized"}, status_code=401)
    nxt = _safe_next(request.url.path + (("?" + request.url.query) if request.url.query else ""))
    if nxt == "/":
        return RedirectResponse("/login", status_code=302)
    from urllib.parse import quote
    return RedirectResponse("/login?next=" + quote(nxt, safe=""), status_code=302)


@app.get("/api/chats")
def api_chats_list():
    if not CHATS_DIR.exists():
        return []
    out = []
    for f in CHATS_DIR.glob("*.json"):
        try:
            c = json.loads(f.read_text())
            out.append({"id": c["id"], "title": c.get("title", "(untitled)"),
                        "created": c.get("created", 0), "model": c.get("model", ""),
                        "updated": c.get("updated", c.get("created", 0)),
                        "msgs": len(c.get("messages", []))})
        except Exception:
            continue
    return sorted(out, key=lambda c: -c["updated"])

@app.get("/api/chats/{cid}")
def api_chat_get(cid: str):
    f = _chat_file(cid)
    if not f.exists():
        raise HTTPException(404)
    return json.loads(f.read_text())

class AppendBody(BaseModel):
    id: str | None = None
    model: str = ""
    role: str
    content: str = ""
    reasoning: str = ""

@app.post("/api/chats/append")
def api_chat_append(b: AppendBody):
    if b.role not in ("user", "assistant", "system"):
        raise HTTPException(400, "bad role")
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    chat = None
    if b.id:
        f = _chat_file(b.id)
        if f.exists():
            chat = json.loads(f.read_text())
    if chat is None:
        cid = uuid.uuid4().hex
        chat = {"id": cid, "title": "", "created": time.time(), "model": b.model, "messages": []}
    else:
        cid = chat["id"]
    msg = {"role": b.role, "content": b.content, "ts": time.time()}
    if b.reasoning:
        msg["reasoning"] = b.reasoning
    chat["messages"].append(msg)
    chat["updated"] = time.time()
    if b.model:
        chat["model"] = b.model
    if not chat["title"]:
        first = next((m["content"] for m in chat["messages"] if m["role"] == "user"), "")
        chat["title"] = first[:70] or "(untitled)"
    _atomic_write(CHATS_DIR / f"{cid}.json", json.dumps(chat))
    return {"id": cid, "title": chat["title"], "msgs": len(chat["messages"])}

@app.delete("/api/chats/{cid}")
def api_chat_delete(cid: str):
    _chat_file(cid).unlink(missing_ok=True)
    return {"deleted": cid}

class RenameChatBody(BaseModel):
    title: str

@app.post("/api/chats/{cid}/rename")
def api_chat_rename(cid: str, b: RenameChatBody):
    f = _chat_file(cid)
    if not f.exists():
        raise HTTPException(404)
    c = json.loads(f.read_text())
    c["title"] = (b.title or "").strip()[:100] or "(untitled)"
    c["updated"] = time.time()
    _atomic_write(f, json.dumps(c))
    return {"id": cid, "title": c["title"]}

class TruncateChatBody(BaseModel):
    keep: int
    content: str | None = None

@app.post("/api/chats/{cid}/truncate")
def api_chat_truncate(cid: str, b: TruncateChatBody):
    """Truncate a conversation to `keep` messages (optionally updating the last user message) for edit/regenerate."""
    f = _chat_file(cid)
    if not f.exists():
        raise HTTPException(404)
    c = json.loads(f.read_text())
    msgs = c.get("messages", [])
    keep = max(0, min(len(msgs), int(b.keep)))
    msgs = msgs[:keep]
    if b.content is not None and msgs and msgs[-1].get("role") == "user":
        msgs[-1]["content"] = b.content
        msgs[-1]["ts"] = time.time()
    c["messages"] = msgs
    c["updated"] = time.time()
    _atomic_write(f, json.dumps(c))
    return {"id": cid, "msgs": len(msgs)}

def _hf_headers():
    tok = CFG.get("hf_token") or os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {tok}"} if tok else {}

@app.get("/api/hf/search")
def api_hf_search(q: str):
    try:
        r = httpx.get("https://huggingface.co/api/models", params={"search": q, "limit": 20, "sort": "downloads", "direction": -1}, headers=_hf_headers(), timeout=15)
        r.raise_for_status()
        res = r.json()
    except httpx.HTTPError as e:
        raise HTTPException(502, f"HF search failed: {e}")
    if not isinstance(res, list):
        raise HTTPException(502, "HF search returned an unexpected shape")
    return [{"id": m["modelId"], "downloads": m.get("downloads", 0), "likes": m.get("likes", 0)}
            for m in res if m.get("modelId")]

@app.get("/api/hf/files")
def api_hf_files(repo: str):
    r = httpx.get(f"https://huggingface.co/api/models/{repo}/tree/main", headers=_hf_headers(), timeout=15)
    if r.status_code != 200:
        raise HTTPException(404, f"repo not found: {repo}")
    tree = r.json()
    if not isinstance(tree, list):
        raise HTTPException(502, "unexpected HF response")
    out = []
    for t in tree:
        pl = t["path"].lower()
        if not pl.endswith(".gguf") or pl.startswith("ggml-vocab"):
            continue
        size = (t.get("lfs") or {}).get("size") or t.get("size", 0)
        out.append({"path": t["path"], "size": size, "size_h": human_size(size)})
    return out

DOWNLOADS = {}
# FastAPI runs sync endpoints on a threadpool, so pull/cancel/resume/list can all touch
# DOWNLOADS concurrently: a bare `sorted(DOWNLOADS.values())` can raise "dictionary
# changed size during iteration" while a pull registers a job.
_dl_lock = threading.Lock()


def _dl_live(d: dict) -> bool:
    """True while the job's worker thread is still running. Status strings alone are
    not enough: a thread can die with status left at "downloading"."""
    t = d.get("_thread")
    return bool(t and t.is_alive())


def _content_range(h):
    """(start, total) from a Content-Range header; either may be None."""
    m = re.match(r"\s*bytes\s+(?:(\d+)-\d+|\*)/(\d+|\*)", h or "")
    if not m:
        return None, None
    start = int(m.group(1)) if m.group(1) is not None else None
    total = int(m.group(2)) if m.group(2) != "*" else None
    return start, total


def _dl_meta_path(tmp: Path) -> Path:
    return tmp.with_name(tmp.name + ".meta")


def _dl_discard(tmp: Path):
    for p in (tmp, _dl_meta_path(tmp)):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _download_once(d: dict, tmp: Path) -> str:
    """One HTTP pass. Returns "complete" when tmp holds the whole file as far as the
    server is concerned, or "restart" when the partial file cannot be trusted and must be
    fetched again from byte 0. A resume is only appended to when the server confirms the
    same object (If-Range on the stored ETag) and the range starts exactly where the
    partial file ends; otherwise a changed upstream file would be stitched into it."""
    meta_path = _dl_meta_path(tmp)
    resume_from = tmp.stat().st_size if tmp.exists() else 0
    meta = _read_json(meta_path, {}) if resume_from > 0 else {}
    if not isinstance(meta, dict):
        meta = {}
    d["done"] = resume_from
    headers = dict(_hf_headers())
    if resume_from > 0:
        headers["Range"] = f"bytes={resume_from}-"
        validator = str(meta.get("etag") or "")
        if validator and not validator.startswith("W/"):  # If-Range needs a strong validator
            headers["If-Range"] = validator
    with httpx.stream("GET", d["url"], headers=headers, follow_redirects=True,
                      timeout=httpx.Timeout(30, read=120)) as r:
        if r.status_code == 416:
            if d["cancel"]:
                raise RuntimeError("paused")
            _, total = _content_range(r.headers.get("content-range"))
            total = total or int(meta.get("total") or 0) or int(d.get("total") or 0)
            if resume_from > 0 and total and resume_from == total:
                d["total"] = total
                return "complete"
            return "restart"
        r.raise_for_status()
        etag = r.headers.get("etag") or ""
        linked = r.headers.get("x-linked-etag") or next(
            (h.headers.get("x-linked-etag") for h in (getattr(r, "history", None) or [])
             if h.headers.get("x-linked-etag")), "")
        cl = int(r.headers.get("content-length") or 0)
        if r.status_code == 206 and resume_from > 0:
            start, total = _content_range(r.headers.get("content-range"))
            if start != resume_from:
                return "restart"
            if total is None and cl:
                total = resume_from + cl
            known = int(meta.get("total") or 0)
            if known and total and known != total:
                return "restart"
            if meta.get("etag") and etag and etag != meta["etag"]:
                return "restart"
            if not meta and total and d.get("total") and int(d["total"]) != total:
                return "restart"  # legacy .part with no sidecar: at least the size must agree
            mode = "ab"
        else:
            if r.status_code == 206:
                start, total = _content_range(r.headers.get("content-range"))
                if start not in (None, 0):
                    return "restart"
            else:
                total = cl or None
            d["done"] = 0
            mode = "wb"
        d["total"] = total or d["total"]
        _write_json(meta_path, {"etag": etag or meta.get("etag", ""), "x_linked_etag": linked,
                                "total": int(d["total"] or 0), "url": d["url"]})
        with open(tmp, mode) as fh:
            for chunk in r.iter_bytes(1 << 20):
                if d["cancel"]:
                    raise RuntimeError("paused")
                fh.write(chunk)
                d["done"] = fh.tell()
    return "complete"


def _download_worker(did: str):
    with _dl_lock:
        d = DOWNLOADS.get(did)
    if d is None:          # cancelled and dropped before we got scheduled
        return
    d["status"] = "downloading"
    dest = Path(d["dest"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        for attempt in range(2):
            if _download_once(d, tmp) == "complete":
                break
            _dl_discard(tmp)   # upstream changed or the range was off: start over from 0
        else:
            raise RuntimeError("server range responses do not match the partial file; retry later")
        if d["cancel"]:
            # All chunks arrived before the cancel landed; don't publish a file the
            # user just cancelled.
            raise RuntimeError("paused")
        size = tmp.stat().st_size
        total = int(d.get("total") or 0)
        if total and size != total:
            if size > total:
                _dl_discard(tmp)
            raise RuntimeError(f"size mismatch: have {size} of {total} bytes; not publishing")
        os.replace(tmp, dest)
        _dl_discard(tmp)       # drops the .part.meta sidecar
        d["status"] = "done"
        _avalon_target_invalidate()
        _model_cache.clear()
        MGR.log(f"pulled {dest.name}")
        notify.send("download_done", "Download finished", f"{d.get('repo')}: {dest.name}")
    except Exception as e:
        cancelled = bool(d["cancel"])
        if cancelled:
            d["status"] = "paused"
            # A cancel that arrives while this thread holds the .part open is deferred
            # to here: unlinking from the request thread would leave the worker writing
            # to an unlinked inode and then failing its rename.
            if d.get("delete_part"):
                _dl_discard(tmp)
                with _dl_lock:
                    DOWNLOADS.pop(did, None)
        else:
            d["status"] = "error"
            d["error"] = str(e)[:300]
            notify.send("download_failed", "Download failed", f"{d.get('repo')}: {dest.name}: {d['error']}")

class PullBody(BaseModel):
    repo: str
    files: list[str]
    sizes: dict[str, int] = {}

@app.post("/api/hf/pull")
def api_hf_pull(b: PullBody):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", b.repo)
    root_dir = Path(CFG["model_dirs"][0]).expanduser()
    root_dir.mkdir(parents=True, exist_ok=True)
    try:
        free_b = shutil.disk_usage(str(root_dir)).free
        need_b = sum(int(b.sizes.get(f, 0) or 0) for f in b.files)
        if need_b > 0 and need_b + 512 * 1024**2 > free_b:
            raise HTTPException(400, f"Insufficient disk space: {human_size(need_b)} required, only {human_size(free_b)} free on {root_dir}")
    except HTTPException:
        raise
    except Exception:
        pass
    started = []
    for f in b.files:
        fname = f.split("/")[-1]
        if not fname.lower().endswith(".gguf"):
            continue
        dest = root_dir / "hf-pulls" / safe / fname
        did = f"{b.repo}:{fname}"
        part = dest.with_suffix(dest.suffix + ".part")
        done_b = part.stat().st_size if part.exists() else 0
        with _dl_lock:
            existing = DOWNLOADS.get(did)
            if existing and _dl_live(existing):
                # did is derived from repo+file, so one did is always one dest: attach to
                # the running job rather than racing a second writer onto the same .part.
                started.append(did)
                continue
            job = {"id": did, "repo": b.repo, "file": fname, "path": f,
                   "url": f"https://huggingface.co/{b.repo}/resolve/main/{f}",
                   "dest": str(dest), "done": done_b, "total": int(b.sizes.get(f, 0) or 0),
                   "status": "queued", "cancel": False, "delete_part": False, "error": ""}
            t = threading.Thread(target=_download_worker, args=(did,), daemon=True)
            job["_thread"] = t
            DOWNLOADS[did] = job
        t.start()
        started.append(did)
    if not started:
        raise HTTPException(400, "no .gguf files in selection")
    return {"started": started}

@app.get("/api/downloads")
def api_downloads():
    with _dl_lock:
        jobs = list(DOWNLOADS.values())
    # _thread is bookkeeping, not API surface (a Thread is not JSON-serialisable).
    return sorted(({k: v for k, v in d.items() if k != "_thread"} for d in jobs),
                  key=lambda d: d["id"])

class CancelBody(BaseModel):
    id: str
    delete_part: bool = False

@app.post("/api/downloads/cancel")
def api_cancel(b: CancelBody):
    with _dl_lock:
        d = DOWNLOADS.get(b.id)
        if not d:
            raise HTTPException(404)
        d["cancel"] = True
        d["delete_part"] = bool(b.delete_part)
        live = _dl_live(d)
        if b.delete_part and not live:
            # No worker holds the file open, so unlink and forget it here. A live worker
            # does that itself once its handle closes.
            _dl_discard(Path(d["dest"] + ".part"))
            DOWNLOADS.pop(b.id, None)
    return {"ok": True, "deferred_to_worker": live}

@app.post("/api/downloads/resume")
def api_resume(b: CancelBody):
    t = None
    with _dl_lock:
        d = DOWNLOADS.get(b.id)
        if not d:
            raise HTTPException(404)
        # Clear cancel first: a live worker re-reads it per chunk, so resuming a running
        # download is just that. The old code returned early on status=="downloading"
        # without clearing it, leaving the job stuck showing "downloading".
        d["cancel"] = False
        d["delete_part"] = False
        d["error"] = ""
        live = _dl_live(d)
        if not live:
            d["status"] = "queued"
            t = threading.Thread(target=_download_worker, args=(b.id,), daemon=True)
            d["_thread"] = t
    if t is not None:
        t.start()
    return {"ok": True, "resumed_live": live}

# ---------------------------------------------------------------- delete
class DeleteBody(BaseModel):
    path: str

@app.post("/api/models/delete")
def api_model_delete(b: DeleteBody):
    p = Path(b.path)
    if p.suffix.lower() != ".gguf":
        raise HTTPException(400, "not a gguf")
    roots = [Path(d).expanduser().resolve() for d in CFG["model_dirs"]]
    rp = p.resolve()
    if not any(rp.is_relative_to(root) for root in roots):
        raise HTTPException(400, "path outside configured model dirs")
    target = rp
    # inside an HF hub cache? delete the whole models--repo dir (frees blob storage)
    for root in roots:
        if rp.is_relative_to(root):
            rel = rp.relative_to(root).parts
            repo_dirs = [x for x in rel if x.startswith("models--")]
            if repo_dirs:
                cand = root.joinpath(*rel[: rel.index(repo_dirs[0]) + 1])
                if cand.name.startswith("models--"):
                    target = cand
            break
    if target.is_dir():
        size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
        count = sum(1 for f in target.rglob("*") if f.is_file())
        shutil.rmtree(target)
    else:
        # A split shard deletes its whole pack: llama.cpp treats the group as one model,
        # and leaving the remaining shards behind would show a broken entry.
        size = 0
        victims = [target]
        sm = SPLIT_RE.search(target.stem)
        if sm:
            base = target.stem[: sm.start()]
            victims = sorted(
                f for f in target.parent.iterdir()
                if f.is_file() and f.suffix.lower() == ".gguf"
                and (m := SPLIT_RE.search(f.stem)) and f.stem[: m.start()] == base
            )
        for f in victims:
            size += f.stat().st_size
            f.unlink(missing_ok=True)
        count = len(victims)
    _model_cache.clear()
    MGR.log(f"deleted {target.name} ({human_size(size)} freed)")
    return {"deleted": str(target), "freed_h": human_size(size), "count": count}

@app.get("/api/models")
def api_models():
    data = scan_models()
    profs = _read_json(LAUNCH_PROFILES_PATH, {})
    mmeta = _read_json(MODEL_META_PATH, {"pins": [], "recents": {}})
    benches = _read_json(BENCHMARKS_PATH, [])
    pins = set(mmeta.get("pins", []))
    recents = mmeta.get("recents", {})
    # One hardware snapshot for the whole list: estimate_vram() would otherwise fork
    # nvidia-smi and probe both servers once per model.
    host_vit = vitals()
    srv_running = bool(MGR.status().get("running") or SMGR.status().get("running"))
    _g = host_vit.get("gpu") or {}
    own_pids = (_own_engine_pids() if srv_running else set()) \
        if (isinstance(_g.get("procs"), list) or _g.get("source") == "amdgpu-sysfs") else None
    # Compute latest benchmark per model path
    best_bench = {}
    for b in benches:
        mp = b.get("model_path") or b.get("model")
        if mp and mp not in best_bench:
            tps = b.get("gen_tps") or b.get("tok_s", 0)
            ptps = b.get("prompt_tps") or b.get("prompt_s", 0)
            best_bench[mp] = {"tok_s": tps, "gen_tps": tps, "prompt_s": ptps, "prompt_tps": ptps, "ts": b.get("ts", 0)}
    for m in data["models"]:
        p = m["path"]
        saved = profs.get(p, {})
        m["pinned"] = p in pins
        m["last_used"] = recents.get(p, 0)
        m["saved_profile"] = saved or None
        m["bench"] = best_bench.get(p)
        m["fit"] = estimate_vram(
            m,
            ctx=int(saved.get("ctx") or CFG.get("ctx", 8192) or 8192),
            ngl=99 if saved.get("ngl") is None else int(saved.get("ngl")),
            ctk=saved.get("ctk") or "f16",
            ctv=saved.get("ctv") or "f16",
            parallel=int(saved.get("parallel") or 1),
            preset=saved.get("preset") or "auto",
            ncmoe=int(saved.get("ncmoe") or 0),
            no_kv_offload=bool((saved.get("knobs") or {}).get("no_kv_offload")),
            ubatch=int(saved.get("ubatch") or 512),
            vit=host_vit, srv_running=srv_running, own_pids=own_pids,
        )
    data["caps"] = bin_caps(CFG.get("server_binary", BIN))
    data["default_ctx"] = int(CFG.get("ctx", 8192) or 8192)
    return data

class PinBody(BaseModel):
    path: str
    pinned: bool | None = None

@app.post("/api/models/pin")
def api_model_pin(b: PinBody):
    mmeta = _read_json(MODEL_META_PATH, {"pins": [], "recents": {}})
    pins = list(mmeta.get("pins", []))
    if b.pinned is True or (b.pinned is None and b.path not in pins):
        if b.path not in pins:
            pins.append(b.path)
        now_pinned = True
    else:
        pins = [x for x in pins if x != b.path]
        now_pinned = False
    mmeta["pins"] = pins
    _write_json(MODEL_META_PATH, mmeta)
    return {"path": b.path, "pinned": now_pinned, "pins": pins}

class FitQueryBody(BaseModel):
    model: str
    preset: str = "auto"
    ctx: int = 8192
    ngl: int = 99
    threads: int = 8
    fa: str = "auto"
    ctk: str = "f16"
    ctv: str = "f16"
    parallel: int = 1
    batch: int = 2048
    ubatch: int = 512
    ncmoe: int = 0
    mlock: bool = False
    no_mmap: bool = False
    draft: str = ""
    draft_max: int = 16
    draft_min: int = 0
    ot: str = ""
    tensor_split: str = ""
    tbatch: int | None = None
    keep: int | None = None
    jinja: str = "on"
    extra_args: str = ""
    knobs: dict = {}
    rpc: bool = False

@app.post("/api/models/fit")
def api_model_fit(b: FitQueryBody):
    meta = next((m for m in scan_models()["models"] if m["path"] == b.model), None)
    if not meta:
        raise HTTPException(404, "model not found")
    fit = estimate_vram(
        meta, ctx=b.ctx, ngl=b.ngl, ctk=b.ctk, ctv=b.ctv,
        parallel=b.parallel, preset=b.preset, ncmoe=b.ncmoe,
        no_kv_offload=bool((b.knobs or {}).get("no_kv_offload")),
        ubatch=int(b.ubatch or 512),
    )
    try:
        args, resolved_preset, eff_ctx = MGR.build_args(
            b.model, preset=b.preset, extra_args=b.extra_args, ctx=b.ctx,
            ngl=b.ngl, threads=b.threads, fa=b.fa, ctk=b.ctk, ctv=b.ctv,
            parallel=b.parallel, batch=b.batch, ubatch=b.ubatch,
            ncmoe=b.ncmoe, mlock=b.mlock, no_mmap=b.no_mmap,
            draft=b.draft, draft_max=b.draft_max, draft_min=b.draft_min,
            ot=b.ot, tensor_split=b.tensor_split, tbatch=b.tbatch, keep=b.keep,
            jinja=b.jinja, port=int(CFG.get("port_base", 8830) or 8830), knobs=b.knobs,
            rpc=b.rpc,
        )
        cmd = _redact_cmd(shlex.join(args))
    except HTTPException as e:
        cmd = f"# {e.detail}"
    return {"fit": fit, "cmd": cmd}

class OptimizeBody(BaseModel):
    model: str = ""
    path: str = ""
    target: str = "balanced"   # speed | balanced | max_ctx | low_vram

@app.post("/api/models/optimize")
def api_model_optimize(b: OptimizeBody):
    target_path = b.path or b.model
    meta = next((m for m in scan_models()["models"] if m["path"] == target_path), None)
    if not meta:
        raise HTTPException(404, "model not found")
    rec = recommend_model_config(meta, b.target)
    try:
        args, _, _ = MGR.build_args(
            target_path, preset=rec["preset"], extra_args=rec["extra_args"],
            ctx=rec["ctx"], ngl=rec["ngl"], threads=rec["threads"],
            fa=rec["fa"], ctk=rec["ctk"], ctv=rec["ctv"],
            parallel=rec["parallel"], batch=rec["batch"], ubatch=rec["ubatch"],
            ncmoe=rec["ncmoe"], draft=rec.get("draft", ""), draft_max=rec.get("draft_max", 16),
            jinja=rec.get("jinja", "on"), port=int(CFG.get("port_base", 8830) or 8830),
        )
        rec["cmd"] = _redact_cmd(shlex.join(args))
    except Exception:
        rec["cmd"] = ""
    rec["recommended"] = dict(rec)
    return rec

@app.get("/api/vitals")
def api_vitals():
    return vitals()

_STATUS_CACHE = {"ts": 0.0, "st": None}
_STATUS_CACHE_LOCK = threading.Lock()

def _cached_mgr_status(ttl: float = 1.0) -> dict:
    """MGR.status() probes the child's /health; the UI polls status and telemetry in the
    same tick, so telemetry reuses a result younger than `ttl` seconds. ttl=0 refreshes."""
    now = time.monotonic()
    with _STATUS_CACHE_LOCK:
        if ttl > 0 and _STATUS_CACHE["st"] is not None and now - _STATUS_CACHE["ts"] < ttl:
            return dict(_STATUS_CACHE["st"])
    st = MGR.status()
    with _STATUS_CACHE_LOCK:
        _STATUS_CACHE.update(ts=now, st=dict(st))
    return st

@app.get("/api/server/status")
def api_status():
    return _cached_mgr_status(ttl=0)

@app.get("/api/server/telemetry")
def api_telemetry():
    st = _cached_mgr_status()
    if st.get("running") and st.get("ready") and st.get("port") != AVALON_PORT:
        tel = MGR.telemetry(st["port"])
        tel["source"] = "panel"
        tel["alias"] = st.get("alias")
        return tel
    av = SMGR.status()
    if av.get("running") and av.get("state") == "ready":
        tel = MGR.telemetry(AVALON_PORT, CFG.get("avalon_api_key", ""))
        tel["source"] = "avalon"
        tel["alias"] = av.get("model") or "qwen3.8-flash-next"
        return tel
    if st.get("running") and st.get("ready"):
        tel = MGR.telemetry(AVALON_PORT, CFG.get("avalon_api_key", ""))
        tel["source"] = "avalon"
        tel["alias"] = "qwen3.8-flash-next"
        return tel
    return {"ready": False}

@app.get("/api/server/log")
def api_log():
    return {"log": "\n".join(list(MGR.logbuf)[-250:])}

# ---------------------------------------------------------------- benchmarks
import statistics

BENCH_PROMPTS = {
    "standard": (
        "Explain the architecture of a modern Transformer language model, comparing multi-head attention, "
        "grouped-query attention, and Mixture-of-Experts routing, and provide a concise Python implementation "
        "of scaled dot-product attention with causal masking."
    ),
    "code": (
        "Write a complete, dependency-free Python 3 LRU cache class with TTL expiration, thread-safety via RLock, "
        "O(1) get/put operations using a doubly-linked list, and unit tests demonstrating eviction order."
    ),
    "short": (
        "Summarize the trade-offs between KV-cache quantization (Q8_0 vs Q4_0) and Flash Attention during "
        "long-context local LLM inference in five crisp bullet points."
    ),
}

class BenchRunBody(BaseModel):
    prompt_key: str = "standard"
    max_tokens: int = 160
    runs: int = 1              # measured runs, median reported (UI one-click: 1, auto-tune: 3)
    warmup: bool = False       # send one discarded request first (cold caches, lazy allocs)
    prefill_tokens: int = 0    # >0: extra long-prompt (~N tokens) prefill probe for batch/ubatch
    engine: str = ""           # pin the engine to measure (llama/avalon/strata/maya); "" = chat target

@app.get("/api/benchmarks")
def api_benchmarks():
    return _read_json(BENCHMARKS_PATH, [])

@app.delete("/api/benchmarks")
def api_benchmarks_clear():
    _write_json(BENCHMARKS_PATH, [])
    return {"cleared": True}

def _bench_engine_target(engine: str):
    """(port, api_key) of one specific engine when it is up and ready, else None.

    The auto-tuner must measure the engine it just launched, not whichever engine
    _chat_target() happens to prefer (llama wins over avalon/strata/maya there)."""
    engine = (engine or "").lower()
    if engine == "llama":
        m = MGR.status()
        if m.get("running") and m.get("ready") and m.get("port") and m["port"] != AVALON_PORT:
            return m["port"], ""
        return None
    if engine == "avalon":
        a = SMGR.status()
        if a.get("running") and a.get("state") == "ready":
            return AVALON_PORT, CFG.get("avalon_api_key", "")
        m = MGR.status()
        if m.get("running") and m.get("ready") and m.get("port") == AVALON_PORT:
            return AVALON_PORT, CFG.get("avalon_api_key", "")
        return None
    if engine == "strata":
        s = strata_status()
        if s.get("running") and s.get("port") and s.get("health") == "ready":
            return s["port"], CFG.get("strata_api_key", "")
        return None
    if engine == "maya":
        my = MAYA.status()
        if my.get("running") and my.get("state") == "ready" and my.get("port"):
            return my["port"], MAYA.active_api_key()
        return None
    return _chat_target()

_BENCH_FILLER = (
    "Section {i}: the scheduler assigns each request a slot, tokenizes the prompt, evaluates it in "
    "micro-batches, stores keys and values in the cache, then samples one token at a time until a stop "
    "condition or the token budget is reached. "
)

def _bench_long_prompt(n_tokens: int) -> str:
    """Deterministic filler of roughly n_tokens tokens (~4 chars/token) for a prefill probe."""
    parts, chars, i = [], 0, 0
    while chars < n_tokens * 4:
        s = _BENCH_FILLER.format(i=i)
        parts.append(s)
        chars += len(s)
        i += 1
    return "".join(parts) + "\nReply with the single word OK."

def _bench_request(port, headers, prompt_txt, max_toks, *, no_cache: bool, model: str | None = None) -> dict:
    """One streamed completion. A random nonce prefix defeats prefix/prompt caching so every
    run pays the full prefill; llama-server based engines also get cache_prompt=false."""
    payload = {
        "messages": [{"role": "user", "content": f"[bench {uuid.uuid4().hex[:12]}] {prompt_txt}"}],
        "max_tokens": max_toks,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if no_cache:
        payload["cache_prompt"] = False
    if model:   # router mode routes by the body's model field
        payload["model"] = model
    t_start = time.perf_counter()
    t_first = None
    gen_chars = 0
    usage = {}
    timings = {}
    with httpx.stream(
        "POST", f"{remote_engines.target_base(port)}/v1/chat/completions",
        headers=headers, json=payload,
        timeout=httpx.Timeout(15.0, read=120.0),
    ) as r:
        r.raise_for_status()
        for raw in r.iter_lines():
            if not raw or not raw.startswith("data: "):
                continue
            dat = raw[6:].strip()
            if dat == "[DONE]":
                break
            try:
                j = json.loads(dat)
            except Exception:
                continue
            if "timings" in j and isinstance(j["timings"], dict):
                timings = j["timings"]
            if "usage" in j and isinstance(j["usage"], dict):
                usage = j["usage"]
            ch = (j.get("choices") or [{}])[0]
            dl = ch.get("delta") or {}
            piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
            if piece:
                if t_first is None:
                    t_first = time.perf_counter()
                gen_chars += len(piece)
    t_end = time.perf_counter()
    total_s = max(0.001, t_end - t_start)
    ttft_ms = round((t_first - t_start) * 1000) if t_first else round(total_s * 250)
    gen_s = max(0.001, t_end - (t_first or t_start))
    comp_toks = int(timings.get("predicted_n") or usage.get("completion_tokens") or max(1, round(gen_chars / 3.8)))
    prompt_toks = int(timings.get("prompt_n") or usage.get("prompt_tokens") or max(1, round(len(prompt_txt) / 3.8)))
    tok_s = round(float(timings.get("predicted_per_second") or (comp_toks / gen_s)), 1)
    prompt_s = round(float(timings.get("prompt_per_second") or (prompt_toks / max(0.005, (t_first - t_start) if t_first else total_s * 0.2))), 1)
    return {"tok_s": tok_s, "prompt_s": prompt_s, "ttft_ms": ttft_ms, "total_s": total_s,
            "prompt_toks": prompt_toks, "comp_toks": comp_toks}

@app.post("/api/benchmarks/run")
def api_benchmark_run(b: BenchRunBody):
    eng = (b.engine or "").lower()
    tgt = _bench_engine_target(eng) if eng else _chat_target()
    if not tgt:
        if eng:
            raise HTTPException(409, f"{eng} is not ready — cannot benchmark it")
        raise HTTPException(409, "No server ready — load a model or start Avalon first")
    port, key = tgt
    rmodel = router_mode.model_for(port)
    cur = _current_llm()
    alias = cur[0] if cur else "model"
    source = cur[4] if cur else "panel"
    if eng:
        source = "panel" if eng == "llama" else eng
    srv = MGR.status()
    model_path = srv.get("model", "") if source == "panel" else str(_avalon_target().get("model") or "")
    preset = srv.get("preset", "avalon") if source == "panel" else (SMGR.status().get("profile") or "avalon")
    if rmodel:
        alias, model_path = rmodel, (router_mode.path_for(rmodel) or model_path)

    prompt_txt = BENCH_PROMPTS.get(b.prompt_key, BENCH_PROMPTS["standard"])
    max_toks = max(32, min(512, int(b.max_tokens or 160)))
    n_runs = max(1, min(7, int(b.runs or 1)))
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    # cache_prompt is a llama-server extension; other engines only get the nonce prefix
    no_cache = source in ("panel", "avalon", "llama")
    MGR.touch()

    t_all = time.perf_counter()
    try:
        if b.warmup:
            _bench_request(port, headers, prompt_txt, 16, no_cache=no_cache, model=rmodel)   # discarded
        samples = [_bench_request(port, headers, prompt_txt, max_toks, no_cache=no_cache, model=rmodel)
                   for _ in range(n_runs)]
    except Exception as e:
        raise HTTPException(502, f"Benchmark request failed: {e}")
    med = lambda k: statistics.median(s[k] for s in samples)
    tok_s = round(float(med("tok_s")), 1)
    prompt_s = round(float(med("prompt_s")), 1)
    ttft_ms = round(float(med("ttft_ms")))
    prompt_toks = int(med("prompt_toks"))
    comp_toks = int(med("comp_toks"))

    prefill = {}
    if b.prefill_tokens and int(b.prefill_tokens) > 0:
        n_pf = max(256, min(8192, int(b.prefill_tokens)))
        try:
            pf = _bench_request(port, headers, _bench_long_prompt(n_pf), 1, no_cache=no_cache, model=rmodel)
            prefill = {"prefill_long_tps": pf["prompt_s"], "prefill_long_tokens": pf["prompt_toks"],
                       "prefill_long_ttft_ms": pf["ttft_ms"]}
        except Exception as e:   # e.g. ctx smaller than the probe: keep the short-prompt result
            prefill = {"prefill_long_error": str(e)[:200]}

    MGR.last_tok_s = tok_s
    MGR.last_prompt_s = prompt_s
    vit = vitals(refresh=True)   # post-run VRAM must not come from a cached sample
    vram_mb = (vit.get("gpu") or {}).get("used_mb", 0)

    entry = {
        "id": uuid.uuid4().hex[:12],
        "ts": time.time(),
        "alias": alias,
        "model": alias,
        "model_path": model_path,
        "preset": preset,
        "source": source,
        "prompt_key": b.prompt_key,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "tok_s": tok_s,
        "gen_tps": tok_s,
        "prompt_s": prompt_s,
        "prompt_tps": prompt_s,
        "ttft_ms": ttft_ms,
        "total_s": round(time.perf_counter() - t_all, 2),
        "vram_mb": vram_mb,
        "runs": n_runs,
        "warmup": bool(b.warmup),
        "samples": [{"tok_s": s["tok_s"], "prompt_s": s["prompt_s"], "ttft_ms": s["ttft_ms"]} for s in samples],
        **prefill,
    }
    if eng:
        entry["engine"] = eng
    benches = _read_json(BENCHMARKS_PATH, [])
    benches.insert(0, entry)
    _write_json(BENCHMARKS_PATH, benches[:100])
    lastgood.on_bench(entry)
    return entry

# ---------------------------------------------------------------- avalon api
@app.get("/api/avalon/targets")
def api_avalon_targets():
    packs = _avalon_scan()
    pinned = CFG.get("avalon_model") or ""
    known = {p["path"] for p in packs}
    out = [{"path": "", "base": "Auto · newest complete pack", "size_h": "", "shards": 0, "draft": None, "current": not pinned}]
    for p in packs:
        out.append({"path": p["path"], "base": p["base"], "size_h": p["size_h"], "shards": p["shards"],
                    "draft": p["draft"], "current": pinned == p["path"]})
    if pinned and pinned not in known:
        bp = Path(pinned)
        out.append({"path": pinned, "base": SPLIT_RE.sub("", bp.stem) + " (pinned)", "size_h": "", "shards": 0,
                    "draft": None, "current": True})
    return {"targets": out, "has_draft": bool(_avalon_target().get("draft"))}

class AvalonTargetBody(BaseModel):
    model: str  # "" = back to auto

@app.post("/api/avalon/target")
def api_avalon_target_set(b: AvalonTargetBody):
    if b.model:
        p = Path(b.model).expanduser()
        if not p.is_file():
            raise HTTPException(404, f"model not found: {b.model}")
        CFG["avalon_model"] = str(p)
    else:
        CFG["avalon_model"] = ""
    _save_config_secure()
    _avalon_target_invalidate()
    tgt = _avalon_target()
    return {"ok": True, "model": CFG["avalon_model"], "base": tgt["base"],
            "has_draft": bool(tgt.get("draft"))}

@app.get("/api/avalon/profiles")
def api_avalon_profiles():
    out = []
    saved_all = CFG.get("avalon_tune") or {}
    tgt = _avalon_target()
    tgt_label = tgt["base"] if tgt["model"] else "no Flash-Next pack detected"
    for key, p in AVALON_PROFILES.items():
        defs = dict(p.get("defaults", {}))
        if key in saved_all and isinstance(saved_all[key], dict):
            defs.update(saved_all[key])
        cmd_str = shlex.join(SMGR.build_args(key))
        out.append({
            "key": key, "label": p["label"],
            "desc": p["desc"].replace("125B MoE IQ3KS", tgt_label),
            "speed": p["speed"], "exclusive": p["exclusive"],
            "draft": p.get("draft", False) and bool(tgt.get("draft")),
            "model": tgt_label, "has_draft": bool(tgt.get("draft")),
            "defaults": defs,
            # What the user explicitly saved (empty = inherit profile defaults) — the tune
            # form restores this, not `defaults`, so unset fields stay unset.
            "saved": saved_all.get(key) if isinstance(saved_all.get(key), dict) else {},
            "cmd": _redact_cmd(cmd_str),
            "cmd_preview": _redact_cmd(cmd_str),
            "available": Path(AVALON_BIN).exists() and bool(tgt.get("model")) and tgt["model"].exists(),
        })
    return out

@app.get("/api/avalon/status")
def api_avalon_status():
    return SMGR.status()

@app.get("/api/avalon/log")
def api_avalon_log():
    return {"log": "\n".join(list(SMGR.logbuf)[-200:])}

class AvalonStartBody(BaseModel):
    profile: str
    tune: dict | None = None

@app.post("/api/avalon/start")
def api_avalon_start(b: AvalonStartBody):
    return SMGR.start(b.profile, b.tune)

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

@app.post("/api/avalon/tune")
def api_avalon_tune(b: AvalonTuneBody):
    if b.profile not in AVALON_PROFILES:
        raise HTTPException(400, "unknown profile")
    tune_dict = dict(b.tune or {})
    # The select-backed fields use 0 to mean "profile default"; draft_n/ubd are free number
    # inputs where an empty box is unset and a typed 0 means "drafting off" — so 0 is a value.
    for k in ("ctx", "batch", "ubatch", "ctk", "ctv", "draft_n", "ubd", "parallel",
              "device", "ngl", "n_cmoe", "fa", "threads", "mlock"):
        val = getattr(b, k, None)
        if val is None or val == "":
            continue
        # 0 is "unset" for the count fields where 0 equals the default anyway.
        if k in ("ctx", "parallel", "n_cmoe", "threads") and val == 0:
            continue
        tune_dict[k] = val
    cmd_str = shlex.join(SMGR.build_args(b.profile, tune_dict))
    if not b.preview:
        CFG.setdefault("avalon_tune", {})[b.profile] = tune_dict
        _save_config_secure()
    return {"ok": True, "cmd": _redact_cmd(cmd_str), "cmd_preview": _redact_cmd(cmd_str),
            "tune": tune_dict, "preview": b.preview}

@app.post("/api/avalon/stop")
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

@app.get("/api/avalon/snapshots")
def api_avalon_snapshots():
    return {"snapshots": _snap_list()}

@app.post("/api/avalon/snapshots")
def api_avalon_snapshot_save(b: AvalonSnapBody):
    prof = b.profile or SMGR.status().get("profile") or "flagship"
    if prof not in AVALON_PROFILES:
        raise HTTPException(400, f"unknown avalon profile: {prof}")
    tune = b.tune if b.tune is not None else (CFG.get("avalon_tune") or {}).get(prof)
    cmd_str = shlex.join(SMGR.build_args(prof, tune))
    snap = {"id": uuid.uuid4().hex[:8], "name": (b.name or "").strip()[:80] or f"{prof} snapshot",
            "profile": prof, "tune": tune, "created": int(time.time()),
            "cmd": _redact_cmd(cmd_str)}
    snaps = _snap_list()
    snaps.insert(0, snap)
    CFG["avalon_snapshots"] = snaps[:20]
    _save_config_secure()
    return snap

@app.post("/api/avalon/snapshots/launch")
def api_avalon_snapshot_launch(b: AvalonSnapLaunchBody):
    snap = next((s for s in _snap_list() if s.get("id") == b.id), None)
    if not snap:
        raise HTTPException(404, "snapshot not found")
    return SMGR.start(snap["profile"], snap.get("tune"))

@app.delete("/api/avalon/snapshots/{sid}")
def api_avalon_snapshot_delete(sid: str):
    snaps = _snap_list()
    kept = [s for s in snaps if s.get("id") != sid]
    if len(kept) == len(snaps):
        raise HTTPException(404, "snapshot not found")
    CFG["avalon_snapshots"] = kept
    _save_config_secure()
    return {"ok": True}

# ---------------------------------------------------------------- avalon access
_cfg_lock = threading.RLock()

def _save_config_secure():
    """CFG holds secrets and is mutated from several request threads: serialise a snapshot
    under the lock and write it atomically at 0600 (the temp file is born 0600 too)."""
    import copy
    with _cfg_lock:
        for attempt in range(3):
            try:
                text = json.dumps(copy.deepcopy(CFG), indent=2)
                break
            except RuntimeError:  # another thread resized a nested dict mid-copy
                if attempt == 2:
                    raise
                time.sleep(0.01)
        _atomic_write(CONFIG_PATH, text, mode=0o600)

_lan_ip_cache = {"ts": 0.0, "ip": "127.0.0.1"}

def _lan_ip(refresh: bool = False):
    now = time.time()
    if not refresh and (now - _lan_ip_cache["ts"]) < 30.0:
        return _lan_ip_cache["ip"]
    ip_out = "127.0.0.1"
    try:
        out = subprocess.check_output(["ip", "-4", "-o", "addr", "show", "scope", "global"],
                                      text=True, timeout=3)
        best = None
        for line in out.splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            ip = parts[3].split("/")[0]
            if ip.startswith("192.168."):
                best = ip
                break
            if best is None and ip.startswith(("10.", "172.")):
                best = ip
        if best:
            ip_out = best
    except Exception:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("10.255.255.255", 1))
                cand = s.getsockname()[0]
                if cand and not cand.startswith("127."):
                    ip_out = cand
        except Exception:
            pass
    _lan_ip_cache["ts"] = now
    _lan_ip_cache["ip"] = ip_out
    return ip_out

def _model_host_state():
    host = model_server_host()
    lan = host == "0.0.0.0"
    ip = _lan_ip()
    m = MGR.status()
    a = SMGR.status()
    s = strata_status()
    my = MAYA.status()
    llama_running = bool(m.get("running") and m.get("port") != AVALON_PORT)
    llama_host = m.get("host", "127.0.0.1") if llama_running else host
    avalon_running = bool(a.get("running"))
    want_av_host = "0.0.0.0" if CFG.get("avalon_lan") else "127.0.0.1"
    avalon_host = a.get("host", "127.0.0.1") if avalon_running else want_av_host
    strata_running = bool(s.get("running"))
    maya_running = bool(my.get("running"))
    maya_host = my.get("host", "127.0.0.1") if maya_running else None
    needs_restart = []
    if llama_running and llama_host != host:
        needs_restart.append("llama.cpp")
    if avalon_running and avalon_host != want_av_host:
        needs_restart.append("avalon")
    return {
        "host": host,
        "lan": lan,
        "ip": ip,
        "avalon_lan": bool(CFG.get("avalon_lan")),
        "running": {
            "llama": {"running": llama_running, "host": llama_host,
                      "port": m.get("port") if llama_running else None,
                      "mismatch": llama_running and llama_host != host},
            "avalon": {"running": avalon_running, "host": avalon_host,
                       "port": AVALON_PORT if avalon_running else None,
                       "mismatch": avalon_running and avalon_host != want_av_host},
            "strata": {"running": strata_running, "port": s.get("port") if strata_running else None},
            "maya": {"running": maya_running, "host": maya_host,
                     "port": my.get("port") if maya_running else None},
        },
        "needs_restart": needs_restart,
    }

class ModelServerHostBody(BaseModel):
    host: str | None = None
    lan: bool | None = None
    restart: bool = False

@app.get("/api/server/host")
def api_server_host_get():
    return _model_host_state()

@app.post("/api/server/host")
@_engine_locked
def api_server_host_set(b: ModelServerHostBody):
    if b.host is not None:
        host = _normalize_model_host(b.host)
    elif b.lan is not None:
        host = "0.0.0.0" if b.lan else "127.0.0.1"
    else:
        host = model_server_host()
    CFG["model_server_host"] = host
    CFG["avalon_lan"] = (host == "0.0.0.0")
    _save_config_secure()

    restarted = []
    restart_errors = {}
    if b.restart:
        m = MGR.status()
        if m.get("running") and m.get("port") != AVALON_PORT and m.get("host", "127.0.0.1") != host:
            try:
                res = MGR.restart()
                if res.get("restarted"):
                    restarted.append("llama.cpp")
                else:
                    restart_errors["llama.cpp"] = res.get("reason", "could not restart")
            except HTTPException as e:
                restart_errors["llama.cpp"] = str(e.detail)
            except Exception as e:
                restart_errors["llama.cpp"] = str(e)
        a = SMGR.status()
        want_av_host = "0.0.0.0" if CFG.get("avalon_lan") else "127.0.0.1"
        if a.get("running") and a.get("profile") and a.get("host", "127.0.0.1") != want_av_host:
            try:
                SMGR.stop()
                SMGR.start(a["profile"])
                restarted.append("avalon")
            except HTTPException as e:
                restart_errors["avalon"] = str(e.detail)
            except Exception as e:
                restart_errors["avalon"] = str(e)

    state = _model_host_state()
    state["restarted"] = restarted
    state["restart_errors"] = restart_errors
    return state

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

@app.get("/api/avalon/access")
def api_avalon_access_get():
    return {"lan": bool(CFG.get("avalon_lan")), "api_key": CFG.get("avalon_api_key", ""),
            "ip": _lan_ip(), "port": AVALON_PORT}

@app.post("/api/avalon/access")
def api_avalon_access_set(b: AvalonAccessBody):
    if b.lan and not CFG.get("avalon_api_key"):
        CFG["avalon_api_key"] = secrets.token_urlsafe(24)
    CFG["avalon_lan"] = bool(b.lan)
    _save_config_secure()
    return _apply_avalon_access()

@app.post("/api/avalon/access/regenerate")
def api_avalon_access_regen():
    CFG["avalon_api_key"] = secrets.token_urlsafe(24)
    _save_config_secure()
    return _apply_avalon_access()

class StartReq(Request):
    pass

# ------------------------------------------------------- coding-agent registry
AGENTS_STATE_PATH = APP_DIR / "agent-registry.json"
PANEL_PROVIDER_ID = "inference-console"

def _load_agents_state():
    st = _read_json(AGENTS_STATE_PATH, {})
    if not isinstance(st, dict):
        st = {}
    if not isinstance(st.get("agents"), dict):
        st["agents"] = {}
    return st

def _save_agents_state(st):
    """Atomic, and never fatal: the agent configs are already written by the time this runs,
    so a read-only state dir must not turn a successful sync into a 500."""
    try:
        _write_json(AGENTS_STATE_PATH, st)
    except OSError as e:
        print(f"agent registry not saved: {e}", flush=True)

def _proc_ctx(pid):
    try:
        argv = [a.decode() for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if a]
        if "-c" in argv:
            return int(argv[argv.index("-c") + 1])
    except Exception:
        pass
    return 8192

def _server_facts(port, timeout: float = 1.5):
    """(model id, n_ctx) as the running server reports them over HTTP. /proc only exists on
    Linux, so the old cmdline probe told every agent `-c 8192` on macOS no matter what the
    server was really loaded with; /props answers the same question on every platform."""
    alias = nctx = None
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=timeout)
        if r.status_code == 200:
            data = (r.json() or {}).get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                alias = str(data[0]["id"])
    except Exception:
        pass
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/props", timeout=timeout)
        if r.status_code == 200:
            j = r.json() or {}
            nctx = (j.get("default_generation_settings") or {}).get("n_ctx") or j.get("n_ctx")
            nctx = int(nctx) if nctx else None
    except Exception:
        nctx = None
    if alias and ("/" in alias or "\\" in alias or alias.lower().endswith(".gguf")):
        alias = Path(alias.replace("\\", "/")).name.removesuffix(".gguf")
        alias = SPLIT_RE.sub("", alias) or None
    return alias, nctx

# ==================== STRATA (Niko1221/Strata) ====================
# Strata is a separate inference engine (github.com/Niko1221/Strata) serving the same
# Qwen3.8-Flash-Next family as the Avalon tab, but unlike Avalon it is a product: it ships
# its own desktop app, terminal monitor, model downloader, preset store and key management.
# So the panel drives it through its documented CLI (`strata launch --output json`,
# `--status`, `--stop`, `--list-presets`, `--plan`) and never parses Strata internals such
# as launch/<name>.json or the strata_control.management bridge — that bridge documents
# itself as an unaudited preview still under integration work, and its plan/execute
# preconditions belong to Strata's own Desktop host.
#
# Strata is not installed on this deployment yet. Every path therefore degrades to an
# explicit "not installed" state carrying the install command, and anything the docs do not
# define is returned as raw CLI output rather than mapped through invented field names.

STRATA_INSTALL_CMD = ("curl -fsSL --connect-timeout 15 --max-time 120 "
                      "https://github.com/Niko1221/Strata/releases/latest/download/install.sh "
                      "-o install.sh && sh install.sh")

STRATA_LOG = deque(maxlen=200)

_STRATA_TTL = 5.0
_strata_cache = {"ts": 0.0, "data": None}

def strata_log(line: str):
    STRATA_LOG.append(f"[{time.strftime('%H:%M:%S')}] {_redact_cmd(line)}")

def strata_bin() -> str | None:
    """Resolve the strata launcher. A broken symlink (an uninstalled app whose helper link
    survives) reads as absent, which is the correct answer here."""
    for cand in (CFG.get("strata_bin"), os.environ.get("STRATA_BIN"), shutil.which("strata"),
                 HOME / ".local/bin/strata", HOME / ".strata/bin/strata",
                 "/usr/local/bin/strata", "/opt/strata/bin/strata"):
        if cand and Path(str(cand)).exists():
            return str(cand)
    return None

def _strata_run(args: list[str], timeout: int = 25) -> dict:
    """Run the Strata CLI. Never raises. `json` is set only when stdout really was JSON, so
    a caller can tell a parsed result from a text one instead of assuming."""
    b = strata_bin()
    if not b:
        return {"ok": False, "rc": None, "installed": False, "json": None,
                "stdout": "", "stderr": "", "error": "strata CLI not found",
                "install_cmd": STRATA_INSTALL_CMD}
    # Output goes to temp files, not pipes: a server that `strata launch` leaves running
    # inherits stdout/stderr, and with pipes run() would wait on it until the timeout.
    fo, fe = tempfile.TemporaryFile(), tempfile.TemporaryFile()
    def _read_back(f, extra=None) -> str:
        try:
            f.seek(0)
            data = f.read()
        except (OSError, ValueError):
            data = b""
        if not data and extra:
            data = extra if isinstance(extra, bytes) else str(extra).encode()
        return data.decode("utf-8", errors="replace")
    try:
        p = subprocess.run([b] + args, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, timeout=timeout)
        rc, out_raw, err_raw = p.returncode, _read_back(fo, p.stdout), _read_back(fe, p.stderr)
    except subprocess.TimeoutExpired as e:
        raw_out = _read_back(fo, e.stdout)
        raw_err = _read_back(fe, e.stderr)
        out_s = raw_out.strip()
        err_s = raw_err.strip()
        tail_src = err_s or out_s
        tail_lines = [ln.strip() for ln in tail_src.splitlines() if ln.strip()][-3:]
        tail = " | ".join(tail_lines)[-300:] if tail_lines else ""
        detail = (f"strata timed out after {timeout}s — last output: {tail}"
                  if tail else f"strata timed out after {timeout}s (no output captured — still loading/downloading or blocked)")
        strata_log(f"timeout ({timeout}s): strata {' '.join(args)}")
        if tail:
            strata_log(f"timeout tail: {tail}")
        return {"ok": False, "rc": None, "installed": True, "json": None, "stdout": out_s[:6000],
                "stderr": err_s[:2000], "error": detail}
    except OSError as e:
        return {"ok": False, "rc": None, "installed": True, "json": None, "stdout": "",
                "stderr": "", "error": f"could not run strata: {e}"}
    finally:
        fo.close()
        fe.close()
    out = out_raw.strip()
    err = err_raw.strip()
    parsed = None
    # Strata can append a human-readable summary line after the JSON payload, which
    # breaks json.loads on the whole stdout. Decode the first JSON value instead;
    # raw_decode stops at the end of that value and ignores the trailing text.
    dec = json.JSONDecoder()
    for idx, ch in enumerate(out):
        if ch in "{[":
            try:
                val, _ = dec.raw_decode(out[idx:])
            except Exception:
                continue
            if isinstance(val, (dict, list)):
                parsed = val
                break
    return {"ok": rc == 0, "rc": rc, "installed": True,
            "json": parsed if isinstance(parsed, (dict, list)) else None,
            "stdout": out[:6000], "stderr": err[:2000], "error": None}

class StrataLaunchBody(BaseModel):
    preset: str | None = None
    family: str | None = None
    model: str | None = None
    model_path: str | None = None
    context: str | None = None          # Strata takes these as words, e.g. "128k"
    kv: str | None = None               # int8 | q4_0 | k8v4 | fp16
    parallel: int | None = None
    vision: str | None = None           # on | off | gpu | cpu
    mtp: str | None = None              # on | off (draft layer)
    drafting: str | None = None         # auto | mtp | dflash2 | off
    gpu: str | None = None              # e.g. "0,1"
    tune: str | None = None             # quick | thorough | skip
    retune: bool = False
    access: str | None = None           # local | lan | cloudflare | tailscale
    port: int | None = None
    no_api_key: bool = False
    new_key: bool = False
    save_preset: str | None = None
    restart: bool = False
    set_: list[str] | None = None       # --set key=value pairs
    plan: bool = False

def strata_build_args(b: "StrataLaunchBody", plan: bool) -> list[str]:
    """Translate the form into `strata launch` flags. Only documented flags are emitted, and
    an unset field emits nothing so Strata's own defaults and presets stay in charge."""
    args = ["launch"]
    if b.preset:
        args += ["--preset", b.preset]
    if b.family:
        args += ["--family", b.family]
    if b.model:
        args += ["--model", b.model]
    if b.model_path:
        args += ["--model-path", b.model_path]
    if b.context:
        args += ["--context", b.context]
    if b.kv:
        args += ["--kv", b.kv]
    if b.parallel:
        args += ["--parallel", str(b.parallel)]
    if b.vision:
        args += ["--vision", b.vision]
    if b.mtp:
        args += ["--mtp", b.mtp]
    if b.drafting:
        args += ["--drafting", b.drafting]
    if b.gpu:
        args += ["--gpu", b.gpu]
    if b.tune:
        args += ["--tune", b.tune]
    if b.retune:
        args += ["--retune"]
    eff_access = b.access or ("lan" if model_server_host() == "0.0.0.0" else None)
    if eff_access:
        args += ["--access", eff_access]
    if b.port:
        args += ["--port", str(b.port)]
    if b.no_api_key:
        args += ["--no-api-key"]
    if b.new_key:
        args += ["--new-key"]
    if b.save_preset:
        args += ["--save-preset", b.save_preset]
    for kv in (b.set_ or []):
        if kv and "=" in kv:
            args += ["--set", kv]
    if b.restart:
        args += ["--restart"]
    if plan:
        args += ["--plan", "--output", "json"]
    else:
        args += ["--yes", "--no-tui", "--output", "json"]
    return args

def _strata_remember(addr: dict):
    """Persist the address a launch reported, so liveness and agent sync can find the
    server after a panel restart. The key is never stored in the clear here."""
    st = dict(CFG.get("strata_last") or {})
    for k in ("address", "port", "model", "profile", "preset"):
        if addr.get(k) not in (None, ""):
            st[k] = addr[k]
    if st:
        CFG["strata_last"] = st
        _save_config_secure()

def _parse_ctx_words(v) -> int | None:
    """'128k' / '8192' / '1m' -> token count, matching how Strata spells contexts."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([km]?)", str(v).strip().lower())
    if not m:
        return None
    n = float(m.group(1)) * (1024 if m.group(2) == "k" else 1024 * 1024 if m.group(2) == "m" else 1)
    return int(n)

def _strata_port() -> int | None:
    last = CFG.get("strata_last") or {}
    for cand in (last.get("port"), CFG.get("strata_port")):
        try:
            n = int(cand)
            if n > 0:
                return n
        except (TypeError, ValueError):
            pass
    return None

def strata_health(port: int | None = None, timeout: float = 1.5) -> str:
    """Liveness from the HTTP surface, which is documented (OpenAI-compatible), rather than
    from a CLI status shape the docs do not define. /health first, then /v1/models."""
    port = port or _strata_port()
    if not port:
        return "unknown"
    for path in ("/health", "/v1/models"):
        try:
            r = httpx.get(f"http://127.0.0.1:{port}{path}", timeout=timeout)
            if r.status_code in (200, 503):
                return "ready" if r.status_code == 200 else "loading"
        except Exception:
            continue
    return "down"

def strata_status(refresh: bool = False) -> dict:
    """Memoized: _current_llm() and _chat_target() run on the 2.5s header poll, and each
    would otherwise fork `strata launch --status` — the same amplification that vitals() had.
    Only the CLI result is cached; liveness is re-checked over HTTP every call, which is a
    cheap loopback GET, so a server stopped outside the panel is still noticed at once."""
    now = time.time()
    cached = _strata_cache["data"]
    if not refresh and cached is not None and now - _strata_cache["ts"] < _STRATA_TTL:
        out = dict(cached)
        out["health"] = strata_health(out.get("port"))
        out["running"] = out["running"] and out["health"] in ("ready", "loading")
        return out
    st = _strata_status_now()
    _strata_cache["ts"] = now
    _strata_cache["data"] = st
    return dict(st)

def _strata_status_now() -> dict:
    b = strata_bin()
    if not b:
        return {"installed": False, "running": False, "health": "unknown",
                "install_cmd": STRATA_INSTALL_CMD,
                "note": "Strata CLI not found. Install it, or set strata_bin in config."}
    r = _strata_run(["launch", "--status", "--output", "json"], timeout=15)
    port = _strata_port()
    out = {"installed": True, "bin": _redact_cmd(b), "running": False,
           "health": strata_health(port), "port": port,
           "parsed": isinstance(r["json"], dict), "error": r["error"],
           "raw": r["stdout"] or r["stderr"] or ""}
    j = r["json"]
    if isinstance(j, dict):
        # Only lift keys we can name. Anything else stays in `raw` for the operator to read.
        for k in ("model", "profile", "preset", "address", "version"):
            if j.get(k) not in (None, ""):
                out[k] = j[k]
        p = j.get("port")
        try:
            if p and int(p) > 0:
                out["port"] = int(p)
                out["health"] = strata_health(out["port"])
        except (TypeError, ValueError):
            pass
        runs = j.get("running")
        if isinstance(runs, list) and runs and isinstance(runs[0], dict):
            # Strata >= 0.1.62 `--status --output json` shape: {"ok": true, "running":
            # [{name, profile, state, port, url, ...}]} instead of the older flat
            # serving/address shape. Same trust level: only lift keys we can name.
            r0 = runs[0]
            if out.get("model") in (None, "") and r0.get("name"):
                out["model"] = r0["name"]
            if out.get("preset") in (None, "") and r0.get("profile"):
                out["preset"] = r0["profile"]
            if out.get("address") in (None, "") and r0.get("url"):
                out["address"] = r0["url"]
            try:
                rp = int(r0.get("port") or 0)
                if rp > 0:
                    out["port"] = rp
                    out["health"] = strata_health(rp)
            except (TypeError, ValueError):
                pass
            if r0.get("state") in ("ready", "loading"):
                out["running"] = True
        serving = j.get("serving")
        if isinstance(serving, bool):
            out["running"] = serving
        elif serving is None and out["health"] in ("ready", "loading"):
            out["running"] = True
    elif out["health"] in ("ready", "loading"):
        out["running"] = True
    return out

def strata_presets() -> dict:
    """Presets from `strata launch --list-presets`. A failed run must read as a failure, not
    as "no presets": its stdout (an error message, or a partial payload left by a timeout)
    must never be mistaken for preset names."""
    r = _strata_run(["launch", "--list-presets", "--output", "json"], timeout=15)
    j = r["json"]
    if isinstance(j, list):
        return {"presets": [p if isinstance(p, dict) else {"name": str(p)} for p in j]}
    if isinstance(j, dict) and isinstance(j.get("presets"), list):
        return {"presets": [p if isinstance(p, dict) else {"name": str(p)} for p in j["presets"]]}
    if not r["ok"]:
        return {"presets": [], "error": _redact_cmd(r["error"] or r["stderr"] or
                                                    "strata launch --list-presets failed")}
    # Text output: keep one name per non-empty line rather than guessing at columns.
    lines = [ln.strip() for ln in (r["stdout"] or "").splitlines() if ln.strip()]
    return {"presets": [{"name": ln} for ln in lines]}

@app.get("/api/strata/status")
def api_strata_status():
    return strata_status()

@app.get("/api/strata/presets")
def api_strata_presets():
    return strata_presets()


class StrataPresetDeleteBody(BaseModel):
    name: str

@app.post("/api/strata/presets/delete")
def api_strata_preset_delete(b: StrataPresetDeleteBody):
    if not strata_bin():
        raise HTTPException(503, f"Strata CLI not found. Install it: {STRATA_INSTALL_CMD}")
    name = b.name.strip()
    if not name:
        raise HTTPException(400, "preset name required")
    r = _strata_run(["launch", "--delete-preset", name, "--output", "json"], timeout=30)
    if not r["ok"]:
        raise HTTPException(502, _redact_cmd(r["error"] or r["stderr"] or r["stdout"] or "delete-preset failed"))
    strata_log(f"deleted preset {name}")
    return {"deleted": name, **strata_presets()}

@app.get("/api/strata/key")
def api_strata_key(reveal: bool = False):
    """`strata launch --show-key` for the running launch. Masked by default; reveal=1 returns
    the raw key for the operator who is already authenticated against the panel."""
    if not strata_bin():
        raise HTTPException(503, f"Strata CLI not found. Install it: {STRATA_INSTALL_CMD}")
    r = _strata_run(["launch", "--show-key"], timeout=15)
    key = (r["stdout"] or "").strip().splitlines()[-1] if r["ok"] and r["stdout"] else ""
    if not key:
        return {"key_set": False, "masked": "", "note": _redact_cmd(r["error"] or r["stderr"] or "no key reported")}
    masked = (key[:4] + "…" + key[-4:]) if len(key) >= 8 else "(short key)"
    return {"key_set": True, "masked": masked, "key": key if reveal else ""}

@app.get("/api/strata/doctor")
def api_strata_doctor():
    """`strata doctor --live`: Strata's own environment/GPU/health report, raw text."""
    r = _strata_run(["doctor", "--live"], timeout=90)
    return {"ok": r["ok"], "raw": r["stdout"] or r["stderr"] or "", "error": r["error"]}

@app.get("/api/strata/update")
def api_strata_update():
    """`strata update --check`: report-only update check; applying it is the operator's call."""
    r = _strata_run(["update", "--check", "--output", "json"], timeout=60)
    return {"ok": r["ok"], "json": r["json"], "raw": r["stdout"] or r["stderr"] or "", "error": r["error"]}

@app.post("/api/strata/launch")
def api_strata_launch(b: StrataLaunchBody):
    if b.plan:   # read-only: no need to hold other engines' start/stop for it
        return _strata_launch(b)
    with ENGINE_LOCK:
        return _strata_launch(b)

def _strata_launch(b: StrataLaunchBody):
    if not strata_bin():
        raise HTTPException(503, f"Strata CLI not found. Install it: {STRATA_INSTALL_CMD}")
    opt = globals().get("OPT_AGENT")
    if not b.plan and opt is not None and getattr(opt, "thermal_lockout", False):
        raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
    busy = None if b.plan else _gpu_busy("strata")
    if busy:
        raise HTTPException(409, f"Stop {busy} first — Strata needs its GPU VRAM.")
    args = strata_build_args(b, plan=b.plan)
    # A plan is read-only, so it is worth the long timeout; a real launch downloads and
    # loads a model and must not be cut off mid-download by a short client-side wait.
    r = _strata_run(args, timeout=60 if b.plan else 900)
    cmd = _redact_cmd(shlex.join(["strata"] + args))
    if b.plan:
        return {"plan": True, "cmd": cmd, "json": r["json"],
                "raw": r["stdout"] or r["stderr"] or "", "ok": r["ok"], "error": r["error"]}
    if not r["ok"]:
        raise HTTPException(502, _redact_cmd(r["error"] or r["stderr"] or r["stdout"]
                                             or "strata launch failed"))
    j = r["json"] if isinstance(r["json"], dict) else {}
    addr = {"address": j.get("address") or j.get("url"), "port": j.get("port"),
            "model": j.get("model"), "preset": j.get("preset"), "profile": j.get("profile")}
    if addr.get("address"):
        m = re.search(r":(\d{2,5})\b", str(addr["address"]))
        if m and not addr.get("port"):
            addr["port"] = int(m.group(1))
    _strata_remember(addr)
    # Remember the context so agent sync advertises the real window, not the config default.
    ctx_src = j.get("context") or b.context
    n = _parse_ctx_words(ctx_src) if ctx_src else None
    if n:
        CFG["strata_ctx"] = n
        _save_config_secure()
    strata_log(f"launch: {cmd}")
    for ln in (r["stdout"] or r["stderr"] or "").splitlines()[-12:]:
        strata_log(ln)
    return {"started": True, "cmd": cmd, "json": r["json"],
            "raw": r["stdout"] or r["stderr"] or "", "state": strata_status(refresh=True)}

@app.post("/api/strata/stop")
@_engine_locked
def api_strata_stop():
    if not strata_bin():
        raise HTTPException(503, f"Strata CLI not found. Install it: {STRATA_INSTALL_CMD}")
    r = _strata_run(["launch", "--stop", "--output", "json"], timeout=120)
    if not r["ok"]:
        raise HTTPException(502, _redact_cmd(r["error"] or r["stderr"] or "strata stop failed"))
    strata_log("stop requested")
    return {"stopped": True, "json": r["json"], "raw": r["stdout"] or r["stderr"] or "",
            "state": strata_status(refresh=True)}

@app.get("/api/strata/telemetry")
def api_strata_telemetry():
    """Strata's server exposes /metrics and its own Monitor reads it, but the counter names
    are not llama.cpp's. Parse generically and report the names actually seen, so a mapping
    can be written against real output instead of guessed llama:* names."""
    port = _strata_port()
    out = {"port": port, "ready": False, "metrics": {}, "metric_keys": []}
    if not port:
        out["note"] = "no Strata address recorded yet — launch one from this tab"
        return out
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=1.5)
        out["ready"] = r.status_code == 200
        if not out["ready"]:
            out["note"] = f"/metrics returned {r.status_code}"
            return out
        seen, vals = [], {}
        for ln in r.text.splitlines():
            if ln.startswith("#") or not ln.strip():
                continue
            parts = ln.split()
            if len(parts) < 2:
                continue
            try:
                vals[parts[0]] = float(parts[-1])
            except ValueError:
                continue
            seen.append(parts[0])
        out["metric_keys"] = sorted(set(seen))[:120]
        out["metrics"] = {k: vals[k] for k in sorted(set(seen))[:120]}
    except Exception as e:
        out["note"] = f"could not read /metrics: {type(e).__name__}"
    return out

@app.get("/api/strata/log")
def api_strata_log():
    return {"log": "\n".join(list(STRATA_LOG)[-120:])}

# ---------------------------------------------------------------- maya api
@app.get("/api/maya/status")
def api_maya_status():
    return MAYA.status()

@app.get("/api/maya/configs")
def api_maya_configs():
    return {"configs": MAYA.discover_configs()}

class MayaStartBody(BaseModel):
    config: str
    switch: bool = False

@app.post("/api/maya/start")
def api_maya_start(b: MayaStartBody):
    return MAYA.switch(b.config) if b.switch else MAYA.start(b.config)

@app.post("/api/maya/switch")
def api_maya_switch(b: MayaStartBody):
    return MAYA.switch(b.config)

@app.post("/api/maya/stop")
def api_maya_stop():
    return MAYA.stop()

@app.get("/api/maya/log")
def api_maya_log():
    return MAYA.tail_log(max_lines=250)

@app.get("/api/maya/key")
def api_maya_key(reveal: bool = False, config: str | None = None):
    """Masked API key for the active (or specified) Maya config; reveal=1 returns the raw key."""
    key = MAYA.active_api_key(config)
    if not key:
        return {"key_set": False, "masked": "", "key": ""}
    return {"key_set": True, "masked": _mask_secret(key), "key": key if reveal else ""}

def _strata_alias() -> str:
    last = CFG.get("strata_last") or {}
    return str(last.get("model") or CFG.get("strata_alias") or "strata")

def _current_llm(prefer: str | None = None):
    """(alias, port, ctx, api_key, source) for whichever llama-server the panel manages is running.
    `prefer` pins the source: None/'auto' keeps the fallback order; a source name answers
    only that server, so the sync endpoint can say "this tab's server isn't running".
    Alias and context come from the server itself, falling back to manifest/panel state."""
    want = lambda s: prefer in (None, "auto", s)

    def from_server(fallback_alias, port, pid, fallback_ctx, key, source):
        alias, ctx = _server_facts(port)
        return (alias or fallback_alias), port, (ctx or fallback_ctx), key, source

    m = MGR.status()
    if want("panel") and m.get("running") and m.get("mode") == "router":
        rid = router_mode.model_for(m["port"]) or m.get("alias")
        return rid, m["port"], (router_mode.ctx_for(rid) or int(CFG.get("ctx", 8192) or 8192)), "", "panel"
    if want("panel") and m.get("running") and m["port"] != AVALON_PORT:
        return from_server(m.get("alias"), m["port"], m.get("pid"), _proc_ctx(m.get("pid")), "", "panel")
    a = SMGR.status()
    if want("avalon") and a.get("running"):
        return from_server(_avalon_target()["base"].lower() or "qwen3.8-flash-next", AVALON_PORT,
                           a.get("pid"), _proc_ctx(a.get("pid")), CFG.get("avalon_api_key", ""), "avalon")
    if want("avalon") and m.get("running"):  # discovery adopted the systemd avalon on 8086
        return from_server(_avalon_target()["base"].lower() or "qwen3.8-flash-next", AVALON_PORT,
                           m.get("pid"), _proc_ctx(m.get("pid")), CFG.get("avalon_api_key", ""), "avalon")
    s = strata_status()
    if want("strata") and s.get("running") and s.get("port"):
        # The key is only forwarded if the operator set strata_api_key deliberately. Strata
        # owns its own key (`strata launch --show-key`); auto-reading it would push a real
        # secret into every synced agent config and into panel state without being asked.
        return from_server(_strata_alias(), s["port"], None, int(CFG.get("strata_ctx") or 8192),
                           CFG.get("strata_api_key", ""), "strata")
    my = MAYA.status()
    if want("maya") and my.get("running") and my.get("port"):
        return (my.get("alias") or my.get("model_name") or "maya"), my["port"], \
            int(my.get("ctx") or 131072), MAYA.active_api_key(), "maya"
    return None

def _chat_target(target: str = ""):
    """(port, api_key) for whichever server can answer chat completions right now, else None.
    An explicit remote target ('remote:<id>') returns (base_url, api_key) instead."""
    if target:
        return remote_engines.chat_target(target)
    m = MGR.status()
    if m.get("running") and m.get("ready") and m["port"] != AVALON_PORT:
        return m["port"], ""
    a = SMGR.status()
    if a.get("running") and a.get("state") == "ready":
        return AVALON_PORT, CFG.get("avalon_api_key", "")
    if m.get("running") and m.get("ready"):  # discovery adopted the systemd avalon on 8086
        return AVALON_PORT, CFG.get("avalon_api_key", "")
    s = strata_status()
    if s.get("running") and s.get("port") and s.get("health") == "ready":
        return s["port"], CFG.get("strata_api_key", "")
    my = MAYA.status()
    if my.get("running") and my.get("state") == "ready" and my.get("port"):
        return my["port"], MAYA.active_api_key()
    return None

def _yaml_dump_block(val, col):
    s = yaml.safe_dump(val, sort_keys=False, default_flow_style=False).rstrip("\n")
    if s.endswith("\n..."):
        s = s[:-4].rstrip("\n")
    pad = " " * col
    return "\n".join(pad + ln if ln.strip() else ln for ln in s.splitlines())

def _yaml_set_top(text, key, value):
    """Replace (or append) one top-level key of a block-mapping YAML document, leaving
    every other byte alone. Returns None when the document shape is not one we can edit
    textually (flow mapping, non-mapping root, duplicate keys)."""
    try:
        root = yaml.compose(text) if text.strip() else None
    except yaml.YAMLError:
        return None
    if root is None:
        return _yaml_dump_block({key: value}, 0) + "\n"
    if not isinstance(root, yaml.MappingNode) or root.flow_style:
        return None
    pairs = [(k, v) for k, v in root.value if isinstance(k, yaml.ScalarNode) and k.value == key]
    if len(pairs) > 1:
        return None
    if not pairs:
        return (text.rstrip("\n") + "\n" if text.strip() else "") + _yaml_dump_block({key: value}, 0) + "\n"
    knode, old = pairs[0]
    start, end = old.start_mark.index, old.end_mark.index
    scalar_new = not isinstance(value, (dict, list))
    if isinstance(old, yaml.ScalarNode) or old.flow_style:
        if scalar_new or (isinstance(value, (dict, list)) and not value):
            inline = yaml.safe_dump([value], default_flow_style=True).strip()[1:-1].strip()
            return text[:start] + inline + text[end:]
        return text[:start].rstrip(" \t") + "\n" + _yaml_dump_block(value, 2) + text[end:]
    # Block collection: PyYAML ends it at the next token, which swallows any blank or
    # comment lines that precede the following key. Give those back to the text.
    lines = text[start:end].splitlines(keepends=True)
    while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("#")):
        lines.pop()
    end = start + sum(len(ln) for ln in lines)
    line_start = text.rfind("\n", 0, start) + 1
    if text[line_start:start].strip() == "":
        new = _yaml_dump_block(value, start - line_start) if not scalar_new else None
        if new is None:
            inline = yaml.safe_dump([value], default_flow_style=True).strip()[1:-1].strip()
            return text[:line_start].rstrip("\n").rstrip() + " " + inline + "\n" + text[end:]
        return text[:line_start] + new + "\n" + text[end:]
    return None

def _yaml_merge(path, apply):
    """Apply `apply(cfg)` to a YAML file. Changed top-level keys are rewritten textually so
    the user's comments and layout survive; if that is impossible the file is re-dumped and
    the result carries a warning naming the .bak copy. The original is always backed up."""
    path = Path(path)
    text = path.read_text() if path.exists() else ""
    try:
        cfg = yaml.safe_load(text) if text.strip() else {}
    except yaml.YAMLError:
        raise HTTPException(400, f"{path} is not valid YAML — fix it first")
    cfg = cfg or {}
    if not isinstance(cfg, dict):
        raise HTTPException(400, f"{path} is not a YAML mapping — fix it first")
    import copy
    new = copy.deepcopy(cfg)
    apply(new)
    out, warn = text, ""
    if any(k not in new for k in cfg):
        out = None
    else:
        for k, v in new.items():
            if k in cfg and cfg[k] == v:
                continue
            out = _yaml_set_top(out, k, v)
            if out is None:
                break
    if out is not None:
        try:
            if (yaml.safe_load(out) or {}) != new:
                out = None
        except yaml.YAMLError:
            out = None
    if out is None:
        out = yaml.safe_dump(new, sort_keys=False)
        if "#" in text:
            warn = f" (warning: could not edit in place, comments were dropped; original saved as {path.name}.bak)"
    _atomic_write(path, out if out.endswith("\n") else out + "\n", backup=True)
    return str(path) + warn

def _jsonc_load(text):
    """json.loads that survives JSONC (// and /* */ comments, trailing commas) — Zed and
    opencode both ship comment-bearing settings files, and a plain json.loads turns a
    perfectly good settings file into a hard "Expecting value: line 1" failure."""
    out, inner, i, n = [], [], 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                j += 1
            out.extend(text[i:j]); inner.extend([True] * (j - i)); i = j
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            out.append(c); inner.append(False); i += 1
    chars = []
    for idx, ch in enumerate(out):
        if ch == "," and not inner[idx]:
            k = idx + 1
            while k < len(out) and out[k] in " \t\r\n":
                k += 1
            if k < len(out) and out[k] in "}]":
                continue  # trailing comma
        chars.append(ch)
    return json.loads("".join(chars))

def _jsonc_skip(text, i):
    """Index of the next significant char at/after i, skipping whitespace and comments.
    Returns (index, saw_comment)."""
    n, saw = len(text), False
    while i < n:
        if text[i] in " \t\r\n":
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i, saw = (n if j < 0 else j), True
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i, saw = (n if j < 0 else j + 2), True
        else:
            break
    return i, saw

def _jsonc_string_end(text, i):
    j = i + 1
    while j < len(text):
        if text[j] == "\\":
            j += 2
            continue
        if text[j] == '"':
            return j + 1
        j += 1
    raise ValueError("unterminated string")

def _jsonc_members(text):
    """Top-level members of a JSONC object: ({key: (val_start, val_end, has_comment)},
    open_brace, end_of_last_member_or_its_comma). None if the root is not an object."""
    i, _ = _jsonc_skip(text, 0)
    if i >= len(text) or text[i] != "{":
        return None
    brace = i
    i += 1
    members, after_last = {}, i
    while True:
        i, _ = _jsonc_skip(text, i)
        if i >= len(text):
            return None
        if text[i] == "}":
            return members, brace, after_last
        if text[i] != '"':
            return None
        kend = _jsonc_string_end(text, i)
        key = json.loads(text[i:kend])
        i, _ = _jsonc_skip(text, kend)
        if i >= len(text) or text[i] != ":":
            return None
        i, _ = _jsonc_skip(text, i + 1)
        vstart, depth, last, has_c = i, 0, i, False
        while i < len(text):
            c = text[i]
            if c == '"':
                i = _jsonc_string_end(text, i)
                last = i
                continue
            if text.startswith("//", i) or text.startswith("/*", i):
                i, _ = _jsonc_skip(text, i)
                has_c = True
                continue
            if c in "{[":
                depth += 1
            elif c in "}]":
                if depth == 0:
                    break
                depth -= 1
            elif c == "," and depth == 0:
                break
            if c not in " \t\r\n":
                last = i + 1
            i += 1
        if key in members:
            return None  # duplicate keys: too ambiguous to edit textually
        members[key] = (vstart, last, has_c)
        after_last = last
        if i < len(text) and text[i] == ",":
            after_last = i + 1
            i += 1

def _jsonc_edit(text, old, new, path):
    """Rewrite only the changed top-level members of a JSONC document so comments elsewhere
    survive. Refuses (HTTP 409) rather than silently dropping a comment."""
    if any(k not in new for k in old):
        raise HTTPException(409, f"{path} has comments; refusing to remove keys from it automatically")
    for k, v in new.items():
        if k in old and old[k] == v:
            continue
        found = _jsonc_members(text)
        if found is None:
            raise HTTPException(409, f"{path} has comments and an unusual layout; not rewriting it "
                                     f"(would drop comments). Add the '{k}' entry by hand.")
        members, brace, after_last = found
        if k in members:
            vs, ve, has_c = members[k]
            if has_c:
                raise HTTPException(409, f"{path}: '{k}' contains comments; not rewriting it "
                                         f"(would drop them). Update '{k}' by hand or remove its comments.")
            ls = text.rfind("\n", 0, vs) + 1
            indent = re.match(r"[ \t]*", text[ls:vs]).group(0)
            val = json.dumps(v, indent=2).replace("\n", "\n" + indent)
            text = text[:vs] + val + text[ve:]
        else:
            m = re.search(r"\n([ \t]+)\S", text[brace:])
            indent = m.group(1) if m else "  "
            entry = "\n" + indent + json.dumps(k) + ": " + json.dumps(v, indent=2).replace("\n", "\n" + indent)
            if members and not text[:after_last].rstrip().endswith(","):
                entry = "," + entry
            text = text[:after_last] + entry + text[after_last:]
            if not members:
                close = _jsonc_skip(text, after_last + len(entry))[0]
                if text[after_last + len(entry):close].find("\n") < 0:
                    text = text[:after_last + len(entry)] + "\n" + text[after_last + len(entry):]
    try:
        ok = _jsonc_load(text) == new
    except ValueError:
        ok = False
    if not ok:
        raise HTTPException(409, f"{path} has comments and could not be edited safely; not rewriting it")
    return text

def _json_merge(path, apply, default=None):
    """Apply `apply(cfg)` to a JSON settings file, atomically and with a .bak copy. Plain
    JSON is re-dumped; JSONC (comments) gets a targeted textual edit so comments survive,
    or a clear refusal when the change would land on top of a comment."""
    import copy
    path = Path(path)
    cfg, text, strict = (copy.deepcopy(default) if default is not None else {}), None, True
    if path.exists():
        text = path.read_text()
        try:
            cfg = json.loads(text)
        except json.JSONDecodeError:
            cfg = _jsonc_load(text)  # raises with a usable message if it really is broken
            strict = False
        if not isinstance(cfg, dict):
            raise HTTPException(400, f"{path} is not a JSON object")
    new = copy.deepcopy(cfg)
    apply(new)
    if text is None or strict:
        out = json.dumps(new, indent=2)
    else:
        out = _jsonc_edit(text, cfg, new, path)
    _atomic_write(path, out, backup=True)
    return str(path)

def _yaml_upsert(path, parent, key, value):
    """Set <parent>.<key> in a YAML file and leave every other byte alone. Round-tripping the
    whole document through safe_load/safe_dump (the old approach) re-indented and stripped
    the comments out of files like ~/.hermes/config.yaml on every single sync."""
    path = Path(path)
    text = path.read_text() if path.exists() else ""
    try:
        root = yaml.compose(text) if text.strip() else None
    except yaml.YAMLError:
        raise HTTPException(400, f"{path} is not valid YAML — fix it first")

    def dump_block(val, col):
        s = yaml.safe_dump(val, sort_keys=False, default_flow_style=False).rstrip("\n")
        pad = " " * col
        return "\n".join(pad + ln if ln.strip() else ln for ln in s.splitlines())

    if isinstance(root, yaml.MappingNode):
        tops = {k.value: v for k, v in root.value if isinstance(k, yaml.ScalarNode)}
        pval = tops.get(parent)
        if isinstance(pval, yaml.MappingNode) and not pval.flow_style:
            pair = next(((kn, vn) for kn, vn in pval.value
                         if isinstance(kn, yaml.ScalarNode) and kn.value == key), None)
            if pair:
                knode, old = pair
                start, end = old.start_mark.index, old.end_mark.index
                line_start = text.rfind("\n", 0, start) + 1
                seg = text[start:end]
                tail_nl = "\n" if seg.endswith("\n") else ""
                if text[line_start:start].strip() == "":     # value sits on its own lines
                    text = text[:line_start] + dump_block(value, start - line_start) + tail_nl + text[end:]
                else:                                        # inline value after `key: `
                    col = knode.start_mark.column + 2
                    text = text[:start] + "\n" + dump_block(value, col) + "\n" + text[end:].lstrip("\n")
            elif pval.value:
                col = pval.value[0][0].start_mark.column
                at = pval.value[-1][1].end_mark.index
                tail = text[at:]
                if tail.startswith("\n"):
                    tail = tail[1:]
                text = text[:at].rstrip("\n") + "\n" + dump_block({key: value}, col) + "\n" + tail
            else:
                root = None  # empty/flow-style parent: fall through to the full rewrite
        elif parent not in tops:
            text = (text.rstrip("\n") + "\n" if text.strip() else "") + \
                f"{parent}:\n" + dump_block({key: value}, 2)
        else:
            root = None  # parent is a scalar/flow mapping: full rewrite below
    else:
        root = None
    if root is None:
        cfg = yaml.safe_load(text) or {}
        if not isinstance(cfg, dict):
            raise HTTPException(400, f"{path} is not a YAML mapping — fix it first")
        sub = cfg.setdefault(parent, {})
        if not isinstance(sub, dict):
            raise HTTPException(400, f"{path}: '{parent}' is not a mapping — fix it first")
        sub[key] = value
        text = yaml.safe_dump(cfg, sort_keys=False)
    _atomic_write(path, text if text.endswith("\n") else text + "\n", backup=True)
    return str(path)

def _toml_strip_section(text, headers):
    out, skip = [], False
    for ln in text.splitlines():
        head = ln.split("#", 1)[0].strip()
        if head.startswith("[") and head.endswith("]"):
            skip = head in headers
        if not skip:
            out.append(ln)
    return "\n".join(out).rstrip() + "\n"

def _w_omp(alias, base, ctx, key=""):
    prov = {"baseUrl": base + "/v1", "api": "openai-completions",
            "auth": "apiKey" if key else "none",
            "models": [{"id": alias, "name": alias, "api": "openai-completions",
                        "reasoning": False, "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "contextWindow": max(ctx, 8192), "maxTokens": min(8192, max(ctx, 8192))}]}
    if key:
        prov["apiKey"] = key
    return _yaml_upsert(HOME / ".omp/agent/models.yml", "providers", PANEL_PROVIDER_ID, prov) \
        + " — omp: omp --model inference-console/" + alias

def _w_opencode(alias, base, ctx, key=""):
    def apply(cfg):
        opts = {"baseURL": base + "/v1"}
        if key:
            opts["apiKey"] = key
        cfg.setdefault("provider", {})[PANEL_PROVIDER_ID] = {
            "npm": "@ai-sdk/openai-compatible",
            "options": opts,
            "models": {alias: {"name": alias}}}
    return _json_merge(HOME / ".config/opencode/opencode.json", apply) + " — opencode: provider inference-console"

def _w_codex(alias, base, ctx, key=""):
    path = Path(HOME / ".codex/config.toml")
    old = path.read_text() if path.exists() else ""
    old = _toml_strip_section(old, {"[model_providers." + PANEL_PROVIDER_ID + "]", "[profiles." + PANEL_PROVIDER_ID + "]"})
    key_ln = f"experimental_bearer_token = \"{key}\"\n" if key else ""
    block = (f"\n[model_providers.{PANEL_PROVIDER_ID}]\nname = \"Inference Console\"\n"
             f"base_url = \"{base}/v1\"\nwire_api = \"chat\"\n{key_ln}"
             f"\n[profiles.{PANEL_PROVIDER_ID}]\nmodel_provider = \"{PANEL_PROVIDER_ID}\"\nmodel = \"{alias}\"\n")
    import tomllib
    merged = old + block
    tomllib.loads(merged)  # validate before touching the user's config
    _atomic_write(path, merged, backup=True)
    return str(path) + " — codex: codex --profile inference-console"

def _w_aider(alias, base, ctx, key=""):
    def apply(cfg):
        cfg["openai-api-base"] = base + "/v1"
        cfg["openai-api-key"] = key or "panel"
        cfg["model"] = "openai/" + alias
    return _yaml_merge(HOME / ".aider.conf.yml", apply) + " — aider: aider (model openai/" + alias + ")"

def _w_zed(alias, base, ctx):
    def apply(cfg):
        lm = cfg.setdefault("language_models", {}).setdefault("openai", {})
        lm["api_url"] = base + "/v1"
        # Merge instead of replacing: available_models is the user's own list of models
        # behind the openai provider, and wiping it unregisters everything else they had.
        keep = [m for m in (lm.get("available_models") or []) if (m or {}).get("name") != alias]
        lm["available_models"] = [{"name": alias, "max_tokens": max(ctx, 8192), "tool_call": True}] + keep
    return _json_merge(HOME / ".config/zed/settings.json", apply) + " — zed: openai provider model " + alias

def _w_continue(alias, base, ctx, key=""):
    def apply(cfg):
        models = [m for m in cfg.get("models", []) if m.get("name") != alias]
        models.append({"name": alias, "provider": "openai", "model": alias,
                       "apiBase": base + "/v1", "apiKey": key or "panel", "capabilities": ["tool_use"]})
        cfg["models"] = models
    return _yaml_merge(HOME / ".continue/config.yaml", apply) + " — continue: model " + alias

def _w_claude(alias, base, ctx, key):
    tok = key or "panel"
    try:
        r = httpx.post(base + "/v1/messages", json={"model": alias, "max_tokens": 1,
                       "messages": [{"role": "user", "content": "hi"}]},
                       headers={"anthropic-version": "2023-06-01",
                                "x-api-key": tok,
                                "Authorization": f"Bearer {tok}"}, timeout=20)
    except httpx.HTTPError:
        raise HTTPException(400, "server unreachable for /v1/messages probe")
    if r.status_code == 404:
        raise HTTPException(400, "this server has no Anthropic-compat /v1/messages endpoint")
    if r.status_code >= 400:
        # 401/403 here almost always means a mismatched key; writing the env block anyway
        # leaves Claude Code pointing at a server that will refuse every request.
        raise HTTPException(400, f"/v1/messages returned {r.status_code}: {(r.text or '')[:200]}")
    def apply(cfg):
        cfg.setdefault("env", {}).update({
            "ANTHROPIC_BASE_URL": base,
            "ANTHROPIC_AUTH_TOKEN": tok,
            "ANTHROPIC_MODEL": alias})
    return _json_merge(HOME / ".claude/settings.json", apply) + " — claude-code: env points at " + base

def _w_pi(alias, base, ctx, key):
    path = HOME / ".pi/agent/models.json"
    def apply(cfg):
        cfg.setdefault("providers", {})[PANEL_PROVIDER_ID] = {
            "baseUrl": base + "/v1", "api": "openai-completions", "apiKey": key or "none",
            "models": [{"id": alias, "name": alias, "api": "openai-completions",
                        "provider": PANEL_PROVIDER_ID, "reasoning": False, "input": ["text"],
                        "contextWindow": max(ctx, 8192), "maxTokens": min(8192, max(ctx, 8192))}]}
    _json_merge(path, apply, default={"$schema": "https://pi.dev/schemas/models.schema.json", "providers": {}})
    return str(path) + " — pi: provider inference-console"

def _w_hermes(alias, base, ctx, key):
    prov = {"name": "Inference Console", "base_url": base + "/v1",
            "default_model": alias, "model": alias,
            "models": {alias: {}}, "models_discovered": True}
    if key:
        prov["api_key"] = key
    return _yaml_upsert(HOME / ".hermes/config.yaml", "providers", PANEL_PROVIDER_ID, prov) \
        + " — hermes: pick /model custom:inference-console"

def _w_kimi(alias, base, ctx, key):
    path = HOME / ".kimi-code/config.toml"
    old = path.read_text() if path.exists() else ""
    old = _toml_strip_section(old, {"[providers." + PANEL_PROVIDER_ID + "]", '[models."' + alias + '"]'})
    block = (f"\n[providers.{PANEL_PROVIDER_ID}]\nname = \"Inference Console\"\ntype = \"openai\"\n"
             f"baseUrl = \"{base}/v1\"\napiKey = \"{key or 'panel'}\"\n"
             f"\n[models.\"{alias}\"]\nprovider = \"{PANEL_PROVIDER_ID}\"\nname = \"{alias} via Inference Console\"\n")
    import tomllib
    merged = old + block
    tomllib.loads(merged)  # validate before touching the user's config
    _atomic_write(path, merged, backup=True)
    return str(path) + " — kimi: model inference-console/" + alias

AGENTS = {
    "omp":         ("omp (oh-my-pi)",     lambda a, b, c, k: _w_omp(a, b, c, k),      "selector inference-console/<alias>"),
    "pi":          ("pi",                 lambda a, b, c, k: _w_pi(a, b, c, k),       "selector inference-console/<alias>"),
    "opencode":    ("OpenCode",           lambda a, b, c, k: _w_opencode(a, b, c, k), "provider inference-console"),
    "codex":       ("Codex CLI",          lambda a, b, c, k: _w_codex(a, b, c, k),    "codex --profile inference-console"),
    "aider":       ("Aider",              lambda a, b, c, k: _w_aider(a, b, c, k),    "openai/<alias>"),
    "zed":         ("Zed",                lambda a, b, c, k: _w_zed(a, b, c),         "merges into Zed openai available_models"),
    "continue":    ("Continue",           lambda a, b, c, k: _w_continue(a, b, c, k), "adds model row"),
    "claude-code": ("Claude Code",        _w_claude,                                  "needs /v1/messages; rewrites ANTHROPIC_BASE_URL"),
    "hermes":      ("Hermes Agent",       lambda a, b, c, k: _w_hermes(a, b, c, k),   "then pick /model custom:inference-console"),
    "kimi":        ("Kimi Code",          lambda a, b, c, k: _w_kimi(a, b, c, k),     "model inference-console/<alias>"),
}

@app.get("/api/agents")
def api_agents(source: str | None = None):
    m = MGR.status()
    a = SMGR.status()
    s = strata_status()
    my = MAYA.status()
    sources = {
        "panel": bool(m.get("running") and m["port"] != AVALON_PORT),
        "avalon": bool(a.get("running") or (m.get("running") and m["port"] == AVALON_PORT)),
        "strata": bool(s.get("running") and s.get("port")),
        "maya": bool(my.get("running") and my.get("port")),
    }
    targets = {}
    for src_name, up in sources.items():
        if not up:
            targets[src_name] = None
            continue
        cur = _current_llm(src_name)
        targets[src_name] = {"alias": cur[0], "port": cur[1], "ctx": cur[2], "source": cur[4]} if cur else None
    src = (source or "auto").lower()
    running = _current_llm(None if src == "auto" else src)
    return {"agents": [{"id": k, "label": v[0], "hint": v[2]} for k, v in AGENTS.items()],
            "registry": _load_agents_state(),
            "running": [running[0], running[1], running[2], running[4]] if running else None,
            "sources": sources,
            "targets": targets,
            "proxy": PROXY.status()}

class AgentSyncBody(BaseModel):
    agents: list[str]
    source: str | None = None  # auto | panel | avalon | strata | maya
    proxy: bool = False        # point agents at the stable proxy port instead of the engine

@app.post("/api/agents/sync")
def api_agents_sync(b: AgentSyncBody):
    src = (b.source or "auto").lower()
    cur = _current_llm(None if src == "auto" else src)
    if not cur:
        if src == "auto":
            raise HTTPException(409, "no running server — start a model first")
        raise HTTPException(409, f"the {src} server isn't running — start it on its tab first")
    alias, port, ctx, key, source = cur
    base = f"http://127.0.0.1:{port}"
    if b.proxy:
        via = PROXY.agent_target()
        if not via:
            raise HTTPException(409, "the stable proxy is not listening — enable it on the Requests tab")
        base, key = via
        port = PROXY.settings()["port"]
    st = _load_agents_state()
    out = {}
    for aid in b.agents:
        if aid not in AGENTS:
            out[aid] = {"ok": False, "detail": "unknown agent"}
            continue
        try:
            detail = AGENTS[aid][1](alias, base, ctx, key)
            st.setdefault("agents", {})[aid] = {"alias": alias, "port": port, "synced_at": time.time()}
            out[aid] = {"ok": True, "detail": detail}
        except HTTPException as e:
            out[aid] = {"ok": False, "detail": str(e.detail)}
        except Exception as e:
            out[aid] = {"ok": False, "detail": f"{type(e).__name__}: {e}"}
    if any(v["ok"] for v in out.values()):
        st.update(alias=alias, port=port, source=source, synced_at=time.time())
        _save_agents_state(st)
    return {"results": out, "alias": alias, "port": port, "source": source}


class StartBody(BaseModel):
    model: str
    preset: str = "auto"
    extra_args: str = ""
    ctx: int | None = None
    ngl: int | None = None
    threads: int | None = None
    fa: str = "auto"
    ctk: str = ""
    ctv: str = ""
    parallel: int | None = None
    batch: int | None = None
    ubatch: int | None = None
    ncmoe: int | None = None
    mlock: bool = False
    no_mmap: bool = False
    draft: str = ""
    draft_max: int = 16
    draft_min: int = 0
    ot: str = ""
    tensor_split: str = ""
    tbatch: int | None = None
    keep: int | None = None
    jinja: str = "on"
    save_profile: bool = True
    knobs: dict = {}
    rpc: bool = False          # EXPERIMENTAL: add --rpc <remote rpc_endpoints> (F4)

@app.post("/api/server/start")
def api_start(b: StartBody):
    return MGR.start(
        b.model, preset=b.preset, extra_args=b.extra_args, ctx=b.ctx,
        ngl=b.ngl, threads=b.threads, fa=b.fa, ctk=b.ctk, ctv=b.ctv,
        parallel=b.parallel, batch=b.batch, ubatch=b.ubatch,
        ncmoe=b.ncmoe, mlock=b.mlock, no_mmap=b.no_mmap,
        draft=b.draft, draft_max=b.draft_max, draft_min=b.draft_min,
        ot=b.ot, tensor_split=b.tensor_split, tbatch=b.tbatch, keep=b.keep,
        jinja=b.jinja, save_profile=b.save_profile, knobs=b.knobs,
        router=router_mode.enabled(),
        rpc=remote_engines.rpc_endpoints() if b.rpc else "",
    )

@app.post("/api/server/stop")
def api_stop():
    return MGR.stop()

# ---------------------------------------------------------------- settings api
class SettingsBody(BaseModel):
    model_dirs: list[str] | None = None
    server_binary: str | None = None
    ctx: int | None = None
    port_base: int | None = None
    model_server_host: str | None = None
    idle_unload_min: int | None = None
    vram_reserve_mb: int | None = None
    hf_token: str | None = None
    strata_bin: str | None = None
    strata_alias: str | None = None
    strata_api_key: str | None = None
    agent_llm_provider: str | None = None
    agent_llm_url: str | None = None
    agent_llm_key: str | None = None
    agent_llm_model: str | None = None
    agent_llm_headers: str | None = None
    agent_llm_fallback_local: bool | None = None
    agent_llm_local_min_params_b: float | None = None
    agent_llm_local_min_file_gb: float | None = None

@app.get("/api/settings")
def api_settings_get():
    bin_path = CFG.get("server_binary", BIN)
    caps = bin_caps(bin_path)
    dirs_info = []
    for d in CFG.get("model_dirs", []):
        p = Path(d).expanduser()
        exists = p.is_dir()
        free_gb = None
        if exists:
            try:
                free_gb = round(shutil.disk_usage(str(p)).free / 2**30, 1)
            except Exception:
                pass
        dirs_info.append({"path": d, "exists": exists, "free_gb": free_gb})
    tok = CFG.get("hf_token", "")
    env_tok = bool(os.environ.get("HF_TOKEN"))
    masked = (tok[:4] + "…" + tok[-4:]) if len(tok) >= 8 else ("(from $HF_TOKEN)" if env_tok else "")
    skey = CFG.get("strata_api_key", "")
    skey_masked = (skey[:4] + "…" + skey[-4:]) if len(skey) >= 8 else ""
    akey = CFG.get("agent_llm_key", "")
    akey_masked = (akey[:4] + "…" + akey[-4:]) if len(akey) >= 8 else ""
    sbin = strata_bin()
    return {
        "model_dirs": CFG.get("model_dirs", []),
        "dirs_info": dirs_info,
        "disks": dirs_info,
        "server_binary": bin_path,
        "bin_caps": caps,
        "caps": caps,
        "ctx": int(CFG.get("ctx", 8192) or 8192),
        "port_base": int(CFG.get("port_base", 8830) or 8830),
        "model_server_host": model_server_host(),
        "model_server_lan": model_server_host() == "0.0.0.0",
        "lan_ip": _lan_ip(),
        "idle_unload_min": int(CFG.get("idle_unload_min", 0) or 0),
        "vram_reserve_mb": int(CFG.get("vram_reserve_mb", 512) or 512),
        "hf_token_set": bool(tok) or env_tok,
        "hf_token_masked": masked,
        "hf_token_preview": masked,
        "config_path": str(CONFIG_PATH),
        "strata_bin": CFG.get("strata_bin", ""),
        "strata_bin_resolved": sbin or "",
        "strata_installed": bool(sbin),
        "strata_alias": CFG.get("strata_alias", ""),
        "strata_api_key_set": bool(skey),
        "strata_api_key_masked": skey_masked,
        "strata_ctx": int(CFG.get("strata_ctx", 8192) or 8192),
        "agent_llm_provider": CFG.get("agent_llm_provider", "custom"),
        "agent_llm_url": CFG.get("agent_llm_url", ""),
        "agent_llm_model": CFG.get("agent_llm_model", ""),
        "agent_llm_headers": CFG.get("agent_llm_headers", ""),
        "agent_llm_key_set": bool(akey),
        "agent_llm_key_masked": akey_masked,
        "agent_llm_fallback_local": bool(CFG.get("agent_llm_fallback_local", True)),
        "agent_llm_local_min_params_b": CFG.get("agent_llm_local_min_params_b", 7),
        "agent_llm_local_min_file_gb": CFG.get("agent_llm_local_min_file_gb", 4),
    }

@app.post("/api/settings")
def api_settings_set(b: SettingsBody):
    if b.model_dirs is not None:
        cleaned = [d.strip() for d in b.model_dirs if d and d.strip()]
        if not cleaned:
            raise HTTPException(400, "At least one model directory is required")
        CFG["model_dirs"] = cleaned
        _model_cache.clear()
    if b.server_binary is not None and b.server_binary.strip():
        CFG["server_binary"] = str(Path(b.server_binary.strip()).expanduser())
    if b.ctx is not None:
        CFG["ctx"] = max(512, min(1048576, int(b.ctx)))
    if b.port_base is not None:
        CFG["port_base"] = max(1024, min(65000, int(b.port_base)))
    if b.model_server_host is not None:
        host = _normalize_model_host(b.model_server_host)
        CFG["model_server_host"] = host
        CFG["avalon_lan"] = (host == "0.0.0.0")
    if b.idle_unload_min is not None:
        CFG["idle_unload_min"] = max(0, min(1440, int(b.idle_unload_min)))
    if b.vram_reserve_mb is not None:
        CFG["vram_reserve_mb"] = max(0, min(16384, int(b.vram_reserve_mb)))
    if b.hf_token is not None:
        val = b.hf_token.strip()
        if val == "clear":
            CFG["hf_token"] = ""
        elif val and val != "__keep__":
            CFG["hf_token"] = val
    if b.strata_bin is not None:
        CFG["strata_bin"] = b.strata_bin.strip()
    if b.strata_alias is not None:
        CFG["strata_alias"] = b.strata_alias.strip()
    if b.strata_api_key is not None:
        val = b.strata_api_key.strip()
        if val == "clear":
            CFG["strata_api_key"] = ""
        elif val and val != "__keep__":
            CFG["strata_api_key"] = val
    if b.agent_llm_provider is not None:
        CFG["agent_llm_provider"] = b.agent_llm_provider.strip() or "custom"
    if b.agent_llm_url is not None:
        CFG["agent_llm_url"] = b.agent_llm_url.strip()
    if b.agent_llm_model is not None:
        CFG["agent_llm_model"] = b.agent_llm_model.strip()
    if b.agent_llm_headers is not None:
        CFG["agent_llm_headers"] = b.agent_llm_headers.strip()
    if b.agent_llm_key is not None:
        val = b.agent_llm_key.strip()
        if val == "clear":
            CFG["agent_llm_key"] = ""
        elif val and val != "__keep__":
            CFG["agent_llm_key"] = val
    if b.agent_llm_fallback_local is not None:
        CFG["agent_llm_fallback_local"] = bool(b.agent_llm_fallback_local)
    if b.agent_llm_local_min_params_b is not None:
        CFG["agent_llm_local_min_params_b"] = max(0.0, min(2000.0, float(b.agent_llm_local_min_params_b)))
    if b.agent_llm_local_min_file_gb is not None:
        CFG["agent_llm_local_min_file_gb"] = max(0.0, min(2000.0, float(b.agent_llm_local_min_file_gb)))
    _save_config_secure()
    return api_settings_get()

# ---------------------------------------------------------------- panel process (restart)
PANEL_STARTED_AT = time.time()

def _self_argv() -> list:
    """argv that re-launches this panel exactly as it was invoked, with a resolved
    interpreter and script/shim path so execv works after a cd or a PATH change."""
    argv = list(sys.argv) or [str(Path(__file__).resolve())]
    first = Path(argv[0])
    if first.exists():
        argv[0] = str(first.resolve())
    else:
        found = shutil.which(argv[0])
        if found:
            argv[0] = found
    return [sys.executable] + argv

def _restart_self(argv: list, delay: float):
    """Replace this process image in place. Nothing else is forked, so the PID stays the
    same (systemd keeps tracking it) and the llama-server/Avalon/Strata children, which run
    in their own sessions, keep serving; the panel re-adopts them from its state files."""
    time.sleep(delay)
    print(f"panel: restarting in place: {' '.join(argv)}", flush=True)
    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except Exception:
            pass
    try:
        os.execv(sys.executable, argv)
    except OSError as e:
        # Do not exit: a failed restart must leave the running panel serving.
        print(f"panel: restart failed, still serving: {e}", flush=True)

class RestartBody(BaseModel):
    delay_ms: int = 600

@app.get("/api/panel/ping")
def api_panel_ping():
    argv = _self_argv()
    return {"ok": True, "pid": os.getpid(), "port": PORT,
            "started_at": PANEL_STARTED_AT, "uptime_s": round(time.time() - PANEL_STARTED_AT, 1),
            "argv": argv, "restartable": Path(argv[0]).exists()}

@app.post("/api/panel/restart")
def api_panel_restart(b: RestartBody | None = None):
    argv = _self_argv()
    if not Path(argv[0]).exists():
        raise HTTPException(400, f"cannot restart: interpreter not found: {argv[0]}")
    delay = max(0.0, min(5.0, (b.delay_ms if b else 600) / 1000))
    _save_sessions()  # keep the tab signed in across the re-exec
    threading.Thread(target=_restart_self, args=(argv, delay), daemon=True).start()
    return {"ok": True, "pid": os.getpid(), "argv": argv, "delay_s": delay}

# ---------------------------------------------------------------- engine setup (one-click installs)
# One background job at a time: download/build runs stream log lines the UI polls.
# The panel admin API can already launch arbitrary binaries, so installing official
# upstream artifacts here stays inside the same trust boundary — but every install
# still requires an explicit confirm from the UI.
SETUP_JOB = {"name": None, "state": "idle", "log": deque(maxlen=500), "started": 0.0}
_SETUP_LOCK = threading.Lock()

def _setup_log(line: str):
    SETUP_JOB["log"].append(line)

def _llama_asset_name(sysname: str, machine: str, variant: str = "auto") -> str | None:
    """Which official llama.cpp release asset fits this host + backend variant."""
    machine = (machine or "").lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    if sysname.startswith("darwin"):
        return f"bin-macos-{'arm64' if arch == 'arm64' else 'x64'}.tar.gz"
    if sysname.startswith("win"):
        if variant == "cpu":
            return f"bin-win-cpu-{arch}.zip"
        return f"bin-win-vulkan-{arch}.zip"
    if sysname.startswith("linux"):
        if variant == "cpu":
            return f"bin-ubuntu-{arch}.tar.gz"
        return f"bin-ubuntu-vulkan-{arch}.tar.gz"
    return None

def _pick_llama_asset(assets: list[dict], sysname: str, machine: str,
                      variant: str = "auto") -> dict | None:
    """assets = [{name, browser_download_url}]. cuda variants match any cuda build."""
    want = _llama_asset_name(sysname, machine, variant)
    if not want:
        return None
    names = [a.get("name", "") for a in assets]
    if variant.startswith("cuda"):
        arch = "arm64" if (machine or "").lower() in ("arm64", "aarch64") else "x64"
        toks = ("cuda", arch)
        for n in names:
            if n.startswith("llama-") and all(t in n for t in toks) and (n.endswith(".tar.gz") or n.endswith(".zip")):
                return next(a for a in assets if a.get("name") == n)
        return None
    for a in assets:
        if a.get("name", "").endswith(want) and a["name"].startswith("llama-"):
            return a
    return None

def _latest_llama_release() -> tuple[str, dict] | None:
    """First recent release that actually carries binary assets (the 'latest' endpoint
    sometimes points at an assets-less nightly tag)."""
    try:
        r = httpx.get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8",
                      headers={"User-Agent": "inference-console"}, timeout=20)
        r.raise_for_status()
        for rel in r.json():
            assets = rel.get("assets") or []
            if assets:
                return rel.get("tag_name", ""), {a["name"]: a.get("browser_download_url", "") for a in assets}
    except Exception as e:
        _setup_log(f"llama.cpp: release lookup failed: {type(e).__name__}: {e}")
    return None

def _install_llama(variant: str = "auto"):
    rel = _latest_llama_release()
    if not rel:
        raise HTTPException(503, "could not reach the llama.cpp releases API")
    tag, urls = rel
    assets = [{"name": n, "browser_download_url": u} for n, u in urls.items()]
    asset = _pick_llama_asset(assets, sys.platform, platform.machine(), variant)
    if not asset or not asset.get("browser_download_url"):
        raise HTTPException(400, f"no llama.cpp build for {sys.platform}/{platform.machine()} variant={variant}")
    name = asset["name"]
    dest = APP_DIR / f"llama-{tag}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    archive = dest / name
    _setup_log(f"llama.cpp: downloading {name}")
    got = 0
    last_report = 0.0
    with httpx.stream("GET", asset["browser_download_url"], timeout=httpx.Timeout(30, read=300),
                      follow_redirects=True) as r:
        r.raise_for_status()
        with open(archive, "wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
                got += len(chunk)
                if time.time() - last_report > 2:
                    last_report = time.time()
                    _setup_log(f"  … {got / 2**20:.0f} MB")
    _setup_log(f"llama.cpp: extracting into {dest}")
    if name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(dest, filter="data")
    else:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    archive.unlink(missing_ok=True)
    exe = "llama-server.exe" if sys.platform.startswith("win") else "llama-server"
    hits = [p for p in dest.rglob(exe) if p.is_file()]
    if not hits:
        raise HTTPException(500, "archive extracted but no llama-server binary found")
    binary = hits[0]
    binary.chmod(0o755)
    CFG["server_binary"] = str(binary)
    _save_config_secure()
    caps = bin_caps(str(binary))
    _setup_log(f"llama.cpp: installed {caps.get('version') or tag} at {binary}")
    _setup_log("server_binary updated in config — the llama.cpp tab now uses this build")

def _install_strata():
    _setup_log("Strata: running the official installer")
    try:
        p = subprocess.run(["sh", "-c", STRATA_INSTALL_CMD], capture_output=True, text=True,
                           timeout=900)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Strata installer timed out after 900s")
    for ln in ((p.stdout or "") + "\n" + (p.stderr or "")).splitlines():
        if ln.strip():
            _setup_log(ln)
    if p.returncode != 0:
        raise HTTPException(502, f"Strata installer exited {p.returncode}")
    b = strata_bin()
    if not b:
        raise HTTPException(502, "installer finished but no strata binary was found")
    _setup_log(f"Strata: installed at {b}")

def _build_avalon():
    src = HOME / "avalon"
    if not src.is_dir():
        raise HTTPException(400, f"no Avalon source at {src} — clone it there first")
    _setup_log("Avalon: configuring cmake build")
    steps = [["cmake", "-B", "build"], ["cmake", "--build", "build", "--config", "Release",
                                        "--target", "llama-server", "-j", str(os.cpu_count() or 4)]]
    for cmd in steps:
        p = subprocess.run(cmd, cwd=str(src), capture_output=True, text=True, timeout=3600)
        for ln in ((p.stdout or "") + "\n" + (p.stderr or "")).splitlines()[-40:]:
            if ln.strip():
                _setup_log(ln)
        if p.returncode != 0:
            raise HTTPException(502, f"{cmd[1] if len(cmd)>1 else cmd[0]} exited {p.returncode}")
    if Path(AVALON_BIN).exists():
        _setup_log(f"Avalon: built {AVALON_BIN}")
    else:
        raise HTTPException(502, "build finished but build/bin/llama-server is missing")

def _setup_job_wrap(fn):
    try:
        fn()
        SETUP_JOB["state"] = "done"
        _setup_log("done.")
    except HTTPException as e:
        SETUP_JOB["state"] = "failed"
        _setup_log(f"failed: {e.detail}")
    except Exception as e:
        SETUP_JOB["state"] = "failed"
        _setup_log(f"failed: {type(e).__name__}: {e}")

def _setup_start(name: str, fn):
    with _SETUP_LOCK:
        if SETUP_JOB["state"] == "running":
            raise HTTPException(409, f"setup job already running: {SETUP_JOB['name']}")
        SETUP_JOB.update(name=name, state="running", started=time.time())
        SETUP_JOB["log"].clear()
    threading.Thread(target=_setup_job_wrap, args=(fn,), daemon=True).start()
    return {"started": name}

class SetupInstallBody(BaseModel):
    engine: str                 # llama | strata | avalon
    variant: str = "auto"       # llama only: auto | cpu | vulkan | cuda
    confirm: bool = False

@app.get("/api/setup/status")
def api_setup_status():
    bin_path = CFG.get("server_binary", BIN)
    caps = bin_caps(bin_path)
    latest = None
    updatable = False
    if caps.get("exists"):
        rel = _latest_llama_release()
        if rel:
            latest = rel[0]
            # Release tags look like "b12430"; `--version` reports "build 12430" —
            # compare the build number, not the raw tag substring.
            build = re.sub(r"^[A-Za-z]+", "", latest or "")
            updatable = bool(build and build not in (caps.get("version") or ""))
    sbin = strata_bin()
    return {
        "llama": {"installed": bool(caps.get("exists")), "binary": bin_path,
                  "version": caps.get("version", ""), "latest": latest or "",
                  "update_available": updatable,
                  "platform": f"{sys.platform}/{platform.machine()}"},
        "strata": {"installed": bool(sbin), "binary": sbin or "",
                   "install_cmd": STRATA_INSTALL_CMD},
        "avalon": {"installed": Path(AVALON_BIN).exists(), "binary": AVALON_BIN,
                   "source": str(HOME / "avalon"), "source_exists": (HOME / "avalon").is_dir()},
        "job": {"name": SETUP_JOB["name"], "state": SETUP_JOB["state"],
                "log": list(SETUP_JOB["log"])[-60:], "started": SETUP_JOB["started"]},
    }

@app.post("/api/setup/install")
def api_setup_install(b: SetupInstallBody):
    if not b.confirm:
        raise HTTPException(400, "install requires confirm: true")
    if b.engine == "llama":
        return _setup_start(f"llama.cpp ({b.variant})", lambda: _install_llama(b.variant))
    if b.engine == "strata":
        return _setup_start("Strata", _install_strata)
    if b.engine == "avalon":
        return _setup_start("Avalon build", _build_avalon)
    raise HTTPException(400, f"unknown engine: {b.engine}")

# ---------------------------------------------------------------- optimization agent api
from agent_memory import AgentStore
from optimizer_agent import AGENT_ACTION_TEMPLATES, HostContext, OptimizerAgent, PROVIDER_PRESETS
from thermal_guard import GPUHardwareController, ThermalGuard, proc_vram_mb

AGENT_STORE = AgentStore(APP_DIR / "agent")
OPT_AGENT = OptimizerAgent(
    host=HostContext(
        cfg=CFG,
        default_bin=BIN,
        avalon_bin=AVALON_BIN,
        avalon_profiles=AVALON_PROFILES,
        launch_profiles_path=LAUNCH_PROFILES_PATH,
        vitals=vitals,
        scan_models=scan_models,
        estimate_vram=estimate_vram,
        bin_caps=bin_caps,
        find_draft=find_draft,
        save_config=_save_config_secure,
        mgr=MGR,
        smgr=SMGR,
        avalon_target=_avalon_target,
        strata_bin=strata_bin,
        strata_status=strata_status,
        strata_build_args=strata_build_args,
        strata_run=_strata_run,
        strata_launch_body_cls=StrataLaunchBody,
        strata_stop=api_strata_stop,
        strata_log_path=STRATA_LOG,
        chat_target=_chat_target,
        benchmark_run=lambda pk, mt, **kw: api_benchmark_run(BenchRunBody(prompt_key=pk, max_tokens=mt, **kw)),
        read_json=_read_json,
        write_json=_write_json,
        sync_agents_fn=lambda ags, src: api_agents_sync(AgentSyncBody(agents=ags, source=src)),
        coding_agents_list=lambda: list(AGENTS.keys()),
        hf_search_fn=api_hf_search,
        hf_files_fn=api_hf_files,
        hf_pull_fn=lambda repo, files, sizes: api_hf_pull(PullBody(repo=repo, files=files, sizes=sizes)),
        downloads_fn=api_downloads,
        thermal_status_fn=lambda: THERMAL_GUARD.status(),
        thermal_eval_fn=lambda: THERMAL_GUARD.evaluate_once(),
        strata_doctor_fn=api_strata_doctor,
        maya_mgr=MAYA,
    ),
    store=AGENT_STORE,
)

def _save_thermal_cfg(c: dict):
    CFG["thermal_guard"] = c
    _save_config_secure()

def _thermal_own_vram():
    """VRAM held by the panel's own engines (DRM fdinfo of their pids), so the guard's
    VRAM-pressure check only counts *external* users of the shared GPU."""
    pids, running = [], False
    for fn in (MGR.status, SMGR.status, MAYA.status, lambda: strata_status(refresh=False)):
        try:
            st = fn() or {}
        except Exception:
            continue
        if st.get("running"):
            running = True
            if st.get("pid"):
                pids.append(int(st["pid"]))
    return {"engines_running": running, "own_mb": proc_vram_mb(pids) if pids else None}

THERMAL_GUARD = ThermalGuard(
    get_config=lambda: CFG.get("thermal_guard") or {},
    save_config=_save_thermal_cfg,
    vitals_fn=vitals,
    downshift_fn=OPT_AGENT.downshift_active_engine,
    killswitch_fn=OPT_AGENT.emergency_killswitch,
    hw=GPUHardwareController(state_path=APP_DIR / "agent" / "thermal_hw_override.json"),
    own_vram_fn=_thermal_own_vram,
    on_normal_fn=OPT_AGENT.clear_thermal_lockout,
)
if (CFG.get("thermal_guard") or {}).get("enabled"):
    THERMAL_GUARD.start_loop()
# never leave the GPU capped / fan in manual mode when the panel exits
app.router.on_shutdown.append(THERMAL_GUARD.shutdown)

# ---------------------------------------------------------------- stable /v1 proxy (proxy.py)
import proxy as _proxy                                # noqa: E402  (needs _chat_target, MGR, ...)
PROXY = _proxy.PROXY.configure(
    get_cfg=lambda: CFG, save_cfg=_save_config_secure, atomic_write=_atomic_write,
    data_dir=APP_DIR, panel=sys.modules[__name__],
    bind_host=lambda: "127.0.0.1", panel_port=PORT)   # loopback unless the user sets proxy.bind
app.include_router(_proxy.router)
app.router.on_startup.append(PROXY.startup)           # background thread: a taken port never blocks boot
app.router.on_shutdown.append(PROXY.shutdown)

# ---------------------------------------------------------------- remote engines (F4)
def _record_remote_bench(entry):
    benches = _read_json(BENCHMARKS_PATH, [])
    benches.insert(0, entry)
    _write_json(BENCHMARKS_PATH, benches[:100])

remote_engines.setup(
    get_cfg=lambda: CFG, save_cfg=lambda: _save_config_secure(),
    bench_request=lambda *a, **k: _bench_request(*a, **k),
    bench_prompts=lambda: BENCH_PROMPTS,
    bench_long_prompt=lambda n: _bench_long_prompt(n),
    record_bench=_record_remote_bench,
    bin_caps=lambda: bin_caps(CFG.get("server_binary", BIN)),
)
app.include_router(remote_engines.router)
app.router.on_startup.append(remote_engines.start_poller)   # not at import: tests stay offline
app.router.on_shutdown.append(remote_engines.stop_poller)
try:   # F2 proxy (sibling branch): feed it healthy remote hosts once both are merged
    import proxy
    proxy.register_backend_provider(remote_engines.backend_provider)
except (ImportError, AttributeError):
    pass

# ---------------------------------------------------------------- private coding eval
from eval_bench import EvalBench, EvalError      # noqa: E402  (needs _chat_target defined)

def _eval_chat(messages, max_tokens=4096):
    """One non-streaming completion from whichever engine is serving.

    The eval loop needs whole replies (file blocks), not token deltas, and it wants the
    engine's real refusal/truncation behaviour rather than a stream that silently ends.
    """
    tgt = _chat_target()
    if not tgt:
        raise HTTPException(409, "No server ready — load a model or start an engine first")
    port, key = tgt
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    MGR.touch()
    rmodel = router_mode.model_for(port)
    with httpx.Client(timeout=httpx.Timeout(60.0, read=1800.0)) as c:
        r = c.post(f"http://127.0.0.1:{port}/v1/chat/completions", headers=headers,
                   json={"messages": messages, "max_tokens": int(max_tokens),
                         "temperature": 0.2, "stream": False,
                         **({"model": rmodel} if rmodel else {})})
        r.raise_for_status()
        j = r.json()
    return ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

EVAL = EvalBench(
    tasks_path=Path(CFG.get("eval_tasks") or (APP_DIR / "evals/tasks.json")),
    work_dir=APP_DIR / "evals/work",
    results_path=APP_DIR / "evals/results.json",
    chat=_eval_chat,
    max_turns=int(CFG.get("eval_max_turns") or 4),
    verifier_timeout=int(CFG.get("eval_verifier_timeout") or 900),
    log=lambda m: MGR.logbuf.append(f"[eval] {m}"),
)

@app.get("/api/eval/tasks")
def api_eval_tasks():
    try:
        tasks = EVAL.tasks()
    except EvalError as e:
        raise HTTPException(400, str(e))
    return {"tasks": tasks, "results": EVAL.results()[:50], "progress": EVAL.progress(),
            "manifest": str(EVAL.tasks_path)}

class EvalRunBody(BaseModel):
    task_id: str
    max_tokens: int = 4096

@app.post("/api/eval/run")
def api_eval_run(b: EvalRunBody):
    if EVAL.progress().get("running"):
        raise HTTPException(409, "an eval run is already in progress")
    if OPT_AGENT.thermal_lockout:
        raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
    if b.task_id not in {t["id"] for t in EVAL.tasks()}:
        raise HTTPException(404, f"unknown task: {b.task_id}")
    if not _chat_target():
        raise HTTPException(409, "No server ready — load a model or start an engine first")
    cur = _current_llm()
    model = cur[0] if cur else "model"
    try:
        EVAL.start(b.task_id, model, b.max_tokens)    # lock check + thread start are atomic
    except EvalError as e:
        raise HTTPException(409, str(e))
    return {"started": True, "task": b.task_id, "model": model}

@app.post("/api/eval/cancel")
def api_eval_cancel():
    """Stop the running eval: kills the verifier process group; the run resets its workspace."""
    if not EVAL.cancel():
        return {"ok": False, "cancel_requested": False, "detail": "no eval run in progress"}
    return {"ok": True, "cancel_requested": True}

@app.get("/api/eval/status")
def api_eval_status():
    return EVAL.progress()

@app.get("/api/eval/results")
def api_eval_results():
    return EVAL.results()

@app.delete("/api/eval/results")
def api_eval_results_clear():
    EVAL.clear_results()
    return {"cleared": True}

class AgentAdviseBody(BaseModel):
    engine: str = "llama"
    goal: str = "balanced"
    model: str = ""
    profile: str = "flagship"
    constraints: dict | None = None
    user_prompt: str = ""
    use_llm: bool = True

class AgentApplyBody(BaseModel):
    engine: str = "llama"
    config: dict
    launch: bool = True
    save_preset_name: str = ""
    goal: str = "balanced"
    checkpoint_label: str = ""

class AgentTuneStartBody(BaseModel):
    engine: str = "llama"
    goal: str = "fastest"
    model: str = ""
    profile: str = "flagship"
    constraints: dict | None = None
    user_prompt: str = ""
    max_trials: int = 5
    max_seconds: int = 240
    save_preset_name: str = ""

class AgentTuneStopBody(BaseModel):
    rollback: bool = False

class AgentDiagnoseBody(BaseModel):
    engine: str = "llama"
    log_text: str | None = None
    last_config: dict | None = None
    use_llm: bool = True

class AgentCheckpointCreateBody(BaseModel):
    engine: str = "llama"
    label: str = ""
    reason: str = "manual"

class AgentCheckpointRestoreBody(BaseModel):
    relaunch: bool = False

class AgentPresetSaveBody(BaseModel):
    name: str
    engine: str = "llama"
    goal: str = "balanced"
    config: dict
    notes: str = ""
    model_key: str = ""

class AgentDocsBody(BaseModel):
    engine: str = "llama"
    query: str = ""

class AgentChatBody(BaseModel):
    message: str = ""
    engine: str = "llama"
    model: str = ""
    action_id: str = ""
    params: dict | None = None
    tab: str = ""          # UI tab the chat was sent from

@app.get("/api/agent/actions")
def api_agent_actions():
    return {"actions": AGENT_ACTION_TEMPLATES}

@app.get("/api/agent/status")
def api_agent_status():
    return {
        "llm": OPT_AGENT.llm_status(),
        "tune": OPT_AGENT.tune_status(),
        "checkpoints_count": len(AGENT_STORE.list_checkpoints(limit=50)),
        "presets_count": len(AGENT_STORE.list_presets()),
        "memory": AGENT_STORE.memory_summary(limit=10),
    }

@app.post("/api/agent/advise")
def api_agent_advise(b: AgentAdviseBody):
    try:
        return OPT_AGENT.advise(
            engine=b.engine, goal=b.goal, model=b.model, profile=b.profile,
            constraints=b.constraints, user_prompt=b.user_prompt, use_llm=b.use_llm,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.post("/api/agent/apply")
def api_agent_apply(b: AgentApplyBody):
    try:
        return OPT_AGENT.apply_config(
            engine=b.engine, config=b.config, launch=b.launch,
            save_preset_name=b.save_preset_name, goal=b.goal,
            checkpoint_label=b.checkpoint_label,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:   # ThermalLockoutError
        raise HTTPException(409, str(e))

@app.post("/api/agent/tune/start")
def api_agent_tune_start(b: AgentTuneStartBody):
    try:
        return OPT_AGENT.start_tune(
            engine=b.engine, goal=b.goal, model=b.model, profile=b.profile,
            constraints=b.constraints, user_prompt=b.user_prompt,
            max_trials=b.max_trials, max_seconds=b.max_seconds,
            save_preset_name=b.save_preset_name,
        )
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.get("/api/agent/tune/status")
def api_agent_tune_status():
    return OPT_AGENT.tune_status()

@app.post("/api/agent/tune/stop")
def api_agent_tune_stop(b: AgentTuneStopBody):
    return OPT_AGENT.stop_tune(rollback=b.rollback)

@app.post("/api/agent/diagnose")
def api_agent_diagnose(b: AgentDiagnoseBody):
    return OPT_AGENT.diagnose_failure(
        engine=b.engine, log_text=b.log_text, last_config=b.last_config, use_llm=b.use_llm,
    )

@app.post("/api/agent/heal")
def api_agent_heal(b: AgentDiagnoseBody):
    return OPT_AGENT.heal_failure(engine=b.engine, last_config=b.last_config)

@app.get("/api/agent/checkpoints")
def api_agent_checkpoints():
    return {"checkpoints": AGENT_STORE.list_checkpoints(limit=30)}

@app.post("/api/agent/checkpoints")
def api_agent_checkpoint_create(b: AgentCheckpointCreateBody):
    return OPT_AGENT.capture_checkpoint(engine=b.engine, label=b.label, reason=b.reason)

@app.post("/api/agent/checkpoints/{cp_id}/restore")
def api_agent_checkpoint_restore(cp_id: str, b: AgentCheckpointRestoreBody):
    try:
        return OPT_AGENT.restore_checkpoint(cp_id, relaunch=b.relaunch)
    except ValueError as e:
        raise HTTPException(404, str(e))

@app.delete("/api/agent/checkpoints/{cp_id}")
def api_agent_checkpoint_delete(cp_id: str):
    if not AGENT_STORE.delete_checkpoint(cp_id):
        raise HTTPException(404, "checkpoint not found")
    return {"ok": True}

@app.get("/api/agent/presets")
def api_agent_presets(engine: str | None = None):
    return {"presets": AGENT_STORE.list_presets(engine=engine)}

@app.post("/api/agent/presets")
def api_agent_preset_save(b: AgentPresetSaveBody):
    return AGENT_STORE.save_preset(
        name=b.name, engine=b.engine, goal=b.goal, config=b.config,
        notes=b.notes, model_key=b.model_key,
    )

@app.delete("/api/agent/presets/{preset_id}")
def api_agent_preset_delete(preset_id: str):
    if not AGENT_STORE.delete_preset(preset_id):
        raise HTTPException(404, "preset not found or builtin")
    return {"ok": True}

@app.get("/api/agent/memory")
def api_agent_memory():
    return AGENT_STORE.memory_summary(limit=30)

@app.delete("/api/agent/memory")
def api_agent_memory_clear():
    AGENT_STORE.clear_memory()
    return {"ok": True}

@app.post("/api/agent/docs")
def api_agent_docs(b: AgentDocsBody):
    return OPT_AGENT.docs.lookup(b.engine, b.query)

@app.post("/api/agent/chat")
def api_agent_chat(b: AgentChatBody):
    return OPT_AGENT.chat(
        message=b.message,
        engine=b.engine,
        model=b.model,
        action_id=b.action_id,
        params=b.params,
        tab=b.tab,
    )

@app.delete("/api/agent/chat")
def api_agent_chat_clear():
    return OPT_AGENT.clear_chat_history()

class AgentThermalConfigBody(BaseModel):
    enabled: bool | None = None
    auto_act: bool | None = None
    warn_temp_c: int | None = None
    throttle_temp_c: int | None = None
    kill_temp_c: int | None = None
    cool_temp_c: int | None = None
    power_throttle_pct: int | None = None
    vram_pressure_pct: int | None = None
    edge_warn_c: int | None = None
    edge_throttle_c: int | None = None
    edge_kill_c: int | None = None
    junction_warn_c: int | None = None
    junction_throttle_c: int | None = None
    junction_kill_c: int | None = None
    mem_warn_c: int | None = None
    mem_throttle_c: int | None = None
    mem_kill_c: int | None = None
    hysteresis_c: int | None = None
    deescalate_polls: int | None = None
    action_cooldown_sec: int | None = None
    vram_pressure_polls: int | None = None

class AgentThermalActionBody(BaseModel):
    action: str

class AgentRouteBody(BaseModel):
    task: str = "coding"
    apply: bool = False
    sync_agents: bool = False
    agents: list[str] | None = None

class AgentSpeculateBody(BaseModel):
    model: str = ""
    draft_candidates: list[str] | None = None
    apply_best: bool = True

class AgentHFRecommendBody(BaseModel):
    query: str
    goal: str = "balanced"
    max_repos: int = 4
    assume_empty_gpu: bool = True

@app.get("/api/agent/thermal")
def api_agent_thermal():
    return THERMAL_GUARD.status()

@app.post("/api/agent/thermal/config")
def api_agent_thermal_config(b: AgentThermalConfigBody):
    patch = {k: v for k, v in b.model_dump().items() if v is not None}
    return {"ok": True, "config": THERMAL_GUARD.update_config(patch), "status": THERMAL_GUARD.status()}

@app.post("/api/agent/thermal/evaluate")
def api_agent_thermal_evaluate():
    return THERMAL_GUARD.evaluate_once()

@app.post("/api/agent/thermal/action")
def api_agent_thermal_action(b: AgentThermalActionBody):
    return THERMAL_GUARD.run_manual_action(b.action)

@app.post("/api/agent/route")
def api_agent_route(b: AgentRouteBody):
    try:
        return OPT_AGENT.route_workload(
            task=b.task, apply=b.apply, sync_agents=b.sync_agents, agents=b.agents,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.post("/api/agent/speculate")
def api_agent_speculate(b: AgentSpeculateBody):
    try:
        return OPT_AGENT.tune_speculation(
            model=b.model, draft_candidates=b.draft_candidates, apply_best=b.apply_best,
        )
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))

@app.post("/api/agent/speculate/start")
def api_agent_speculate_start(b: AgentSpeculateBody):
    """Background speculation tune: returns at once; poll /api/agent/tune/status
    (session.kind == "speculation", final result in session.result), cancel via
    /api/agent/tune/stop. The sync /api/agent/speculate endpoint is unchanged."""
    try:
        return OPT_AGENT.start_speculation(
            model=b.model, draft_candidates=b.draft_candidates, apply_best=b.apply_best,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))

@app.post("/api/agent/hf/recommend")
def api_agent_hf_recommend(b: AgentHFRecommendBody):
    try:
        return OPT_AGENT.recommend_hf(
            query=b.query,
            goal=b.goal,
            max_repos=b.max_repos,
            assume_empty_gpu=b.assume_empty_gpu,
        )
    except Exception as e:
        raise HTTPException(502, f"HF recommendation failed: {e}")

class AgentProviderBody(BaseModel):
    provider: str | None = None
    url: str | None = None
    model: str | None = None
    api_key: str | None = None
    headers: str | None = None
    fallback_local: bool | None = None

class AgentProviderModelsBody(BaseModel):
    provider: str | None = None
    url: str | None = None
    api_key: str | None = None

@app.get("/api/agent/provider")
def api_agent_provider_get():
    akey = CFG.get("agent_llm_key", "")
    akey_masked = (akey[:4] + "…" + akey[-4:]) if len(akey) >= 8 else ""
    return {
        "presets": PROVIDER_PRESETS,
        "provider": CFG.get("agent_llm_provider", "custom"),
        "url": CFG.get("agent_llm_url", ""),
        "model": CFG.get("agent_llm_model", ""),
        "headers": CFG.get("agent_llm_headers", ""),
        "key_set": bool(akey),
        "key_masked": akey_masked,
        "fallback_local": bool(CFG.get("agent_llm_fallback_local", True)),
        "status": OPT_AGENT.llm_status(),
    }

@app.post("/api/agent/provider")
def api_agent_provider_set(b: AgentProviderBody):
    if b.provider is not None:
        CFG["agent_llm_provider"] = b.provider.strip() or "custom"
    if b.url is not None:
        CFG["agent_llm_url"] = b.url.strip()
    if b.model is not None:
        CFG["agent_llm_model"] = b.model.strip()
    if b.headers is not None:
        CFG["agent_llm_headers"] = b.headers.strip()
    if b.api_key is not None:
        val = b.api_key.strip()
        if val == "clear":
            CFG["agent_llm_key"] = ""
        elif val and val != "__keep__":
            CFG["agent_llm_key"] = val
    if b.fallback_local is not None:
        CFG["agent_llm_fallback_local"] = bool(b.fallback_local)
    _save_config_secure()
    return api_agent_provider_get()

@app.post("/api/agent/provider/models")
def api_agent_provider_models(b: AgentProviderModelsBody):
    return OPT_AGENT.fetch_provider_models(provider=b.provider, url=b.url, api_key=b.api_key)

@app.post("/api/agent/provider/test")
def api_agent_provider_test():
    return OPT_AGENT.test_provider()

# ---------------------------------------------------------------- chat api
@app.post("/api/chat")
async def api_chat(req: Request):
    # _chat_target() probes engines over HTTP and may fork the strata CLI: keep it off the loop.
    target = (req.query_params.get("target") or "") if req is not None else ""   # F4: remote:<id>
    tgt = await run_in_threadpool(_chat_target, target) if target else await run_in_threadpool(_chat_target)
    if not tgt:
        raise HTTPException(409, "no model ready — load one in the Models, Strata, Avalon, or Maya tab")
    MGR.touch()
    port, key = tgt
    body = await req.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "expected a JSON object body")
    body.setdefault("stream", True)
    rmodel = await run_in_threadpool(router_mode.model_for, port, body.get("model"))
    if rmodel:   # router mode: the body's model must be a router-known id
        body["model"] = rmodel
    url = f"{remote_engines.target_base(port)}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    client = httpx.AsyncClient(timeout=None)
    async def gen():
        try:
            async with client.stream("POST", url, json=body, headers=headers) as r:
                async for chunk in r.aiter_bytes():
                    MGR.touch()
                    yield chunk
        finally:
            await client.aclose()
    return StreamingResponse(gen(), media_type="text/event-stream")

# ---------------------------------------------------------------- launch knobs (F1)
def _lk_build_args(model: str, opts: dict, port):
    allowed = set(StartBody.model_fields) - {"model", "save_profile"}
    args, _, _ = MGR.build_args(model, port=port, **{k: v for k, v in opts.items() if k in allowed})
    return args

launch_knobs.init(
    app_dir=APP_DIR, status=lambda: _cached_mgr_status(), atomic_write=_atomic_write,
    launch_opts=lambda: (MGR.info or {}).get("launch_opts") or {}, build_args=_lk_build_args,
    default_port=lambda: int(CFG.get("port_base", 8830) or 8830),
    server_binary=lambda: CFG.get("server_binary", BIN),
)
app.include_router(launch_knobs.router)

# ---------------------------------------------------------------- router mode (F3)
def _router_argv(path: str, prof: dict) -> list:
    """Single-model argv for one library entry, built by the same builder as a normal launch."""
    keys = ("preset", "extra_args", "ctx", "ngl", "threads", "fa", "ctk", "ctv", "parallel",
            "batch", "ubatch", "ncmoe", "mlock", "no_mmap", "draft", "draft_max", "draft_min",
            "ot", "tensor_split", "tbatch", "keep", "jinja", "knobs")
    return MGR.build_args(path, **{k: prof[k] for k in keys if prof.get(k) is not None})[0]

def _router_estimate(m: dict, prof: dict, vit: dict, srv_running: bool) -> dict:
    return estimate_vram(
        m, ctx=int(prof.get("ctx") or CFG.get("ctx", 8192) or 8192),
        ngl=99 if prof.get("ngl") is None else int(prof["ngl"]),
        ctk=prof.get("ctk") or "f16", ctv=prof.get("ctv") or "f16",
        parallel=int(prof.get("parallel") or 1), preset=prof.get("preset") or "auto",
        ncmoe=int(prof.get("ncmoe") or 0), vit=vit, srv_running=srv_running,
        no_kv_offload=bool((prof.get("knobs") or {}).get("no_kv_offload")))

def _router_bind():
    # Lambdas resolve panel globals at call time, so tests can monkeypatch them.
    router_mode.bind(
        cfg=lambda: CFG, save_cfg=lambda: _save_config_secure(),
        atomic_write=lambda p, d: _atomic_write(p, d), app_dir=APP_DIR,
        models=lambda: scan_models()["models"],
        profiles=lambda: _read_json(LAUNCH_PROFILES_PATH, {}),
        model_meta=lambda: _read_json(MODEL_META_PATH, {"pins": [], "recents": {}}),
        caps=lambda: bin_caps(CFG.get("server_binary", BIN)),
        binary=lambda: CFG.get("server_binary", BIN),
        argv=lambda p, prof: _router_argv(p, prof), vitals=lambda: vitals(),
        estimate=lambda *a: _router_estimate(*a),
        info=lambda: MGR.info, start=lambda model: MGR.start(model or "", router=True),
    )

_router_bind()
app.include_router(router_mode.router)

# ---------------------------------------------------------------- UI
# ---------------------------------------------------------------- F5: last-good, A/B, notify, HF fit
import notify, lastgood, hf_rank  # noqa: E402
notify.bind(lambda: CFG, _save_config_secure, MGR.log)
lastgood.install(sys.modules[__name__])
hf_rank.bind(sys.modules[__name__])
app.include_router(notify.router)
app.include_router(lastgood.router)
app.include_router(hf_rank.router)
app.router.on_startup.append(lastgood.WATCHER.start)
app.router.on_shutdown.append(lastgood.WATCHER.stop)

@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=INDEX_PAGE, headers={"Cache-Control": "no-cache, no-store, must-revalidate"})

HTML, INDEX_PAGE = _web_page("index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=CFG.get("bind_host", "0.0.0.0"), port=PORT, log_level="info")
