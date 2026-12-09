#!/usr/bin/env python3
"""Inference Console — local model library, llama-server control, system vitals, chat.

Single-file FastAPI app. Dependencies: fastapi, uvicorn, httpx.
Config: ~/.config/inference-console/config.json (created with defaults on first run).
"""
import json, os, re, secrets, shutil, signal, socket, struct, subprocess, sys, tarfile, threading, time, uuid, zipfile, platform
import shlex
from collections import deque
from functools import wraps
from pathlib import Path
import tempfile

import httpx
import yaml
import remote_engines
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, RedirectResponse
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

LOGIN_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Inference Console — Sign in</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<script>try{const s=localStorage.getItem('ic.theme');const m=document.querySelector('meta[name="color-scheme"]');if(s==='light'||s==='dark'){if(m)m.content=s;document.documentElement.dataset.theme=s;}else{document.documentElement.dataset.theme=matchMedia('(prefers-color-scheme: light)').matches?'light':'dark';}}catch(_){document.documentElement.dataset.theme='dark';}</script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='8' fill='%23101217'/><path d='M8 10h16M8 16h10M8 22h13' stroke='%2394A6E8' stroke-width='2.5' stroke-linecap='round'/><circle cx='23' cy='16' r='2.5' fill='%2372B896'/></svg>">
<style>
:root{
  color-scheme:light dark;
  --font-display:"Inter",ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --font-sans:"Inter",ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --font-mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --dur-state:120ms;--ease-state:ease-out;
  --l-surface:#F6F7FA;--d-surface:#08090C;
  --l-lowest:#FFFFFF;--d-lowest:#050608;
  --l-low:#FFFFFF;--d-low:#101217;
  --l-container:#F2F4F8;--d-container:#13161D;
  --l-high:#E8ECF3;--d-high:#171A21;
  --l-on-surface:#141821;--d-on-surface:#ECEFF4;
  --l-on-var:#3C4659;--d-on-var:#A8B1C2;
  --l-outline:#5C677D;--d-outline:#788296;
  --l-outline-var:#DCE2EC;--d-outline-var:#1F242E;
  --l-outline-hi:#B8C3D4;--d-outline-hi:#2B313F;
  --l-primary:#4B5CA8;--d-primary:#94A6E8;
  --l-on-primary:#FFFFFF;--d-on-primary:#0B1021;
  --l-error:#B94A48;--d-error:#D98282;

  --surface:var(--d-surface);--lowest:var(--d-lowest);--low:var(--d-low);
  --container:var(--d-container);--high:var(--d-high);
  --on-surface:var(--d-on-surface);--on-var:var(--d-on-var);
  --outline:var(--d-outline);--outline-var:var(--d-outline-var);--outline-hi:var(--d-outline-hi);
  --primary:var(--d-primary);--on-primary:var(--d-on-primary);
  --error:var(--d-error);
}
:root:has(> head > meta[name="color-scheme"][content="dark"]){color-scheme:dark}
:root:has(> head > meta[name="color-scheme"][content="light"]){color-scheme:light}
@media (prefers-color-scheme:light){
  :root:not([data-theme=dark]){
    --surface:var(--l-surface);--lowest:var(--l-lowest);--low:var(--l-low);
    --container:var(--l-container);--high:var(--l-high);
    --on-surface:var(--l-on-surface);--on-var:var(--l-on-var);
    --outline:var(--l-outline);--outline-var:var(--l-outline-var);--outline-hi:var(--l-outline-hi);
    --primary:var(--l-primary);--on-primary:var(--l-on-primary);
    --error:var(--l-error);
  }
}
[data-theme=light]{
  --surface:var(--l-surface);--lowest:var(--l-lowest);--low:var(--l-low);
  --container:var(--l-container);--high:var(--l-high);
  --on-surface:var(--l-on-surface);--on-var:var(--l-on-var);
  --outline:var(--l-outline);--outline-var:var(--l-outline-var);--outline-hi:var(--l-outline-hi);
  --primary:var(--l-primary);--on-primary:var(--l-on-primary);
  --error:var(--l-error);
}
@supports (color:light-dark(white,black)){
  :root{
    --surface:light-dark(var(--l-surface),var(--d-surface));
    --lowest:light-dark(var(--l-lowest),var(--d-lowest));
    --low:light-dark(var(--l-low),var(--d-low));
    --container:light-dark(var(--l-container),var(--d-container));
    --high:light-dark(var(--l-high),var(--d-high));
    --on-surface:light-dark(var(--l-on-surface),var(--d-on-surface));
    --on-var:light-dark(var(--l-on-var),var(--d-on-var));
    --outline:light-dark(var(--l-outline),var(--d-outline));
    --outline-var:light-dark(var(--l-outline-var),var(--d-outline-var));
    --outline-hi:light-dark(var(--l-outline-hi),var(--d-outline-hi));
    --primary:light-dark(var(--l-primary),var(--d-primary));
    --on-primary:light-dark(var(--l-on-primary),var(--d-on-primary));
    --error:light-dark(var(--l-error),var(--d-error));
  }
}
*,*::before,*::after{box-sizing:border-box}
body{margin:0;min-height:100vh;display:grid;place-items:center;padding:1.5rem;
  background-color:var(--surface);color:var(--on-surface);
  font-family:var(--font-sans);font-size:.9375rem;line-height:1.55;
  -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
:focus-visible{outline:2px solid var(--primary);outline-offset:2px;border-radius:8px}
.card{width:min(26rem,94vw);background:var(--low);border:1px solid var(--outline-var);
  border-radius:12px;padding:1.75rem}
.brand{display:flex;align-items:center;gap:.75rem;margin-bottom:1.5rem;padding-bottom:1.125rem;border-bottom:1px solid var(--outline-var)}
.mark{width:2.25rem;height:2.25rem;border-radius:8px;background:var(--high);border:1px solid var(--outline-hi);display:grid;place-items:center;color:var(--primary);flex-shrink:0}
.mark svg{width:1.125rem;height:1.125rem}
.brand b{font-family:var(--font-display);font-size:1.125rem;font-weight:600;line-height:1.3;letter-spacing:-.015em;display:block}
.brand span.sub{display:block;font-family:var(--font-sans);font-size:.8125rem;line-height:1.4;color:var(--on-var);margin-top:.125rem}
label{display:block;color:var(--on-var);font-size:.875rem;font-weight:500;line-height:1.4;margin-bottom:.5rem}
input{width:100%;min-block-size:2.75rem;padding:.625rem .875rem;border-radius:8px;border:1px solid var(--outline-hi);background:var(--lowest);color:var(--on-surface);
  font-family:var(--font-sans);font-size:.9375rem;line-height:1.45;transition:border-color var(--dur-state) var(--ease-state)}
input::placeholder{color:var(--outline);font-family:var(--font-sans);font-weight:400}
input:focus{border-color:var(--primary);outline:2px solid var(--primary);outline-offset:1px}
button.sub{width:100%;min-block-size:2.75rem;margin-top:1rem;padding:.625rem 1rem;border:1px solid transparent;border-radius:8px;
  background:var(--primary);color:var(--on-primary);font-family:var(--font-sans);font-weight:600;font-size:.9375rem;line-height:1.4;cursor:pointer;
  transition:filter var(--dur-state) var(--ease-state),opacity var(--dur-state) var(--ease-state)}
button.sub:hover{filter:brightness(1.06)}
@media (prefers-reduced-motion:no-preference){button.sub:active{transform:translateY(1px)}}
button.sub[disabled]{opacity:.55;cursor:progress}
#msg{color:var(--error);font-size:.875rem;line-height:1.45;min-block-size:1.25rem;margin-top:.75rem}
.hint{color:var(--outline);font-family:var(--font-sans);font-size:.8125rem;line-height:1.45;margin:1rem 0 0;text-align:center;text-wrap:pretty}
.theme{position:fixed;top:1rem;right:1rem;min-inline-size:2.25rem;min-block-size:2.25rem;display:grid;place-items:center;border-radius:8px;
  border:1px solid var(--outline-var);background:var(--low);color:var(--on-var);cursor:pointer;margin:0;padding:.375rem;
  transition:color var(--dur-state) var(--ease-state),border-color var(--dur-state) var(--ease-state),background-color var(--dur-state) var(--ease-state)}
.theme:hover{color:var(--on-surface);border-color:var(--outline-hi);background:var(--high)}
.theme svg{width:1rem;height:1rem}
@media (forced-colors:active){
  .card,input,.theme{border:1px solid CanvasText}
  button.sub{border:1px solid ButtonText}
}
</style></head><body>
<button class="theme" id="theme" aria-label="Toggle color theme"></button>
<div class="card">
 <div class="brand">
  <span class="mark" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M5 7h14M5 12h9M5 17h11"/><circle cx="18" cy="12" r="2" fill="currentColor"/></svg></span>
  <div><b>Inference Console</b><span class="sub">Local AI workbench</span></div>
 </div>
 <form>
  <label for="pw">Host sudo password</label>
  <input id="pw" type="password" placeholder="Enter your system login password" autocomplete="current-password" autofocus>
  <button type="submit" class="sub" id="go">Unlock console</button>
  <div id="msg" role="alert"></div>
 </form>
 <p class="hint">PAM sudo auth · 5 attempts / 5 min</p>
</div>
<script>
const SUN='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5M17.5 17.5L19 19M19 5l-1.5 1.5M6.5 17.5L5 19"/></svg>';
const MOON='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M20 14a8 8 0 01-9.5-9.5A8 8 0 1020 14z"/></svg>';
function $(s){return document.querySelector(s)}
const sysMQ=matchMedia('(prefers-color-scheme: light)');
function sysScheme(){return sysMQ.matches?'light':'dark'}
function syncTheme(){
 const stored=(()=>{try{return localStorage.getItem('ic.theme')}catch(_){return null}})();
 const eff=(stored==='light'||stored==='dark')?stored:sysScheme();
 document.documentElement.dataset.theme=eff;
 const meta=$('meta[name="color-scheme"]');
 if(meta)meta.content=(stored==='light'||stored==='dark')?stored:'light dark';
 $('#theme').innerHTML=eff==='dark'?SUN:MOON;
 $('#theme').title=eff==='dark'?'Switch to light theme':'Switch to dark theme';
}
syncTheme();
sysMQ.addEventListener('change',syncTheme);
window.addEventListener('storage',e=>{if(e.key==='ic.theme')syncTheme()});
$('#theme').onclick=()=>{
 const cur=document.documentElement.dataset.theme||sysScheme();
 const next=cur==='dark'?'light':'dark';
 try{
  if(next===sysScheme())localStorage.removeItem('ic.theme');
  else localStorage.setItem('ic.theme',next);
 }catch(_){}
 syncTheme();
};
function safeNext(n){
 n=String(n||'');
 if(n.charAt(0)!=='/'||n.charAt(1)==='/'||n.charAt(1)==='\\'||/[\u0000-\u001f]/.test(n)||n.indexOf('/login')===0)return '/';
 return n;
}
async function go(ev){ev.preventDefault();
 const m=$('#msg'),b=$('#go'),pw=$('#pw');m.textContent='';
 b.disabled=true;b.textContent='Verifying…';
 try{const r=await fetch('/api/login',{method:'POST',headers:{'Content-Type':'application/json','X-IC':'1'},
  body:JSON.stringify({password:pw.value})});
  if(r.ok){location.replace(safeNext(new URLSearchParams(location.search).get('next')));return}
  m.textContent=(r.status===429)?'Too many attempts — wait 5 minutes.':'Incorrect password.';
  pw.select();
 }catch(e){m.textContent='Failed: '+e}
 b.disabled=false;b.textContent='Unlock console'}
document.querySelector('form').addEventListener('submit',go);
</script></body></html>"""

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
    return HTMLResponse(content=LOGIN_HTML, headers={"Cache-Control": "no-store"})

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
    if ok or request.url.path in ("/login", "/api/login"):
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
    return HTMLResponse(content=HTML, headers={"Cache-Control": "no-cache, no-store, must-revalidate"})

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Inference Console · Local Inference Manager</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<script>
(() => {
  try {
    const s = localStorage.getItem('ic.theme');
    const m = document.querySelector('meta[name="color-scheme"]');
    if (s === 'light' || s === 'dark') {
      if (m) m.content = s;
      document.documentElement.dataset.theme = s;
    } else {
      document.documentElement.dataset.theme = matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
    }
  } catch (e) {
    document.documentElement.dataset.theme = 'dark';
  }
})();
</script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='8' fill='%23101217'/><path d='M8 10h16M8 16h10M8 22h13' stroke='%2394A6E8' stroke-width='2.5' stroke-linecap='round'/><circle cx='23' cy='16' r='2.5' fill='%2372B896'/></svg>">
<style>
/* ==========================================================================
   Inference Console — Quiet Obsidian Design System (Google Stitch)
   Deep obsidian charcoal surfaces · Calm non-neon accents · Inter + JetBrains Mono
   ========================================================================== */
:root {
  color-scheme: light dark;

  --font-display: "Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-sans: "Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans", sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;

  --r-sm: 6px;
  --r: 8px;
  --r-md: 12px;
  --r-lg: 14px;
  --r-full: 9999px;
  --rail: 236px;

  --dur-state: 120ms;
  --ease-state: ease-out;
  --dur-enter: 180ms;
  --ease-enter: cubic-bezier(0.2, 0, 0, 1);
  --dur-exit: 140ms;
  --ease-exit: cubic-bezier(0.3, 0, 1, 1);

  /* Quiet Obsidian dark tokens — deeper charcoal, subtle hairlines, WCAG AA/AAA text */
  --d-surface: #08090C;
  --d-surface-dim: #08090C;
  --d-surface-bright: #1E222B;
  --d-surface-lowest: #050608;
  --d-surface-low: #101217;
  --d-surface-container: #13161D;
  --d-surface-high: #171A21;
  --d-surface-highest: #1E222B;
  --d-on-surface: #ECEFF4;
  --d-on-surface-variant: #A8B1C2;
  --d-outline: #788296;
  --d-outline-variant: #1F242E;
  --d-outline-hover: #2B313F;
  --d-primary: #94A6E8;
  --d-on-primary: #0B1021;
  --d-primary-container: #1C2238;
  --d-on-primary-container: #C7D1F7;
  --d-secondary: #D9A78B;
  --d-on-secondary: #2B160C;
  --d-secondary-container: #261B16;
  --d-on-secondary-container: #E8C4B0;
  --d-tertiary: #D6B46C;
  --d-on-tertiary: #292110;
  --d-error: #D98282;
  --d-on-error: #2B1012;
  --d-error-container: #2B1517;
  --d-on-error-container: #F0B9B9;
  --d-success: #72B896;
  --d-on-success: #092117;
  --d-success-container: #12261D;
  --d-on-success-container: #B3DFCA;
  --d-warning: #D6B46C;
  --d-on-warning: #292110;
  --d-warning-container: #292110;
  --d-on-warning-container: #EDD8A8;

  /* Calm light counterpart tokens */
  --l-surface: #F6F7FA;
  --l-surface-dim: #E6E9F0;
  --l-surface-bright: #FFFFFF;
  --l-surface-lowest: #FFFFFF;
  --l-surface-low: #FFFFFF;
  --l-surface-container: #F2F4F8;
  --l-surface-high: #E9EDF4;
  --l-surface-highest: #DFE5EE;
  --l-on-surface: #141821;
  --l-on-surface-variant: #3C4659;
  --l-outline: #5C677D;
  --l-outline-variant: #DCE2EC;
  --l-outline-hover: #B8C3D4;
  --l-primary: #4B5CA8;
  --l-on-primary: #FFFFFF;
  --l-primary-container: #EAEFFA;
  --l-on-primary-container: #354485;
  --l-secondary: #8C5E47;
  --l-on-secondary: #FFFFFF;
  --l-secondary-container: #F9EAE2;
  --l-on-secondary-container: #6A4431;
  --l-tertiary: #8A6518;
  --l-on-tertiary: #FFFFFF;
  --l-error: #B94A48;
  --l-on-error: #FFFFFF;
  --l-error-container: #FCECEC;
  --l-on-error-container: #8F3432;
  --l-success: #2F7D5C;
  --l-on-success: #FFFFFF;
  --l-success-container: #E7F5EE;
  --l-on-success-container: #1F5B41;
  --l-warning: #9A7120;
  --l-on-warning: #FFFFFF;
  --l-warning-container: #FBF4E2;
  --l-on-warning-container: #6B4D12;

  /* Semantic tokens (dark default + fallbacks) */
  --surface: var(--d-surface);
  --surface-dim: var(--d-surface-dim);
  --surface-bright: var(--d-surface-bright);
  --surface-lowest: var(--d-surface-lowest);
  --surface-low: var(--d-surface-low);
  --surface-container: var(--d-surface-container);
  --surface-high: var(--d-surface-high);
  --surface-highest: var(--d-surface-highest);
  --on-surface: var(--d-on-surface);
  --on-surface-variant: var(--d-on-surface-variant);
  --outline: var(--d-outline);
  --outline-variant: var(--d-outline-variant);
  --outline-hover: var(--d-outline-hover);
  --primary: var(--d-primary);
  --on-primary: var(--d-on-primary);
  --primary-container: var(--d-primary-container);
  --on-primary-container: var(--d-on-primary-container);
  --secondary: var(--d-secondary);
  --on-secondary: var(--d-on-secondary);
  --secondary-container: var(--d-secondary-container);
  --on-secondary-container: var(--d-on-secondary-container);
  --tertiary: var(--d-tertiary);
  --on-tertiary: var(--d-on-tertiary);
  --error: var(--d-error);
  --on-error: var(--d-on-error);
  --error-container: var(--d-error-container);
  --on-error-container: var(--d-on-error-container);
  --success: var(--d-success);
  --on-success: var(--d-on-success);
  --success-container: var(--d-success-container);
  --on-success-container: var(--d-on-success-container);
  --warning: var(--d-warning);
  --on-warning: var(--d-on-warning);
  --warning-container: var(--d-warning-container);
  --on-warning-container: var(--d-on-warning-container);

  /* Compatibility aliases for dynamic/inline styles */
  --bg: var(--surface);
  --bg-2: var(--surface-lowest);
  --panel: var(--surface-low);
  --panel-2: var(--surface-container);
  --raise: var(--surface-high);
  --bd: var(--outline-variant);
  --bd-2: var(--outline-hover);
  --border: var(--outline-variant);
  --fg: var(--on-surface);
  --fg-2: var(--on-surface-variant);
  --mut: var(--outline);
  --faint: var(--outline);
  --acc: var(--primary);
  --acc-2: var(--secondary);
  --acc-ink: var(--on-primary);
  --ok: var(--success);
  --warn: var(--warning);
  --err: var(--error);
  --mono: var(--font-mono);

  scrollbar-color: var(--outline-hover) transparent;
}
:root:has(> head > meta[name="color-scheme"][content="dark"]) { color-scheme: dark; }
:root:has(> head > meta[name="color-scheme"][content="light"]) { color-scheme: light; }

@media (prefers-color-scheme: light) {
  :root:not([data-theme="dark"]) {
    --surface: var(--l-surface);
    --surface-dim: var(--l-surface-dim);
    --surface-bright: var(--l-surface-bright);
    --surface-lowest: var(--l-surface-lowest);
    --surface-low: var(--l-surface-low);
    --surface-container: var(--l-surface-container);
    --surface-high: var(--l-surface-high);
    --surface-highest: var(--l-surface-highest);
    --on-surface: var(--l-on-surface);
    --on-surface-variant: var(--l-on-surface-variant);
    --outline: var(--l-outline);
    --outline-variant: var(--l-outline-variant);
    --outline-hover: var(--l-outline-hover);
    --primary: var(--l-primary);
    --on-primary: var(--l-on-primary);
    --primary-container: var(--l-primary-container);
    --on-primary-container: var(--l-on-primary-container);
    --secondary: var(--l-secondary);
    --on-secondary: var(--l-on-secondary);
    --secondary-container: var(--l-secondary-container);
    --on-secondary-container: var(--l-on-secondary-container);
    --tertiary: var(--l-tertiary);
    --on-tertiary: var(--l-on-tertiary);
    --error: var(--l-error);
    --on-error: var(--l-on-error);
    --error-container: var(--l-error-container);
    --on-error-container: var(--l-on-error-container);
    --success: var(--l-success);
    --on-success: var(--l-on-success);
    --success-container: var(--l-success-container);
    --on-success-container: var(--l-on-success-container);
    --warning: var(--l-warning);
    --on-warning: var(--l-on-warning);
    --warning-container: var(--l-warning-container);
    --on-warning-container: var(--l-on-warning-container);
  }
}
[data-theme="light"] {
  --surface: var(--l-surface);
  --surface-dim: var(--l-surface-dim);
  --surface-bright: var(--l-surface-bright);
  --surface-lowest: var(--l-surface-lowest);
  --surface-low: var(--l-surface-low);
  --surface-container: var(--l-surface-container);
  --surface-high: var(--l-surface-high);
  --surface-highest: var(--l-surface-highest);
  --on-surface: var(--l-on-surface);
  --on-surface-variant: var(--l-on-surface-variant);
  --outline: var(--l-outline);
  --outline-variant: var(--l-outline-variant);
  --outline-hover: var(--l-outline-hover);
  --primary: var(--l-primary);
  --on-primary: var(--l-on-primary);
  --primary-container: var(--l-primary-container);
  --on-primary-container: var(--l-on-primary-container);
  --secondary: var(--l-secondary);
  --on-secondary: var(--l-on-secondary);
  --secondary-container: var(--l-secondary-container);
  --on-secondary-container: var(--l-on-secondary-container);
  --tertiary: var(--l-tertiary);
  --on-tertiary: var(--l-on-tertiary);
  --error: var(--l-error);
  --on-error: var(--l-on-error);
  --error-container: var(--l-error-container);
  --on-error-container: var(--l-on-error-container);
  --success: var(--l-success);
  --on-success: var(--l-on-success);
  --success-container: var(--l-success-container);
  --on-success-container: var(--l-on-success-container);
  --warning: var(--l-warning);
  --on-warning: var(--l-on-warning);
  --warning-container: var(--l-warning-container);
  --on-warning-container: var(--l-on-warning-container);
}
@supports (color: light-dark(white, black)) {
  :root {
    --surface: light-dark(var(--l-surface), var(--d-surface));
    --surface-dim: light-dark(var(--l-surface-dim), var(--d-surface-dim));
    --surface-bright: light-dark(var(--l-surface-bright), var(--d-surface-bright));
    --surface-lowest: light-dark(var(--l-surface-lowest), var(--d-surface-lowest));
    --surface-low: light-dark(var(--l-surface-low), var(--d-surface-low));
    --surface-container: light-dark(var(--l-surface-container), var(--d-surface-container));
    --surface-high: light-dark(var(--l-surface-high), var(--d-surface-high));
    --surface-highest: light-dark(var(--l-surface-highest), var(--d-surface-highest));
    --on-surface: light-dark(var(--l-on-surface), var(--d-on-surface));
    --on-surface-variant: light-dark(var(--l-on-surface-variant), var(--d-on-surface-variant));
    --outline: light-dark(var(--l-outline), var(--d-outline));
    --outline-variant: light-dark(var(--l-outline-variant), var(--d-outline-variant));
    --outline-hover: light-dark(var(--l-outline-hover), var(--d-outline-hover));
    --primary: light-dark(var(--l-primary), var(--d-primary));
    --on-primary: light-dark(var(--l-on-primary), var(--d-on-primary));
    --primary-container: light-dark(var(--l-primary-container), var(--d-primary-container));
    --on-primary-container: light-dark(var(--l-on-primary-container), var(--d-on-primary-container));
    --secondary: light-dark(var(--l-secondary), var(--d-secondary));
    --on-secondary: light-dark(var(--l-on-secondary), var(--d-on-secondary));
    --secondary-container: light-dark(var(--l-secondary-container), var(--d-secondary-container));
    --on-secondary-container: light-dark(var(--l-on-secondary-container), var(--d-on-secondary-container));
    --tertiary: light-dark(var(--l-tertiary), var(--d-tertiary));
    --on-tertiary: light-dark(var(--l-on-tertiary), var(--d-on-tertiary));
    --error: light-dark(var(--l-error), var(--d-error));
    --on-error: light-dark(var(--l-on-error), var(--d-on-error));
    --error-container: light-dark(var(--l-error-container), var(--d-error-container));
    --on-error-container: light-dark(var(--l-on-error-container), var(--d-on-error-container));
    --success: light-dark(var(--l-success), var(--d-success));
    --on-success: light-dark(var(--l-on-success), var(--d-on-success));
    --success-container: light-dark(var(--l-success-container), var(--d-success-container));
    --on-success-container: light-dark(var(--l-on-success-container), var(--d-on-success-container));
    --warning: light-dark(var(--l-warning), var(--d-warning));
    --on-warning: light-dark(var(--l-on-warning), var(--d-on-warning));
    --warning-container: light-dark(var(--l-warning-container), var(--d-warning-container));
    --on-warning-container: light-dark(var(--l-on-warning-container), var(--d-on-warning-container));
  }
}

*, *::before, *::after { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; accent-color: var(--primary); }
body {
  margin: 0;
  min-height: 100vh;
  background-color: var(--surface);
  color: var(--on-surface);
  font-family: var(--font-sans);
  font-size: 0.9375rem;
  font-weight: 400;
  line-height: 1.55;
  text-align: start;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
::selection { background: color-mix(in oklab, var(--primary) 28%, transparent); color: var(--on-surface); }
input, textarea { caret-color: var(--primary); }
h1, h2, h3 {
  margin: 0;
  font-family: var(--font-display);
  letter-spacing: -0.015em;
  color: var(--on-surface);
  text-wrap: balance;
}
a { color: var(--primary); text-decoration: none; }
a:hover { text-decoration: underline; }
code, pre, .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
.num { font-variant-numeric: tabular-nums; }
.skip {
  position: absolute; left: -1px; top: -48px;
  background: var(--primary); color: var(--on-primary);
  padding: 0.5rem 0.875rem; border-radius: var(--r); z-index: 99; font-weight: 600;
}
.skip:focus { top: 0.5rem; left: 0.5rem; }
:focus-visible { outline: 2px solid var(--primary); outline-offset: 2px; border-radius: var(--r); }

@supports not (scrollbar-color: auto) {
  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-thumb { background: var(--outline-hover); border-radius: 99px; border: 2px solid transparent; background-clip: content-box; }
  ::-webkit-scrollbar-track { background: transparent; }
}

/* ---------- Workbench Shell (236px left rail + 56px sticky topbar) ---------- */
.shell { display: grid; grid-template-columns: var(--rail) minmax(0, 1fr); min-height: 100vh; }
.rail {
  position: sticky;
  top: 0;
  height: 100vh;
  display: flex;
  flex-direction: column;
  background: var(--surface-low);
  border-right: 1px solid var(--outline-variant);
  padding: 0.875rem 0.75rem;
  gap: 0.875rem;
  overflow-y: auto;
  z-index: 45;
}
.rail-top {
  display: flex; align-items: center; justify-content: space-between; gap: 0.5rem;
  padding: 0.125rem 0.25rem 0.875rem;
  border-bottom: 1px solid var(--outline-variant);
}
.brand { display: flex; align-items: center; gap: 0.6875rem; min-width: 0; }
.mark {
  width: 2rem; height: 2rem;
  border-radius: var(--r);
  background: var(--surface-high);
  border: 1px solid var(--outline-hover);
  color: var(--primary);
  display: grid; place-items: center;
  flex-shrink: 0;
}
.mark svg { width: 1rem; height: 1rem; }
.brand .nm {
  font-family: var(--font-display);
  font-size: 0.9375rem; font-weight: 600; line-height: 1.25; letter-spacing: -0.015em;
  color: var(--on-surface);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.brand .sub {
  display: block;
  font-family: var(--font-sans);
  font-size: 0.75rem; font-weight: 500; line-height: 1.35;
  color: var(--outline);
}
.nav { display: flex; flex-direction: column; gap: 1rem; flex: 1; min-height: 0; }
.nav-grp { display: flex; flex-direction: column; gap: 2px; }
.nav-lbl {
  font-family: var(--font-sans);
  font-size: 0.75rem; font-weight: 600; line-height: 1.35;
  color: var(--outline);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 0.25rem 0.625rem 0.25rem;
}
.nav button {
  display: flex; align-items: center; gap: 0.625rem;
  min-block-size: 2.375rem;
  padding: 0.4375rem 0.6875rem;
  border: 1px solid transparent;
  border-radius: var(--r);
  background: transparent;
  color: var(--on-surface-variant);
  font-family: var(--font-sans);
  font-size: 0.875rem; font-weight: 500; line-height: 1.35;
  cursor: pointer; white-space: nowrap; text-align: start; width: 100%;
  transition: background-color var(--dur-state) var(--ease-state), color var(--dur-state) var(--ease-state), border-color var(--dur-state) var(--ease-state);
}
.nav button svg { width: 1rem; height: 1rem; opacity: 0.76; flex-shrink: 0; }
.nav button .nl { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
.nav button .nb {
  font-size: 0.75rem; font-family: var(--font-mono);
  color: var(--on-surface-variant);
  background: var(--surface-lowest);
  border: 1px solid var(--outline-variant);
  border-radius: var(--r-sm);
  padding: 0.0625rem 0.4375rem; line-height: 1.35;
  font-variant-numeric: tabular-nums;
}
.nav button .ndot { width: 7px; height: 7px; border-radius: var(--r-full); background: var(--outline-hover); flex-shrink: 0; }
.nav button .ndot.ok { background: var(--success); }
.nav button .ndot.warn { background: var(--warning); }
.nav button:hover { color: var(--on-surface); background: var(--surface-container); }
.nav button.on {
  color: var(--on-surface);
  font-weight: 600;
  background: var(--surface-high);
  border-color: var(--outline-hover);
}
.nav button.on svg { color: var(--primary); opacity: 1; }
.nav button.on .nb { color: var(--on-primary-container); background: var(--primary-container); border-color: color-mix(in oklab, var(--primary) 32%, transparent); }

.rail-foot { border-top: 1px solid var(--outline-variant); padding-top: 0.75rem; display: flex; flex-direction: column; gap: 0.5rem; }
.rail-vitals {
  padding: 0.6875rem 0.75rem;
  border-radius: var(--r);
  background: var(--surface-lowest);
  border: 1px solid var(--outline-variant);
  cursor: pointer;
  transition: border-color var(--dur-state) var(--ease-state), background-color var(--dur-state) var(--ease-state);
}
.rail-vitals:hover { border-color: var(--outline-hover); background: var(--surface-container); }
.rv-row {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 0.8125rem; font-family: var(--font-mono);
  color: var(--on-surface);
  font-variant-numeric: tabular-nums;
}
.rv-row span:last-child { color: var(--on-surface-variant); }

.work { display: flex; flex-direction: column; min-width: 0; min-height: 100vh; }
header.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  min-block-size: 3.5rem;
  display: flex;
  align-items: center;
  gap: 0.625rem;
  padding: 0.5rem 1.5rem;
  background: color-mix(in oklab, var(--surface) 92%, transparent);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--outline-variant);
}
.mob-menu { display: none; }
.view-title {
  font-family: var(--font-display);
  font-size: 1rem; font-weight: 600; line-height: 1.35; letter-spacing: -0.015em;
  color: var(--on-surface);
  white-space: nowrap;
}
.hgap { flex: 1; min-width: 0.25rem; }
.tele-strip { display: flex; align-items: center; gap: 0.4375rem; flex-wrap: nowrap; overflow: hidden; }
.pill {
  display: inline-flex; align-items: center; gap: 0.4375rem;
  min-block-size: 2rem;
  padding: 0.25rem 0.75rem;
  border-radius: var(--r-full);
  border: 1px solid var(--outline-variant);
  background: var(--surface-low);
  color: var(--on-surface-variant);
  font-family: var(--font-mono);
  font-size: 0.8125rem; font-weight: 500; line-height: 1.35;
  white-space: nowrap; max-width: min(320px, 30vw); overflow: hidden; text-overflow: ellipsis;
  font-variant-numeric: tabular-nums;
  cursor: pointer;
  transition: border-color var(--dur-state) var(--ease-state), background-color var(--dur-state) var(--ease-state);
}
.pill:hover { border-color: var(--outline-hover); background: var(--surface-high); }
.pill.ok { color: var(--on-success-container); border-color: color-mix(in oklab, var(--success) 28%, transparent); background: var(--success-container); }
.pill.ok .dot { background: var(--success); }
.pill.warn {
  color: var(--on-warning-container);
  border-color: color-mix(in oklab, var(--warning) 35%, transparent);
  background: var(--warning-container);
}
.pill.warn .dot { background: var(--warning); }
.pill.err { color: var(--error); border-color: color-mix(in oklab, var(--error) 45%, transparent); background: color-mix(in oklab, var(--error) 12%, var(--surface-low)); }
.pill.err .dot { background: var(--error); }
.jobs { display: inline-flex; gap: 0.375rem; min-width: 0; }
.jobs .pill.job { max-width: 14rem; }
body.stale .tele-strip .tag, body.stale .rail-vitals, body.stale #t-server .grid4, body.stale #vitals,
body.stale #stratametricscard, body.stale #t-maya .grid { opacity: 0.45; filter: grayscale(0.6); }
.pill .dot { width: 7px; height: 7px; border-radius: var(--r-full); background: var(--outline); flex-shrink: 0; }

.icon {
  display: grid; place-items: center;
  min-inline-size: 2.125rem; min-block-size: 2.125rem;
  padding: 0.375rem;
  border-radius: var(--r);
  border: 1px solid var(--outline-variant);
  background: var(--surface-low);
  color: var(--on-surface-variant);
  cursor: pointer; flex-shrink: 0;
  transition: background-color var(--dur-state) var(--ease-state), color var(--dur-state) var(--ease-state), border-color var(--dur-state) var(--ease-state);
}
.icon:hover { color: var(--on-surface); border-color: var(--outline-hover); background: var(--surface-high); }
.icon svg { width: 1rem; height: 1rem; }

.cmdbtn {
  display: inline-flex; align-items: center; gap: 0.4375rem;
  min-block-size: 2.125rem; padding: 0.25rem 0.75rem;
  border-radius: var(--r);
  border: 1px solid var(--outline-variant);
  background: var(--surface-low);
  color: var(--on-surface);
  font-family: var(--font-sans);
  font-size: 0.8125rem; font-weight: 500; line-height: 1.35;
  cursor: pointer; flex-shrink: 0;
  transition: background-color var(--dur-state) var(--ease-state), color var(--dur-state) var(--ease-state), border-color var(--dur-state) var(--ease-state);
}
.cmdbtn:hover { color: var(--on-surface); border-color: var(--outline-hover); background: var(--surface-high); }
.cmdbtn svg { width: 0.9375rem; height: 0.9375rem; color: var(--primary); }
.cmdbtn kbd { border: 0; background: transparent; padding: 0; color: var(--outline); font-size: 0.75rem; }

/* ---------- Main Layout & Tonal Cards ---------- */
main { padding: 1.5rem 1.5rem 2.75rem; max-width: 1360px; width: 100%; margin: 0 auto; flex: 1; }
@media (prefers-reduced-motion: no-preference) {
  section:not(.hide) { animation: view-enter var(--dur-enter) var(--ease-enter); }
}
@keyframes view-enter { from { opacity: 0; transform: translateY(3px); } to { opacity: 1; transform: none; } }
.hide { display: none !important; }

.hf-shell { display: grid; grid-template-columns: minmax(0, 1fr) 360px; gap: 1.25rem; align-items: start; }
.rail-sticky { position: sticky; top: 4.5rem; }

.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; }
.grid.g4, .grid4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 1rem; }

.card {
  background: var(--surface-low);
  border: 1px solid var(--outline-variant);
  border-radius: var(--r-md);
  padding: 1.25rem 1.5rem;
  margin-bottom: 1.25rem;
}
.card.sub {
  background: var(--surface-container);
  border-color: var(--outline-variant);
  padding: 1rem 1.125rem;
  margin-bottom: 0.875rem;
}
.hd {
  display: flex; align-items: center; gap: 0.75rem;
  justify-content: space-between; flex-wrap: wrap;
  margin: 0 0 1rem;
}
.hd h2 {
  font-family: var(--font-display);
  font-size: 1rem; font-weight: 600; line-height: 1.35; letter-spacing: -0.015em;
  display: flex; align-items: center; gap: 0.5rem;
}
.hd .meta { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }
.two { display: flex; gap: 1.25rem; align-items: flex-start; flex-wrap: wrap; }
.two > .side { width: 280px; flex: 0 0 280px; }
.two > .main { flex: 1; min-width: 300px; }
.hint { color: var(--on-surface-variant); font-size: 0.84375rem; line-height: 1.5; text-wrap: pretty; }
.sep { height: 1px; background: var(--outline-variant); margin: 1rem 0; }
.form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.875rem 1rem; }
.field { display: flex; flex-direction: column; gap: 0.375rem; }
.field label {
  font-size: 0.8125rem; font-weight: 500; line-height: 1.4;
  color: var(--on-surface-variant);
  display: flex; flex-wrap: wrap; justify-content: flex-start; align-items: center; gap: 0.25rem 0.5rem;
}
.field label > span { margin-left: auto; color: var(--primary); font-weight: 500; font-family: var(--font-mono); font-size: 0.8125rem; font-variant-numeric: tabular-nums; }

/* ---------- Controls & Buttons ---------- */
.btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 0.4375rem;
  min-block-size: 2.25rem;
  padding: 0.4375rem 0.875rem;
  border-radius: var(--r);
  border: 1px solid var(--outline-hover);
  background: var(--surface-high);
  color: var(--on-surface);
  font-family: var(--font-sans);
  font-size: 0.875rem; font-weight: 500; line-height: 1.35;
  cursor: pointer; white-space: nowrap;
  transition: background-color var(--dur-state) var(--ease-state), border-color var(--dur-state) var(--ease-state), color var(--dur-state) var(--ease-state), filter var(--dur-state) var(--ease-state), opacity var(--dur-state) var(--ease-state);
}
.btn svg { width: 0.9375rem; height: 0.9375rem; flex-shrink: 0; }
.btn:hover { background: var(--surface-highest); border-color: var(--outline); color: var(--on-surface); }
@media (prefers-reduced-motion: no-preference) { .btn:active { transform: translateY(1px); } }
.btn.primary { background: var(--primary); border-color: transparent; color: var(--on-primary); font-weight: 600; }
.btn.primary:hover { filter: brightness(1.06); background: var(--primary); border-color: transparent; color: var(--on-primary); }
.btn.acc2 {
  background: var(--secondary-container);
  border-color: color-mix(in oklab, var(--secondary) 35%, transparent);
  color: var(--on-secondary-container);
}
.btn.acc2:hover { border-color: color-mix(in oklab, var(--secondary) 55%, transparent); filter: brightness(1.06); color: var(--on-secondary-container); }
.btn.danger {
  background: var(--error-container);
  border-color: color-mix(in oklab, var(--error) 35%, transparent);
  color: var(--on-error-container);
}
.btn.danger:hover { border-color: color-mix(in oklab, var(--error) 55%, transparent); filter: brightness(1.08); color: var(--on-error-container); }
.btn.sm { min-block-size: 2rem; padding: 0.3125rem 0.75rem; font-size: 0.8125rem; line-height: 1.35; border-radius: var(--r); }
.btn.xs { min-block-size: 1.75rem; padding: 0.25rem 0.5625rem; font-size: 0.8125rem; line-height: 1.3; border-radius: var(--r-sm); }
.btn[disabled] { opacity: 0.42; cursor: not-allowed; transform: none; pointer-events: none; }

select, input[type=text], input[type=password], input[type=search], input[type=number], textarea {
  background: var(--surface-lowest);
  border: 1px solid var(--outline-hover);
  color: var(--on-surface);
  border-radius: var(--r);
  padding: 0.5rem 0.75rem;
  font-family: var(--font-sans);
  font-size: 0.875rem; line-height: 1.45;
  transition: border-color var(--dur-state) var(--ease-state);
}
input::placeholder, textarea::placeholder { color: var(--outline); font-family: var(--font-sans); }
select:focus, input:focus, textarea:focus { border-color: var(--primary); outline: 2px solid var(--primary); outline-offset: 1px; }
input[type=checkbox], input[type=radio] { accent-color: var(--primary); width: 1rem; height: 1rem; cursor: pointer; }
input[type=range] { accent-color: var(--primary); width: 100%; cursor: pointer; }

.toolbar { display: flex; align-items: center; gap: 0.625rem; flex-wrap: wrap; margin-bottom: 1rem; }
.search { position: relative; flex: 1; min-width: 200px; }
.search svg { position: absolute; left: 0.6875rem; top: 50%; transform: translateY(-50%); width: 0.9375rem; height: 0.9375rem; color: var(--outline); pointer-events: none; }
.search input { width: 100%; padding-left: 2.125rem; }
.segs {
  display: flex; gap: 3px; padding: 3px;
  background: var(--surface-lowest); border: 1px solid var(--outline-variant);
  border-radius: var(--r); flex-wrap: wrap;
}
.segs button {
  border: 1px solid transparent; background: transparent; color: var(--on-surface-variant);
  font-family: var(--font-sans); font-size: 0.8125rem; font-weight: 500; line-height: 1.35;
  padding: 0.3125rem 0.6875rem; border-radius: 6px; cursor: pointer; white-space: nowrap;
  transition: background-color var(--dur-state) var(--ease-state), color var(--dur-state) var(--ease-state), border-color var(--dur-state) var(--ease-state);
}
.segs button:hover { color: var(--on-surface); background: var(--surface-container); }
.segs button.on { background: var(--surface-high); color: var(--on-surface); font-weight: 600; border-color: var(--outline-hover); }

.switch { display: inline-flex; align-items: center; gap: 0.5rem; cursor: pointer; user-select: none; }
.switch input { position: absolute; opacity: 0; pointer-events: none; }
.switch .track {
  width: 2.375rem; height: 1.375rem; border-radius: var(--r-full);
  background: var(--surface-lowest); border: 1px solid var(--outline-hover);
  position: relative; flex-shrink: 0;
  transition: background-color var(--dur-state) var(--ease-state), border-color var(--dur-state) var(--ease-state);
}
.switch .track::after {
  content: ""; position: absolute; top: 2px; left: 2px;
  width: 1rem; height: 1rem; border-radius: var(--r-full); background: var(--outline);
  transition: transform var(--dur-state) var(--ease-state), background-color var(--dur-state) var(--ease-state);
}
.switch input:checked + .track { background: var(--primary-container); border-color: var(--primary); }
.switch input:checked + .track::after { transform: translateX(1rem); background: var(--primary); }
.switch input:focus-visible + .track { outline: 2px solid var(--primary); outline-offset: 2px; }
input[type="checkbox"][switch] { accent-color: var(--success); margin: 0; width: auto; height: auto; cursor: pointer; vertical-align: middle; }
input[type="checkbox"][switch]:focus:not(:focus-visible) { outline: none; }
input[type="checkbox"][switch]:focus-visible { outline: 3px solid var(--primary); outline-offset: 3px; }
html.no-native-switch input[type="checkbox"][switch] {
  appearance: none; -webkit-appearance: none;
  width: 34px; height: 18px; border-radius: var(--r-full);
  background: var(--surface-lowest); border: 1px solid var(--outline-hover);
  position: relative; flex-shrink: 0;
  transition: background-color var(--dur-state) var(--ease-state), border-color var(--dur-state) var(--ease-state);
}
html.no-native-switch input[type="checkbox"][switch]::after {
  content: ""; position: absolute; top: 2px; left: 2px;
  width: 12px; height: 12px; border-radius: var(--r-full);
  background: var(--outline);
  transition: transform var(--dur-state) var(--ease-state), background-color var(--dur-state) var(--ease-state);
}
html.no-native-switch input[type="checkbox"][switch]:checked {
  background: var(--success-container); border-color: var(--success);
}
html.no-native-switch input[type="checkbox"][switch]:checked::after {
  transform: translateX(16px); background: var(--success);
}
html.no-native-switch input[type="checkbox"][switch]:disabled { opacity: 0.5; cursor: not-allowed; }
.host-toggle {
  display: inline-flex; align-items: center; gap: 0.4375rem;
  min-block-size: 2rem; padding: 0.25rem 0.75rem; border-radius: var(--r-full);
  border: 1px solid var(--outline-variant); background: var(--surface-low);
  color: var(--on-surface-variant); font-family: var(--font-mono);
  font-size: 0.8125rem; font-weight: 500; line-height: 1.35;
  cursor: pointer; white-space: nowrap; user-select: none; flex-shrink: 0;
  transition: border-color var(--dur-state) var(--ease-state), background-color var(--dur-state) var(--ease-state), color var(--dur-state) var(--ease-state);
}
.host-toggle:hover { border-color: var(--outline-hover); color: var(--on-surface); background: var(--surface-high); }
.host-toggle.on {
  color: var(--on-success-container);
  border-color: color-mix(in oklab, var(--success) 38%, transparent);
  background: var(--success-container);
}

/* ---------- Tags / Stats / Meters ---------- */
.tag {
  display: inline-flex; align-items: center; gap: 0.3125rem;
  padding: 0.1875rem 0.5625rem; border-radius: var(--r-sm);
  border: 1px solid var(--outline-variant);
  background: var(--surface-high); color: var(--on-surface-variant);
  font-family: var(--font-mono); font-size: 0.8125rem; font-weight: 500; line-height: 1.35;
  white-space: nowrap; font-variant-numeric: tabular-nums;
}
.tag:empty { display: none; }
.tag.acc { color: var(--on-primary-container); border-color: color-mix(in oklab, var(--primary) 30%, transparent); background: var(--primary-container); }
.tag.sec { color: var(--on-secondary-container); border-color: color-mix(in oklab, var(--secondary) 30%, transparent); background: var(--secondary-container); }
.tag.ok { color: var(--on-success-container); border-color: color-mix(in oklab, var(--success) 25%, transparent); background: var(--success-container); }
.tag.warn { color: var(--on-warning-container); border-color: color-mix(in oklab, var(--warning) 28%, transparent); background: var(--warning-container); }
.tag.err { color: var(--on-error-container); border-color: color-mix(in oklab, var(--error) 28%, transparent); background: var(--error-container); }
.tag.mut { color: var(--on-surface-variant); background: var(--surface-lowest); }
.tag.pill-tag { border-radius: var(--r-full); padding: 0.25rem 0.6875rem; }

.kvs { display: flex; gap: 0.5rem; flex-wrap: wrap; align-items: center; }
/* long paths (setup bin/src, disk list) wrap instead of widening the page on phones */
.kvs > .tag { max-width: 100%; white-space: normal; overflow-wrap: anywhere; }
#set-disks { overflow-wrap: anywhere; }
.stat {
  font-family: var(--font-mono); font-size: 1.625rem; font-weight: 600;
  letter-spacing: -0.025em; font-variant-numeric: tabular-nums; line-height: 1.2;
  color: var(--on-surface);
}
.stat small { font-family: var(--font-sans); font-size: 0.84375rem; font-weight: 500; color: var(--on-surface-variant); letter-spacing: 0; }
.stat.is-primary { color: var(--primary); }
.stat.is-secondary { color: var(--secondary); }
.stat.is-success { color: var(--success); }

.meter {
  height: 6px; border-radius: var(--r-full);
  background: var(--surface-lowest);
  border: 1px solid var(--outline-variant);
  overflow: hidden; margin: 0.5rem 0 0.25rem; display: flex;
}
.meter i { display: block; height: 100%; background: var(--primary); transition: opacity var(--dur-state) var(--ease-state); }
.meter i.kv { background: var(--secondary); }
.meter i.cmp { background: var(--success); }
.meter.sec i { background: var(--secondary); }
.meter.ok i { background: var(--success); }
.meter.warn i { background: var(--warning); }
.meter.err i { background: var(--error); }
.spark { width: 100%; height: 28px; display: block; margin-top: 0.5rem; opacity: 0.85; }

/* ---------- Model List ---------- */
.mlist { display: flex; flex-direction: column; gap: 0.625rem; }
.mrow {
  display: grid; grid-template-columns: auto minmax(0, 1fr) minmax(185px, 240px) auto;
  gap: 0.875rem 1rem; align-items: center; padding: 0.9375rem 1.125rem;
  border: 1px solid var(--outline-variant); border-radius: var(--r-md);
  background: var(--surface-container);
  transition: border-color var(--dur-state) var(--ease-state), background-color var(--dur-state) var(--ease-state);
}
.mrow:hover { border-color: var(--outline-hover); background: var(--surface-high); }
.mrow.run { border-color: color-mix(in oklab, var(--primary) 50%, var(--outline-variant)); background: var(--surface-high); }
.pinbtn {
  background: transparent; border: 0; color: var(--outline);
  cursor: pointer; padding: 0.3125rem; border-radius: var(--r-sm); display: grid; place-items: center;
  transition: color var(--dur-state) var(--ease-state), background-color var(--dur-state) var(--ease-state);
}
.pinbtn:hover { color: var(--secondary); background: var(--surface-highest); }
.pinbtn.on { color: var(--secondary); }
.pinbtn svg { width: 1rem; height: 1rem; }
.mrow .nm { font-weight: 600; font-size: 0.9375rem; line-height: 1.4; color: var(--on-surface); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; display: flex; align-items: center; gap: 0.5rem; }
.mrow .pth { color: var(--outline); font-size: 0.8125rem; line-height: 1.4; font-family: var(--font-mono); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; margin-top: 0.1875rem; }
.mrow .tags { display: flex; gap: 0.375rem; flex-wrap: wrap; margin-top: 0.5rem; }
.fitbox { display: flex; flex-direction: column; gap: 0.1875rem; font-family: var(--font-mono); font-size: 0.8125rem; font-variant-numeric: tabular-nums; }
.fitbox .fit-top { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; color: var(--on-surface); font-weight: 500; }
.fitbox .fit-sub { color: var(--on-surface-variant); font-size: 0.8125rem; }
.mrow .acts { display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap; justify-content: flex-end; }
.mrow .acts select { padding: 0.375rem 0.625rem; font-size: 0.8125rem; font-family: var(--font-sans); }
.shardlist { display: grid; gap: 3px; margin: -4px 0 0.5rem; padding: 0.5rem 0.75rem; border: 1px solid var(--outline-variant); border-radius: var(--r); background: var(--surface-lowest); }
.shardlist .shrow { display: flex; justify-content: space-between; gap: 0.625rem; padding: 0.25rem 0.375rem; border-radius: var(--r-sm); cursor: copy; }
.shardlist .shrow:hover { background: var(--surface-container); }
.shardlist .shrow code { font-size: 0.8125rem; font-family: var(--font-mono); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--on-surface-variant); }
.shardlist .shrow .hint { flex: none; font-family: var(--font-mono); }
.empty { text-align: center; color: var(--on-surface-variant); padding: 2rem 1rem; border: 1px dashed var(--outline-hover); border-radius: var(--r-md); background: var(--surface-lowest); }
.empty b { display: block; color: var(--on-surface); font-family: var(--font-display); font-size: 0.9375rem; margin-bottom: 0.3125rem; }

/* ---------- Logs & Command Preview ---------- */
.cmdbox {
  font-family: var(--font-mono); font-size: 0.8125rem; line-height: 1.55;
  color: var(--on-primary-container); background: var(--surface-lowest);
  border: 1px solid var(--outline-variant); border-radius: var(--r);
  padding: 0.6875rem 0.875rem; overflow-x: auto; white-space: pre-wrap; overflow-wrap: break-word;
}
.logbar { display: flex; gap: 0.625rem; align-items: center; flex-wrap: wrap; margin-bottom: 0.625rem; }
.log {
  font-family: var(--font-mono); font-size: 0.8125rem; line-height: 1.65;
  color: var(--on-surface-variant); background: var(--surface-lowest);
  border: 1px solid var(--outline-variant); border-radius: var(--r);
  padding: 0.875rem 1rem; max-height: 440px; overflow: auto;
  white-space: pre-wrap; overflow-wrap: break-word; margin: 0;
}
.log.wrapoff { white-space: pre; }
.log .e { color: var(--error); }
.log .w { color: var(--warning); }
.log .g { color: var(--outline); }

/* ---------- Tables ---------- */
.tbl-wrap { overflow-x: auto; border: 1px solid var(--outline-variant); border-radius: var(--r); background: var(--surface-lowest); }
table.tbl { width: 100%; border-collapse: collapse; font-family: var(--font-mono); font-size: 0.84375rem; font-variant-numeric: tabular-nums; }
table.tbl th, table.tbl td { padding: 0.6875rem 0.875rem; text-align: start; border-bottom: 1px solid var(--outline-variant); }
table.tbl th { background: var(--surface-container); color: var(--on-surface-variant); font-family: var(--font-sans); font-weight: 600; font-size: 0.78125rem; letter-spacing: 0.04em; text-transform: uppercase; white-space: nowrap; text-wrap: balance; }
table.tbl tr:last-child td { border-bottom: 0; }
table.tbl tr:hover td { background: var(--surface-low); }

/* ---------- Chat ---------- */
.thread { display: flex; flex-direction: column; gap: 0.875rem; padding: 0.25rem; min-height: 40vh; max-height: 58vh; overflow-y: auto; }
.msg {
  max-width: min(86%, 68ch); padding: 0.9375rem 1.125rem;
  border-radius: var(--r-md); border: 1px solid var(--outline-variant);
  background: var(--surface-container); color: var(--on-surface);
  font-size: 0.9375rem; line-height: 1.65; overflow-wrap: break-word; position: relative;
}
.msg.u { align-self: flex-end; background: var(--primary-container); border-color: color-mix(in oklab, var(--primary) 32%, transparent); }
.msg.a { align-self: flex-start; background: var(--surface-container); }
.msg .who { font-family: var(--font-mono); font-size: 0.8125rem; font-weight: 500; color: var(--primary); margin-bottom: 0.375rem; display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; }
.msg.u .who { color: var(--on-primary-container); }
.msg .codewrap { margin: 0.625rem 0; border: 1px solid var(--outline-variant); border-radius: var(--r); overflow: hidden; background: var(--surface-lowest); }
.msg .codebar { display: flex; align-items: center; justify-content: space-between; padding: 0.375rem 0.75rem; background: var(--surface-low); border-bottom: 1px solid var(--outline-variant); font-family: var(--font-mono); font-size: 0.8125rem; color: var(--on-surface-variant); }
.msg pre { margin: 0; padding: 0.875rem 1rem; overflow: auto; font-size: 0.84375rem; line-height: 1.6; background: transparent; border: 0; color: var(--on-surface); }
.msg code { font-size: 0.84375rem; background: var(--surface-lowest); padding: 0.125rem 0.375rem; border-radius: var(--r-sm); border: 1px solid var(--outline-variant); color: var(--on-primary-container); }
.msg pre code { background: none; border: 0; padding: 0; color: inherit; }
.msg .md-h { font-family: var(--font-display); font-weight: 600; margin: 0.625rem 0 0.25rem; }
.msg ul, .msg ol { margin: 0.5rem 0; padding-left: 1.375rem; }
.msg details { margin-bottom: 0.625rem; border: 1px solid var(--outline-variant); border-radius: var(--r); padding: 0.5rem 0.75rem; background: var(--surface-lowest); color: var(--on-surface-variant); font-size: 0.84375rem; }
.msg summary { cursor: pointer; font-weight: 600; color: var(--secondary); font-family: var(--font-mono); font-size: 0.8125rem; }
.msg details[open] summary { margin-bottom: 0.375rem; }
.msg .think { white-space: pre-wrap; font-family: var(--font-mono); font-size: 0.8125rem; line-height: 1.55; }
.msg .bar { display: flex; gap: 0.375rem; justify-content: flex-end; margin-top: 0.5rem; opacity: 0.78; transition: opacity var(--dur-state) var(--ease-state); }
.msg:hover .bar, .msg:focus-within .bar { opacity: 1; }
.typing { color: var(--primary); font-size: 0.84375rem; font-family: var(--font-mono); }
.composer {
  display: flex; gap: 0.625rem; align-items: flex-end;
  border: 1px solid var(--outline-hover); border-radius: var(--r-md);
  padding: 0.625rem 0.75rem; background: var(--surface-lowest); margin-top: 0.75rem;
  transition: border-color var(--dur-state) var(--ease-state);
}
.composer:focus-within { border-color: var(--primary); outline: 2px solid var(--primary); outline-offset: 1px; }
.composer textarea { flex: 1; border: 0; background: transparent; color: var(--on-surface); resize: none; min-height: 1.75rem; max-height: 220px; padding: 0.25rem 0; font-family: var(--font-sans); font-size: 0.9375rem; line-height: 1.55; }
.composer textarea:focus { outline: 0; box-shadow: none; }
.clist { display: flex; flex-direction: column; gap: 0.375rem; max-height: 54vh; overflow-y: auto; }
.citem {
  display: flex; align-items: center; gap: 0.5rem; padding: 0.625rem 0.75rem;
  border-radius: var(--r); border: 1px solid var(--outline-variant); background: var(--surface-container);
  cursor: pointer; transition: background-color var(--dur-state) var(--ease-state), border-color var(--dur-state) var(--ease-state);
}
.citem:hover, .citem.on { background: var(--surface-high); border-color: var(--outline-hover); }
.citem .t { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 0.875rem; font-weight: 500; color: var(--on-surface); }
.citem .s { font-family: var(--font-mono); font-size: 0.8125rem; color: var(--outline); white-space: nowrap; font-variant-numeric: tabular-nums; }

/* ---------- HF / Downloads / Setup Cards ---------- */
.frow {
  display: flex; align-items: center; gap: 0.75rem; padding: 0.625rem 0.875rem;
  border-radius: var(--r); cursor: pointer;
  border: 1px solid var(--outline-variant); background: var(--surface-container); margin-bottom: 0.5rem;
  transition: background-color var(--dur-state) var(--ease-state), border-color var(--dur-state) var(--ease-state);
}
.frow:hover { background: var(--surface-high); border-color: var(--outline-hover); }
.frow .p { flex: 1; min-width: 0; font-family: var(--font-mono); font-size: 0.84375rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--on-surface); }
.dl { padding: 0.875rem; border: 1px solid var(--outline-variant); border-radius: var(--r); background: var(--surface-container); margin-bottom: 0.625rem; }
.dl:last-child { margin-bottom: 0; }
.setup-card {
  padding: 1rem 1.125rem; border-radius: var(--r-md);
  background: var(--surface-container); border: 1px solid var(--outline-variant);
  display: flex; flex-direction: column; justify-content: space-between; gap: 0.75rem;
}

/* ---------- Native Dialog & Command Palette ---------- */
dialog {
  border: 1px solid var(--outline-hover); border-radius: var(--r-lg);
  background: var(--surface-low); color: var(--on-surface);
  padding: 0; max-width: min(780px, 95vw); width: 100%; max-height: 88vh;
}
dialog:modal { overscroll-behavior: contain; display: flex; flex-direction: column; }
dialog:not([open]) { display: none; }
dialog::backdrop { background: rgba(4, 5, 8, 0.78); overflow: hidden; overscroll-behavior: contain; }
@media (prefers-reduced-motion: no-preference) {
  dialog {
    opacity: 0; transform: translateY(6px);
    transition: opacity var(--dur-exit) var(--ease-exit), transform var(--dur-exit) var(--ease-exit), display var(--dur-exit), overlay var(--dur-exit);
    transition-behavior: allow-discrete;
  }
  dialog[open] {
    opacity: 1; transform: none;
    transition: opacity var(--dur-enter) var(--ease-enter), transform var(--dur-enter) var(--ease-enter), display var(--dur-enter), overlay var(--dur-enter);
    transition-behavior: allow-discrete;
  }
  @starting-style { dialog[open] { opacity: 0; transform: translateY(6px); } }
}
.dlg-hd { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; padding: 1.125rem 1.375rem; border-bottom: 1px solid var(--outline-variant); }
.dlg-eyebrow { font-family: var(--font-mono); font-size: 0.75rem; font-weight: 600; line-height: 1.35; letter-spacing: 0.04em; text-transform: uppercase; color: var(--primary); margin-bottom: 0.125rem; }
.dlg-hd h2 { font-size: 1.125rem; font-weight: 600; line-height: 1.35; letter-spacing: -0.015em; }
.dlg-bd { padding: 1.25rem 1.375rem; overflow-y: auto; min-height: 0; flex: 1; }
.dlg-ft { display: flex; gap: 0.5rem; justify-content: flex-end; align-items: center; padding: 0.875rem 1.375rem; border-top: 1px solid var(--outline-variant); flex-wrap: wrap; background: var(--surface-lowest); border-radius: 0 0 var(--r-lg) var(--r-lg); }

.pal-search-bar { display: flex; align-items: center; gap: 0.625rem; padding: 0.875rem 1.125rem; border-bottom: 1px solid var(--outline-variant); }
.pal-search-bar svg { width: 1.125rem; height: 1.125rem; color: var(--primary); flex-shrink: 0; }
.pal-search-bar input { flex: 1; border: 0; background: transparent; padding: 0; font-family: var(--font-sans); font-size: 0.9375rem; color: var(--on-surface); }
.pal-search-bar input:focus { outline: 0; border: 0; }
.pal-list { display: flex; flex-direction: column; gap: 0.25rem; max-height: 52vh; overflow-y: auto; padding: 0.75rem; }
.pal-item {
  display: flex; align-items: center; justify-content: space-between; gap: 0.75rem;
  padding: 0.625rem 0.75rem; border-radius: var(--r); border: 1px solid transparent;
  background: transparent; color: var(--on-surface); cursor: pointer; text-align: start; font: inherit; width: 100%;
  transition: background-color var(--dur-state) var(--ease-state), border-color var(--dur-state) var(--ease-state);
}
.pal-item:hover { background: var(--surface-container); }
.pal-item.sel { background: var(--surface-high); border-color: var(--outline-hover); }
.pal-item .pi-main { display: flex; align-items: center; gap: 0.5rem; min-width: 0; font-weight: 500; font-size: 0.9375rem; }
.pal-item.sel .pi-main { color: var(--primary); }
.pal-item .pi-sub { font-size: 0.8125rem; color: var(--on-surface-variant); font-family: var(--font-mono); white-space: nowrap; }
.pal-ft { display: flex; align-items: center; justify-content: space-between; gap: 0.625rem; padding: 0.625rem 1.125rem; background: var(--surface-lowest); border-top: 1px solid var(--outline-variant); font-family: var(--font-mono); font-size: 0.78125rem; color: var(--on-surface-variant); }

/* ---------- Toasts ---------- */
.toasts { position: fixed; right: 1.125rem; bottom: 1.125rem; display: flex; flex-direction: column; gap: 0.5rem; z-index: 95; max-width: min(440px, 92vw); }
.toast {
  display: flex; gap: 0.625rem; align-items: flex-start; padding: 0.75rem 0.9375rem;
  border-radius: var(--r); border: 1px solid var(--outline-hover);
  background: var(--surface-high); color: var(--on-surface); cursor: pointer; font-size: 0.875rem; line-height: 1.45;
}
@media (prefers-reduced-motion: no-preference) {
  .toast { animation: tin var(--dur-enter) var(--ease-enter); }
  .toast.out { animation: tout var(--dur-exit) var(--ease-exit) forwards; }
}
.toast .tm { min-width: 0; overflow-wrap: anywhere; }
.toast .tacts { display: flex; gap: 0.375rem; flex-wrap: wrap; margin-top: 0.5rem; }
.toast .ti { width: 8px; height: 8px; border-radius: var(--r-full); background: var(--primary); margin-top: 0.375rem; flex-shrink: 0; }
.toast.ok { border-color: color-mix(in oklab, var(--success) 45%, var(--outline-variant)); }
.toast.ok .ti { background: var(--success); }
.toast.err { border-color: color-mix(in oklab, var(--error) 48%, var(--outline-variant)); }
.toast.err .ti { background: var(--error); }
.toast.warn { border-color: color-mix(in oklab, var(--warning) 45%, var(--outline-variant)); }
.toast.warn .ti { background: var(--warning); }
@keyframes tin { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@keyframes tout { to { opacity: 0; transform: translateY(4px); } }

/* ---------- Footer Allocation Strip ---------- */
footer {
  width: 100%; padding: 0.625rem 1.5rem;
  background: var(--surface-low); border-top: 1px solid var(--outline-variant);
  color: var(--outline); font-family: var(--font-mono); font-size: 0.8125rem; line-height: 1.4;
  font-variant-numeric: tabular-nums;
  display: flex; gap: 0.625rem 1.125rem; flex-wrap: wrap; align-items: center; justify-content: space-between;
}
footer .ft-group { display: flex; align-items: center; gap: 0.875rem; flex-wrap: wrap; }
kbd {
  font-family: var(--font-mono); font-size: 0.75rem;
  border: 1px solid var(--outline-hover); border-radius: var(--r-sm);
  padding: 0.0625rem 0.375rem; background: var(--surface-lowest); color: var(--on-surface-variant);
}

/* ---------- Responsive Mobile Rail (< 1024px) ---------- */
.rail-backdrop { display: none; position: fixed; inset: 0; background: rgba(4, 5, 8, 0.74); z-index: 44; }
@media (max-width: 1120px) {
  .hf-shell { grid-template-columns: 1fr; }
  .rail-sticky { position: static; }
}
@media (max-width: 1024px) {
  .shell { grid-template-columns: 1fr; }
  .rail { position: fixed; left: 0; top: 0; bottom: 0; width: 256px; transform: translateX(-105%); }
  @media (prefers-reduced-motion: no-preference) {
    .rail { transition: transform var(--dur-enter) var(--ease-enter); }
  }
  body.nav-open .rail { transform: translateX(0); }
  body.nav-open .rail-backdrop { display: block; }
  .mob-menu { display: grid; }
  header.topbar { padding: 0.5rem 1rem; }
  main { padding: 1.125rem 1rem 2rem; }
  .two > .side { width: 100%; flex: 1 1 100%; }
  .mrow { grid-template-columns: auto 1fr; }
  .mrow .fitbox { grid-column: 1 / -1; }
  .mrow .acts { grid-column: 1 / -1; justify-content: flex-start; }
  .thread { max-height: none; }
}

/* ---------- Phones (<= 600px) & touch targets ---------- */
#hdrtext { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
@media (max-width: 600px) {
  .view-title, .cmdbtn kbd, #agentdrawerbtn .lbl, #hdrhostlbl { display: none; }
  #hdrhostwrap { padding-inline: 0.375rem; }
  header.topbar { gap: 0.375rem; }
  .tele-strip { flex: 1 1 auto; min-width: 0; }
  .tele-strip .pill { max-width: 100%; min-width: 0; }
  .hgap { flex: 0 0 0; min-width: 0; }
  .toasts { top: 0.75rem; bottom: auto; left: 0.75rem; right: 0.75rem; max-width: none; }
}
@media (pointer: coarse) {
  .btn.xs, .btn.sm { min-block-size: 2.125rem; }
  .btn:not(.danger) + .btn.danger { margin-inline-start: 0.625rem; }
}

/* ---------- Agent Chat Sidebar & Action Menu Templates ---------- */
.sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; border: 0; }
.agent-drawer {
  position: fixed; top: 0; right: 0; bottom: 0; width: min(470px, 96vw);
  background: var(--surface-low); border-left: 1px solid var(--outline-variant);
  z-index: 85; display: flex; flex-direction: column; transform: translateX(100%);
}
@media (prefers-reduced-motion: no-preference) {
  .agent-drawer { transition: transform var(--dur-enter) var(--ease-enter); }
}
.agent-drawer.open { transform: translateX(0); }
.agent-drawer-hd { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; padding: 0.875rem 1.125rem; border-bottom: 1px solid var(--outline-variant); }
.agent-drawer-hd h2 { font-family: var(--font-display); font-size: 0.9375rem; font-weight: 600; margin: 0; display: flex; align-items: center; gap: 0.375rem; }
.agent-drawer-bd { flex: 1; overflow-y: auto; padding: 0.875rem 1.125rem; display: flex; flex-direction: column; gap: 0.625rem; }
.agent-drawer-ft { padding: 0.875rem 1rem; border-top: 1px solid var(--outline-variant); display: flex; flex-direction: column; gap: 0.5rem; background: var(--surface-lowest); }
.agent-msg { padding: 0.75rem 0.875rem; border-radius: var(--r); border: 1px solid var(--outline-variant); background: var(--surface-container); color: var(--on-surface); font-size: 0.875rem; line-height: 1.55; white-space: pre-wrap; overflow-wrap: break-word; }
.agent-msg.usr { background: var(--primary-container); border-color: color-mix(in oklab, var(--primary) 32%, transparent); align-self: flex-end; max-width: 88%; }
.agent-msg.bot { align-self: flex-start; max-width: 97%; color: var(--on-surface-variant); }
.agent-acts { display: flex; gap: 0.375rem; flex-wrap: wrap; margin-top: 0.5rem; }
.agent-chips { display: flex; gap: 0.375rem; flex-wrap: wrap; }

.ag-menu-panel { border-bottom: 1px solid var(--outline-variant); background: var(--surface-lowest); max-height: 48vh; display: flex; flex-direction: column; overflow: hidden; }
.ag-menu-panel[hidden] { display: none; }
.ag-menu-bar { display: flex; align-items: center; gap: 0.375rem; padding: 0.5rem 0.75rem; border-bottom: 1px solid var(--outline-variant); }
.ag-menu-bar input { flex: 1; min-width: 0; padding: 0.4375rem 0.625rem; font-size: 0.8125rem; }
.ag-menu-toggle-all[aria-expanded="true"] .expand,
.ag-menu-toggle-all[aria-expanded="false"] .collapse { display: none; }
.ag-menu-acc { overflow-y: auto; padding: 0.5rem 0.625rem 0.625rem; display: flex; flex-direction: column; gap: 0.375rem; }
.ag-menu-acc details { border: 1px solid var(--outline-variant); border-radius: var(--r); background: var(--surface-low); }
.ag-menu-acc summary { list-style: none; display: flex; align-items: center; gap: 0.375rem; padding: 0.5rem 0.625rem; font-size: 0.84375rem; font-weight: 600; color: var(--on-surface); cursor: pointer; user-select: none; }
.ag-menu-acc summary::-webkit-details-marker { display: none; }
.ag-menu-acc summary::before {
  content: ""; inline-size: 9px; block-size: 9px; flex-shrink: 0;
  border-right: 1.75px solid currentColor; border-bottom: 1.75px solid currentColor;
  transform: rotate(-45deg) translate(-1px, -1px); margin-right: 2px; opacity: 0.75;
}
.ag-menu-acc details[open] > summary::before { transform: rotate(45deg) translate(-1px, -1px); }
.ag-menu-acc details::details-content { interpolate-size: allow-keywords; overflow: clip; contain: layout; }
.ag-menu-acc details:not([open])::details-content { block-size: 0; }
@media (prefers-reduced-motion: no-preference) {
  .ag-menu-acc summary::before { transition: transform var(--dur-enter) var(--ease-enter); }
  .ag-menu-acc details::details-content { transition: block-size var(--dur-enter) var(--ease-enter), content-visibility var(--dur-enter) var(--ease-enter); transition-behavior: allow-discrete; }
}
.ag-menu-grid { display: grid; grid-template-columns: 1fr; gap: 0.375rem; padding: 0 0.5rem 0.5rem; }
.ag-act-item {
  display: flex; flex-direction: column; align-items: flex-start; gap: 0.1875rem; width: 100%; text-align: start;
  padding: 0.5625rem 0.6875rem; border-radius: var(--r); border: 1px solid var(--outline-variant);
  background: var(--surface-container); color: var(--on-surface); cursor: pointer;
  transition: border-color var(--dur-state) var(--ease-state), background-color var(--dur-state) var(--ease-state);
}
.ag-act-item:hover, .ag-act-item:focus-visible { border-color: var(--outline-hover); background: var(--surface-high); }
.ag-act-item-top { display: flex; align-items: center; justify-content: space-between; gap: 0.375rem; width: 100%; font-size: 0.84375rem; font-weight: 600; }
.ag-act-item-desc { font-size: 0.8125rem; color: var(--on-surface-variant); line-height: 1.4; }
.ag-tpl-form { border: 1px solid var(--outline-hover); border-radius: var(--r); background: var(--surface-container); padding: 0.75rem 0.875rem; display: flex; flex-direction: column; gap: 0.5rem; }
.ag-tpl-form[hidden] { display: none; }
.ag-tpl-hd { display: flex; align-items: center; justify-content: space-between; gap: 0.375rem; }
.ag-tpl-title { font-family: var(--font-display); font-size: 0.875rem; font-weight: 600; color: var(--primary); }
.ag-tpl-fields { display: flex; flex-direction: column; gap: 0.4375rem; }
.ag-tpl-field { display: flex; flex-direction: column; gap: 0.25rem; font-size: 0.8125rem; color: var(--on-surface-variant); }
.ag-tpl-field.chk { flex-direction: row; align-items: center; gap: 0.375rem; color: var(--on-surface); cursor: pointer; }
.ag-tpl-field input[type="text"], .ag-tpl-field input[type="number"], .ag-tpl-field select { padding: 0.4375rem 0.625rem; font-size: 0.8125rem; }
.ag-tpl-btns { display: flex; gap: 0.375rem; flex-wrap: wrap; justify-content: flex-end; margin-top: 0.125rem; }

/* ---------- Polish: shared fixes for blocks added by separate features ---------- */
/* a switch inside a form field is a control, not the value readout that `.field label > span` styles */
.field label.switch { display: inline-flex; flex-wrap: nowrap; align-self: flex-start; gap: 0.5rem; }
.field label.switch > span { margin-left: 0; color: var(--on-surface-variant); font-family: var(--font-sans); font-size: 0.84375rem; font-weight: 400; }
.field label.switch > .hint b { color: var(--on-surface); }
/* a field holding only a switch lines it up with the inputs beside it */
.form-grid > .field > label.switch:only-child { margin-top: auto; min-block-size: 2.375rem; }
/* long single-line badges wrap instead of running past the card on narrow screens */
#ld-fit-badge, #t-avalon .tag.ok { max-width: 100%; white-space: normal; overflow-wrap: anywhere; }
.empty code, .hint code { overflow-wrap: anywhere; }
/* dialogs scroll their body, never themselves (no nested scrollbar, no gap under the footer) */
/* the hidden switch input is absolutely positioned; anchor it to its switch, or it anchors to the
   dialog and stretches the dialog's own scroll area past the footer */
.switch { position: relative; }
dialog:modal:has(> .dlg-bd) { overflow: clip; }
dialog > .dlg-hd, dialog > .dlg-ft { flex-shrink: 0; }
/* an empty log reads as "nothing yet", not as a broken box */
pre.log:empty::before { content: "No log output yet."; color: var(--outline); font-family: var(--font-sans); }
@media (max-width: 600px) {
  /* the host switch lives in Settings and on each engine tab; on a phone it starves the status pill */
  #hdrhostwrap { display: none; }
  /* keyboard shortcuts mean nothing on a touch screen */
  footer .ft-group:first-child { display: none; }
  .agent-drawer { width: 100vw; }
  .agent-drawer-hd > div { flex-wrap: wrap; justify-content: flex-end; min-width: 0; }
  #ag-sb-llm { display: none; }
}

@media (forced-colors: active) {
  .card, .mrow, .rail-vitals, .btn, .tag, .pill, dialog, .cmdbox, .log, .agent-drawer { border: 1px solid CanvasText; }
  .nav button.on, .segs button.on, .mrow.run, .citem.on, .pal-item.sel { outline: 2px solid Highlight; }
  .meter i { forced-color-adjust: none; background: Highlight; }
}
</style></head>
<body>
<a class="skip" href="#main">Skip to content</a>
<div class="rail-backdrop" id="railbackdrop"></div>
<div class="shell">
<aside class="rail" id="rail" aria-label="Primary navigation">
  <div class="rail-top">
    <div class="brand">
      <span class="mark" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M5 7h14M5 12h9M5 17h11"/><circle cx="18" cy="12" r="2" fill="currentColor"/></svg></span>
      <span class="nm">Inference Console<span class="sub">Local AI Workbench</span></span>
    </div>
  </div>
  <nav class="nav" id="nav" aria-label="Sections">
    <div class="nav-grp">
      <div class="nav-lbl">Workspace</div>
      <button data-t="models" class="on"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 7c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3z"/><path d="M4 7v10c0 1.7 3.6 3 8 3s8-1.3 8-3V7"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/></svg><span class="nl">Models</span><span class="nb" id="nb-models">0</span></button>
      <button data-t="agent"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 2a4 4 0 014 4v1h2a2 2 0 012 2v6a5 5 0 01-5 5H9a5 5 0 01-5-5V9a2 2 0 012-2h2V6a4 4 0 014-4z"/><circle cx="9.5" cy="13" r="1"/><circle cx="14.5" cy="13" r="1"/></svg><span class="nl">Agent</span></button>
      <button data-t="chat"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M21 12a8 8 0 01-8 8H7l-4 3 1.2-4.2A8 8 0 1121 12z"/></svg><span class="nl">Chat</span></button>
    </div>
    <div class="nav-grp">
      <div class="nav-lbl">Engines</div>
      <button data-t="server"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="4" width="18" height="7" rx="2"/><rect x="3" y="13" width="18" height="7" rx="2"/><path d="M7 7.5h.01M7 16.5h.01"/></svg><span class="nl">llama.cpp</span><span class="ndot" id="nd-server" title="llama.cpp status"></span></button>
      <button data-t="strata"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 2l9 5-9 5-9-5 9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg><span class="nl">Strata</span><span class="ndot" id="nd-strata" title="Strata status"></span></button>
      <button data-t="avalon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/></svg><span class="nl">Avalon</span><span class="ndot" id="nd-avalon" title="Avalon status"></span></button>
      <button data-t="maya"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 2L4 7v10l8 5 8-5V7l-8-5z"/><circle cx="12" cy="12" r="3"/></svg><span class="nl">Maya</span><span class="ndot" id="nd-maya" title="Maya status"></span></button>
      <button data-t="requests"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 6h11M4 12h16M4 18h9"/><path d="M17 3l3 3-3 3"/><path d="M17 15l3 3-3 3"/></svg><span class="nl">Requests</span><span class="ndot" id="nd-requests" title="Stable /v1 proxy status"></span></button>
      <button data-t="remote"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 010 18M12 3a14 14 0 000 18"/></svg><span class="nl">Remote</span><span class="ndot" id="nd-remote" title="Remote hosts status"></span></button>
    </div>
    <div class="nav-grp">
      <div class="nav-lbl">System</div>
      <button data-t="vitals"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 12h4l2.5-6 4 12L16 12h5"/></svg><span class="nl">Vitals</span></button>
      <button data-t="hf"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3v12m0 0l-4-4m4 4l4-4"/><path d="M4 17v2a2 2 0 002 2h12a2 2 0 002-2v-2"/></svg><span class="nl">Downloads</span><span class="nb hide" id="nb-dl">0</span></button>
      <button data-t="settings"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 00.33 1.82l.06.06a2 2 0 01-2.83 2.83l-.06-.06a1.65 1.65 0 00-1.82-.33 1.65 1.65 0 00-1 1.51V21a2 2 0 01-4 0v-.09a1.65 1.65 0 00-1-1.51 1.65 1.65 0 00-1.82.33l-.06.06a2 2 0 01-2.83-2.83l.06-.06a1.65 1.65 0 00.33-1.82 1.65 1.65 0 00-1.51-1H3a2 2 0 010-4h.09a1.65 1.65 0 001.51-1 1.65 1.65 0 00-.33-1.82l-.06-.06a2 2 0 012.83-2.83l.06.06a1.65 1.65 0 001.82.33h.08a1.65 1.65 0 001-1.51V3a2 2 0 014 0v.09a1.65 1.65 0 001 1.51h.08a1.65 1.65 0 001.82-.33l.06-.06a2 2 0 012.83 2.83l-.06.06a1.65 1.65 0 00-.33 1.82v.08a1.65 1.65 0 001.51 1H21a2 2 0 010 4h-.09a1.65 1.65 0 00-1.51 1z"/></svg><span class="nl">Settings</span></button>
    </div>
  </nav>
  <div class="rail-foot">
    <div class="rail-vitals" id="railvitals" title="Click to open System Vitals">
      <div class="rv-row"><span id="rv-mem-lbl">Memory</span><span id="rv-mem-val">…</span></div>
      <div class="meter" id="rv-mem-bar" style="margin:4px 0 6px"><i style="width:0%"></i></div>
      <div class="rv-row"><span>CPU</span><span id="rv-cpu-val">…</span></div>
    </div>
  </div>
</aside>

<div class="work">
<header class="topbar">
  <button class="icon mob-menu" id="mobmenu" aria-label="Toggle navigation"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M4 12h16M4 17h16"/></svg></button>
  <span class="view-title" id="viewtitle">Models</span>
  <span class="hgap"></span>
  <div class="tele-strip">
    <button type="button" class="pill" id="hdrstatus" title="Active inference server (click to inspect)"><span class="dot"></span><span id="hdrtext">checking…</span></button>
    <span class="tag acc hide" id="hdrtps" title="Live generation throughput"></span>
    <span class="tag mut hide" id="hdrkv" title="KV cache fill"></span>
    <span class="tag mut hide" id="hdridle" title="Idle auto-unload timer"></span>
    <span class="jobs hide" id="jobs" aria-label="Background jobs"></span>
  </div>
  <label class="host-toggle" id="hdrhostwrap" title="Bind llama.cpp, Avalon and Strata to 0.0.0.0 (LAN/tailnet) instead of 127.0.0.1. The panel and the proxy have their own bind settings.">
    <input type="checkbox" switch id="hdrhost">
    <span id="hdrhostlbl">0.0.0.0</span>
  </label>
  <button class="cmdbtn" id="agentdrawerbtn" title="Toggle Optimization Agent Chat Sidebar (Esc closes)" aria-label="Toggle Agent Chat Sidebar" aria-controls="agentdrawer" aria-expanded="false">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2a4 4 0 014 4v1h2a2 2 0 012 2v6a5 5 0 01-5 5H9a5 5 0 01-5-5V9a2 2 0 012-2h2V6a4 4 0 014-4z"/></svg>
    <span class="lbl">Agent</span>
  </button>
  <button class="cmdbtn" id="cmdbtn" title="Command palette (Ctrl+K or Cmd+K)" aria-label="Open command palette">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
    <kbd>⌘K</kbd>
  </button>
  <button class="icon" id="theme" title="Toggle light / dark theme" aria-label="Toggle theme"></button>
  <button class="icon" id="logout" title="Sign out" aria-label="Sign out"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M15 12H4m0 0l3.5-3.5M4 12l3.5 3.5"/><path d="M9 4h7a2 2 0 012 2v12a2 2 0 01-2 2H9"/></svg></button>
</header>

<main id="main">
<!-- ==================== MODELS ==================== -->
<section id="t-models">
  <div class="card">
    <div class="hd">
      <h2>Model library</h2>
      <div class="meta">
        <span class="tag mut" id="libinfo">scanning…</span>
        <span class="tag mut" id="vramchip"></span>
        <button class="btn sm" id="rescan" title="Re-scan model directories">Rescan</button>
      </div>
    </div>
    <div class="toolbar">
      <div class="search">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
        <input id="msearch" type="search" placeholder="Filter by name, quant, arch… (press /)" aria-label="Filter models">
      </div>
      <div class="segs" id="mfilter" role="group" aria-label="Filter models">
        <button data-f="all" class="on">All</button>
        <button data-f="pin">Pinned</button>
        <button data-f="recent">Recent</button>
        <button data-f="fit">Fits VRAM</button>
        <button data-f="moe">MoE</button>
        <button data-f="vl">Vision</button>
        <button data-f="run">Loaded</button>
      </div>
      <select id="msort" aria-label="Sort models">
        <option value="smart">Pinned &amp; Recent</option>
        <option value="name">Name A–Z</option>
        <option value="size">Largest first</option>
        <option value="small">Smallest first</option>
        <option value="speed">Fastest (bench tok/s)</option>
        <option value="arch">Architecture</option>
      </select>
    </div>
    <div id="modellist" class="mlist"></div>
    <p class="hint" style="margin:12px 0 0">VRAM fit estimates combine model weights, KV cache at default context, and compute buffer against your GPU/RAM budget. Click <b>Tune &amp; Launch</b> on any model for the interactive config optimizer.</p>
  </div>
</section>

<!-- ==================== SERVER & BENCH ==================== -->
<section id="t-server" class="hide">
  <div class="card">
    <div class="hd">
      <h2>Active llama-server</h2>
      <div class="meta">
        <span class="tag" id="srvchip">checking…</span>
        <span class="tag mut hide" id="srvidlechip"></span>
      </div>
    </div>
    <div id="srvdetail" class="kvs"></div>
    <div id="srvcmdwrap" class="hide" style="margin-top:10px">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
        <span class="hint">Active launch command</span>
        <button class="btn xs" id="srvcopycmd">Copy command</button>
      </div>
      <div class="cmdbox" id="srvcmd"></div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;align-items:center">
      <button class="btn danger" id="srvstop">Stop server</button>
      <button class="btn" id="srvtune">Tune active model…</button>
      <button class="btn acc2" data-agent-quick="llama:tune">Agent Auto-Tune</button>
      <button class="btn" data-agent-quick="llama:diagnose">Diagnose failure</button>
      <button class="btn" id="agentsbtn">Register in coding agents…</button>
      <label class="host-toggle" id="srvhostwrap" title="Bind llama.cpp, Avalon and Strata to 0.0.0.0 (LAN/tailnet) instead of 127.0.0.1">
        <input type="checkbox" switch id="srvhost">
        <span>Host on 0.0.0.0</span>
      </label>
      <span class="hint" id="srvhostnote">Binds 127.0.0.1 (this machine only)</span>
    </div>
  </div>

  <!-- ==== feature:router ==== -->
  <div class="card" id="rt-card">
    <div class="hd">
      <h2>Router mode</h2>
      <div class="meta">
        <span class="tag mut" id="rt-chip">off</span>
        <label class="switch" title="Serve the whole library from one llama-server (--models-preset); models load and unload without restarts"><input type="checkbox" id="rt-on"><span class="track"></span><span class="hint">Enabled</span></label>
      </div>
    </div>
    <p class="hint" style="margin:0 0 8px">One llama-server serves every library model, each with its saved launch profile. Requests pick a model by its id; up to <b>models max</b> stay loaded (least recently used is unloaded first).</p>
    <div class="form-grid">
      <div class="field"><label>Models max (0 = unlimited)</label><input id="rt-max" type="number" min="0" max="16" step="1"></div>
      <div class="field"><label>Memory margin MiB (auto or number, 0 = off)</label><input id="rt-margin" type="text" placeholder="auto"></div>
      <div class="field"><label>Stop timeout (s)</label><input id="rt-stopto" type="number" min="0" max="600" step="1"></div>
      <div class="field"><label class="switch"><input type="checkbox" id="rt-autoload"><span class="track"></span><span class="hint">Autoload on request</span></label></div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;align-items:center">
      <button class="btn sm" id="rt-save">Save settings</button>
      <button class="btn sm" id="rt-suggest" title="Fit the most-used models' VRAM estimates into the GPU minus the reserve">Suggest models max</button>
      <span class="hint" id="rt-suggest-out"></span>
      <button class="btn primary sm" id="rt-start">Start router</button>
      <button class="btn sm" id="rt-preview">Preview preset INI</button>
      <button class="btn sm" id="rt-copy">Copy INI</button>
      <button class="btn sm" id="rt-write" title="Write the INI to the app data dir without starting">Write file</button>
    </div>
    <div class="cmdbox hide" id="rt-ini" style="white-space:pre;max-height:320px;overflow:auto;margin-top:10px"></div>
    <div id="rt-models" class="kvs" style="margin-top:10px"></div>
  </div>
  <!-- ==== end feature:router ==== -->

  <div class="grid4" style="margin-bottom:14px">
    <div class="card" style="margin:0">
      <div class="hd" style="margin-bottom:6px"><h2>Generation speed</h2><span class="tag acc" id="t-gen-src">idle</span></div>
      <div class="stat"><span id="t-gen-tps">0</span> <small>tok/s</small></div>
      <p class="hint" style="margin:6px 0 0" id="t-gen-sub">Waiting for requests</p>
    </div>
    <div class="card" style="margin:0">
      <div class="hd" style="margin-bottom:6px"><h2>Prompt eval</h2><span class="tag mut">prefill</span></div>
      <div class="stat"><span id="t-pp-tps">0</span> <small>tok/s</small></div>
      <p class="hint" style="margin:6px 0 0" id="t-pp-sub">Prompt processing rate</p>
    </div>
    <div class="card" style="margin:0">
      <div class="hd" style="margin-bottom:6px"><h2>KV cache fill</h2><span class="tag mut" id="t-kv-pct">0%</span></div>
      <div class="stat"><span id="t-kv-used">0</span> <small>/ <span id="t-kv-max">0</span> tok</small></div>
      <div class="meter" id="t-kv-meter"><i style="width:0%"></i></div>
    </div>
    <div class="card" style="margin:0">
      <div class="hd" style="margin-bottom:6px"><h2>Parallel slots</h2><span class="tag mut" id="t-slot-badge">0 / 0</span></div>
      <div class="stat"><span id="t-slot-busy">0</span> <small>active</small></div>
      <div class="kvs" style="margin-top:6px" id="t-slot-pills"></div>
    </div>
  </div>

  <div class="card">
    <div class="hd">
      <h2>One-click benchmark &amp; history</h2>
      <div class="meta">
        <select id="benchprompt" aria-label="Benchmark prompt">
          <option value="standard">Standard reasoning &amp; math prompt</option>
          <option value="code">Code generation (Python token bucket)</option>
          <option value="short">Short latency / TTFT probe</option>
        </select>
        <select id="benchmax" aria-label="Max tokens">
          <option value="96">96 tokens</option>
          <option value="160" selected>160 tokens</option>
          <option value="256">256 tokens</option>
          <option value="384">384 tokens</option>
        </select>
        <button class="btn primary sm" id="benchrun">Run benchmark</button>
        <button class="btn xs danger" id="benchclear" title="Clear saved benchmark history">Clear</button>
      </div>
    </div>
    <div id="benchtable"></div>
  </div>

  <div class="card">
    <div class="hd">
      <h2>Private coding eval &amp; pass rate</h2>
      <div class="meta">
        <select id="evaltask" aria-label="Eval task"></select>
        <button class="btn primary sm" id="evalrun">Run task</button>
        <button class="btn sm danger hide" id="evalcancel" title="Stop the running eval">Cancel</button>
        <button class="btn xs danger" id="evalclear" title="Clear saved eval results">Clear</button>
      </div>
    </div>
    <p class="hint" style="margin:0 0 8px">Real tasks taken from your own repos, graded by their own test command — no judge model.
      The active model gets the failing verifier output, asks for files to read, and rewrites them; tests are read-only.</p>
    <div id="evalstatus" class="hint" style="margin-bottom:8px"></div>
    <div id="evaltable"></div>
  </div>

  <!-- ==== feature:lastgood ==== -->
  <div class="card" id="lg-card">
    <div class="hd">
      <h2>A/B compare &amp; last-good configs</h2>
      <div class="meta">
        <span class="tag mut" id="lg-build" title="llama-server build id">build …</span>
        <label class="switch" title="When the llama-server build changes, offer to re-bench the last-good configs of the 3 most recently used models"><input type="checkbox" id="lg-autoreg"><span class="track"></span><span class="hint">Regression check on upgrade</span></label>
      </div>
    </div>
    <p class="hint" style="margin:0 0 8px">A launch becomes <b>last good</b> for its model and llama.cpp build when a benchmark succeeds with no crash or OOM.
      A/B runs both configs on the same llama-server, one after the other (first run warmed up, each run with a long-prefill probe), then restores the original config.
      Ranges that overlap are marked <i>within noise</i>.</p>
    <div class="form-grid" style="grid-template-columns:repeat(auto-fit,minmax(220px,1fr))">
      <div class="field"><label for="ab-a">Config A</label><select id="ab-a"></select></div>
      <div class="field"><label for="ab-b">Config B</label><select id="ab-b"></select></div>
      <div class="field"><label for="ab-runs">Runs per config</label><input id="ab-runs" type="number" min="1" max="5" value="3"></div>
      <div class="field"><label for="ab-prefill">Prefill probe (tokens)</label><input id="ab-prefill" type="number" min="0" max="8192" step="256" value="2048"></div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:10px">
      <button class="btn primary sm" id="ab-start">Run A/B</button>
      <button class="btn sm danger hide" id="ab-cancel">Cancel</button>
      <button class="btn xs" id="ab-reload" title="Reload profiles, last-good entries and checkpoints">Refresh sources</button>
      <span class="hint" id="ab-progress"></span>
    </div>
    <div id="ab-table" style="margin-top:10px"></div>
    <div id="lg-regress" style="margin-top:10px"></div>
    <div id="lg-list" style="margin-top:10px"></div>
  </div>
  <div class="card hide" id="nt-card">
    <div class="hd"><h2>Notifications</h2><span class="tag mut" id="nt-chip">off</span></div>
    <p class="hint" style="margin:0 0 10px">Fire-and-forget alerts (5 s timeout, at most one per event type every 30 s). Secrets are never shown again after saving:
      leave a field empty to keep it, or type <code>clear</code> to remove it.</p>
    <div class="form-grid" style="grid-template-columns:repeat(auto-fit,minmax(260px,1fr))">
      <div class="field">
        <label class="switch"><input type="checkbox" id="nt-tg-on"><span class="track"></span><span class="hint"><b>Telegram</b> (bot API sendMessage)</span></label>
        <input id="nt-tg-token" type="password" autocomplete="off" placeholder="bot token" aria-label="Telegram bot token">
        <input id="nt-tg-chat" type="text" placeholder="chat id" aria-label="Telegram chat id" style="margin-top:6px">
      </div>
      <div class="field">
        <label class="switch"><input type="checkbox" id="nt-ntfy-on"><span class="track"></span><span class="hint"><b>ntfy</b> (POST url/topic)</span></label>
        <input id="nt-ntfy-url" type="text" placeholder="https://ntfy.sh" aria-label="ntfy server URL">
        <input id="nt-ntfy-topic" type="password" autocomplete="off" placeholder="topic" aria-label="ntfy topic" style="margin-top:6px">
      </div>
      <div class="field">
        <label class="switch"><input type="checkbox" id="nt-wh-on"><span class="track"></span><span class="hint"><b>Webhook</b> (JSON POST)</span></label>
        <input id="nt-wh-url" type="password" autocomplete="off" placeholder="https://example.com/hook" aria-label="Webhook URL">
      </div>
    </div>
    <div class="field" style="margin-top:10px"><label>Events</label><div id="nt-events" style="display:flex;gap:6px 14px;flex-wrap:wrap"></div></div>
    <div style="display:flex;gap:8px;justify-content:flex-end;flex-wrap:wrap;margin-top:12px">
      <span class="hint" id="nt-last" style="margin-right:auto"></span>
      <button class="btn" id="nt-test">Send test</button>
      <button class="btn primary" id="nt-save">Save notifications</button>
    </div>
  </div>
  <!-- ==== end feature:lastgood ==== -->

  <div class="card">
    <div class="hd"><h2>Server log</h2><span class="tag mut" id="logn"></span></div>
    <div class="logbar">
      <div class="search" style="flex:1"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
        <input id="logfilter" type="search" placeholder="Filter log lines…" aria-label="Filter log"></div>
      <label class="switch"><input type="checkbox" id="logauto" checked><span class="track"></span><span class="hint">Follow</span></label>
      <label class="switch"><input type="checkbox" id="logwrap" checked><span class="track"></span><span class="hint">Wrap</span></label>
      <button class="btn sm" id="logcopy">Copy</button><button class="btn sm" id="logsave">Save</button>
    </div>
    <pre class="log" id="log"></pre>
  </div>
</section>

<!-- ==================== STRATA ==================== -->
<section id="t-strata" class="hide">
  <div class="card">
    <div class="hd"><h2>Strata · GGUF server engine</h2><span class="tag" id="stratchip">checking…</span></div>
    <div id="stratainstall" class="hide" style="margin-bottom:10px">
      <p class="hint" style="margin:0 0 8px">Strata is a standalone inference engine (OpenAI/Anthropic-compatible server on localhost) with
        one-command model setup. Install it, or point the panel at an existing launcher in Settings.</p>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <code id="stratainstcmd" class="cmdbox" style="flex:1;min-width:300px"></code>
        <button class="btn xs" id="stratacopyinst">Copy install command</button>
      </div>
    </div>
    <div id="stratadetail" class="kvs"></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;align-items:center">
      <button class="btn primary hide" id="st-start" title="Launch the last-used preset with the settings it saved">Start</button>
      <button class="btn" id="st-toggleform">Launch options…</button>
      <button class="btn danger" id="stratastopbtn" disabled>Stop</button>
      <button class="btn" id="stratadoctor">Run doctor</button>
      <button class="btn" id="strataupdate">Check update</button>
      <button class="btn acc2" data-agent-quick="strata:tune">Agent Auto-Tune</button>
      <button class="btn" data-agent-quick="strata:diagnose">Diagnose</button>
      <button class="btn" id="strataagentsbtn" title="Point omp, opencode, codex, aider, zed, pi, claude-code, hermes, kimi… at the running Strata server">Register in coding agents…</button>
      <label class="host-toggle" id="stratahostwrap" title="Bind llama.cpp, Avalon and Strata to 0.0.0.0 (LAN/tailnet). Strata launches default to --access lan.">
        <input type="checkbox" switch id="stratahost">
        <span>Host on 0.0.0.0</span>
      </label>
      <span class="tag hide" id="stratakeychip" title="API key of the running launch (strata launch --show-key)"></span>
    </div>
  </div>

  <div class="card hide" id="strataformcard" style="margin-top:14px">
    <div class="hd"><h2>Launch configuration</h2><span class="tag mut">only filled fields are passed, Strata defaults stay in charge</span></div>
    <div class="form-grid">
      <div class="field"><label>Preset</label><select id="st-preset"><option value="">(none)</option></select></div>
      <div class="field"><label>Family</label><select id="st-family"><option value="">auto</option><option value="qwen">qwen (Flash-Next)</option><option value="coder">coder</option><option value="unsloth">unsloth</option><option value="gyro">gyro</option><option value="swift">swift</option><option value="nvfp4">nvfp4</option><option value="qwen36">qwen36 (35B)</option></select></div>
      <div class="field"><label>Model / quant</label><input id="st-model" type="text" placeholder="e.g. iq3_xxs, q2_0, UD-Q4_K_XL"></div>
      <div class="field"><label>Model path (files I already have)</label><input id="st-modelpath" type="text" placeholder="/path/to/model folder or .gguf"></div>
      <div class="field"><label>Context</label><select id="st-context"><option value="">default</option><option>8k</option><option>32k</option><option>64k</option><option>128k</option><option>256k</option><option>512k</option></select></div>
      <div class="field"><label>KV format (--kv)</label><select id="st-kv"><option value="">default (int8)</option><option>int8</option><option>q4_0</option><option>k8v4</option><option>fp16</option></select></div>
      <div class="field"><label>Parallel requests</label><select id="st-parallel"><option value="">fit to card</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option><option>6</option><option>7</option><option>8</option></select></div>
      <div class="field"><label>Vision</label><select id="st-vision"><option value="">auto</option><option>on</option><option>off</option><option>gpu</option><option>cpu</option></select></div>
      <div class="field"><label>MTP draft layer (--mtp)</label><select id="st-mtp"><option value="">auto (on)</option><option>on</option><option>off</option></select></div>
      <div class="field"><label>Drafting mode</label><select id="st-drafting"><option value="">auto</option><option>mtp</option><option>dflash2</option><option>off</option></select></div>
      <div class="field"><label>Tuning</label><select id="st-tune"><option value="">skip (CLI default)</option><option>quick</option><option>thorough</option></select></div>
      <div class="field"><label>Access</label><select id="st-access"><option value="" id="st-access-def">default (127.0.0.1 / local)</option><option>local</option><option>lan</option><option>cloudflare</option><option>tailscale</option></select></div>
      <div class="field"><label>Port</label><input id="st-port" type="number" min="1024" max="65535" placeholder="blank = Strata picks"></div>
      <div class="field"><label>GPU cards (--gpu)</label><input id="st-gpu" type="text" placeholder="e.g. 0,1 (blank = all)"></div>
      <div class="field"><label>Save as preset</label><input id="st-savepreset" type="text" placeholder="preset name (optional)"></div>
      <div class="field" style="grid-column:1 / -1"><label>Advanced engine settings (--set, space-separated key=value)</label><input id="st-set" type="text" placeholder="e.g. prefill=65536 STRATA_PIN_BY_NEED=1"></div>
      <div class="field" style="grid-column:1 / -1">
        <div style="display:flex;gap:16px;flex-wrap:wrap;padding-top:4px">
          <label class="switch"><input type="checkbox" id="st-restart"><span class="track"></span><span class="hint">restart if busy</span></label>
          <label class="switch"><input type="checkbox" id="st-retune"><span class="track"></span><span class="hint">re-tune</span></label>
          <label class="switch"><input type="checkbox" id="st-newkey"><span class="track"></span><span class="hint">new API key</span></label>
          <label class="switch"><input type="checkbox" id="st-nokey"><span class="track"></span><span class="hint">no API key (open to anyone who can reach it)</span></label>
        </div>
      </div>
    </div>
    <div style="margin-top:12px">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
        <span class="hint">Command preview</span>
        <button type="button" class="btn xs" id="st-copycmd">Copy command</button>
      </div>
      <div class="cmdbox" id="st-cmd"></div>
    </div>
    <div style="display:flex;gap:8px;justify-content:flex-end;margin-top:12px;flex-wrap:wrap">
      <button class="btn" id="st-plan">Preview plan (read-only)</button>
      <button class="btn primary" id="st-launch">Launch</button>
    </div>
    <div class="cmdbox hide" id="st-out" style="margin-top:12px;white-space:pre-wrap;max-height:340px;overflow:auto"></div>
  </div>

  <div class="card" style="margin-top:14px">
    <div class="hd"><h2>Strata presets</h2><button class="btn xs" id="st-refreshpresets">Refresh</button></div>
    <div id="st-presets" class="kvs"></div>
  </div>

  <div class="card hide" id="stratametricscard" style="margin-top:14px">
    <div class="hd"><h2>Strata live metrics</h2><span class="tag acc" id="st-metrics-chip">polling</span></div>
    <div id="st-metrics" class="kvs"></div>
  </div>

  <div class="card" style="margin-top:14px">
    <div class="hd"><h2>Strata log</h2><span class="tag mut" id="stlogn"></span></div>
    <div class="logbar">
      <div class="search" style="flex:1"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
        <input id="stlogfilter" type="search" placeholder="Filter Strata log…" aria-label="Filter Strata log"></div>
      <label class="switch"><input type="checkbox" id="stlogauto" checked><span class="track"></span><span class="hint">Follow</span></label>
      <button class="btn sm" id="stlogcopy">Copy</button>
    </div>
    <pre class="log" id="stratalog" style="max-height:280px"></pre>
  </div>
</section>

<!-- ==================== AVALON ==================== -->
<section id="t-avalon" class="hide">
  <div class="card">
    <div class="hd"><h2>Avalon · Qwen3.8-Flash-Next (125B MoE)</h2><span class="tag" id="avalonchip">checking…</span></div>
    <div id="avalondetail" class="kvs" style="margin-bottom:10px"></div>
    <div style="display:flex;gap:8px;align-items:center;margin-bottom:10px;flex-wrap:wrap">
      <span class="hint">Avalon target</span>
      <select id="avtargetsel" style="min-width:min(280px,100%);flex:1"><option>loading…</option></select>
      <span class="hint" id="avtargetdraft"></span>
    </div>
    <div id="avalonprofiles"></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;align-items:center">
      <button class="btn primary" id="avalonstart">Start selected profile</button>
      <button class="btn danger" id="avalonstop">Stop</button>
      <button class="btn acc2" id="avalontunebtn">Config Optimizer &amp; Tuning…</button>
      <button class="btn acc2" data-agent-quick="avalon:tune">Agent Auto-Tune</button>
      <button class="btn" data-agent-quick="avalon:diagnose">Diagnose</button>
      <button class="btn" id="avalonagentsbtn" title="Point omp, opencode, codex, aider, zed, pi, claude-code, hermes, kimi… at this Avalon server">Register in coding agents…</button>
      <span class="hint">OpenAI-compatible · streams <code>reasoning_content</code></span>
    </div>

    <div id="avalontunebox" class="card sub hide" style="margin-top:14px">
      <div class="hd">
        <h2>Avalon Config Optimizer &amp; Parameter Overrides</h2>
        <div class="meta">
          <button class="btn xs" data-avopt="speed">Preset: Max Speed (MTP)</button>
          <button class="btn xs" data-avopt="balanced">Preset: Balanced 65k</button>
          <button class="btn xs" data-avopt="max_ctx">Preset: 131k Flagship</button>
          <button class="btn xs" data-avopt="reset">Reset overrides</button>
        </div>
      </div>
      <div class="form-grid">
        <div class="field"><label>Context window (-c) <span id="av-ctx-lbl">default</span></label>
          <select id="av-ctx"><option value="0">Profile default</option><option value="32768">32,768 (32k)</option><option value="65536">65,536 (65k)</option><option value="98304">98,304 (96k)</option><option value="131072">131,072 (131k)</option></select></div>
        <div class="field"><label>Batch / Ubatch (-b / -ub)</label>
          <div style="display:flex;gap:6px"><input id="av-batch" type="number" placeholder="batch (2048)" min="128" max="8192" step="128" style="width:50%"><input id="av-ubatch" type="number" placeholder="ubatch (512)" min="64" max="4096" step="64" style="width:50%"></div></div>
        <div class="field"><label>KV cache K / V (-ctk / -ctv)</label>
          <div style="display:flex;gap:6px">
            <select id="av-ctk" style="width:50%"><option value="">default (q8_0)</option><option value="f16">f16</option><option value="q8_0">q8_0</option><option value="q5_1">q5_1</option><option value="q4_0">q4_0</option><option value="iq4_nl">iq4_nl</option></select>
            <select id="av-ctv" style="width:50%"><option value="">default</option><option value="f16">f16</option><option value="q8_0">q8_0</option><option value="q5_1">q5_1</option><option value="q4_0">q4_0</option><option value="iq4_nl">iq4_nl</option></select>
          </div></div>
        <div class="field"><label>MTP Draft (--draft-max / -ubd)</label>
          <div style="display:flex;gap:6px"><input id="av-draft" type="number" placeholder="draft_n (3)" min="0" max="16" style="width:50%"><input id="av-ubd" type="number" placeholder="ubd (512)" min="64" max="2048" step="64" style="width:50%"></div></div>
        <div class="field"><label>Parallel slots (-np)</label>
          <select id="av-np"><option value="0">Profile default (1)</option><option value="1">1 slot</option><option value="2">2 slots</option><option value="4">4 slots</option></select></div>
        <div class="field"><label>GPU device (--device)</label>
          <select id="av-device">
            <option value="ROCm0">ROCm0 · RX 7900 XT eGPU (20 GB, recommended)</option>
            <option value="ROCm1">ROCm1 · 780M iGPU (32 GB GTT, shares system RAM)</option>
            <option value="ROCm0,ROCm1">ROCm0 + ROCm1 split</option>
          </select>
          <div class="hint">ROCm0 only. The iGPU has no FA kernels in this ROCm build, so any launch that touches it dies with “invalid device function”.</div></div>
        <div class="field"><label>GPU layers (-ngl) · empty = auto-fit</label>
          <input id="av-ngl" type="number" placeholder="auto-fit (-fit on)" min="0" max="999">
          <div class="hint">Recommended: leave empty. The fork’s <code>-fit</code> measures dense weights + KV + buffers against device memory and places what fits. A fixed <code>-ngl 99</code> only works when the whole model fits in VRAM.</div></div>
        <div class="field"><label>MoE experts in CPU RAM (--n-cpu-moe)</label>
          <input id="av-cmoe" type="number" placeholder="fork default (none forced)" min="0" max="999">
          <div class="hint">Recommended: 999 for this pack. Expert weights are 48 GiB vs 20 GB VRAM; forcing them to CPU lets <code>-fit</code> keep attention + KV on the eGPU. Empty = fork decides.</div></div>
        <div class="field"><label>Flash Attention (-fa)</label>
          <select id="av-fa"><option value="">default (on)</option><option value="on">on (recommended on ROCm0)</option><option value="off">off</option></select>
          <div class="hint">On cuts KV memory and speeds prefill on NAVI31. Only relevant if you force the iGPU, which lacks the kernels anyway.</div></div>
        <div class="field"><label>CPU threads (-t)</label>
          <input id="av-threads" type="number" placeholder="fork default (all cores)" min="1" max="256">
          <div class="hint">Threads for layers that stay on CPU. Recommended: physical cores (8 on this box), since SMT threads add contention.</div></div>
        <div class="field"><label>Lock weights in RAM (--mlock)</label>
          <select id="av-mlock"><option value="">off (recommended)</option><option value="on">on</option></select>
          <div class="hint">With 48 GiB of experts, mlock would pin them resident and OOM this 61 GB machine. Leave off; the page cache does the job.</div></div>
      </div>
      <div style="margin-top:10px">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
          <span class="hint">Resolved Avalon command line</span>
          <button class="btn xs" id="avcopycmd">Copy command</button>
        </div>
        <div class="cmdbox" id="avcmdpreview"></div>
      </div>
      <div style="display:flex;gap:8px;justify-content:flex-end;margin-top:10px">
        <button class="btn sm" id="avsavetune">Save tuning</button>
        <button class="btn sm primary" id="avapplystart">Save &amp; Restart Avalon</button>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="hd"><h2>One-click launches</h2>
      <div style="display:flex;gap:6px;align-items:center">
        <input id="avsnapname" type="text" placeholder="name this launch…" style="width:220px">
        <button class="btn sm" id="avsnapsave">Save current</button>
      </div></div>
    <div class="hint" style="margin-bottom:8px">A snapshot freezes the profile and every tuning field exactly as resolved right now, and relaunches with one click using the same command line.</div>
    <div id="avsnaps"></div>
  </div>

  <div class="card">
    <div class="hd"><h2>Network access</h2>
      <label class="switch"><input type="checkbox" id="avalonlan"><span class="track"></span><span class="hint">Expose to LAN (0.0.0.0)</span></label></div>
    <div id="avalonaccess" class="kvs"></div>
  </div>
  <div class="card">
    <div class="hd"><h2>Avalon log</h2><span class="tag mut" id="avlogn"></span></div>
    <div class="logbar">
      <div class="search" style="flex:1"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
        <input id="avlogfilter" type="search" placeholder="Filter Avalon log…" aria-label="Filter Avalon log"></div>
      <label class="switch"><input type="checkbox" id="avlogauto" checked><span class="track"></span><span class="hint">Follow</span></label>
      <button class="btn sm" id="avlogcopy">Copy</button>
    </div>
    <pre class="log" id="avalonlog" style="max-height:280px"></pre>
  </div>
</section>

<!-- ==================== MAYA ==================== -->
<section id="t-maya" class="hide">
  <div class="card">
    <div class="hd"><h2>Project Maya</h2><span class="tag mut" id="mayachip">checking…</span></div>
    <div id="mayadetail" class="kvs" style="margin-bottom:10px"></div>

    <div class="grid g4" style="margin-bottom:12px">
      <div class="card sub" style="margin:0">
        <div class="hd" style="margin-bottom:4px"><h2>Decode speed</h2><span class="tag mut" id="m-state-tag">idle</span></div>
        <div class="stat"><span id="m-dec-tps">—</span> <small>tok/s</small></div>
        <p class="hint" style="margin:4px 0 0" id="m-dec-sub">Waiting for log telemetry</p>
      </div>
      <div class="card sub" style="margin:0">
        <div class="hd" style="margin-bottom:4px"><h2>Prefill speed</h2></div>
        <div class="stat"><span id="m-pre-tps">—</span> <small>tok/s</small></div>
        <p class="hint" style="margin:4px 0 0">Prompt processing rate</p>
      </div>
      <div class="card sub" style="margin:0">
        <div class="hd" style="margin-bottom:4px"><h2>VRAM &amp; Experts</h2></div>
        <div class="stat"><span id="m-vram">—</span> <small>GB</small></div>
        <p class="hint" style="margin:4px 0 0" id="m-exp-sub">Experts in VRAM: —</p>
      </div>
      <div class="card sub" style="margin:0">
        <div class="hd" style="margin-bottom:4px"><h2>Context &amp; Load</h2></div>
        <div class="stat"><span id="m-ctx">—</span> <small>ctx</small></div>
        <p class="hint" style="margin:4px 0 0" id="m-load-sub">Load / warmup: —</p>
      </div>
    </div>

    <div id="mayaconfigs"></div>

    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;align-items:center">
      <button class="btn primary" id="mayastart">Start selected</button>
      <button class="btn acc2" id="mayaswitch" title="Stop the running Maya config and start the selected one">Switch to selected</button>
      <button class="btn danger" id="mayastop">Stop</button>
      <button class="btn acc2" data-agent-quick="maya:tune">Agent Auto-Tune</button>
      <button class="btn" data-agent-quick="maya:diagnose">Diagnose</button>
      <button class="btn" id="mayaagentsbtn" title="Point coding agents at this Maya server">Register in coding agents…</button>
      <button class="btn sm" id="mayakeybtn" title="Reveal masked API key for the active Maya config">Reveal API key</button>
      <span class="hint">OpenAI &amp; Anthropic API · exclusive GPU · <code>ROCM_PATH</code> managed automatically</span>
    </div>
  </div>

  <div class="card">
    <div class="hd">
      <h2>Maya engine log</h2>
      <div class="meta">
        <span class="hint mono" id="mayalogpath"></span>
        <button class="btn sm" id="mayalogref">Refresh</button>
      </div>
    </div>
    <div class="logbar">
      <div class="search" style="flex:1"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
        <input id="mayalogfilter" type="search" placeholder="Filter Maya log…" aria-label="Filter Maya log"></div>
      <label class="switch"><input type="checkbox" id="mayalogauto" checked><span class="track"></span><span class="hint">Follow</span></label>
      <button class="btn sm" id="mayalogcopy">Copy</button>
      <span class="tag mut" id="mayalogn"></span>
    </div>
    <pre class="log" id="mayalog" style="max-height:300px"></pre>
  </div>
</section>

<!-- ==================== AGENT / OPTIMIZER ==================== -->
<section id="t-agent" class="hide">
  <div class="card">
    <div class="hd">
      <h2>Engine Optimization Agent</h2>
      <div class="meta">
        <span class="tag mut" id="ag-llm-chip" title="No LLM configured: advice comes from built-in rules and docs">rules only</span>
        <span class="tag mut" id="ag-tune-chip">idle</span>
        <button class="btn sm" id="ag-open-sidebar">Open Chat Sidebar</button>
      </div>
    </div>
    <p class="hint" style="margin:0 0 12px">MoE-aware, doc-grounded optimizer across llama.cpp, Avalon, Strata, and Project Maya. Every Apply or Auto-Tune run automatically creates a safety checkpoint first so you can revert at any time.</p>
    <div class="form-grid">
      <div class="field">
        <label>Target engine</label>
        <select id="ag-engine">
          <option value="llama">llama.cpp</option>
          <option value="avalon">Avalon</option>
          <option value="strata">Strata</option>
          <option value="maya">Project Maya</option>
        </select>
      </div>
      <div class="field">
        <label>Optimization goal</label>
        <select id="ag-goal">
          <option value="fastest">Fastest (max gen tok/s)</option>
          <option value="low_latency">Lowest latency (min TTFT / prefill)</option>
          <option value="max_context">Longest stable context</option>
          <option value="balanced" selected>Balanced</option>
          <option value="low_vram">Low VRAM / cool</option>
          <option value="multi_user">Multi-user / parallel slots</option>
        </select>
      </div>
      <div class="field" id="ag-model-wrap">
        <label>Model / profile</label>
        <select id="ag-model"><option value="">(auto-select active / pinned)</option></select>
      </div>
      <div class="field">
        <label>Min context constraint (optional)</label>
        <input id="ag-minctx" type="number" min="0" step="4096" placeholder="e.g. 32768">
      </div>
      <div class="field">
        <label>Extra VRAM headroom MB (optional)</label>
        <input id="ag-headroom" type="number" min="0" step="512" placeholder="e.g. 4096">
      </div>
      <div class="field">
        <label>Max auto-tune trials</label>
        <input id="ag-trials" type="number" min="1" max="12" value="5">
      </div>
      <div class="field" style="grid-column:1 / -1">
        <label>Custom preference / constraint (natural language — works deterministically + with optional LLM)</label>
        <input id="ag-prompt" type="text" placeholder="e.g. longest context with at least 64k tokens and leave 4 GB VRAM free">
      </div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;align-items:center">
      <button class="btn primary" id="ag-advise">Dry-Run Advise</button>
      <button class="btn acc2" id="ag-tune-start">Start Active Auto-Tune</button>
      <button class="btn" id="ag-diagnose">Diagnose Engine Failure</button>
      <button class="btn" id="ag-cp-now">Create Checkpoint</button>
    </div>
  </div>

  <!-- Agent LLM Provider (Hermes-style presets + Custom OpenAI-compatible + Always-On Model Polling) -->
  <div class="card">
    <div class="hd">
      <h2>Agent LLM Provider</h2>
      <div class="meta">
        <span class="tag mut" id="ag-prov-models-chip">models: —</span>
        <button class="btn xs" id="ag-prov-poll">Poll Models</button>
        <button class="btn xs" id="ag-prov-test">Test Connection</button>
        <button class="btn primary xs" id="ag-prov-save">Save Provider</button>
      </div>
    </div>
    <p class="hint" style="margin:0 0 10px">Choose any common provider (OpenAI, Anthropic, OpenRouter, Gemini, DeepSeek, xAI, Groq, Together, Fireworks, Mistral, Moonshot/Kimi, Z.ai, Nous/Hermes, Ollama, LM Studio, vLLM) or a custom OpenAI-compatible URL. Models are polled automatically.</p>
    <div class="form-grid">
      <div class="field">
        <label>Provider</label>
        <select id="ag-prov-select"></select>
      </div>
      <div class="field">
        <label>Base URL (editable for custom providers)</label>
        <input id="ag-prov-url" type="text" placeholder="https://api.example.com/v1">
      </div>
      <div class="field">
        <label>API Key <span id="ag-prov-key-status"></span></label>
        <input id="ag-prov-key" type="password" placeholder="(leave blank to keep existing; type 'clear' to remove)">
      </div>
      <div class="field">
        <label>Model (auto-polled or type custom ID)</label>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <input id="ag-prov-model" type="text" list="ag-prov-models-dl" placeholder="select or type model id" style="flex:1 1 9rem;min-width:0">
          <select id="ag-prov-model-pick" aria-label="Polled models" style="flex:1 1 9rem;min-width:0"><option value="">— polled models —</option></select>
        </div>
        <datalist id="ag-prov-models-dl"></datalist>
      </div>
      <div class="field">
        <label>Custom Headers JSON (optional)</label>
        <input id="ag-prov-headers" type="text" placeholder='e.g. {"HTTP-Referer":"https://localhost"}'>
      </div>
      <div class="field" style="justify-content:center">
        <label class="switch"><input type="checkbox" id="ag-prov-fallback" checked><span class="track"></span><span class="hint">Fall back to active local engine when external LLM is unset</span></label>
      </div>
    </div>
    <div id="ag-prov-msg" class="hint" style="margin-top:8px"></div>
  </div>

  <div class="card hide" id="ag-result-card">
    <div class="hd">
      <h2 id="ag-result-title">Recommendation</h2>
      <div class="meta">
        <button class="btn primary sm hide" id="ag-apply-btn">Checkpoint, Apply &amp; Launch</button>
        <button class="btn sm hide" id="ag-save-preset-btn">Save as Preset</button>
      </div>
    </div>
    <div id="ag-result-moe" class="kvs" style="margin-bottom:8px"></div>
    <div id="ag-result-notes" style="margin-bottom:10px;font-size:12.5px;line-height:1.5"></div>
    <pre class="cmdbox" id="ag-result-cfg" style="white-space:pre-wrap;max-height:240px;overflow:auto"></pre>
  </div>

  <div class="card hide" id="ag-tune-card">
    <div class="hd">
      <h2>Active Auto-Tune Session</h2>
      <div class="meta">
        <span class="tag acc" id="ag-tune-state">running</span>
        <button class="btn danger sm" id="ag-tune-stop">Stop</button>
        <button class="btn danger sm" id="ag-tune-rollback">Stop &amp; Rollback</button>
      </div>
    </div>
    <div id="ag-tune-trials" style="margin-bottom:10px"></div>
    <pre class="log" id="ag-tune-log" style="max-height:200px"></pre>
  </div>

  <div class="grid">
    <div class="card">
      <div class="hd">
        <h2>Safety Checkpoints</h2>
        <button class="btn xs" id="ag-cp-refresh">Refresh</button>
      </div>
      <div id="ag-checkpoints"><span class="hint">No checkpoints yet.</span></div>
    </div>
    <div class="card">
      <div class="hd">
        <h2>Reusable Presets</h2>
        <button class="btn xs" id="ag-pre-refresh">Refresh</button>
      </div>
      <div id="ag-presets"><span class="hint">Loading presets…</span></div>
    </div>
  </div>

  <div class="card">
    <div class="hd">
      <h2>Persistent Memory &amp; VRAM Calibration</h2>
      <div class="meta">
        <button class="btn xs" id="ag-mem-refresh">Refresh</button>
        <button class="btn xs danger" id="ag-mem-clear">Clear Memory</button>
      </div>
    </div>
    <div id="ag-memory"><span class="hint">No empirical trials recorded yet.</span></div>
  </div>

  <!-- Phase 2: Workload Router & Speculative Decoding -->
  <div class="grid">
    <div class="card">
      <div class="hd"><h2>Workload Router &amp; Coding-Agent Sync</h2></div>
      <p class="hint" style="margin:0 0 10px">Pick a workload — the agent selects the best local model + engine + config (MoE-aware &amp; memory-backed) and can sync coding agents automatically.</p>
      <div class="form-grid">
        <div class="field">
          <label>Workload / Task</label>
          <select id="ag-route-task">
            <option value="coding">Coding Agent (≥32k ctx, fast)</option>
            <option value="long_doc">Long-Doc Analysis (max context)</option>
            <option value="fast_chat">Fast Chat (low latency / TTFT)</option>
            <option value="vision">Vision (mmproj)</option>
            <option value="reasoning">Deep Reasoning / Large MoE</option>
          </select>
        </div>
        <div class="field" style="justify-content:center">
          <label class="switch"><input type="checkbox" id="ag-route-sync" checked><span class="track"></span><span class="hint">Auto-sync coding agents (omp, claude-code, codex, aider…)</span></label>
        </div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
        <button class="btn" id="ag-route-preview">Preview Selection</button>
        <button class="btn primary" id="ag-route-apply">Launch &amp; Sync</button>
      </div>
      <div id="ag-route-out" style="margin-top:10px;font-size:12.5px"></div>
    </div>

    <div class="card">
      <div class="hd"><h2>Speculative Decoding Auto-Pairing</h2></div>
      <p class="hint" style="margin:0 0 10px">Benchmarks baseline (no draft) vs candidate draft/MTP models in your library and disables speculation automatically if overhead hurts net tok/s.</p>
      <div class="field">
        <label>Target model (llama.cpp)</label>
        <select id="ag-spec-model"><option value="">(auto-select active / pinned)</option></select>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
        <button class="btn acc2" id="ag-spec-run">Auto-Pair &amp; Benchmark Drafts</button>
      </div>
      <div id="ag-spec-out" style="margin-top:10px;font-size:12.5px"></div>
    </div>
  </div>

  <!-- Phase 2: Graduated Thermal & Shared-GPU Guard -->
  <div class="card">
    <div class="hd">
      <h2>Graduated Thermal &amp; Shared-GPU Guard</h2>
      <div class="meta">
        <span class="tag mut" id="tg-state-chip">normal</span>
        <button class="btn xs" id="tg-eval-now">Evaluate Now</button>
      </div>
    </div>
    <p class="hint" id="tg-hw-hint" style="margin:0 0 10px">Ladder: (1) Ramp GPU fans to 100% &amp; throttle power cap → (2) Checkpoint &amp; downshift to low-VRAM profile → (3) Emergency killswitch. Auto-restores fans &amp; power once cool.</p>
    <div class="form-grid">
      <div class="field"><label>Warn / Fan+Power (°C)</label><input id="tg-warn" type="number" value="80"></div>
      <div class="field"><label>Downshift (°C)</label><input id="tg-throttle" type="number" value="88"></div>
      <div class="field"><label>Killswitch (°C)</label><input id="tg-kill" type="number" value="95"></div>
      <div class="field"><label>Cool / Auto-Restore (°C)</label><input id="tg-cool" type="number" value="70"></div>
      <div class="field"><label>Power Throttle (%)</label><input id="tg-pwrpct" type="number" value="15" min="5" max="40"></div>
      <div class="field"><label>VRAM Pressure (%)</label><input id="tg-vrampct" type="number" value="92" min="60" max="99"></div>
    </div>
    <div style="display:flex;gap:14px;flex-wrap:wrap;margin:10px 0;align-items:center">
      <label class="switch"><input type="checkbox" id="tg-enabled"><span class="track"></span><span class="hint">Enable background watchdog</span></label>
      <label class="switch"><input type="checkbox" id="tg-autoact"><span class="track"></span><span class="hint">Auto-execute ladder actions</span></label>
      <button class="btn primary sm" id="tg-save">Save Guard Policy</button>
    </div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px">
      <button class="btn xs" data-tg-act="max_fans">Max Fans</button>
      <button class="btn xs" data-tg-act="throttle_power">Throttle Power</button>
      <button class="btn xs" data-tg-act="restore_hw">Restore Auto Fan/Power</button>
      <button class="btn xs" data-tg-act="downshift">Downshift Profile</button>
      <button class="btn xs danger" data-tg-act="killswitch">Emergency Killswitch</button>
    </div>
    <div id="tg-events" class="hint"></div>
  </div>

  <!-- Phase 2: Hardware-Aware HF Model / Quant Recommender -->
  <div class="card">
    <div class="hd"><h2>Hardware-Aware Hugging Face Recommender</h2></div>
    <p class="hint" style="margin:0 0 10px">Searches Hugging Face GGUF repos and scores quants against your real VRAM + RAM with MoE-aware hybrid placement (pairs matching mmproj/draft files automatically).</p>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <input id="ag-hf-q" type="text" placeholder="e.g. Qwen3-Coder, DeepSeek, Llama-3.3, Gemma-3…" style="flex:1;min-width:220px">
      <select id="ag-hf-goal">
        <option value="balanced">Balanced</option>
        <option value="fastest">Fastest (Full GPU)</option>
        <option value="max_context">Max Context</option>
        <option value="low_vram">Low VRAM</option>
      </select>
      <button class="btn primary" id="ag-hf-go">Recommend Quants</button>
    </div>
    <div id="ag-hf-out" style="margin-top:10px"></div>
  </div>
</section>

<!-- ==================== VITALS ==================== -->
<section id="t-vitals" class="hide">
  <div class="hd" style="margin-bottom:10px"><h2>System vitals</h2>
    <div class="meta"><span class="tag mut" id="vupdatetime">ready</span><button class="btn sm" id="vrefresh">Refresh</button></div></div>
  <div id="vitals" class="grid"></div>
</section>

<!-- ==================== CHAT ==================== -->
<section id="t-chat" class="hide">
  <div class="two">
    <div class="card side">
      <div class="hd"><h2>Chats</h2><button class="btn sm primary" id="newchat">+ New</button></div>
      <div class="search" style="margin-bottom:8px">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
        <input id="csearch" type="search" placeholder="Search conversations…" aria-label="Search conversations">
      </div>
      <div id="chatlist" class="clist"></div>
    </div>
    <div class="card main">
      <div class="hd">
        <h2 id="chattitle">Conversation</h2>
        <div class="meta">
          <span class="tag" id="chatmodel">no model</span>
          <select id="chatremote" class="hide" aria-label="Chat target" title="Chat with the local engine or a remote host" style="max-width:180px"></select>
          <button class="btn xs" id="sysbtn" title="System prompt &amp; sampling parameters">Prompt &amp; Sampling</button>
          <button class="btn xs" id="chatexportmd" title="Export chat as Markdown">Export MD</button>
          <button class="btn xs" id="chatexportjson" title="Export chat as JSON">JSON</button>
        </div>
      </div>
      <div id="sysbox" class="card sub hide">
        <div class="field" style="margin-bottom:10px">
          <label>System Prompt <button type="button" class="btn xs" id="sp-reset">Reset defaults</button></label>
          <textarea id="sysprompt" rows="2" style="width:100%"></textarea>
        </div>
        <div class="form-grid">
          <div class="field"><label>Temperature <span id="sp-temp-v">0.70</span></label>
            <input id="sp-temp" type="range" min="0" max="2" step="0.05" value="0.7"></div>
          <div class="field"><label>Top P <span id="sp-topp-v">0.95</span></label>
            <input id="sp-topp" type="range" min="0.05" max="1" step="0.05" value="0.95"></div>
          <div class="field"><label>Min P <span id="sp-minp-v">0.05</span></label>
            <input id="sp-minp" type="range" min="0" max="0.5" step="0.01" value="0.05"></div>
          <div class="field"><label>Repeat Penalty <span id="sp-rep-v">1.05</span></label>
            <input id="sp-rep" type="range" min="1" max="1.5" step="0.01" value="1.05"></div>
          <div class="field"><label>Max Tokens <span id="sp-max-v">default</span></label>
            <input id="sp-max" type="number" placeholder="0 = unlimited" min="0" max="65536" step="128" value="0"></div>
        </div>
      </div>
      <div id="chat" class="thread"></div>
      <div class="composer">
        <textarea id="prompt" rows="1" placeholder="Message… Enter to send, Shift+Enter for a new line" aria-label="Message"></textarea>
        <button class="btn danger" id="stopbtn" style="display:none">Stop</button>
        <button class="btn primary" id="sendbtn">Send</button>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin:7px 2px 0">
        <span class="hint" id="chatnote"></span>
        <span class="hint mono" id="chatcount"></span>
      </div>
    </div>
  </div>
</section>

<!-- ==================== HF PULL ==================== -->
<section id="t-hf" class="hide">
  <div class="hf-shell">
    <div>
      <div class="card">
        <div class="hd"><h2>Search Hugging Face GGUF</h2><span class="tag mut" id="hfinfo"></span></div>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <div class="search"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
            <input id="hfq" type="search" placeholder="Search GGUF repositories (e.g. Qwen3, Llama-3.3, Gemma-3)… press Enter" aria-label="Search Hugging Face"></div>
          <button class="btn primary" id="hfsearch">Search</button>
        </div>
        <div id="hfresults" style="margin-top:12px"></div>
      </div>
      <div class="card hide" id="hffilesbox">
        <div class="hd"><h2 id="hfrepo"></h2><div class="meta"><span class="tag mut" id="hftotal"></span>
          <button class="btn sm" id="hfnone">Clear</button></div></div>
        <div id="hffiles"></div>
        <button class="btn primary" id="hfpull" style="margin-top:12px">Pull selected (resumable)</button>
      </div>
    </div>
    <aside class="card rail-sticky" aria-label="Downloads queue">
      <div class="hd"><h2>Downloads queue</h2><span class="tag mut" id="dlinfo"></span></div>
      <div id="downloads"><span class="hint">No downloads queued. Partial <code>.part</code> files automatically resume where they left off.</span></div>
    </aside>
  </div>
</section>

<!-- ==================== SETTINGS ==================== -->
<section id="t-settings" class="hide">
  <div class="card" style="margin-bottom:16px">
    <div class="hd"><h2>Engine setup</h2><span class="tag mut" id="setupjobchip">idle</span></div>
    <p class="hint" style="margin:0 0 12px">One-click installs pull official upstream artifacts (llama.cpp GitHub releases, the official Strata installer). Avalon builds from your local source tree. Each action asks for confirmation and streams its log below.</p>
    <div class="form-grid" style="grid-template-columns:repeat(auto-fit,minmax(260px,1fr))">
      <div class="setup-card">
        <div class="field">
          <label>llama.cpp <span id="setup-llama-chip" class="tag mut">checking…</span></label>
          <div class="kvs" id="setup-llama-detail" style="margin-top:4px"></div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <select id="setup-llama-variant" style="width:136px">
            <option value="auto">auto backend</option>
            <option value="cpu">cpu only</option>
            <option value="vulkan">vulkan</option>
            <option value="cuda">cuda</option>
          </select>
          <button class="btn primary sm" id="setup-llama-btn">Install latest</button>
        </div>
      </div>
      <div class="setup-card">
        <div class="field">
          <label>Strata <span id="setup-strata-chip" class="tag mut">checking…</span></label>
          <div class="kvs" id="setup-strata-detail" style="margin-top:4px"></div>
        </div>
        <div><button class="btn primary sm" id="setup-strata-btn">Install (official installer)</button></div>
      </div>
      <div class="setup-card">
        <div class="field">
          <label>Avalon <span id="setup-avalon-chip" class="tag mut">checking…</span></label>
          <div class="kvs" id="setup-avalon-detail" style="margin-top:4px"></div>
        </div>
        <div><button class="btn sm" id="setup-avalon-btn">Build from source</button></div>
      </div>
    </div>
    <pre class="log hide" id="setuplog" style="max-height:220px;margin-top:12px"></pre>
  </div>
  <div class="card">
    <div class="hd"><h2>Panel &amp; Runtime Settings</h2><span class="tag mut" id="set-caps-badge"></span></div>
    <div class="form-grid" style="grid-template-columns:repeat(auto-fit,minmax(260px,1fr))">
      <div class="field" style="grid-column:1 / -1">
        <label>Model directories (one absolute path per line; first existing dir receives Downloads) <span id="set-disks"></span></label>
        <textarea id="set-dirs" rows="3"></textarea>
      </div>
      <div class="field" style="grid-column:1 / -1">
        <label>llama-server binary path <span id="set-bin-ver"></span></label>
        <input id="set-bin" type="text" placeholder="e.g. /usr/local/bin/llama-server">
        <div class="kvs" id="set-bin-flags" style="margin-top:4px"></div>
      </div>
      <div class="field">
        <label>Default Context Window (tokens)</label>
        <input id="set-ctx" type="number" min="512" max="262144" step="512">
      </div>
      <div class="field">
        <label>Default Server Port</label>
        <input id="set-port" type="number" min="1024" max="65535">
      </div>
      <div class="field" style="grid-column:1 / -1">
        <label>Model server bind host (llama.cpp, Avalon, Strata)</label>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding-top:2px">
          <label class="host-toggle" id="sethostwrap">
            <input type="checkbox" switch id="set-modelhost">
            <span>Host model servers on 0.0.0.0</span>
          </label>
          <span class="hint" id="set-modelhost-hint">Binds 127.0.0.1 (this machine only)</span>
        </div>
      </div>
      <div class="field">
        <label>Auto-unload when idle (minutes, 0 = disabled)</label>
        <input id="set-idle" type="number" min="0" max="1440">
      </div>
      <div class="field">
        <label>VRAM safety reserve (MB kept free for display/OS)</label>
        <input id="set-reserve" type="number" min="0" max="16384" step="128">
      </div>
      <div class="field" style="grid-column:1 / -1">
        <label>Hugging Face Token (optional, for gated repos or higher rate limits) <span id="set-hf-status"></span></label>
        <input id="set-hftok" type="password" placeholder="hf_… (leave blank to keep existing)">
      </div>
      <div class="field" style="grid-column:1 / -1">
        <label>Strata CLI path (optional; blank = auto-detect: $STRATA_BIN, PATH, ~/.strata/bin, /usr/local/bin, app bundle) <span id="set-strata-status"></span></label>
        <input id="set-stratabin" type="text" placeholder="blank = auto-detect">
      </div>
      <div class="field">
        <label>Strata model alias (advertised to coding agents)</label>
        <input id="set-strataalias" type="text" placeholder="blank = use last launched model name">
      </div>
      <div class="field">
        <label>Strata API key override (only if you manage the key yourself) <span id="set-stratakey-status"></span></label>
        <input id="set-stratakey" type="password" placeholder="(leave blank to keep existing)">
      </div>
      <div class="field" style="grid-column:1 / -1;border-top:1px solid var(--bd);padding-top:10px;margin-top:4px">
        <label style="font-weight:650">Optimization Agent · Optional OpenAI-Compatible LLM</label>
        <span class="hint">Leave blank to run purely deterministically (or fall back to the active local model for dry-run advice).</span>
      </div>
      <div class="field">
        <label>Agent LLM Base URL</label>
        <input id="set-agenturl" type="text" placeholder="e.g. https://api.openai.com/v1 or http://127.0.0.1:11434/v1">
      </div>
      <div class="field">
        <label>Agent LLM Model</label>
        <input id="set-agentmodel" type="text" placeholder="e.g. gpt-4o-mini, claude-3-5-sonnet, qwen3-14b">
      </div>
      <div class="field">
        <label>Agent LLM API Key <span id="set-agentkey-status"></span></label>
        <input id="set-agentkey" type="password" placeholder="(leave blank to keep existing; type 'clear' to remove)">
      </div>
      <div class="field" style="justify-content:center">
        <label class="switch"><input type="checkbox" id="set-agentfallback" checked><span class="track"></span><span class="hint">Fall back to active local engine when external LLM is unset</span></label>
      </div>
    </div>
    <div style="display:flex;gap:8px;justify-content:flex-end;margin-top:14px">
      <button class="btn" id="set-reload">Reload</button>
      <button class="btn primary" id="set-save">Save settings</button>
    </div>
  </div>
  <div class="card">
    <div class="hd"><h2>Panel process</h2><span class="tag mut" id="panel-proc-chip">—</span></div>
    <div class="hint" style="margin-bottom:10px">Restart re-execs the panel in place. Running llama-server, Avalon, and Strata processes keep serving, and this tab reconnects on its own.</div>
    <div style="display:flex;gap:8px;align-items:center;justify-content:space-between;flex-wrap:wrap">
      <span class="hint mono" id="panel-proc-detail"></span>
      <button class="btn danger" id="panelrestart">Restart panel</button>
    </div>
  </div>
</section>
<!-- ==================== feature:proxy (Requests tab) ==================== -->
<section id="t-requests" class="hide">
  <style>
  #t-requests .rq-url { display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap; }
  #t-requests .rq-url code { font-family: var(--font-mono); padding: 0.25rem 0.5rem; border: 1px solid var(--outline-variant); border-radius: var(--r-md); background: var(--surface-lowest); }
  #t-requests .rq-filters { display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap; margin-bottom: 0.75rem; }
  #t-requests .rq-filters select, #t-requests .rq-filters input[type="text"] { width: auto; min-width: 8rem; }
  #t-requests table.tbl td { white-space: nowrap; padding: 0.4375rem 0.625rem; }
  #t-requests table.tbl tbody tr { cursor: pointer; }
  #t-requests .rq-slots { display: flex; gap: 0.25rem; flex-wrap: wrap; margin: 0.375rem 0; }
  #t-requests .rq-slot { min-width: 1.75rem; padding: 0.125rem 0.375rem; border-radius: 0.375rem; border: 1px solid var(--outline-variant); font-family: var(--font-mono); font-size: 0.75rem; text-align: center; }
  #t-requests .rq-slot.busy { background: var(--primary-container, #2a3b6b); border-color: transparent; }
  #rq-dlg pre { max-height: 32vh; overflow: auto; white-space: pre-wrap; word-break: break-word; }
  </style>
  <div class="card">
    <div class="hd"><h2>Stable /v1 proxy</h2>
      <div class="meta"><span class="tag mut" id="rq-chip">checking…</span><span class="tag mut hide" id="rq-route"></span></div></div>
    <p class="hint" style="margin:0 0 10px">Point clients here once. The proxy routes each request to the live engine (or the one its <code>model</code> names), adds the engine key, and holds requests while an engine is loading.</p>
    <div class="rq-url" style="margin-bottom:10px">
      <span class="hint">OpenAI base URL</span><code id="rq-baseurl">—</code><button class="btn xs" id="rq-copyurl">Copy</button>
      <span class="hint">Anthropic base URL</span><code id="rq-anthurl">—</code><button class="btn xs" id="rq-copyanth">Copy</button>
    </div>
    <p class="hint hide" id="rq-err" style="color:var(--warn,#c80);margin:0 0 10px"></p>
    <div class="form-grid" style="grid-template-columns:repeat(auto-fit,minmax(180px,1fr))">
      <div class="field"><label>Enabled</label><label class="switch"><input type="checkbox" id="rq-enabled"><span class="track"></span><span class="hint">Listen on the proxy port</span></label></div>
      <div class="field"><label>Port</label><input id="rq-port" type="number" min="1024" max="65535" placeholder="8800"></div>
      <div class="field"><label>Bind address</label><input id="rq-bind" type="text" placeholder="empty = this machine only (127.0.0.1)" title="Empty = this machine only (127.0.0.1). Set 0.0.0.0 to allow LAN/tailnet clients, and set a Client key."><span class="hint">Empty = this machine only (127.0.0.1). Set 0.0.0.0 to allow LAN/tailnet clients, and set a Client key.</span></div>
      <div class="field"><label>Queue timeout (s)</label><input id="rq-qto" type="number" min="0" max="3600" placeholder="120"></div>
      <div class="field"><label>Client key (optional)</label><input id="rq-key" type="text" autocomplete="off" spellcheck="false" placeholder="none: no key required"></div>
      <div class="field"><label>Body capture</label><label class="switch"><input type="checkbox" id="rq-capture"><span class="track"></span><span class="hint">Keep request/response bodies (64KB each, memory only)</span></label></div>
    </div>
    <div style="display:flex;gap:8px;justify-content:flex-end;flex-wrap:wrap;margin-top:12px">
      <button class="btn" id="rq-copykey">Copy key</button>
      <button class="btn" id="rq-genkey">Generate key</button>
      <button class="btn primary" id="rq-save">Save &amp; restart proxy</button>
    </div>
  </div>
  <div class="card">
    <div class="hd"><h2>Queue</h2><div class="meta"><span class="tag mut" id="rq-qchip">—</span></div></div>
    <div class="grid4" id="rq-queue"><div class="empty">No engine is running.</div></div>
  </div>
  <div class="card">
    <div class="hd"><h2>Requests</h2>
      <div class="meta"><span class="tag mut" id="rq-count">0</span>
        <label class="switch"><input type="checkbox" id="rq-live" checked><span class="track"></span><span class="hint">Live</span></label>
        <button class="btn sm danger" id="rq-clear">Clear</button></div></div>
    <div class="rq-filters">
      <select id="rq-f-engine" aria-label="Engine filter"><option value="">all engines</option></select>
      <select id="rq-f-status" aria-label="Status filter"><option value="">all statuses</option><option value="ok">ok</option><option value="error">errors</option></select>
      <input id="rq-f-q" type="text" placeholder="search model, route, client, error" aria-label="Search requests">
      <select id="rq-f-limit" aria-label="Rows"><option>50</option><option selected>100</option><option>250</option><option>500</option></select>
    </div>
    <div class="tbl-wrap"><table class="tbl"><thead><tr><th>Time</th><th>Route</th><th>Model</th><th>Engine</th><th>Status</th><th>Prompt</th><th>Cached</th><th>Out</th><th>TTFT</th><th>Prefill t/s</th><th>Decode t/s</th><th>Draft acc</th><th>Duration</th></tr></thead>
      <tbody id="rq-rows"><tr><td colspan="13" class="hint">No requests yet.</td></tr></tbody></table></div>
  </div>
  <dialog id="rq-dlg" closedby="any" style="max-width:min(820px,96vw)">
    <div class="dlg-hd"><h2 id="rq-dlg-title">Request</h2>
      <button class="icon" data-close="rq-dlg" aria-label="Close"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg></button></div>
    <div class="dlg-bd" id="rq-dlg-body"></div>
    <div class="dlg-ft"><button type="button" class="btn" data-close="rq-dlg">Close</button></div>
  </dialog>
</section>
<!-- ==================== end feature:proxy ==================== -->

<!-- ==================== feature:remote ==================== -->
<section id="t-remote" class="hide">
  <div class="card">
    <div class="hd"><h2>Remote engines</h2>
      <div class="meta"><span class="hint" id="rm-sum"></span><button class="btn sm primary" id="rm-add">+ Add host</button></div></div>
    <p class="hint" style="margin:0 0 12px">llama-server instances on other machines (for example over the tailnet). Polled every few seconds:
      <code>/health</code>, <code>/props</code>, <code>/slots</code>, <code>/metrics</code> (needs <code>--metrics</code> on the remote) and <code>/v1/models</code>.
      Healthy hosts can be chatted with, benchmarked, and are offered to the <code>/v1</code> proxy.</p>
    <div id="rm-list" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem"></div>
  </div>
  <div class="card hide" id="rm-logcard">
    <div class="hd"><h2 id="rm-logtitle">Remote log</h2>
      <div class="meta"><button class="btn sm" id="rm-logref">Refresh</button><button class="btn sm" id="rm-logclose">Close</button></div></div>
    <pre class="log" id="rm-log" style="max-height:340px"></pre>
  </div>
  <dialog id="rmdlg" closedby="closerequest" style="max-width:min(580px,95vw)">
    <div class="dlg-hd">
      <h2 id="rm-dlgtitle">Add remote host</h2>
      <button class="icon" data-close="rmdlg" aria-label="Close"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg></button>
    </div>
    <form id="rm-form">
      <div class="dlg-bd">
        <div class="form-grid">
          <div class="field"><label for="rm-name">Name</label><input id="rm-name" type="text" maxlength="64" placeholder="e.g. Acer laptop"></div>
          <div class="field"><label for="rm-url">Base URL</label><input id="rm-url" type="url" required placeholder="e.g. http://192.168.1.50:8080"></div>
          <div class="field"><label for="rm-key">API key (optional)</label><input id="rm-key" type="password" autocomplete="off" placeholder="--api-key of the remote server"></div>
          <div class="field"><label for="rm-prio">Proxy priority</label><input id="rm-prio" type="number" step="1" value="0"><span class="hint">Only used when no local engine is ready; higher wins.</span></div>
          <div class="field" style="grid-column:1 / -1"><label class="switch"><input type="checkbox" id="rm-enabled" checked><span class="track"></span><span class="hint">Enabled (polled, offered to chat and the proxy)</span></label></div>
        </div>
        <details style="margin-top:10px"><summary>SSH control (optional)</summary>
          <p class="hint">Runs <code>ssh -o BatchMode=yes user@host systemctl --user start|stop|restart &lt;unit&gt;</code> and <code>journalctl --user -u &lt;unit&gt;</code>. Needs key-based ssh from the panel host; nothing is installed remotely.</p>
          <div class="form-grid">
            <div class="field"><label for="rm-sshhost">SSH host</label><input id="rm-sshhost" type="text" placeholder="e.g. 192.168.1.50"></div>
            <div class="field"><label for="rm-sshuser">SSH user</label><input id="rm-sshuser" type="text" placeholder="e.g. jane"></div>
            <div class="field"><label for="rm-sshunit">systemd --user unit</label><input id="rm-sshunit" type="text" placeholder="e.g. llama-server.service"></div>
          </div>
        </details>
        <details style="margin-top:10px"><summary>RPC offload endpoint (experimental)</summary>
          <p class="hint">A ggml <code>rpc-server</code> on this host (<code>host:port</code>). When set, the llama.cpp launch dialog offers <code>--rpc</code>. Usually slower than local over a LAN; off unless you tick it at launch.</p>
          <div class="field"><label for="rm-rpc">RPC endpoint (host:port)</label><input id="rm-rpc" type="text" placeholder="e.g. 192.168.1.50:50052"></div>
        </details>
        <div id="rm-testres" class="hint" style="margin-top:10px"></div>
      </div>
      <div class="dlg-ft">
        <button type="button" class="btn" id="rm-test">Test connection</button>
        <button type="button" class="btn" data-close="rmdlg">Cancel</button>
        <button type="submit" class="btn primary" id="rm-save">Save</button>
      </div>
    </form>
  </dialog>
</section>
<!-- ==================== end feature:remote ==================== -->
</main>

<!-- ==================== AGENT CHAT SIDEBAR ==================== -->
<aside id="agentdrawer" class="agent-drawer" aria-label="Optimization Agent Chat">
  <div class="agent-drawer-hd">
    <h2>Agent</h2>
    <div style="display:flex;gap:6px;align-items:center">
      <button type="button" class="btn xs" id="ag-menu-toggle" aria-expanded="false" aria-controls="ag-menu-panel">Actions Menu</button>
      <button type="button" class="btn xs" id="ag-sb-clear" title="Clear chat">Clear</button>
      <span class="tag mut" id="ag-sb-llm" title="No LLM configured: answers come from built-in rules and docs">rules only</span>
      <button class="icon" id="ag-sb-close" aria-label="Close sidebar"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg></button>
    </div>
  </div>
  <div id="ag-menu-panel" class="ag-menu-panel" hidden>
    <div class="ag-menu-bar">
      <label for="ag-menu-filter" class="sr-only">Filter agent actions</label>
      <input id="ag-menu-filter" type="search" placeholder="Filter actions (quant, pull, tune, stop, bench, sync)…">
      <button type="button" class="btn xs ag-menu-toggle-all" id="ag-menu-expand-all" aria-expanded="false">
        <span class="expand">Expand all</span>
        <span class="collapse">Collapse all</span>
      </button>
    </div>
    <div id="ag-menu-acc" class="ag-menu-acc" aria-label="Agent action categories"></div>
  </div>
  <div class="agent-drawer-bd" id="ag-sb-msgs">
    <div class="agent-msg bot">Pick any workflow from <b>Actions Menu</b> above (quant calculator &amp; downloads, engine optimization, auto-tune, benchmarks, diagnostics, thermal guard, coding-agent sync) or type freely below.</div>
  </div>
  <div class="agent-drawer-ft">
    <form id="ag-tpl-form" class="ag-tpl-form" hidden>
      <div class="ag-tpl-hd">
        <span class="ag-tpl-title" id="ag-tpl-title">Action Template</span>
        <button type="button" class="btn xs" id="ag-tpl-cancel">Cancel</button>
      </div>
      <div class="hint" id="ag-tpl-desc"></div>
      <div class="ag-tpl-fields" id="ag-tpl-fields"></div>
      <div class="ag-tpl-btns">
        <button type="button" class="btn xs" id="ag-tpl-insert">Insert as Prompt</button>
        <button type="submit" class="btn xs primary" id="ag-tpl-run">Run Action</button>
      </div>
    </form>
    <div class="agent-chips">
      <button type="button" class="btn xs primary" data-ag-tpl="hf_quant_empty_gpu">Calc &amp; Pull Quant (Empty GPU)</button>
      <button type="button" class="btn xs" data-ag-tpl="optimize_engine">Optimize Engine</button>
      <button type="button" class="btn xs" data-ag-tpl="system_status">System Status</button>
      <button type="button" class="btn xs" data-ag-tpl="diagnose_engine">Diagnose Crash</button>
      <button type="button" class="btn xs" data-ag-tpl="stop_all_engines">Free GPU</button>
    </div>
    <form id="ag-sb-form" style="display:flex;gap:6px">
      <label for="ag-sb-in" class="sr-only">Message the agent</label>
      <input id="ag-sb-in" type="text" placeholder="Ask anything or pick an action template…" style="flex:1">
      <button type="submit" class="btn primary sm" id="ag-sb-send">Send</button>
    </form>
  </div>
</aside>

<!-- ==================== MODALS (<dialog>) ==================== -->
<dialog id="launchdlg" closedby="closerequest">
  <div class="dlg-hd">
    <div>
      <div class="dlg-eyebrow">Tune &amp; Launch</div>
      <h2 id="ld-title">Tune &amp; Launch Model</h2>
    </div>
    <button class="icon" data-close="launchdlg" aria-label="Close"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg></button>
  </div>
  <div class="dlg-bd">
    <div class="card sub" style="margin-bottom:12px">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
        <span style="font-weight:650;font-size:12.5px">Auto-Config Optimizer</span>
        <div class="segs" id="ld-opt-btns">
          <button type="button" data-opt="balanced">Balanced</button>
          <button type="button" data-opt="speed">Max Speed</button>
          <button type="button" data-opt="max_ctx">Max Context</button>
          <button type="button" data-opt="low_vram">Low VRAM</button>
        </div>
      </div>
      <div id="ld-opt-notes" class="kvs"></div>
    </div>

    <div class="card sub" style="margin-bottom:12px">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
        <span style="font-weight:650;font-size:12.5px" id="ld-fit-label">VRAM / Memory Fit</span>
        <span class="tag" id="ld-fit-badge">calculating…</span>
      </div>
      <div class="meter" id="ld-fit-meter" style="height:9px;margin:8px 0 6px"></div>
      <div class="kvs" id="ld-fit-breakdown"></div>
    </div>

    <div class="form-grid">
      <div class="field">
        <label>Base Preset</label>
        <select id="ld-preset">
          <option value="auto">auto preset</option>
          <option value="dense-gpu">dense · full offload</option>
          <option value="moe-split">MoE · split experts</option>
          <option value="vision">vision + mmproj</option>
          <option value="igpu-full">iGPU full (780M)</option>
          <option value="igpu-vision">iGPU vision (780M)</option>
        </select>
      </div>
      <div class="field">
        <label>Context Window (-c) <span id="ld-ctx-val">16384</span></label>
        <input id="ld-ctx" type="range" min="2048" max="131072" step="2048" value="16384">
        <div class="kvs" style="margin-top:2px">
          <button type="button" class="btn xs" data-ctx="4096">4k</button>
          <button type="button" class="btn xs" data-ctx="8192">8k</button>
          <button type="button" class="btn xs" data-ctx="16384">16k</button>
          <button type="button" class="btn xs" data-ctx="32768">32k</button>
          <button type="button" class="btn xs" data-ctx="65536">65k</button>
          <button type="button" class="btn xs" data-ctx="131072">131k</button>
        </div>
      </div>
      <div class="field">
        <label>GPU Layers (-ngl) <span id="ld-ngl-val">99</span></label>
        <input id="ld-ngl" type="range" min="0" max="99" step="1" value="99">
      </div>
      <div class="field">
        <label>CPU Threads (-t, 0 = auto)</label>
        <input id="ld-threads" type="number" min="0" max="128" value="0">
      </div>
      <div class="field">
        <label>Flash Attention (-fa)</label>
        <select id="ld-fa">
          <option value="auto">auto (recommended)</option>
          <option value="on">on</option>
          <option value="off">off</option>
        </select>
      </div>
      <div class="field">
        <label>KV Cache K / V (-ctk / -ctv)</label>
        <div style="display:flex;gap:6px">
          <select id="ld-ctk" style="width:50%">
            <option value="f16">K: f16</option><option value="bf16">K: bf16</option>
            <option value="q8_0">K: q8_0</option><option value="q5_1">K: q5_1</option>
            <option value="q4_0">K: q4_0</option><option value="iq4_nl">K: iq4_nl</option>
          </select>
          <select id="ld-ctv" style="width:50%">
            <option value="f16">V: f16</option><option value="bf16">V: bf16</option>
            <option value="q8_0">V: q8_0</option><option value="q5_1">V: q5_1</option>
            <option value="q4_0">V: q4_0</option><option value="iq4_nl">V: iq4_nl</option>
          </select>
        </div>
      </div>
      <div class="field">
        <label>Parallel Slots (--parallel)</label>
        <select id="ld-parallel">
          <option value="1">1 slot</option><option value="2">2 slots</option>
          <option value="4">4 slots</option><option value="8">8 slots</option>
        </select>
      </div>
      <div class="field">
        <label>Batch / Ubatch (-b / -ub)</label>
        <div style="display:flex;gap:6px">
          <input id="ld-batch" type="number" min="128" max="8192" step="128" value="2048" style="width:50%">
          <input id="ld-ubatch" type="number" min="64" max="4096" step="64" value="512" style="width:50%">
        </div>
      </div>
      <div class="field" id="ld-ncmoe-wrap">
        <label>MoE CPU Expert Layers (--n-cpu-moe)</label>
        <input id="ld-ncmoe" type="number" min="0" max="128" value="0">
      </div>
      <div class="field" id="ld-draft-wrap">
        <label>Speculative draft model (--model-draft)</label>
        <input id="ld-draft" type="text" list="draftlist" placeholder="MTP / draft GGUF beside the model (blank = off)">
        <datalist id="draftlist"></datalist>
      </div>
      <div class="field" id="ld-draftmax-wrap">
        <label>Draft max / min tokens</label>
        <div style="display:flex;gap:6px">
          <input id="ld-draftmax" type="number" min="1" max="64" value="16" style="width:50%">
          <input id="ld-draftmin" type="number" min="0" max="16" value="0" style="width:50%">
        </div>
      </div>
      <div class="field">
        <label>Tensor overrides (-ot, e.g. <code>*.ffn_.*_exps.=CPU</code>)</label>
        <input id="ld-ot" type="text" placeholder="blank = preset default">
      </div>
      <div class="field">
        <label>Tensor split (--tensor-split, per-device)</label>
        <input id="ld-tsplit" type="text" placeholder="e.g. 1 1 or 0,3 (blank = off)">
      </div>
      <div class="field">
        <label>Batch threads (--threads-batch)</label>
        <input id="ld-tbatch" type="number" min="0" max="256" value="0">
      </div>
      <div class="field">
        <label>Keep system prompt in cache (--keep tokens)</label>
        <input id="ld-keep" type="number" min="0" max="65536" value="0">
      </div>
      <div class="field">
        <label>Chat template (--jinja)</label>
        <select id="ld-jinja">
          <option value="on">on (recommended)</option>
          <option value="off">off (legacy template)</option>
        </select>
      </div>
      <div class="field">
        <label>Memory Policy</label>
        <div style="display:flex;gap:12px;padding-top:5px">
          <label class="switch"><input type="checkbox" id="ld-mlock"><span class="track"></span><span class="hint">mlock</span></label>
          <label class="switch"><input type="checkbox" id="ld-nommap"><span class="track"></span><span class="hint">no-mmap</span></label>
        </div>
      </div>
      <div class="field hide" id="ld-rpc-field" style="grid-column:1 / -1">
        <label class="switch"><input type="checkbox" id="ld-rpc"><span class="track"></span><span class="hint"><b>Experimental:</b> offload layers to remote ggml rpc-server(s) <code id="ld-rpc-eps"></code> via <code>--rpc</code>. Usually slower than local over a LAN.</span></label>
      </div>
      <div class="field" style="grid-column:1 / -1">
        <label>Extra CLI flags (appended to llama-server command)</label>
        <input id="ld-extra" type="text" placeholder="e.g. --temp 0.6 --cache-reuse 256">
      </div>
    </div>

    <!-- ==== feature:launch-knobs ==== -->
    <details class="card sub" id="lk-adv" style="margin-top:12px">
      <summary style="cursor:pointer;font-weight:650;font-size:12.5px">Advanced: speculation, reasoning, cache, misc <span class="tag mut" id="lk-count"></span></summary>
      <div class="kvs" id="lk-notes" style="margin:8px 0"></div>
      <div class="form-grid">
        <div class="field"><label>Speculation type (--spec-type)</label>
          <select id="lk-spec_type" data-lk="spec_type"><option value="">auto (draft-simple with a draft model)</option></select></div>
        <div class="field"><label>Draft devices (-devd)</label>
          <input id="lk-device_draft" data-lk="device_draft" type="text" placeholder="e.g. ROCm0, Vulkan1, none"></div>
        <div class="field"><label>Draft GPU layers (-ngld)</label>
          <input id="lk-gpu_layers_draft" data-lk="gpu_layers_draft" type="text" placeholder="auto / all / N"></div>
        <div class="field"><label>Draft MoE CPU layers (--n-cpu-moe-draft)</label>
          <input id="lk-n_cpu_moe_draft" data-lk="n_cpu_moe_draft" type="number" min="0" max="256" placeholder="off"></div>
        <div class="field"><label>Draft KV K / V (-ctkd / -ctvd)</label>
          <div style="display:flex;gap:6px">
            <select id="lk-ctk_draft" data-lk="ctk_draft" style="width:50%"><option value="">K: default</option></select>
            <select id="lk-ctv_draft" data-lk="ctv_draft" style="width:50%"><option value="">V: default</option></select>
          </div></div>
        <div class="field"><label>Reasoning (--reasoning)</label>
          <select id="lk-reasoning" data-lk="reasoning"><option value="">default</option></select></div>
        <div class="field"><label>Reasoning format (--reasoning-format)</label>
          <select id="lk-reasoning_format" data-lk="reasoning_format"><option value="">default</option></select></div>
        <div class="field"><label>Reasoning effort (--reasoning-effort)</label>
          <select id="lk-reasoning_effort" data-lk="reasoning_effort"><option value="">default</option></select></div>
        <div class="field"><label>Reasoning budget tokens (-1 = unlimited)</label>
          <input id="lk-reasoning_budget" data-lk="reasoning_budget" type="number" min="-1" placeholder="default"></div>
        <div class="field"><label>Budget-exhausted message</label>
          <input id="lk-reasoning_budget_message" data-lk="reasoning_budget_message" type="text" placeholder="--reasoning-budget-message"></div>
        <div class="field"><label>Built-in chat template (--chat-template)</label>
          <select id="lk-chat_template" data-lk="chat_template"><option value="">from model metadata</option></select></div>
        <div class="field"><label>Template file (--chat-template-file)</label>
          <input id="lk-chat_template_file" data-lk="chat_template_file" type="text" placeholder="/path/to/template.jinja"></div>
        <div class="field"><label>Server built-in tools (--tools, comma list or all)</label>
          <input id="lk-tools" data-lk="tools" type="text" list="lk-toollist" placeholder="off"><datalist id="lk-toollist"></datalist></div>
        <div class="field"><label>Cache reuse chunk (--cache-reuse)</label>
          <input id="lk-cache_reuse" data-lk="cache_reuse" type="number" min="0" placeholder="0 = off"></div>
        <div class="field"><label>Prompt cache RAM MiB (--cache-ram, -1 = no limit)</label>
          <input id="lk-cache_ram" data-lk="cache_ram" type="number" min="-1" placeholder="default 8192"></div>
        <div class="field"><label>Context checkpoints per slot (--ctx-checkpoints)</label>
          <input id="lk-ctx_checkpoints" data-lk="ctx_checkpoints" type="number" min="0" placeholder="default 32"></div>
        <div class="field"><label>Unified KV (--kv-unified)</label>
          <select id="lk-kv_unified" data-lk="kv_unified"><option value="">default</option><option value="on">on</option><option value="off">off</option></select></div>
        <div class="field"><label>Slot save path (--slot-save-path, off = disable)</label>
          <input id="lk-slot_save_path" data-lk="slot_save_path" type="text" placeholder="default: panel slots dir"></div>
        <div class="field"><label>Sleep when idle, seconds (--sleep-idle-seconds)</label>
          <input id="lk-sleep_idle_seconds" data-lk="sleep_idle_seconds" type="number" min="1" placeholder="off (panel idle-unload kills instead)"></div>
        <div class="field"><label>Fit margin MiB per device (--fit-target)</label>
          <input id="lk-fit_target" data-lk="fit_target" type="text" placeholder="e.g. 1024 or 1024,512"></div>
        <div class="field"><label>Fit minimum ctx (--fit-ctx)</label>
          <input id="lk-fit_ctx" data-lk="fit_ctx" type="number" min="0" placeholder="default 4096"></div>
        <div class="field"><label>Toggles</label>
          <div style="display:flex;gap:12px;padding-top:5px;flex-wrap:wrap">
            <label class="switch"><input type="checkbox" id="lk-swa_full" data-lk="swa_full"><span class="track"></span><span class="hint">swa-full</span></label>
            <label class="switch"><input type="checkbox" id="lk-no_kv_offload" data-lk="no_kv_offload"><span class="track"></span><span class="hint">no-kv-offload</span></label>
            <label class="switch"><input type="checkbox" id="lk-no_webui" data-lk="no_webui"><span class="track"></span><span class="hint">no-webui</span></label>
          </div></div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:10px;align-items:center">
        <button type="button" class="btn xs" id="lk-tpl-preview" title="POST a sample conversation to the running server's /apply-template">Preview template</button>
        <span class="hint">Export:</span>
        <button type="button" class="btn xs" data-lk-export="sh">bash</button>
        <button type="button" class="btn xs" data-lk-export="systemd">systemd unit</button>
        <button type="button" class="btn xs" data-lk-export="docker">docker</button>
        <button type="button" class="btn xs" data-lk-export="ini">preset INI</button>
      </div>
    </details>
    <!-- ==== end feature:launch-knobs ==== -->

    <div style="margin-top:12px">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
        <span class="hint">Live command preview</span>
        <button type="button" class="btn xs" id="ld-copycmd">Copy command</button>
      </div>
      <div class="cmdbox" id="ld-cmd"></div>
    </div>
  </div>
  <div class="dlg-ft">
    <button type="button" class="btn" data-close="launchdlg">Cancel</button>
    <button type="button" class="btn primary" id="ld-launch">Save &amp; Launch</button>
  </div>
</dialog>

<dialog id="cmdpal" closedby="any" style="max-width:min(640px,95vw)">
  <div class="pal-search-bar">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
    <input id="pal-q" type="search" placeholder="Jump to view, launch model, or run action…" aria-label="Command palette search">
    <kbd>ESC</kbd>
  </div>
  <div id="pal-list" class="pal-list"></div>
  <div class="pal-ft">
    <span>↑↓ Navigate · Enter Select</span>
    <span>Inference Console</span>
  </div>
</dialog>

<dialog id="confirmdlg" closedby="any" style="max-width:min(460px,94vw)">
  <div class="dlg-hd">
    <h2 id="cf-title">Confirm</h2>
    <button class="icon" data-close="confirmdlg" aria-label="Close"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg></button>
  </div>
  <div class="dlg-bd"><p id="cf-msg" style="margin:0;color:var(--fg-2);line-height:1.6"></p></div>
  <div class="dlg-ft">
    <button type="button" class="btn" id="cf-no" autofocus>Cancel</button>
    <button type="button" class="btn primary" id="cf-yes">Confirm</button>
  </div>
</dialog>

<dialog id="agentsdlg" closedby="any" style="max-width:min(600px,94vw)">
  <div class="dlg-hd">
    <h2>Register into coding agents</h2>
    <button class="icon" data-close="agentsdlg" aria-label="Close"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg></button>
  </div>
  <div class="dlg-bd" id="ag-body"></div>
  <div class="dlg-ft">
    <button type="button" class="btn" data-close="agentsdlg">Close</button>
    <button type="button" class="btn primary" id="ag-apply">Apply</button>
  </div>
</dialog>

<dialog id="renamedlg" closedby="any" style="max-width:min(440px,94vw)">
  <div class="dlg-hd">
    <h2>Rename conversation</h2>
    <button class="icon" data-close="renamedlg" aria-label="Close"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg></button>
  </div>
  <form id="ren-form">
    <div class="dlg-bd">
      <div class="field">
        <label for="ren-input">Conversation title</label>
        <input id="ren-input" type="text" maxlength="120" required style="width:100%">
      </div>
    </div>
    <div class="dlg-ft">
      <button type="button" class="btn" data-close="renamedlg">Cancel</button>
      <button type="submit" class="btn primary">Save title</button>
    </div>
  </form>
</dialog>

<footer>
  <div class="ft-group">
    <span><kbd>⌘K</kbd> command palette</span>
    <span title="1 Models · 2 Agent · 3 Chat · 4 llama.cpp · 5 Strata · 6 Avalon · 7 Maya · 8 Requests · 9 Remote · 0 Settings"><kbd>1</kbd>–<kbd>9</kbd>, <kbd>0</kbd> switch tabs (sidebar order)</span>
    <span><kbd>/</kbd> filter</span>
    <span><kbd>Esc</kbd> close</span>
  </div>
  <div class="ft-group">
    <span id="footnote"></span>
  </div>
</footer>
</div></div>

<div class="toasts" id="toasts" aria-live="polite"></div>

<script>
/* ============================== helpers ============================== */
const $=(s,r=document)=>r.querySelector(s);
const $$=(s,r=document)=>Array.from(r.querySelectorAll(s));
if(!('switch' in HTMLInputElement.prototype)){
  document.documentElement.classList.add('no-native-switch');
  $$('input[type="checkbox"][switch]').forEach(el=>el.setAttribute('role','switch'));
}
const esc=v=>String(v==null?'':v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const n0=v=>Number(v||0).toLocaleString();
const gib=b=>(Number(b||0)/1073741824).toFixed(2)+' GB';
const ago=t=>{const s=Date.now()/1000-(t||0);if(s<60)return'just now';if(s<3600)return((s/60)|0)+'m ago';
  if(s<86400)return((s/3600)|0)+'h ago';return((s/86400)|0)+'d ago'};
const fmtUp=s=>{s=s|0;const h=(s/3600)|0,m=((s%3600)/60)|0;return h?h+'h '+m+'m':m?m+'m '+(s%60)+'s':s+'s'};

/* X-IC fetch wrapper */
// Every same-origin request carries X-IC: the server rejects state-changing /api calls
// without it (CSRF guard), so no call site can forget it.
(()=>{
  const _fetch=window.fetch.bind(window);
  window.fetch=function(u,o){
    const url=typeof u==='string'?u:(u&&u.url)||'';
    const same=url.charAt(0)==='/'&&url.charAt(1)!=='/'||url.indexOf(location.origin+'/')===0;
    if(!same)return _fetch(u,o);
    o=Object.assign({},o||{});
    const h=new Headers(o.headers||{});h.set('X-IC','1');o.headers=h;
    return _fetch(u,o);
  };
})();
/* end X-IC */
function authRedirect(){
  if(location.pathname==='/login')return;
  location.href='/login?next='+encodeURIComponent(location.pathname+location.search+location.hash);
}
// FastAPI error bodies: 422 gives a list of {loc,msg}; some handlers return objects.
function fmtDetail(j){
  if(j==null)return '';
  if(typeof j==='string')return j;
  const d=(typeof j==='object'&&'detail' in j)?j.detail:j;
  if(d==null)return '';
  if(typeof d==='string')return d;
  if(Array.isArray(d))return d.map(e=>{
    if(e&&typeof e==='object'&&'msg' in e){
      const loc=(Array.isArray(e.loc)?e.loc:[]).filter(x=>x!=='body'&&x!=='query'&&x!=='path');
      return (loc.length?loc.join('.')+': ':'')+e.msg;
    }
    return typeof e==='string'?e:JSON.stringify(e);
  }).join('; ');
  return JSON.stringify(d);
}
async function errText(r){
  let d=await r.text();
  try{d=fmtDetail(JSON.parse(d))||d}catch(e){}
  return String(d).slice(0,400);
}
async function api(url,opt){
  const r=await fetch(url,opt);
  if(r.status===401){authRedirect();throw new Error('session expired, signing in again')}
  if(!r.ok)throw new Error(await errText(r));
  return r.json();
}
const post=(u,b)=>api(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
// In-flight guard for interval pollers: a slow endpoint must not stack requests.
const INFLIGHT={};
function poll(name,fn){
  if(INFLIGHT[name])return Promise.resolve();
  INFLIGHT[name]=true;
  let p;try{p=Promise.resolve(fn())}catch(e){p=Promise.resolve()}
  return p.catch(()=>{}).finally(()=>{INFLIGHT[name]=false});
}

async function copy(text,label){
  try{await navigator.clipboard.writeText(text)}
  catch(e){
    const ta=document.createElement('textarea');ta.value=text;ta.style.position='fixed';ta.style.opacity='0';
    document.body.appendChild(ta);ta.select();
    let ok=false;try{ok=document.execCommand('copy')}catch(_){}
    ta.remove();if(!ok)return toast('Clipboard blocked by the browser — select and copy manually','err');
  }
  toast((label||'Copied')+' · '+String(text).slice(0,60),'ok',2400);
}

/* ============================== toasts & sound ============================== */
const MOBILE_MQ=matchMedia('(max-width: 600px)');
// opts: {sticky, actions:[{label,run}]}. Errors get role=alert and a Copy button, and on
// phones they stay until tapped so a message that scrolled past can still be read.
function toast(msg,kind,ms,opts){
  kind=kind||'info';opts=opts||{};
  const t=document.createElement('div');t.className='toast '+kind;
  if(kind==='err')t.setAttribute('role','alert');
  t.innerHTML='<span class="ti"></span><div class="tm"><div>'+esc(msg)+'</div></div>';
  const kill=()=>{t.classList.add('out');setTimeout(()=>t.remove(),180)};
  const acts=(opts.actions||[]).slice();
  if(kind==='err')acts.push({label:'Copy',keep:true,run:()=>copy(String(msg),'Error')});
  if(acts.length){
    const bar=document.createElement('div');bar.className='tacts';
    acts.forEach(a=>{
      const b=document.createElement('button');b.type='button';b.className='btn xs';b.textContent=a.label;
      b.addEventListener('click',ev=>{ev.stopPropagation();try{a.run()}catch(_){}if(!a.keep)kill()});
      bar.appendChild(b);
    });
    t.querySelector('.tm').appendChild(bar);
  }
  $('#toasts').appendChild(t);
  t.addEventListener('click',kill);
  const sticky=opts.sticky||ms===0||(kind==='err'&&MOBILE_MQ.matches);
  if(!sticky)setTimeout(kill,ms||(kind==='err'?9000:4000));
  return t;
}

function playReadyChime(){
  try{
    const Ctx=window.AudioContext||window.webkitAudioContext;
    if(!Ctx)return;
    const ctx=new Ctx();
    const notes=[523.25,659.25,783.99];
    notes.forEach((f,i)=>{
      const o=ctx.createOscillator(),g=ctx.createGain();
      o.type='sine';o.frequency.value=f;
      g.gain.setValueAtTime(0.0001,ctx.currentTime+i*0.09);
      g.gain.exponentialRampToValueAtTime(0.08,ctx.currentTime+i*0.09+0.02);
      g.gain.exponentialRampToValueAtTime(0.0001,ctx.currentTime+i*0.09+0.28);
      o.connect(g);g.connect(ctx.destination);
      o.start(ctx.currentTime+i*0.09);o.stop(ctx.currentTime+i*0.09+0.3);
    });
  }catch(e){}
}

/* ============================== native dialogs & light-dismiss ============================== */
$$('dialog').forEach(dlg=>{
  dlg.addEventListener('close',()=>{dlg.returnValue='';});
  if(!('closedBy' in HTMLDialogElement.prototype)&&dlg.getAttribute('closedby')==='any'){
    dlg.addEventListener('click',e=>{
      if(e.target!==dlg)return;
      const r=dlg.getBoundingClientRect();
      const inside=r.top<=e.clientY&&e.clientY<=r.top+r.height&&r.left<=e.clientX&&e.clientX<=r.left+r.width;
      if(!inside)dlg.close();
    });
  }
});
// Tie each form label to its control (for=) so tapping the label focuses it and screen
// readers announce it; labels that wrap their own control (switches) are left alone.
$$('.field').forEach(f=>{
  const l=f.querySelector(':scope > label');
  if(!l||l.htmlFor||l.querySelector('input,select,textarea'))return;
  const c=f.querySelector('input[id],select[id],textarea[id]');
  if(c)l.htmlFor=c.id;
});
document.addEventListener('click',e=>{
  const c=e.target.closest('[data-close]');
  if(c){const d=document.getElementById(c.dataset.close);if(d&&d.open)d.close();}
});

let cfRes=null;
const cfDlg=$('#confirmdlg');
cfDlg.addEventListener('close',()=>{if(cfRes){const r=cfRes;cfRes=null;r(false);}});
$('#cf-no').addEventListener('click',()=>{if(cfRes){const r=cfRes;cfRes=null;cfDlg.close();r(false);}});
$('#cf-yes').addEventListener('click',()=>{if(cfRes){const r=cfRes;cfRes=null;cfDlg.close();r(true);}});
function confirmDlg(title,msg,okLabel,danger){
  return new Promise(res=>{
    if(cfDlg.open)cfDlg.close();
    $('#cf-title').textContent=title||'Confirm';
    $('#cf-msg').innerHTML=msg||'';
    const yes=$('#cf-yes');
    yes.textContent=okLabel||'Confirm';
    yes.className='btn '+(danger?'danger':'primary');
    cfRes=res;
    cfDlg.showModal();
    $('#cf-no').focus();
  });
}

/* ============================== theme ============================== */
const SUN='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5M17.5 17.5L19 19M19 5l-1.5 1.5M6.5 17.5L5 19"/></svg>';
const MOON='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M20 14a8 8 0 01-9.5-9.5A8 8 0 1020 14z"/></svg>';
const themeMeta=$('meta[name="color-scheme"]');
const sysThemeMQ=matchMedia('(prefers-color-scheme: light)');
function sysTheme(){return sysThemeMQ.matches?'light':'dark';}
function syncTheme(){
  const stored=(()=>{try{return localStorage.getItem('ic.theme')}catch(_){return null}})();
  const eff=(stored==='light'||stored==='dark')?stored:sysTheme();
  document.documentElement.dataset.theme=eff;
  if(themeMeta)themeMeta.content=(stored==='light'||stored==='dark')?stored:'light dark';
  $('#theme').innerHTML=eff==='dark'?SUN:MOON;
  $('#theme').title=eff==='dark'?'Switch to light theme':'Switch to dark theme';
}
syncTheme();
sysThemeMQ.addEventListener('change',syncTheme);
window.addEventListener('storage',e=>{if(e.key==='ic.theme')syncTheme()});
$('#theme').addEventListener('click',()=>{
  const next=(document.documentElement.dataset.theme||sysTheme())==='dark'?'light':'dark';
  try{
    if(next===sysTheme())localStorage.removeItem('ic.theme');
    else localStorage.setItem('ic.theme',next);
  }catch(_){}
  syncTheme();
});
$('#logout').addEventListener('click',async()=>{
  if(!await confirmDlg('Sign out','End this panel session?','Sign out',true))return;
  try{await post('/api/logout')}catch(e){}
  location.href='/login';
});

/* ============================== tabs & workbench rail ============================== */
// Same order as the rail, so digit shortcuts 1-9 and 0 (10th) match what the user sees.
const TABS=['models','agent','chat','server','strata','avalon','maya','requests','remote','vitals','hf','settings'];
// 1-9 follow the rail; 0 is always Settings; tabs past the ninth have no digit.
const tabKey=i=>TABS[i]==='settings'?'0':i<9?String(i+1):'';
const TAB_TITLES={models:'Model Library',server:'llama.cpp Server & Bench',strata:'Strata Engine',
  avalon:'Avalon 125B MoE',maya:'Project Maya',requests:'Requests & Proxy',agent:'Optimization Agent',vitals:'System Vitals',chat:'Chat',hf:'Hugging Face Downloads',settings:'Settings & Setup'};
let tab='models';
function closeNav(){document.body.classList.remove('nav-open')}
$('#mobmenu').addEventListener('click',()=>document.body.classList.toggle('nav-open'));
$('#railbackdrop').addEventListener('click',closeNav);
$('#railvitals').addEventListener('click',()=>setTab('vitals'));
function setTab(t){
  if(TABS.indexOf(t)<0)t='models';
  tab=t;localStorage.setItem('ic.tab',t);
  closeNav();
  $('#viewtitle').textContent=TAB_TITLES[t]||t;
  $$('.nav button').forEach(b=>{const on=b.dataset.t===t;b.classList.toggle('on',on);
    if(on)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');});
  $$('main section').forEach(s=>s.classList.toggle('hide',s.id!=='t-'+t));
  if(t==='server'){refreshLog();pollTelemetry();loadBenchmarks();loadEval();}
  if(t==='strata'){loadStrata();loadStrataPresets();loadStrataKey();pollStrataTelemetry();refreshStrataLog();}
  if(t==='avalon'){loadAvalon(true);loadAvalonAccess();}
  if(t==='maya'){loadMaya();refreshMayaLog();}
  if(t==='agent'){loadAgentAll();}
  if(t==='settings'){loadSettings();loadSetup();}
  if(t==='vitals')refreshVitals();
}
$$('.nav button').forEach(b=>{
  b.addEventListener('click',()=>setTab(b.dataset.t));
  const i=TABS.indexOf(b.dataset.t);
  if(i>=0&&tabKey(i)){const k=tabKey(i),nl=b.querySelector('.nl');
    b.title=(nl?nl.textContent:b.dataset.t)+' (press '+k+')';b.setAttribute('aria-keyshortcuts',k);}
});
$('#hdrstatus').addEventListener('click',()=>{
  const ct=chatTarget();
  if(ct)setTab(ct.src==='avalon'?'avalon':ct.src==='strata'?'strata':ct.src==='maya'?'maya':'server');
  else if(ACTIVE)setTab('server');
  else if(AV&&AV.running)setTab('avalon');
  else if(STRATA&&STRATA.running)setTab('strata');
  else if(MAYA&&MAYA.running)setTab('maya');
  else setTab('models');
});

/* ============================== models & launch modal ============================== */
let MODELS=[],MMP=[],ACTIVE=null,AV=null,STRATA=null,MAYA=null,FILTER='all',SORT='smart',CAPS={},DEF_CTX=16384;
const SHX=new Set(); // expanded multi-shard groups
const STAR_ON='<svg viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.8"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>';
const STAR_OFF='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>';

async function loadModels(){
  const d=await api('/api/models');
  MODELS=d.models||[];MMP=d.mmproj||[];CAPS=d.caps||{};DEF_CTX=d.default_ctx||16384;
  renderModels();
}
function fitMeterHtml(fit){
  if(!fit)return '<div class="fitbox"><span class="hint">no estimate</span></div>';
  const tot=Math.max(1,fit.usable_mb||fit.budget_mb||1);
  const wPct=Math.min(100,Math.round(100*(fit.weights_vram_mb||0)/tot));
  const kvPct=Math.min(100-wPct,Math.round(100*(fit.kv_vram_mb||0)/tot));
  const cPct=Math.min(100-wPct-kvPct,Math.round(100*(fit.compute_mb||0)/tot));
  const tone=fit.status==='fit'?'ok':fit.status==='tight'?'warn':'err';
  const lbl=fit.status==='fit'?'Fits':fit.status==='tight'?'Tight':'Exceeds';
  return '<div class="fitbox" title="Weights: '+n0(fit.weights_vram_mb)+' MB · KV: '+n0(fit.kv_vram_mb)+' MB · Compute: '+n0(fit.compute_mb)+' MB / Budget: '+n0(fit.budget_mb)+' MB ('+esc(fit.budget_source)+')">'
    +'<div class="fit-top"><span>'+(fit.vram_used_mb/1024).toFixed(1)+' / '+((fit.usable_mb||fit.budget_mb)/1024).toFixed(1)+' GB</span>'
    +'<span class="tag '+tone+'" style="padding:0 6px;font-size:10px">'+lbl+' '+fit.pct+'%</span></div>'
    +'<div class="meter '+(tone==='ok'?'':tone)+'" style="margin:3px 0"><i style="width:'+wPct+'%"></i><i class="kv" style="width:'+kvPct+'%"></i><i class="cmp" style="width:'+cPct+'%"></i></div>'
    +'<div class="fit-sub">W '+(fit.weights_vram_mb/1024).toFixed(1)+'G · KV '+n0(fit.kv_vram_mb)+'M'+(fit.ram_offload_mb>0?' · RAM '+(fit.ram_offload_mb/1024).toFixed(1)+'G':'')+'</div></div>';
}
function modelRow(m,i){
  const running=ACTIVE&&ACTIVE.model===m.path;
  const savedP=(m.saved_profile&&m.saved_profile.preset)||'auto';
  const tags=[(m.arch&&m.arch!=='?'?'<span class="tag">'+esc(m.arch)+'</span>':'<span class="tag mut" title="Architecture not found in the GGUF header">unknown arch</span>'),'<span class="tag acc">'+esc(m.quant)+'</span>'];
  if(m.params)tags.push('<span class="tag">'+esc(m.params)+'</span>');
  if(m.ctx_len)tags.push('<span class="tag mut">'+n0(m.ctx_len)+' ctx</span>');
  tags.push('<span class="tag mut">'+esc(m.size_h)+'</span>');
  if(m.moe)tags.push('<span class="tag sec">MoE'+(m.experts?' '+m.experts+'x':'')+'</span>');
  if(m.vl)tags.push('<span class="tag sec">VISION</span>');
  if(m.imatrix)tags.push('<span class="tag mut">imatrix</span>');
  if(m.bench&&m.bench.gen_tps)tags.push('<span class="tag ok" title="Last benchmark speed">'+m.bench.gen_tps+' tok/s</span>');
  if(m.saved_profile)tags.push('<span class="tag mut" title="Custom launch profile saved">tuned</span>');
  if(running)tags.push('<span class="tag ok">loaded</span>');
  const sh=m.shards&&m.shards.length>1;
  const chev=SHX.has(m.path)
    ?'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:12px;height:12px"><path d="M6 9l6 6 6-6"/></svg>'
    :'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:12px;height:12px"><path d="M9 6l6 6-6 6"/></svg>';
  if(sh)tags.push('<button class="btn xs" data-act="shards" title="Show individual shard files">'+chev+' '+m.shards.length+' shards</button>');
  return '<div class="mrow'+(running?' run':'')+'" data-i="'+i+'" data-path="'+esc(m.path)+'" data-name="'+esc(m.name)+'" data-size="'+esc(m.size_h)+'"'+(sh?' data-shards="'+m.shards.length+'"':'')+'">'
    +'<button class="pinbtn'+(m.pinned?' on':'')+'" data-act="pin" title="'+(m.pinned?'Unpin model':'Pin model to top')+'" aria-label="Pin '+esc(m.name)+'">'+(m.pinned?STAR_ON:STAR_OFF)+'</button>'
    +'<div style="min-width:0"><div class="nm" title="'+esc(m.path)+'"><span>'+esc(m.name)+'</span></div>'
    +'<div class="pth">'+esc(m.path.replace(/^\/[^/]*\//,'/…/'))+'</div>'
    +'<div class="tags">'+tags.join('')+'</div></div>'
    +fitMeterHtml(m.fit)
    +'<div class="acts"><select data-preset aria-label="Preset for '+esc(m.name)+'">'
    +['auto|auto preset','dense-gpu|dense · full offload','moe-split|MoE · split experts','vision|vision + mmproj',
      'igpu-full|iGPU full (780M)','igpu-vision|iGPU vision (780M)']
      .map(o=>{const p=o.split('|');return '<option value="'+p[0]+'"'+(p[0]===savedP?' selected':'')+'>'+p[1]+'</option>'}).join('')
    +'</select>'
    +'<button class="btn primary sm" data-act="start">'+(running?'Reload':'Load')+'</button>'
    +'<button class="btn sm acc2" data-act="tune" title="Open Launch &amp; Config Optimizer">Tune &amp; Launch…</button>'
    +'<button class="btn xs" data-act="copy" title="Copy file path">Path</button>'
    +'<button class="btn xs danger" data-act="del" title="'+(sh?'Delete all shard files of this pack':'Delete model file')+'">Delete</button></div></div>';
}
function shardListHtml(m){
  if(!(m.shards&&m.shards.length>1&&SHX.has(m.path)))return '';
  return '<div class="shardlist">'+m.shards.map(s=>
    '<div class="shrow" data-shardpath="'+esc(s.path)+'" title="Click to copy path"><code>'+esc(s.name)+'</code><span class="hint">'+gib(s.size)+'</span></div>'
  ).join('')+'</div>';
}
function renderModels(){
  const q=$('#msearch').value.trim().toLowerCase();
  let list=MODELS.filter(m=>{
    if(FILTER==='pin'&&!m.pinned)return false;
    if(FILTER==='recent'&&!m.last_used)return false;
    if(FILTER==='fit'&&(!m.fit||m.fit.status==='overflow'))return false;
    if(FILTER==='moe'&&!m.moe)return false;
    if(FILTER==='vl'&&!m.vl)return false;
    if(FILTER==='run'&&!(ACTIVE&&ACTIVE.model===m.path))return false;
    if(q&&!(m.name+' '+m.arch+' '+m.quant+' '+(m.params||'')).toLowerCase().includes(q))return false;
    return true;
  });
  const by={
    smart:(a,b)=>(Number(!!b.pinned)-Number(!!a.pinned))||((b.last_used||0)-(a.last_used||0))||a.name.localeCompare(b.name),
    name:(a,b)=>a.name.localeCompare(b.name),
    size:(a,b)=>b.size-a.size,
    small:(a,b)=>a.size-b.size,
    speed:(a,b)=>((b.bench&&b.bench.gen_tps)||0)-((a.bench&&a.bench.gen_tps)||0),
    arch:(a,b)=>a.arch.localeCompare(b.arch)||a.name.localeCompare(b.name)
  }[SORT]||((a,b)=>a.name.localeCompare(b.name));
  list=list.slice().sort(by);
  const bytes=MODELS.reduce((s,m)=>s+m.size,0);
  $('#libinfo').textContent=MODELS.length+' models · '+gib(bytes)+(MMP.length?' · '+MMP.length+' mmproj':'');
  if($('#nb-models'))$('#nb-models').textContent=String(MODELS.length);
  if(MODELS[0]&&MODELS[0].fit){
    const f=MODELS[0].fit;
    $('#vramchip').textContent=f.budget_source+': '+((f.usable_mb||f.budget_mb)/1024).toFixed(1)+' GB usable';
  }
  if(!list.length){
    $('#modellist').innerHTML='<div class="empty"><b>'+(MODELS.length?'No model matches this filter':'No GGUF models found')+'</b>'
      +(MODELS.length?'Clear the filter or press Rescan.':'Add files under a configured model dir in Settings, or use the Downloads tab.')+'</div>';
    return;
  }
  $('#modellist').innerHTML=list.map(m=>modelRow(m,MODELS.indexOf(m))+shardListHtml(m)).join('');
}
$('#msearch').addEventListener('input',renderModels);
$('#msort').addEventListener('change',e=>{SORT=e.target.value;renderModels()});
$$('#mfilter button').forEach(b=>b.addEventListener('click',()=>{
  $$('#mfilter button').forEach(x=>x.classList.toggle('on',x===b));FILTER=b.dataset.f;renderModels()}));
$('#rescan').addEventListener('click',async()=>{
  const b=$('#rescan');b.disabled=true;
  try{await loadModels();toast('Library rescanned — '+MODELS.length+' models','ok',2200)}
  catch(e){toast('Scan failed: '+e.message,'err')}
  b.disabled=false;
});
$('#modellist').addEventListener('click',async e=>{
  const shr=e.target.closest('.shrow');
  if(shr)return copy(shr.dataset.shardpath,'Shard path');
  const b=e.target.closest('[data-act]');if(!b)return;
  const row=b.closest('.mrow');const path=row.dataset.path;
  const m=MODELS.find(x=>x.path===path);
  if(b.dataset.act==='shards'){
    SHX.has(path)?SHX.delete(path):SHX.add(path);
    renderModels();return;
  }
  if(b.dataset.act==='pin'){
    try{const r=await post('/api/models/pin',{path,pinned:!(m&&m.pinned)});
      if(m)m.pinned=r.pinned;renderModels();}catch(err){toast('Pin failed: '+err.message,'err')}
    return;
  }
  if(b.dataset.act==='copy')return copy(path,'Path');
  if(b.dataset.act==='tune'){if(m)openLaunchModal(m);return;}
  if(b.dataset.act==='del'){
    const ns=row.dataset.shards;
    const what=ns?('<b>'+ns+' shard files</b> of'):('the file');
    if(!await confirmDlg('Delete model',what+' <b>'+esc(row.dataset.name)+'</b> ('+esc(row.dataset.size)+')<br><code>'
      +esc(path)+(ns?'<br><span class="hint">…and '+(ns-1)+' more shards of this pack</span>':'')+'</code><br><br>This permanently removes '+(ns?'them all':'it')+' from disk.','Delete',true))return;
    b.disabled=true;
    try{const d=await post('/api/models/delete',{path});
      toast('Deleted · '+d.freed_h+' freed','ok');await loadModels()}
    catch(err){toast('Delete failed: '+err.message,'err');b.disabled=false}
    return;
  }
  const sel=row.querySelector('[data-preset]');
  const saved=(m&&m.saved_profile)||{};
  const body=Object.assign({},saved,{model:path,preset:sel?sel.value:(saved.preset||'auto')});
  b.disabled=true;const old=b.textContent;b.textContent='Starting…';
  try{await launchWithConflictRetry(body,row.dataset.name);
    toast('Loading '+row.dataset.name+'…','ok');await pollStatus(true);await loadModels()}
  catch(err){if(!err.cancelled)toast('Start failed: '+err.message,'err',12000)}
  b.disabled=false;b.textContent=old;
});

/* ---------- Launch & Config Optimizer Modal ---------- */
let LD_MODEL=null,LD_TIMER=null;
function getLaunchForm(){
  return {
    model:LD_MODEL?LD_MODEL.path:'',
    preset:$('#ld-preset').value,
    ctx:Number($('#ld-ctx').value)||16384,
    ngl:Number($('#ld-ngl').value),
    threads:Number($('#ld-threads').value)||0,
    fa:$('#ld-fa').value,
    ctk:$('#ld-ctk').value,
    ctv:$('#ld-ctv').value,
    parallel:Number($('#ld-parallel').value)||1,
    batch:Number($('#ld-batch').value)||2048,
    ubatch:Number($('#ld-ubatch').value)||512,
    ncmoe:Number($('#ld-ncmoe').value)||0,
    mlock:$('#ld-mlock').checked,
    no_mmap:$('#ld-nommap').checked,
    draft:$('#ld-draft').value.trim(),
    draft_max:Number($('#ld-draftmax').value)||16,
    draft_min:Number($('#ld-draftmin').value)||0,
    ot:$('#ld-ot').value.trim(),
    tensor_split:$('#ld-tsplit').value.trim(),
    tbatch:Number($('#ld-tbatch').value)||null,
    keep:Number($('#ld-keep').value)||null,
    jinja:$('#ld-jinja').value,
    extra_args:$('#ld-extra').value.trim(),
    rpc:!$('#ld-rpc-field').classList.contains('hide')&&$('#ld-rpc').checked,
    save_profile:true
  };
}
function applyLaunchForm(p){
  const maxBlocks=(LD_MODEL&&LD_MODEL.blocks)||99;
  $('#ld-ngl').max=Math.max(99,maxBlocks);
  $('#ld-preset').value=p.preset||'auto';
  const ctx=p.ctx||DEF_CTX||16384;
  $('#ld-ctx').value=ctx;$('#ld-ctx-val').textContent=n0(ctx);
  const ngl=p.ngl!=null&&p.ngl>=0?p.ngl:99;
  $('#ld-ngl').value=ngl;$('#ld-ngl-val').textContent=ngl>=99?'99 (all)':String(ngl);
  $('#ld-threads').value=p.threads||0;
  $('#ld-fa').value=p.fa||'auto';
  $('#ld-ctk').value=p.ctk||'f16';
  $('#ld-ctv').value=p.ctv||'f16';
  $('#ld-parallel').value=String(p.parallel||1);
  $('#ld-batch').value=p.batch||2048;
  $('#ld-ubatch').value=p.ubatch||512;
  $('#ld-ncmoe').value=p.ncmoe||0;
  $('#ld-mlock').checked=!!p.mlock;
  $('#ld-nommap').checked=!!p.no_mmap;
  $('#ld-draft').value=p.draft||'';
  $('#ld-draftmax').value=p.draft_max||16;
  $('#ld-draftmin').value=p.draft_min||0;
  $('#ld-ot').value=p.ot||'';
  $('#ld-tsplit').value=p.tensor_split||'';
  $('#ld-tbatch').value=p.tbatch||0;
  $('#ld-keep').value=p.keep||0;
  $('#ld-jinja').value=p.jinja||'on';
  $('#ld-extra').value=p.extra_args||'';
  $('#ld-ncmoe-wrap').classList.toggle('hide',!(LD_MODEL&&LD_MODEL.moe));
  $('#ld-draft-wrap').classList.toggle('hide',!CAPS.draft);
  $('#ld-draftmax-wrap').classList.toggle('hide',!CAPS.draft);
}
let LD_SEQ=0;
async function updateLaunchPreview(){
  if(!LD_MODEL)return;
  const f=getLaunchForm();
  $('#ld-ctx-val').textContent=n0(f.ctx);
  $('#ld-ngl-val').textContent=f.ngl>=99?'99 (all)':String(f.ngl);
  const seq=++LD_SEQ;  // slider drags fire many requests; only the newest may paint
  try{
    const r=await post('/api/models/fit',f);
    if(seq!==LD_SEQ)return;
    const fit=r.fit||{};
    const tone=fit.status==='fit'?'ok':fit.status==='tight'?'warn':'err';
    const b=$('#ld-fit-badge');
    b.className='tag '+tone;
    b.textContent=fit.label+' · '+n0(fit.vram_used_mb)+' / '+n0(fit.usable_mb||fit.budget_mb)+' MB ('+fit.pct+'%)';
    const tot=Math.max(1,fit.usable_mb||fit.budget_mb||1);
    const wPct=Math.min(100,Math.round(100*(fit.weights_vram_mb||0)/tot));
    const kvPct=Math.min(100-wPct,Math.round(100*(fit.kv_vram_mb||0)/tot));
    const cPct=Math.min(100-wPct-kvPct,Math.round(100*(fit.compute_mb||0)/tot));
    const m=$('#ld-fit-meter');
    m.className='meter '+(tone==='ok'?'':tone);
    m.innerHTML='<i style="width:'+wPct+'%"></i><i class="kv" style="width:'+kvPct+'%"></i><i class="cmp" style="width:'+cPct+'%"></i>';
    $('#ld-fit-breakdown').innerHTML=[
      '<span class="tag">Weights VRAM: <b>'+n0(fit.weights_vram_mb)+' MB</b></span>',
      '<span class="tag warn">KV Cache ('+esc(f.ctk)+'/'+esc(f.ctv)+'): <b>'+n0(fit.kv_vram_mb)+' MB</b></span>',
      '<span class="tag ok">Compute: <b>'+n0(fit.compute_mb)+' MB</b></span>',
      fit.ram_offload_mb>0?'<span class="tag mut">CPU/RAM offload: <b>'+n0(fit.ram_offload_mb)+' MB</b></span>':''
    ].filter(Boolean).join('');
    $('#ld-cmd').textContent=r.cmd||'';
  }catch(e){
    if(seq!==LD_SEQ)return;
    const b=$('#ld-fit-badge');
    b.className='tag err';b.textContent='estimate failed: '+e.message;
  }
}
// Per-model draft of the launch form, so closing the dialog (Esc, Cancel, a stray tap)
// does not throw away edits; cleared once the launch is accepted.
const ldDraftKey=p=>'ic.ld.'+p;
function saveLaunchDraft(){
  if(!LD_MODEL)return;
  try{sessionStorage.setItem(ldDraftKey(LD_MODEL.path),JSON.stringify(getLaunchForm()))}catch(_){}
}
function loadLaunchDraft(p){
  try{const v=sessionStorage.getItem(ldDraftKey(p));return v?JSON.parse(v):null}catch(_){return null}
}
function clearLaunchDraft(p){try{sessionStorage.removeItem(ldDraftKey(p))}catch(_){}}
function schedLaunchPreview(){
  saveLaunchDraft();
  if(LD_TIMER)clearTimeout(LD_TIMER);
  LD_TIMER=setTimeout(updateLaunchPreview,90);
}
function openLaunchModal(m){
  LD_MODEL=m;
  $('#ld-title').textContent='Tune & Launch — '+m.name;
  $('#ld-opt-notes').innerHTML='<span class="hint">Choose an optimization target above to auto-calculate flags for this '+(m.arch&&m.arch!=='?'?esc(m.arch)+' ':'')+'('+esc(m.size_h)+') model.</span>';
  $$('#ld-opt-btns button').forEach(b=>b.classList.remove('on'));
  const draft=loadLaunchDraft(m.path);
  const base=draft||m.saved_profile||{preset:'auto',ctx:DEF_CTX,ngl:99,fa:'auto',ctk:'f16',ctv:'f16',parallel:1,batch:2048,ubatch:512};
  applyLaunchForm(base);
  if(draft)$('#ld-opt-notes').innerHTML='<span class="tag acc">Restored your unsaved edits</span> <button type="button" class="btn xs" id="ld-discard">Discard edits</button>';
  const dir=m.path.replace(/\/[^/]+$/,'/');
  const cands=MODELS.filter(x=>x.path.startsWith(dir)&&x.path!==m.path
              &&/mtp|draft/i.test(x.name)&&!/mmproj/i.test(x.name));
  $('#draftlist').innerHTML=cands.map(x=>'<option value="'+esc(x.path)+'">'+esc(x.name)+'</option>').join('');
  if(!$('#ld-draft').value&&CAPS.draft&&cands.length)$('#ld-draft').value=cands[0].path;
  $('#launchdlg').showModal();
  updateLaunchPreview();
}
$$('#launchdlg input, #launchdlg select').forEach(el=>el.addEventListener('input',schedLaunchPreview));
$$('#launchdlg [data-ctx]').forEach(b=>b.addEventListener('click',()=>{
  $('#ld-ctx').value=b.dataset.ctx;schedLaunchPreview();
}));
/* ---------- load guards: confirm replacing a running model, stop-and-retry on VRAM conflicts ---------- */
const CONFLICT_STOPS=[
  [/stop maya first/i,'Maya','/api/maya/stop'],
  [/stop avalon( first)?/i,'Avalon','/api/avalon/stop'],
  [/stop strata first/i,'Strata','/api/strata/stop'],
  [/stop the llama\.cpp server first/i,'the llama.cpp server','/api/server/stop'],
];
function cancelled(){const e=new Error('cancelled');e.cancelled=true;return e}
async function withConflictRetry(run){
  try{return await run()}
  catch(e){
    const c=CONFLICT_STOPS.find(x=>x[0].test(e.message||''));
    if(!c)throw e;
    if(!await confirmDlg('GPU in use',esc(e.message)+'<br><br>Stop '+esc(c[1])+' and retry?','Stop '+c[1]+' & retry',true))throw cancelled();
    USER_STOP_AT=Date.now();
    try{await post(c[2],{})}catch(e2){throw new Error('could not stop '+c[1]+': '+e2.message)}
    await new Promise(r=>setTimeout(r,1500));  // let the engine release VRAM before retrying
    return await run();
  }
}
async function launchWithConflictRetry(body,name){
  if(ACTIVE&&ACTIVE.model&&ACTIVE.model!==body.model){
    const up=ACTIVE.uptime?' (up '+fmtUp(ACTIVE.uptime)+')':'';
    if(!await confirmDlg('Replace running model','Unload <b>'+esc(ACTIVE.alias||ACTIVE.model)+'</b>'+esc(up)
      +' and load <b>'+esc(name||String(body.model).split('/').pop())+'</b>?<br><br>Requests in flight on the current model are interrupted.','Unload & load',true))throw cancelled();
  }
  return withConflictRetry(()=>post('/api/server/start',body));
}
$$('#ld-opt-btns button').forEach(b=>b.addEventListener('click',async()=>{
  if(!LD_MODEL)return;
  $$('#ld-opt-btns button').forEach(x=>x.classList.toggle('on',x===b));
  try{
    const r=await post('/api/models/optimize',{path:LD_MODEL.path,target:b.dataset.opt});
    applyLaunchForm(r.recommended||{});saveLaunchDraft();
    $('#ld-opt-notes').innerHTML=(r.notes||[]).map(n=>'<span class="tag acc">'+esc(n)+'</span>').join('');
    $('#ld-cmd').textContent=r.cmd||'';
    updateLaunchPreview();
  }catch(e){toast('Optimize failed: '+e.message,'err')}
}));
$('#ld-copycmd').addEventListener('click',()=>copy($('#ld-cmd').textContent,'CLI command'));
$('#ld-opt-notes').addEventListener('click',e=>{
  if(!e.target.closest('#ld-discard')||!LD_MODEL)return;
  const m=LD_MODEL;clearLaunchDraft(m.path);openLaunchModal(m);
});
$('#ld-launch').addEventListener('click',async()=>{
  if(!LD_MODEL)return;
  const btn=$('#ld-launch');btn.disabled=true;btn.textContent='Launching…';
  try{
    await launchWithConflictRetry(getLaunchForm(),LD_MODEL.name);
    clearLaunchDraft(LD_MODEL.path);
    $('#launchdlg').close();
    toast('Launching '+LD_MODEL.name+'…','ok');
    await pollStatus(true);await loadModels();
  }catch(e){if(!e.cancelled)toast('Launch failed: '+e.message,'err',10000)}
  btn.disabled=false;btn.textContent='Save & Launch';
});
$('#srvtune').addEventListener('click',()=>{
  const m=ACTIVE&&MODELS.find(x=>x.path===ACTIVE.model);
  if(m)openLaunchModal(m);
  else if(MODELS[0])openLaunchModal(MODELS[0]);
  else toast('No models in library','warn');
});

/* ============================== model server host (0.0.0.0 toggle) ============================== */
let MODEL_HOST_STATE={host:'127.0.0.1',lan:false,ip:'127.0.0.1',needs_restart:[],running:{}};
function drawModelHost(){
  const on=!!MODEL_HOST_STATE.lan;
  const host=MODEL_HOST_STATE.host||'127.0.0.1';
  const ip=MODEL_HOST_STATE.ip||'127.0.0.1';
  const tip=on
    ?('llama.cpp, Avalon and Strata bind 0.0.0.0 (LAN: '+ip+'). Click to go back to 127.0.0.1 (this machine only).')
    :'llama.cpp, Avalon and Strata bind 127.0.0.1 (this machine only). Click to bind 0.0.0.0 (LAN/tailnet).';
  for(const [id,wrap] of [['#hdrhost','#hdrhostwrap'],['#srvhost','#srvhostwrap'],['#stratahost','#stratahostwrap']]){
    const inp=$(id),w=$(wrap);
    if(inp)inp.checked=on;
    if(w){w.classList.toggle('on',on);w.title=tip;}
  }
  const setInp=$('#set-modelhost'),setWrap=$('#sethostwrap'),setHint=$('#set-modelhost-hint');
  if(setInp){setInp.checked=on;}
  if(setWrap){setWrap.classList.toggle('on',on);}
  if(setHint){
    setHint.textContent=on
      ?('Binds 0.0.0.0 · reachable on LAN at '+ip)
      :'Binds 127.0.0.1 (this machine only)';
  }
  const stDef=$('#st-access-def');
  if(stDef)stDef.textContent=on?'default (0.0.0.0 / lan)':'default (127.0.0.1 / local)';
  const note=$('#srvhostnote');
  if(note){
    const runningHost=ACTIVE&&ACTIVE.host?ACTIVE.host:null;
    const mismatch=!!(ACTIVE&&ACTIVE.port!==((AV&&AV.port)||8086)&&runningHost&&runningHost!==host);
    if(mismatch){
      note.innerHTML='<span class="tag warn">running on '+esc(runningHost)+' · restart to bind '+esc(host)+'</span> '
        +'<button type="button" class="btn xs primary" id="srvhostrestart">Restart now</button>';
    }else if(on){
      const port=(ACTIVE&&ACTIVE.port)||'port';
      note.textContent=ip&&ip!=='127.0.0.1'
        ?('Binds 0.0.0.0 · LAN http://'+ip+':'+port+'/v1')
        :'Binds 0.0.0.0 (all interfaces)';
    }else{
      note.textContent='Binds 127.0.0.1 (this machine only)';
    }
  }
  if(typeof stPreview==='function'&&$('#st-cmd'))stPreview();
}
async function loadModelHost(){
  try{
    MODEL_HOST_STATE=await api('/api/server/host');
    drawModelHost();
  }catch(e){}
}
async function restartMismatchedServers(){
  const btn=$('#srvhostrestart');
  if(btn){btn.disabled=true;btn.textContent='Restarting…';}
  try{
    const r=await post('/api/server/host',{host:MODEL_HOST_STATE.host,restart:true});
    MODEL_HOST_STATE=r;
    const errs=r.restart_errors||{};
    const errKeys=Object.keys(errs);
    if(r.restarted&&r.restarted.length){
      toast('Restarted '+r.restarted.join(' & ')+' on '+r.host,'ok',4500);
    }
    if(errKeys.length){
      toast('Restart error ('+errKeys.map(k=>k+': '+errs[k]).join('; ')+')','err',9000);
    }
    drawModelHost();
    await Promise.all([pollStatus(true),loadAvalonAccess(),loadAvalon()]);
  }catch(e){
    toast('Restart failed: '+e.message,'err',8000);
    if(btn){btn.disabled=false;btn.textContent='Restart now';}
  }
}
async function toggleModelHost(on){
  const inputs=['#hdrhost','#srvhost','#stratahost'].map(id=>$(id)).filter(Boolean);
  inputs.forEach(i=>i.disabled=true);
  try{
    const r=await post('/api/server/host',{lan:!!on,restart:false});
    MODEL_HOST_STATE=r;
    drawModelHost();
    await Promise.all([loadAvalonAccess(),loadAvalon(),pollStatus(true)]);
    if($('#launchdlg')&&$('#launchdlg').open)updateLaunchPreview();
    const need=r.needs_restart||[];
    if(need.length){
      const ok=await confirmDlg(
        'Apply bind host to running server?',
        'Saved: model servers will bind <b>'+esc(r.host)+'</b>'
          +(r.lan&&r.ip&&r.ip!=='127.0.0.1'?' (LAN: <code>'+esc(r.ip)+'</code>)':'')
          +'.<br><br>Restart running <b>'+esc(need.join(' & '))+'</b> now to apply immediately? (Cancel to apply on next launch.)',
        'Restart now',false);
      if(ok){await restartMismatchedServers();}
      else{toast('Saved ('+r.host+'). Restart the running server to apply.','warn',5000);}
    }else if(r.running&&r.running.strata&&r.running.strata.running){
      toast('Model servers set to '+r.host+'. Relaunch Strata to apply.','ok',5000);
    }else{
      toast(r.lan
        ?('Model servers set to 0.0.0.0'+(r.ip&&r.ip!=='127.0.0.1'?' (LAN: '+r.ip+')':''))
        :'Model servers set to 127.0.0.1 (this machine only)','ok',3500);
    }
  }catch(e){
    toast('Failed to update host: '+e.message,'err',8000);
    drawModelHost();
  }
  inputs.forEach(i=>i.disabled=false);
}
for(const id of ['#hdrhost','#srvhost','#stratahost']){
  const el=$(id);
  if(el)el.addEventListener('change',e=>toggleModelHost(e.target.checked));
}
$('#srvhostnote').addEventListener('click',e=>{
  if(e.target.closest('#srvhostrestart'))restartMismatchedServers();
});

/* ============================== server status, telemetry & bench ============================== */
let lastRunModel=null,wasLoading=false,TELE=null;
function chatTarget(){
  if(window.RC_TARGET)return window.RC_TARGET;   // F4: a remote host picked in the Chat/Remote tab
  const ap=(AV&&AV.port)||8086;
  if(ACTIVE&&ACTIVE.ready&&ACTIVE.port!==ap)return{alias:ACTIVE.alias,port:ACTIVE.port,src:'panel'};
  if(AV&&AV.running&&AV.state==='ready')return{alias:AV.model||'qwen3.8-flash-next',port:ap,src:'avalon'};
  if(ACTIVE&&ACTIVE.ready&&ACTIVE.port===ap)return{alias:'qwen3.8-flash-next',port:ap,src:'avalon'};
  if(STRATA&&STRATA.running&&STRATA.health==='ready'&&STRATA.port)return{alias:STRATA.model||'strata',port:STRATA.port,src:'strata'};
  if(MAYA&&MAYA.running&&MAYA.state==='ready'&&MAYA.port)return{alias:MAYA.alias||MAYA.model_name||'maya',port:MAYA.port,src:'maya'};
  return null;
}
let PANEL_FAILS=0;
function panelReachable(ok){
  if(ok){
    if(PANEL_FAILS>=2)document.body.classList.remove('stale');
    PANEL_FAILS=0;return;
  }
  PANEL_FAILS++;
  if(PANEL_FAILS>=2){
    document.body.classList.add('stale');
    $('#hdrstatus').className='pill err';
    $('#hdrtext').textContent='panel unreachable · retrying';
    document.title='⚠ Panel unreachable — Inference Console';
  }
}
function drawHeader(){
  if(PANEL_FAILS>=2)return;   // keep the unreachable state until a status poll succeeds
  const p=$('#hdrstatus'),t=$('#hdrtext');
  const ct=chatTarget();
  if(ct){
    p.className='pill ok';
    t.textContent=ct.alias+' · :'+ct.port+(ct.src==='avalon'?' · avalon':ct.src==='strata'?' · strata':ct.src==='maya'?' · maya':'');
    document.title='● '+ct.alias+' — Inference Console';
  }else if(ACTIVE){
    p.className='pill warn';
    t.textContent=ACTIVE.alias+' · loading…';
    document.title='◌ Loading '+ACTIVE.alias+' — Inference Console';
  }else if(AV&&AV.running){
    p.className='pill warn';
    t.textContent='avalon · loading…';
    document.title='◌ Loading Avalon — Inference Console';
  }else if(STRATA&&STRATA.running){
    p.className='pill warn';
    t.textContent='strata · loading…';
    document.title='◌ Loading Strata — Inference Console';
  }else if(MAYA&&MAYA.running){
    p.className='pill warn';
    t.textContent=(MAYA.model_name||'maya')+' · loading…';
    document.title='◌ Loading Maya — Inference Console';
  }else{
    p.className='pill';
    t.textContent='no server running';
    document.title='Inference Console — Local Inference Manager';
  }
  const setDot=(id,st)=>{const d=$(id);if(d)d.className='ndot'+(st==='ok'?' ok':st==='warn'?' warn':'');};
  const ap=(AV&&AV.port)||8086;
  setDot('#nd-server',(ACTIVE&&ACTIVE.port!==ap)?(ACTIVE.ready?'ok':'warn'):'');
  setDot('#nd-avalon',(AV&&AV.running)?(AV.state==='ready'?'ok':'warn'):(ACTIVE&&ACTIVE.port===ap?(ACTIVE.ready?'ok':'warn'):''));
  setDot('#nd-strata',(STRATA&&STRATA.running)?(STRATA.health==='ready'?'ok':'warn'):'');
  setDot('#nd-maya',(MAYA&&MAYA.running)?(MAYA.state==='ready'?'ok':'warn'):'');
  const idleChip=$('#hdridle'),srvIdle=$('#srvidlechip');
  if(ACTIVE&&ACTIVE.ready&&ACTIVE.idle_unload_min>0&&ACTIVE.idle_remaining_s!=null){
    const txt='idle unload '+fmtUp(ACTIVE.idle_remaining_s);
    idleChip.textContent=txt;idleChip.classList.remove('hide');
    srvIdle.textContent=txt;srvIdle.classList.remove('hide');
  }else{
    idleChip.classList.add('hide');srvIdle.classList.add('hide');
  }
}
let PREV_SRV=null,LAST_EXIT_TS=null,LAST_EXIT_SEEDED=false,USER_STOP_AT=0;
function exitHeadline(le){
  const tail=(le.tail||[]).map(String).filter(l=>l.trim());
  return tail.find(l=>/error|fail|abort|out of memory|oom|invalid|cannot|unable/i.test(l))||tail[0]||'';
}
function noteLastExit(st,prevSrv){
  const le=st.last_exit;
  const ts=le&&typeof le==='object'?le.ts:null;
  if(!LAST_EXIT_SEEDED){LAST_EXIT_SEEDED=true;LAST_EXIT_TS=ts;return;}  // old exits are not news
  if(ts==null||ts===LAST_EXIT_TS)return;
  LAST_EXIT_TS=ts;
  if(st.running||!(prevSrv==='loading'||prevSrv==='ready'))return;
  // A stop we asked for is not a crash: clean exit, SIGTERM from the panel, or a recent Stop click.
  if(le.rc===0||le.rc===-15||le.rc===143||Date.now()-USER_STOP_AT<20000)return;
  const name=String(le.model||'').split('/').pop();
  const line=exitHeadline(le);
  toast('llama-server '+(prevSrv==='loading'?'crashed while loading':'exited')+' (rc '+le.rc+')'
    +(name?' · '+name:'')+(line?': '+line.slice(0,220):''),'err',0,
    {sticky:true,actions:[{label:'Open log',run:()=>setTab('server')}].concat(typeof lgCrashActions==='function'?lgCrashActions(le.model):[])});
}
function lastExitHtml(le){
  if(!le||typeof le!=='object'||le.ts==null)return '';
  const tail=(le.tail||[]).map(String);
  return '<details style="margin-top:8px;width:100%"><summary class="hint">Last exit · rc '+esc(le.rc)
    +(le.model?' · '+esc(String(le.model).split('/').pop()):'')+' · '+esc(ago(le.ts))+'</summary>'
    +(tail.length?'<pre class="log" style="max-height:200px">'+tail.map(esc).join('\n')+'</pre>':'')+'</details>';
}
function pollStatus(force){
  return api('/api/server/status').then(st=>{
    panelReachable(true);
    const prevSrv=PREV_SRV;
    PREV_SRV=st.running?(st.ready?'ready':'loading'):'stopped';
    noteLastExit(st,prevSrv);
    const nowLoading=!!(st.running&&!st.ready);
    if(wasLoading&&st.running&&st.ready){
      playReadyChime();
      toast('Model ready: '+st.alias+' on :'+st.port,'ok',4500);
    }
    wasLoading=nowLoading;
    ACTIVE=st.running?st:null;
    const chip=$('#srvchip');
    chip.textContent=st.running?(st.ready?'running · ready':'running · loading'):'stopped';
    chip.className='tag '+(st.running?(st.ready?'ok':'warn'):'mut');
    if(st.configured_host&&st.configured_host!==MODEL_HOST_STATE.host){
      MODEL_HOST_STATE.host=st.configured_host;
      MODEL_HOST_STATE.lan=st.configured_host==='0.0.0.0';
    }
    if(st.running){
      const bindHost=st.host||'127.0.0.1';
      const lanUrl=(bindHost==='0.0.0.0'&&MODEL_HOST_STATE.ip&&MODEL_HOST_STATE.ip!=='127.0.0.1')
        ?('http://'+MODEL_HOST_STATE.ip+':'+st.port+'/v1'):'';
      $('#srvdetail').innerHTML=[
        ['alias',st.alias],['pid',st.pid],['host',bindHost],['port',':'+st.port],['preset',st.preset],
        ['uptime',fmtUp(st.uptime)],st.adopted?['source','adopted']:null]
        .filter(Boolean).map(kv=>'<span class="tag'+(kv[0]==='host'&&kv[1]==='0.0.0.0'?' ok':'')+'">'+esc(kv[0])+' <b>'+esc(kv[1])+'</b></span>').join('')
        +'<button class="btn xs" data-copy="http://127.0.0.1:'+st.port+'/v1">Copy base URL</button>'+proxyCopyBtn()
        +(lanUrl?'<span class="tag ok">LAN · '+esc(lanUrl)+'</span><button class="btn xs" data-copy="'+esc(lanUrl)+'">Copy LAN URL</button>':'');
      if(st.cmd){$('#srvcmdwrap').classList.remove('hide');$('#srvcmd').textContent=st.cmd;}
      else $('#srvcmdwrap').classList.add('hide');
      $('#srvstop').disabled=false;$('#agentsbtn').disabled=false;
    }else{
      $('#srvdetail').innerHTML='<button class="btn primary" data-goto="models">Pick a model to launch…</button> <span class="hint">or press ⌘K anywhere</span>'
        +lastExitHtml(st.last_exit);
      $('#srvcmdwrap').classList.add('hide');
      $('#srvstop').disabled=true;$('#agentsbtn').disabled=true;
    }
    drawModelHost();
    const now=ACTIVE?ACTIVE.model:null;
    if(force||now!==lastRunModel){lastRunModel=now;renderModels()}
    drawHeader();drawChatTarget();
  },()=>panelReachable(false)).catch(()=>{});
}
$('#srvdetail').addEventListener('click',e=>{const b=e.target.closest('[data-copy]');if(b)return copy(b.dataset.copy,'Base URL');
  const g=e.target.closest('[data-goto]');if(g)setTab(g.dataset.goto)});
$('#srvcopycmd').addEventListener('click',()=>copy($('#srvcmd').textContent,'Launch command'));
$('#srvstop').addEventListener('click',async()=>{
  if(!await confirmDlg('Stop server','Stop the loaded model? Running requests will be interrupted.','Stop',true))return;
  $('#srvstop').disabled=true;USER_STOP_AT=Date.now();
  try{await post('/api/server/stop');toast('Server stopped','ok')}catch(e){toast('Stop failed: '+e.message,'err')}
  pollStatus(true);$('#srvstop').disabled=false;
});

async function pollTelemetry(){
  try{
    const t=await api('/api/server/telemetry');TELE=t;
    const hdrTps=$('#hdrtps'),hdrKv=$('#hdrkv');
    if(t.running){
      if(t.gen_tps){hdrTps.textContent=t.gen_tps+' tok/s';hdrTps.classList.remove('hide');}
      else hdrTps.classList.add('hide');
      if(t.kv_max){hdrKv.textContent='KV '+t.kv_pct+'%';hdrKv.classList.remove('hide');}
      else hdrKv.classList.add('hide');
    }else{
      hdrTps.classList.add('hide');hdrKv.classList.add('hide');
    }
    $('#t-gen-tps').textContent=t.gen_tps!=null?t.gen_tps:'—';
    $('#t-gen-src').textContent=t.slots_busy>0?'generating':(t.running?'ready':'offline');
    $('#t-gen-src').className='tag '+(t.slots_busy>0?'ok':(t.running?'acc':'mut'));
    $('#t-gen-sub').textContent=t.tokens_predicted_total?n0(t.tokens_predicted_total)+' total generated tokens':'Waiting for requests';
    $('#t-pp-tps').textContent=t.prompt_tps!=null?t.prompt_tps:'—';
    $('#t-kv-pct').textContent=(t.kv_pct||0)+'%';
    $('#t-kv-used').textContent=n0(t.kv_used||0);
    $('#t-kv-max').textContent=n0(t.kv_max||0);
    const kvm=$('#t-kv-meter');
    kvm.className='meter '+lvlCls(t.kv_pct||0);
    kvm.innerHTML='<i style="width:'+Math.min(100,t.kv_pct||0)+'%"></i>';
    $('#t-slot-badge').textContent=(t.slots_busy||0)+' / '+(t.slots_total||0);
    $('#t-slot-busy').textContent=t.slots_busy||0;
    $('#t-slot-pills').innerHTML=(t.slots||[]).map(s=>
      '<span class="tag '+(s.busy?'ok':'mut')+'">#'+s.id+' '+(s.busy?'busy':'idle')+(s.n_past?' ('+n0(s.n_past)+' tok)':'')+'</span>'
    ).join('')||'<span class="hint">no active slots</span>';
  }catch(e){}
}

async function loadBenchmarks(){
  try{
    const list=await api('/api/benchmarks');
    if(!list.length){
      $('#benchtable').innerHTML='<div class="empty"><b>No benchmark runs recorded yet</b>Start any model (or Avalon) and click <strong>Run benchmark</strong> above to measure prompt eval tok/s, generation tok/s, time to first token, and VRAM usage.</div>';
      return;
    }
    const maxTps=Math.max(1,...list.map(b=>b.gen_tps||0));
    $('#benchtable').innerHTML='<div class="tbl-wrap"><table class="tbl"><thead><tr>'
      +'<th>Model</th><th>Preset</th><th>Gen speed</th><th>Prompt eval</th><th>TTFT</th><th>Tokens</th><th>VRAM</th><th>When</th>'
      +'</tr></thead><tbody>'+list.map(b=>{
        const w=Math.max(4,Math.round(100*(b.gen_tps||0)/maxTps));
        return '<tr>'
          +'<td><b>'+esc(b.model)+'</b></td>'
          +'<td><span class="tag mut">'+esc(b.preset||'—')+'</span></td>'
          +'<td style="min-width:150px"><div style="display:flex;align-items:center;gap:8px"><b style="color:var(--ok)">'+b.gen_tps+' tok/s</b>'
          +'<div class="meter" style="flex:1;margin:0;height:6px"><i style="width:'+w+'%"></i></div></div></td>'
          +'<td>'+(b.prompt_tps!=null?b.prompt_tps+' tok/s':'—')+'</td>'
          +'<td>'+n0(b.ttft_ms)+' ms</td>'
          +'<td>'+n0(b.completion_tokens)+' tok ('+b.total_s+'s)</td>'
          +'<td>'+(b.vram_mb?n0(b.vram_mb)+' MB':'—')+'</td>'
          +'<td class="hint">'+esc(ago(b.ts))+'</td></tr>';
      }).join('')+'</tbody></table></div>';
  }catch(e){}
}
$('#benchrun').addEventListener('click',async()=>{
  const b=$('#benchrun');b.disabled=true;const old=b.textContent;b.textContent='Benchmarking…';
  const t0=Date.now();
  const tm=setInterval(()=>{b.textContent='Benchmarking… '+Math.round((Date.now()-t0)/1000)+'s'},1000);
  try{
    const r=await post('/api/benchmarks/run',{prompt_key:$('#benchprompt').value,max_tokens:Number($('#benchmax').value)||160});
    toast('Benchmark complete: '+r.gen_tps+' tok/s (TTFT '+r.ttft_ms+' ms)','ok',5000);
    await loadBenchmarks();await loadModels();
  }catch(e){toast('Benchmark failed: '+e.message,'err',9000)}
  clearInterval(tm);b.disabled=false;b.textContent=old;
});
$('#benchclear').addEventListener('click',async()=>{
  if(!await confirmDlg('Clear benchmarks','Remove all saved benchmark results?','Clear',true))return;
  try{await api('/api/benchmarks',{method:'DELETE'});loadBenchmarks();loadModels();toast('Benchmark history cleared','ok')}
  catch(e){toast('Failed: '+e.message,'err')}
});

/* ============================== private coding eval ============================== */
let EVALPOLL=null;
let EVAL_PROG=null,TUNE_ST=null,EVAL_CANCEL_OK=true,EVAL_STARTING=false;
function paintEvalStatus(p){
  if(!p)return;
  EVAL_PROG=p;
  // The run button stays disabled (with elapsed time) for as long as the server says a run is live.
  const b=$('#evalrun'),c=$('#evalcancel');
  if(p.running){
    const el=p.started?fmtUp(Math.max(0,Date.now()/1000-p.started)):'';
    b.disabled=true;b.textContent='Running…'+(el?' '+el:'');
    c.classList.toggle('hide',!EVAL_CANCEL_OK);
  }else if(!EVAL_STARTING){
    b.disabled=false;b.textContent='Run task';c.classList.add('hide');c.disabled=false;
  }
  const lines=(p.lines||[]).slice(-4);
  const head=p.running?('running <b>'+esc(p.task)+'</b> — '+esc(p.stage||'')+(p.turn?' (turn '+p.turn+')':'')):'idle';
  $('#evalstatus').innerHTML=head+(lines.length?'<br><span style="opacity:.75">'+lines.map(esc).join('<br>')+'</span>':'');
}
function evalTable(list){
  if(!list.length){
    $('#evaltable').innerHTML='<div class="empty"><b>No eval runs recorded yet</b>Load a model, pick a task, and press <b>Run task</b>. Each run is graded by that task&rsquo;s own verifier command on this machine.</div>';
    return;
  }
  $('#evaltable').innerHTML='<div class="tbl-wrap"><table class="tbl"><thead><tr>'
    +'<th>Task</th><th>Model</th><th>Result</th><th>Turns</th><th>Time</th><th>When</th>'
    +'</tr></thead><tbody>'+list.map(r=>'<tr>'
      +'<td><b>'+esc(r.task)+'</b>'+(r.error?'<br><span class="hint">'+esc(r.error)+'</span>':'')+'</td>'
      +'<td>'+esc(r.model||'—')+'</td>'
      +'<td>'+(r.passed?'<span class="tag ok">pass</span>':'<span class="tag err">fail</span>')+'</td>'
      +'<td>'+(r.turns||0)+'</td>'
      +'<td>'+(r.seconds||0)+'s</td>'
      +'<td class="hint">'+esc(ago(r.ts))+'</td></tr>').join('')+'</tbody></table></div>';
}
async function loadEval(){
  try{
    const d=await api('/api/eval/tasks');
    const sel=$('#evaltask');
    if(!(d.tasks||[]).length){
      sel.innerHTML='<option value="">no tasks manifest</option>';
      evalTable([]);
      $('#evaltable').innerHTML='<div class="empty"><b>No eval tasks found</b>Write a manifest to <code>'+esc(d.manifest||'')+'</code> or set <code>eval_tasks</code> in config.json. See eval_bench.py for the record shape.</div>';
      return;
    }
    const cur=sel.value;
    sel.innerHTML=d.tasks.map(t=>'<option value="'+esc(t.id)+'">'+esc(t.id)+(t.language?' · '+esc(t.language):'')+'</option>').join('');
    if(cur&&d.tasks.some(t=>t.id===cur))sel.value=cur;
    evalTable(d.results||[]);
    paintEvalStatus(d.progress);
    if(d.progress&&d.progress.running)startEvalPoll();
  }catch(e){}
}
function startEvalPoll(){
  if(EVALPOLL)return;
  EVALPOLL=setInterval(async()=>{
    if(document.hidden||INFLIGHT.evalpoll)return;
    INFLIGHT.evalpoll=true;
    try{
      const p=await api('/api/eval/status');
      paintEvalStatus(p);
      if(!p.running){clearInterval(EVALPOLL);EVALPOLL=null;await loadEval();
        const d=await api('/api/eval/results');
        const last=(d||[])[0];
        if(last)toast(last.passed?'Eval passed: '+last.task:'Eval failed: '+last.task,last.passed?'ok':'err',6000);
      }
    }catch(e){clearInterval(EVALPOLL);EVALPOLL=null}
    finally{INFLIGHT.evalpoll=false}
  },1500);
}
$('#evalrun').addEventListener('click',async()=>{
  const b=$('#evalrun');const id=$('#evaltask').value;
  if(!id){toast('No eval task selected','err');return}
  b.disabled=true;b.textContent='Starting…';EVAL_STARTING=true;
  try{
    await post('/api/eval/run',{task_id:id});
    toast('Eval started: '+id,'ok',4000);
    paintEvalStatus({running:true,task:id,started:Date.now()/1000,lines:[]});
    startEvalPoll();
  }catch(e){toast('Eval failed to start: '+e.message,'err',9000);b.disabled=false;b.textContent='Run task'}
  EVAL_STARTING=false;
});
$('#evalcancel').addEventListener('click',async()=>{
  const c=$('#evalcancel');
  if(!await confirmDlg('Cancel eval','Stop the running eval task? Its result is not recorded.','Cancel eval',true))return;
  c.disabled=true;
  try{
    const r=await fetch('/api/eval/cancel',{method:'POST',headers:{'Content-Type':'application/json','X-IC':'1'},body:'{}'});
    if(r.status===401)return authRedirect();
    if(r.status===404||r.status===405){EVAL_CANCEL_OK=false;c.classList.add('hide');
      return toast('This panel version cannot cancel an eval; it stops after its current turn','warn',6000);}
    if(!r.ok)throw new Error(await errText(r));
    toast('Cancelling eval…','ok');
  }catch(e){toast('Cancel failed: '+e.message,'err');c.disabled=false}
});
$('#evalclear').addEventListener('click',async()=>{
  if(!await confirmDlg('Clear eval results','Remove all saved eval results?','Clear',true))return;
  try{await api('/api/eval/results',{method:'DELETE'});loadEval();toast('Eval history cleared','ok')}
  catch(e){toast('Failed: '+e.message,'err')}
});

/* ============================== log viewer ============================== */
// Follow only while the reader is already at the bottom; scrolling up to read pauses it.
function nearBottom(el){return el.scrollHeight-el.scrollTop-el.clientHeight<48}
let LOGTEXT='';
function paintLog(){
  const f=$('#logfilter').value.trim().toLowerCase();
  const lines=LOGTEXT?LOGTEXT.split('\n'):[];
  const shown=lines.filter(l=>!f||l.toLowerCase().includes(f));
  const html=shown.map(l=>{
    const e=esc(l);
    if(/error|failed|exception|abort|refused/i.test(l))return '<span class="e">'+e+'</span>';
    if(/warn|deprecat/i.test(l))return '<span class="w">'+e+'</span>';
    if(/^\s*$/.test(l))return '<span class="g">·</span>';
    return e;
  }).join('\n');
  const p=$('#log');
  if(p.innerHTML!==html){const nb=nearBottom(p);p.innerHTML=html;if($('#logauto').checked&&nb)p.scrollTop=1e9}
  $('#logn').textContent=lines.length?shown.length+' / '+lines.length+' lines':'';
}
async function refreshLog(){
  try{const d=await api('/api/server/log');
    if(d.log!==LOGTEXT){LOGTEXT=d.log;paintLog()}}catch(e){}
}
$('#logfilter').addEventListener('input',paintLog);
$('#logauto').addEventListener('change',()=>{if($('#logauto').checked){const p=$('#log');p.scrollTop=1e9}});
$('#logwrap').addEventListener('change',e=>$('#log').classList.toggle('wrapoff',!e.target.checked));
$('#logcopy').addEventListener('click',()=>copy(LOGTEXT,'Log'));
$('#logsave').addEventListener('click',()=>{
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([LOGTEXT],{type:'text/plain'}));
  a.download='inference-console-'+new Date().toISOString().slice(0,16).replace(/[:T]/g,'-')+'.log';
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),4000)});

/* ============================== vitals ============================== */
const VH={gpu:[],cpu:[],mem:[]};let VIT=null,VT=0;
function pushHist(){
  if(!VIT)return;
  const add=(k,v)=>{if(v==null)return;const a=VH[k];a.push(v);if(a.length>70)a.shift()};
  add('gpu',VIT.gpu?Math.round(100*(VIT.gpu.used_mb||0)/(VIT.gpu.total_mb||1)):null);
  add('cpu',VIT.cpu?VIT.cpu.percent:null);
  add('mem',VIT.mem?Math.round(100*VIT.mem.used_gb/VIT.mem.total_gb):null);
}
function spark(arr){
  if(!arr||arr.length<3)return '<div style="height:26px"></div>';
  const w=100,ht=26,mx=Math.max.apply(null,arr.concat([1]));
  const pts=arr.map((v,i)=>((i/(arr.length-1))*w).toFixed(1)+','+(ht-1.5-(v/mx)*(ht-4)).toFixed(1)).join(' ');
  return '<svg class="spark" viewBox="0 0 '+w+' '+ht+'" preserveAspectRatio="none" aria-hidden="true">'
    +'<polyline points="'+pts+'" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"/></svg>';
}
const lvlCls=p=>p>=90?'err':p>=75?'warn':'';
function card(o){
  const mCls=lvlCls(o.pct||0)||(o.meter||'');
  return '<div class="card" style="margin:0;color:var(--'+(o.tone||'acc')+');'+(o.raw||'')+'">'
    +'<div class="hd" style="margin-bottom:8px"><h2 style="color:var(--on-surface-variant);font-size:13px">'+o.title+'</h2>'
    +'<span class="tag" style="color:inherit">'+o.badge+'</span></div>'
    +'<div class="stat" style="color:var(--on-surface)">'+o.big+'</div>'
    +'<div class="meter '+mCls+'"><i style="width:'+Math.min(100,o.pct||0)+'%"></i></div>'+spark(o.hist)+'</div>';
}
function drawVitals(){
  if(!VIT){$('#vitals').innerHTML='<div class="empty"><b>No vitals yet</b>Sensors unreadable on this host.</div>';return}
  const v=VIT;let out='';
  if(v.gpu){
    const g=v.gpu,pct=Math.round(100*(g.used_mb||0)/(g.total_mb||1)),idle=g.util===0;
    const bits=[g.power_w!=null?g.power_w+' W':null,idle?null:(g.fan_rpm?g.fan_rpm+' RPM':null),
      idle?null:(g.sclk_mhz?g.sclk_mhz+' MHz':null),g.mclk_mhz?g.mclk_mhz+' MHz mem':null].filter(Boolean);
    out+=card({title:'dGPU VRAM'+(g.stale?' · cached':''),tone:idle?'mut':'primary',pct:pct,
      badge:(idle?'idle':(g.temp!=null?g.temp+'°C jct':'')+(g.temp_mem!=null?' · '+g.temp_mem+'°C mem':''))+(g.stale?' · stale':'')+' · '+(g.util||0)+'% util',
      big:n0(g.used_mb)+' <small>/ '+n0(g.total_mb)+' MB</small>',hist:VH.gpu});
    if(bits.length)out+='<div class="card" style="margin:0"><div class="hd" style="margin-bottom:8px"><h2 style="color:var(--on-surface-variant);font-size:13px">GPU clocks &amp; power</h2></div>'
      +'<div class="kvs">'+bits.map(b=>'<span class="tag">'+esc(b)+'</span>').join('')+'</div>'
      +'<p class="hint" style="margin:8px 0 0">Sensors sleep with the card; readings are held until it wakes.</p></div>';
  }
  if(v.mem){const p=Math.round(100*v.mem.used_gb/v.mem.total_gb);
    out+=card({title:'System RAM',tone:'secondary',meter:'sec',pct:p,badge:p+'%',big:v.mem.used_gb+' <small>/ '+v.mem.total_gb+' GB</small>',hist:VH.mem})}
  if(v.cpu){out+=card({title:'CPU Load',tone:'success',meter:'ok',pct:v.cpu.percent,badge:(v.cpu.cores||'?')+' threads',
      big:v.cpu.percent+'%',hist:VH.cpu})}
  Object.keys(v.disk||{}).forEach(k=>{const d=v.disk[k],p=Math.round(100*d.used_gb/d.total_gb);
    out+=card({title:'Disk '+k,tone:'primary',pct:p,badge:(d.free_gb!=null?d.free_gb+' GB free':p+'%'),big:d.used_gb+' <small>/ '+d.total_gb+' GB</small>'})});
  if(!out)out='<div class="empty"><b>No vitals yet</b>Sensors unreadable on this host.</div>';
  $('#vitals').innerHTML=out;
  $('#vupdatetime').textContent='updated '+Math.max(0,Math.round((Date.now()-VT)/1000))+'s ago';
  if(v.gpu&&v.gpu.total_mb){
    const gp=Math.round(100*(v.gpu.used_mb||0)/v.gpu.total_mb);
    $('#rv-mem-lbl').textContent='VRAM';
    $('#rv-mem-val').textContent=(v.gpu.used_mb/1024).toFixed(1)+'/'+(v.gpu.total_mb/1024).toFixed(0)+'G';
    $('#rv-mem-bar').className='meter '+lvlCls(gp);
    $('#rv-mem-bar').innerHTML='<i style="width:'+Math.min(100,gp)+'%"></i>';
  }else if(v.mem&&v.mem.total_gb){
    const mp=Math.round(100*v.mem.used_gb/v.mem.total_gb);
    $('#rv-mem-lbl').textContent='RAM';
    $('#rv-mem-val').textContent=v.mem.used_gb+'/'+v.mem.total_gb+'G';
    $('#rv-mem-bar').className='meter '+lvlCls(mp);
    $('#rv-mem-bar').innerHTML='<i style="width:'+Math.min(100,mp)+'%"></i>';
  }
  if(v.cpu)$('#rv-cpu-val').textContent=v.cpu.percent+'%';
}
async function refreshVitals(){
  try{VIT=await api('/api/vitals');VT=Date.now();pushHist();drawVitals()}catch(e){drawVitals()}
}
$('#vrefresh').addEventListener('click',refreshVitals);

/* ============================== chat ============================== */
let HIST=[],CHATS_CACHE=[],CID=null,BUSY=false,AC=null,PENDING_TRUNC=null,STREAM=null;
const DEF_SYS='You are a helpful local assistant. Be concise.';
$('#sysprompt').value=localStorage.getItem('ic.sys')||DEF_SYS;
function syncSamplingLabels(){
  $('#sp-temp-v').textContent=Number($('#sp-temp').value).toFixed(2);
  $('#sp-topp-v').textContent=Number($('#sp-topp').value).toFixed(2);
  $('#sp-minp-v').textContent=Number($('#sp-minp').value).toFixed(2);
  $('#sp-rep-v').textContent=Number($('#sp-rep').value).toFixed(2);
  const mx=Number($('#sp-max').value)||0;
  $('#sp-max-v').textContent=mx>0?n0(mx)+' tok':'default';
}
['sp-temp','sp-topp','sp-minp','sp-rep','sp-max'].forEach(id=>{
  const saved=localStorage.getItem('ic.'+id);
  if(saved!=null)$('#'+id).value=saved;
  $('#'+id).addEventListener('input',()=>{syncSamplingLabels();localStorage.setItem('ic.'+id,$('#'+id).value)});
});
syncSamplingLabels();
$('#sp-reset').addEventListener('click',()=>{
  $('#sysprompt').value=DEF_SYS;localStorage.setItem('ic.sys',DEF_SYS);
  const defs={'sp-temp':'0.7','sp-topp':'0.95','sp-minp':'0.05','sp-rep':'1.05','sp-max':'0'};
  Object.keys(defs).forEach(k=>{$('#'+k).value=defs[k];localStorage.removeItem('ic.'+k);});
  syncSamplingLabels();toast('Sampling defaults restored','ok',1800);
});
$('#sysbtn').addEventListener('click',()=>{
  const box=$('#sysbox');box.classList.toggle('hide');
  if(box.classList.contains('hide'))localStorage.setItem('ic.sys',$('#sysprompt').value||DEF_SYS);
  else $('#sysprompt').focus();
});
$('#sysprompt').addEventListener('change',()=>localStorage.setItem('ic.sys',$('#sysprompt').value||DEF_SYS));

function drawChatTarget(){
  const ct=chatTarget(),t=$('#chatmodel');
  if(ct){t.className='tag ok';t.textContent=ct.alias+' · :'+ct.port}
  else{t.className='tag warn';t.textContent='no model loaded'}
  $('#sendbtn').disabled=BUSY||!ct;
  $('#chatnote').textContent=ct?'':'Start a model in the Models, Strata, Avalon, or Maya tab to chat.';
}
function md(src){
  const blocks=[];
  let s=String(src||'').replace(/```(\w*)\n?([\s\S]*?)```/g,(m,lang,code)=>{
    const clean=String(code).replace(/\n+$/,'');
    blocks.push('<div class="codewrap"><div class="codebar"><span>'+esc(lang||'code')+'</span>'
      +'<button type="button" class="btn xs" data-copy="'+esc(clean)+'">Copy code</button></div>'
      +'<pre><code>'+esc(clean)+'</code></pre></div>');
    return '\u0000'+(blocks.length-1)+'\u0000';
  });
  s=esc(s);
  s=s.replace(/`([^`\n]+)`/g,'<code>$1</code>');
  s=s.replace(/\*\*([^*\n]+)\*\*/g,'<strong>$1</strong>');
  s=s.replace(/(^|[\s(])\*([^*\n]+)\*/g,'$1<em>$2</em>');
  s=s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  s=s.replace(/^#{1,4}\s+(.+)$/gm,'<div class="md-h">$1</div>');
  s=s.replace(/^(?:[-*]\s+.+(?:\n|$))+/gm,b=>'<ul>'+b.trim().split('\n')
    .map(l=>'<li>'+l.replace(/^[-*]\s+/,'')+'</li>').join('')+'</ul>');
  s=s.replace(/^(?:\d+[.)]\s+.+(?:\n|$))+/gm,b=>'<ol>'+b.trim().split('\n')
    .map(l=>'<li>'+l.replace(/^\d+[.)]\s+/,'')+'</li>').join('')+'</ol>');
  s=s.replace(/\n{2,}/g,'<br><br>').replace(/\n/g,'<br>');
  return s.replace(/\u0000(\d+)\u0000/g,(m,i)=>blocks[+i]);
}
function addMsg(m,idx){
  const d=document.createElement('div');
  d.className='msg '+(m.role==='user'?'u':'a');
  if(idx!=null)d.dataset.idx=idx;
  const body=md(m.content||'');
  const actions=m.role==='user'
    ?'<div class="bar"><button class="btn xs" data-edit="'+(idx!=null?idx:'')+'">Edit &amp; Resubmit</button><button class="btn xs" data-copy="'+esc(m.content)+'">Copy</button></div>'
    :(m.content?'<div class="bar"><button class="btn xs" data-regen="'+(idx!=null?idx:'')+'">Regenerate</button><button class="btn xs" data-copy="'+esc(m.content)+'">Copy</button></div>':'');
  d.innerHTML='<div class="who"><span>'+esc(m.role==='user'?'You':'Assistant')+'</span></div>'
    +(m.reasoning?'<details><summary>Reasoning trace</summary><div class="think">'+esc(m.reasoning)+'</div></details>':'')
    +'<div class="ans">'+(body||'<span class="typing">generating response…</span>')+'</div>'
    +actions;
  $('#chat').appendChild(d);
  $('#chat').scrollTop=1e9;
  return d;
}
function redrawThread(){
  $('#chat').innerHTML='';
  if(!HIST.length){emptyThread();return;}
  HIST.forEach((m,i)=>addMsg(m,i));
}
$('#chat').addEventListener('click',async e=>{
  const cp=e.target.closest('[data-copy]');
  if(cp)return copy(cp.dataset.copy,'Copied');
  const ed=e.target.closest('[data-edit]');
  if(ed&&!BUSY){
    const idx=Number(ed.dataset.edit);
    const msg=HIST[idx];if(!msg)return;
    $('#prompt').value=msg.content;autosize();saveDraft();$('#prompt').focus();
    // Only the local view is cut here; the saved chat is truncated when the edit is sent.
    HIST=HIST.slice(0,idx);
    PENDING_TRUNC=CID?{cid:CID,keep:idx}:null;
    redrawThread();
    $('#chatnote').textContent='Editing: sending replaces the rest of this chat. Reopen the chat to cancel.';
    return;
  }
  const rg=e.target.closest('[data-regen]');
  if(rg&&!BUSY){
    let idx=Number(rg.dataset.regen);
    if(isNaN(idx)||idx<0)idx=HIST.length-1;
    let userIdx=idx-1;
    while(userIdx>=0&&HIST[userIdx].role!=='user')userIdx--;
    if(userIdx<0)return;
    const promptText=HIST[userIdx].content;
    HIST=HIST.slice(0,userIdx);
    PENDING_TRUNC=CID?{cid:CID,keep:userIdx}:null;
    redrawThread();
    $('#prompt').value=promptText;
    send();
  }
});
function renderChatList(){
  const q=($('#csearch').value||'').trim().toLowerCase();
  const cs=CHATS_CACHE.filter(c=>!q||(c.title||'').toLowerCase().includes(q));
  const delSvg='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:12px;height:12px"><path d="M18 6L6 18M6 6l12 12"/></svg>';
  const renSvg='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:12px;height:12px"><path d="M12 20h9M16.5 3.5a2.12 2.12 0 013 3L7 19l-4 1 1-4z"/></svg>';
  $('#chatlist').innerHTML=cs.length?cs.map(c=>'<div class="citem'+(c.id===CID?' on':'')+'" data-id="'+c.id+'">'
    +'<span class="t" title="'+esc(c.title)+'">'+esc(c.title||'(untitled)')+'</span>'
    +'<span class="s">'+(c.msgs||0)+' · '+esc(ago(c.updated||c.created))+'</span>'
    +'<button class="btn xs" data-ren="'+c.id+'" data-title="'+esc(c.title||'')+'" title="Rename chat" aria-label="Rename chat">'+renSvg+'</button>'
    +'<button class="btn xs danger" data-del="'+c.id+'" title="Delete chat" aria-label="Delete chat">'+delSvg+'</button></div>').join('')
    :'<span class="hint">'+(CHATS_CACHE.length?'No matching chats.':'No chats yet — start one below.')+'</span>';
}
async function loadChatList(){
  try{CHATS_CACHE=await api('/api/chats');renderChatList();}catch(e){}
}
$('#csearch').addEventListener('input',renderChatList);
let REN_CID=null;
$('#ren-form').addEventListener('submit',async e=>{
  e.preventDefault();
  const next=$('#ren-input').value.trim();
  if(!next||!REN_CID)return;
  try{
    await post('/api/chats/'+REN_CID+'/rename',{title:next});
    if(CID===REN_CID)$('#chattitle').textContent=next;
    $('#renamedlg').close();loadChatList();toast('Conversation renamed','ok',2000);
  }catch(err){toast('Rename failed: '+err.message,'err')}
});
$('#chatlist').addEventListener('click',async e=>{
  const ren=e.target.closest('[data-ren]');
  if(ren){
    e.stopPropagation();
    REN_CID=ren.dataset.ren;
    $('#ren-input').value=ren.dataset.title||'';
    $('#renamedlg').showModal();
    $('#ren-input').focus();$('#ren-input').select();
    return;
  }
  const del=e.target.closest('[data-del]');
  if(del){
    e.stopPropagation();
    if(!await confirmDlg('Delete chat','This conversation will be removed from disk.','Delete',true))return;
    try{await api('/api/chats/'+del.dataset.del,{method:'DELETE'});
      if(CID===del.dataset.del)newChat();loadChatList()}catch(err){toast('Delete failed: '+err.message,'err')}
    return;
  }
  const it=e.target.closest('[data-id]');if(it)openChat(it.dataset.id);
});
async function openChat(id,quiet){
  try{
    const c=await api('/api/chats/'+id);CID=id;localStorage.setItem('ic.cid',id);PENDING_TRUNC=null;
    $('#chattitle').textContent=c.title||'Conversation';
    HIST=(c.messages||[]).filter(m=>m.role!=='system');
    redrawThread();loadChatList();return true;
  }catch(e){if(!quiet)toast('Could not open chat: '+e.message,'err');return false}
}
function emptyThread(){
  $('#chattitle').textContent='Conversation';
  $('#chat').innerHTML='<div class="empty"><b>New conversation</b>Pick a saved chat on the left, or type a message below.</div>';
}
function newChat(){CID=null;HIST=[];PENDING_TRUNC=null;localStorage.removeItem('ic.cid');emptyThread();loadChatList();$('#prompt').focus()}
$('#newchat').addEventListener('click',newChat);

$('#chatexportmd').addEventListener('click',()=>{
  if(!HIST.length)return toast('Nothing to export','warn');
  const mdOut=HIST.map(m=>'### '+(m.role==='user'?'User':'Assistant')+'\n\n'+(m.reasoning?'<think>\n'+m.reasoning+'\n</think>\n\n':'')+m.content).join('\n\n---\n\n');
  const url=URL.createObjectURL(new Blob([mdOut],{type:'text/markdown'}));
  const a=document.createElement('a');a.href=url;a.download='chat-'+(CID||'export')+'.md';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),4000);
});
$('#chatexportjson').addEventListener('click',()=>{
  if(!HIST.length)return toast('Nothing to export','warn');
  const url=URL.createObjectURL(new Blob([JSON.stringify(HIST,null,2)],{type:'application/json'}));
  const a=document.createElement('a');a.href=url;a.download='chat-'+(CID||'export')+'.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),4000);
});

const ta=$('#prompt');
// Unsent draft survives reloads; cleared when the message is sent.
function saveDraft(){try{if(ta.value)localStorage.setItem('ic.draft',ta.value);else localStorage.removeItem('ic.draft')}catch(_){}}
try{const dr=localStorage.getItem('ic.draft');if(dr&&!ta.value)ta.value=dr;}catch(_){}
ta.addEventListener('input',saveDraft);
// A reload or tab close mid-stream keeps what has arrived so far (keepalive outlives the page).
window.addEventListener('pagehide',()=>{
  saveDraft();
  const st=STREAM;
  if(!st||st.saved||!CID)return;
  const text=st.text();
  if(!text)return;
  st.saved=true;
  try{fetch('/api/chats/append',{method:'POST',keepalive:true,headers:{'Content-Type':'application/json','X-IC':'1'},
    body:JSON.stringify({id:CID,model:st.alias,role:'assistant',content:text.slice(-18000)+'\n\n(interrupted: page closed mid-reply)',
      reasoning:st.reasoning().slice(-2000)})})}catch(_){}
});
function autosize(){
  ta.style.height='auto';ta.style.height=Math.min(220,ta.scrollHeight)+'px';
  const len=ta.value.length;
  $('#chatcount').textContent=len?(n0(len)+' chars · ~'+n0(Math.ceil(len/4))+' tok'):'';
}
ta.addEventListener('input',autosize);
ta.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}});
$('#sendbtn').addEventListener('click',send);
$('#stopbtn').addEventListener('click',()=>{if(AC)AC.abort()});

async function send(){
  const q=ta.value.trim();
  if(!q||BUSY)return;
  const ct=chatTarget();
  if(!ct)return toast('Start a model first (Models, Strata, Avalon or Maya tab), or pick a remote host','warn');
  ta.value='';autosize();saveDraft();
  const th=$('#chat');if(th.querySelector('.empty'))th.innerHTML='';
  const um={role:'user',content:q};HIST.push(um);addMsg(um,HIST.length-1);
  BUSY=true;$('#sendbtn').disabled=true;$('#stopbtn').style.display='';
  if(PENDING_TRUNC){
    const pt=PENDING_TRUNC;PENDING_TRUNC=null;
    if(pt.cid===CID){try{await post('/api/chats/'+CID+'/truncate',{keep:pt.keep})}catch(err){}}
  }
  try{
    const r0=await post('/api/chats/append',{id:CID,model:ct.alias,role:'user',content:q});
    if(r0&&r0.id){CID=r0.id;localStorage.setItem('ic.cid',CID);loadChatList();}
  }catch(e){}
  const asstIdx=HIST.length;
  const box=addMsg({role:'assistant',content:''},asstIdx);
  const ans=box.querySelector('.ans'),who=box.querySelector('.who');
  AC=new AbortController();
  let buff='',bufa='',t0=0,toks=0,stopped=false,hadErr=false;
  const stream={alias:ct.alias,saved:false,text:()=>bufa||'',reasoning:()=>buff||''};STREAM=stream;
  const payload={
    messages:[{role:'system',content:$('#sysprompt').value||DEF_SYS}].concat(HIST.map(m=>({role:m.role,content:m.content}))),
    temperature:Number($('#sp-temp').value),
    top_p:Number($('#sp-topp').value),
    min_p:Number($('#sp-minp').value),
    repeat_penalty:Number($('#sp-rep').value)
  };
  const mx=Number($('#sp-max').value)||0;
  if(mx>0)payload.max_tokens=mx;
  try{
    const r=await fetch('/api/chat'+(ct.target?'?target='+encodeURIComponent(ct.target):''),{method:'POST',headers:{'Content-Type':'application/json','X-IC':'1'},signal:AC.signal,
      body:JSON.stringify(payload)});
    if(r.status===401){authRedirect();throw new Error('session expired, signing in again')}
    if(!r.ok){hadErr=true;const d=await errText(r);ans.innerHTML='<span style="color:var(--err)">'+esc(/no model/i.test(d)?'No model running. Load one first.':'error: '+d)+'</span>'}
    else{
      const rd=r.body.getReader(),dec=new TextDecoder();let sbuf='';
      for(;;){
        const it=await rd.read();if(it.done)break;
        sbuf+=dec.decode(it.value,{stream:true});
        const lines=sbuf.split('\n');sbuf=lines.pop();
        for(const ln of lines){
          if(ln.indexOf('data: ')!==0)continue;
          const d=ln.slice(6);if(d==='[DONE]')continue;
          try{
            const j=JSON.parse(d);
            if(t0===0)t0=performance.now();
            const dl=(j.choices&&j.choices[0]&&j.choices[0].delta)||{};
            if(dl.reasoning_content){buff+=dl.reasoning_content;
              let de=box.querySelector('details');
              if(!de){de=document.createElement('details');de.open=true;de.innerHTML='<summary>Reasoning trace</summary><div class="think"></div>';
                box.insertBefore(de,ans)}
              de.querySelector('.think').textContent=buff}
            if(dl.content){bufa+=dl.content;ans.innerHTML=md(bufa)}
            if(j.usage&&j.usage.completion_tokens)toks=j.usage.completion_tokens;
          }catch(e){}
        }
        $('#chat').scrollTop=1e9;
      }
    }
  }catch(e){
    if(e.name==='AbortError'){stopped=true;ans.innerHTML=md(bufa||buff||'(stopped)')}
    else{hadErr=true;ans.innerHTML='<span style="color:var(--err)">'+esc('error: '+e.message)+'</span>'}
  }
  const finalText=bufa||buff||'';
  const secs=Math.max(.001,(performance.now()-(t0||performance.now()))/1000);
  const tps=toks?(toks/secs).toFixed(1):Math.round((finalText.length/4)/secs);
  who.innerHTML='<span>Assistant</span><span class="tag mut">'+(stopped?'stopped · ':hadErr?'error · ':'')+tps+' tok/s · '+esc(ct.alias)+'</span>';
  STREAM=null;
  if(finalText&&!hadErr){
    box.insertAdjacentHTML('beforeend','<div class="bar"><button class="btn xs" data-regen="'+asstIdx+'">Regenerate</button><button class="btn xs" data-copy="'+esc(finalText)+'">Copy</button></div>');
    HIST.push({role:'assistant',content:finalText,reasoning:buff});
    // pagehide already stored a partial copy (page came back from bfcache): replace it.
    const fix=stream.saved&&CID?post('/api/chats/'+CID+'/truncate',{keep:asstIdx}).catch(()=>{}):Promise.resolve();
    fix.then(()=>post('/api/chats/append',{id:CID,model:ct.alias,role:'assistant',content:finalText,reasoning:buff}))
      .then(r=>{if(r&&r.id){CID=r.id;loadChatList()}}).catch(()=>{});
  }else if(hadErr){
    // Retry reuses Regenerate: it re-sends the user message right above this reply.
    box.insertAdjacentHTML('beforeend','<div class="bar"><button class="btn xs primary" data-regen="'+asstIdx+'">Retry</button></div>');
  }
  BUSY=false;AC=null;$('#stopbtn').style.display='none';drawChatTarget();ta.focus();
}

/* ============================== agents registry ============================== */
let AGSRC=null; // null = auto (panel first); 'panel' | 'avalon' | 'strata' | 'maya' pins the source
let AGRES='';  // last Apply's per-agent result rows, kept across post-Apply re-render
async function openAgentsDlg(source,keepResults){
  AGSRC=source||null;
  if(!keepResults)AGRES='';
  let d;try{d=await api('/api/agents')}catch(e){return toast('Failed: '+e.message,'err')}
  const reg=(d.registry&&d.registry.agents)||{};
  const srcs=d.sources||{};
  const tgts=d.targets||{};
  const selSrc=AGSRC||'auto';
  const targetFor=s=>{
    if(s==='auto')return d.running?{alias:d.running[0],port:d.running[1],source:d.running[3]||''}:null;
    return tgts[s]||null;
  };
  const fmtTarget=t=>t?(esc(t.alias)+' @ :'+t.port+(t.source?' ('+esc(t.source)+')':'')):'nothing running';
  const srcOpts=['auto','panel','avalon','strata','maya'].map(s=>{
    const t=targetFor(s);
    const up=Boolean(t||(s!=='auto'&&srcs[s]));
    return '<option value="'+s+'"'+(s===selSrc?' selected':'')+'>'+s
      +(s==='auto'?' (first running)':(up?(t?' · '+t.alias+' @ :'+t.port:' · running'):' · stopped'))+'</option>';
  }).join('');
  const curT=targetFor(selSrc);
  const srcOk=selSrc==='auto'?Boolean(d.running):Boolean(srcs[selSrc]);
  const rows=d.agents.map(a=>{
    const r=reg[a.id];
    return '<label class="frow"><input type="checkbox" class="agchk" value="'+esc(a.id)+'"'+(r?' checked':'')+'>'
      +'<span style="flex:1;min-width:0"><b>'+esc(a.label)+'</b>'
      +(r?' <span class="tag ok">'+esc(r.alias)+'@'+r.port+' · '+esc(ago(r.synced_at))+'</span>':'')
      +'<br><span class="hint mono">'+esc(a.hint||'')+'</span></span></label>';
  }).join('');
  const dlg=$('#agentsdlg');
  $('#ag-body').innerHTML='<p style="margin:0 0 8px;color:var(--fg-2)">Writes each selected agent config to point at <b id="ag-target">'+fmtTarget(curT)+'</b>.</p>'
    +'<div style="display:flex;gap:8px;align-items:center;margin:0 0 8px"><label class="hint" for="ag-src">Source</label>'
    +'<select id="ag-src" style="flex:1">'+srcOpts+'</select>'
    +'<button type="button" class="btn xs" id="ag-all">All</button>'
    +'<button type="button" class="btn xs" id="ag-none">None</button></div>'
    +'<p class="hint'+(srcOk?' hide':'')+'" id="ag-src-warn" style="margin:0 0 8px;color:var(--warn,#c80)">'
    +(srcOk?'':(selSrc==='auto'?'No server is running — start an engine first.':'The '+esc(selSrc)+' server isn’t running — start it on its tab, or pick another source.'))+'</p>'
    +agProxyRow(d.proxy)
    +'<div style="max-height:42vh;overflow:auto">'+rows+'</div>'
    +'<div id="agres" style="margin-top:10px">'+AGRES+'</div>';
  $('#ag-src').addEventListener('change',e=>{
    const v=e.target.value;
    AGSRC=v==='auto'?null:v;
    const t=targetFor(v);
    $('#ag-target').innerHTML=fmtTarget(t);
    const w=$('#ag-src-warn');
    const ok=v==='auto'?Boolean(d.running):Boolean(srcs[v]);
    if(!ok){
      w.textContent=v==='auto'?'No server is running — start an engine first.':'The '+v+' server isn’t running — start it on its tab, or pick another source.';
      w.classList.remove('hide');
    }else w.classList.add('hide');
  });
  $('#ag-all').addEventListener('click',()=>$$('.agchk',$('#agentsdlg')).forEach(x=>x.checked=true));
  $('#ag-none').addEventListener('click',()=>$$('.agchk',$('#agentsdlg')).forEach(x=>x.checked=false));
  if(!dlg.open)dlg.showModal();
  if(keepResults&&AGRES){const ar=$('#agres');if(ar)ar.scrollIntoView({block:'nearest'});}
}
$('#agentsbtn').addEventListener('click',()=>openAgentsDlg(null,false));
$('#avalonagentsbtn').addEventListener('click',()=>openAgentsDlg('avalon',false));
$('#strataagentsbtn').addEventListener('click',()=>openAgentsDlg('strata',false));
$('#mayaagentsbtn').addEventListener('click',()=>openAgentsDlg('maya',false));
$('#ag-apply').addEventListener('click',async()=>{
  const apply=$('#ag-apply');
  const picks=$$('.agchk',$('#agentsdlg')).filter(x=>x.checked).map(x=>x.value);
  if(!picks.length){
    const ar=$('#agres');
    if(ar){ar.innerHTML='<div class="frow" style="cursor:default"><span class="tag warn">select</span><span class="p">Pick at least one agent checkbox above, then click Apply.</span></div>';ar.scrollIntoView({block:'nearest'});}
    return toast('Pick at least one agent','warn');
  }
  apply.disabled=true;apply.textContent='Applying…';
  let r;try{r=await post('/api/agents/sync',{agents:picks,source:AGSRC||'auto',proxy:Boolean($('#ag-proxy')&&$('#ag-proxy').checked)})}
  catch(e){
    apply.disabled=false;apply.textContent='Apply';
    const ar=$('#agres');
    if(ar){ar.innerHTML='<div class="frow" style="cursor:default"><span class="tag err">error</span><span class="p">'+esc(e.message)+'</span></div>';ar.scrollIntoView({block:'nearest'});}
    return toast('Sync failed: '+e.message,'err',12000);
  }
  const rs=Object.keys(r.results).map(k=>r.results[k]);
  const okN=rs.filter(v=>v.ok).length;
  AGRES='<div class="hint" style="margin-bottom:4px">Registered <b>'+okN+' of '+picks.length+'</b> for <b>'+esc(r.alias)+' @ :'+r.port+'</b></div>'
    +Object.keys(r.results).map(k=>{const v=r.results[k];
    return '<div class="frow" style="cursor:default"><span class="tag '+(v.ok?'ok':'err')+'">'+(v.ok?'ok':'fail')+'</span>'
      +'<span class="p" title="'+esc(v.detail)+'">'+esc(k)+' — '+esc(v.detail)+'</span></div>'}).join('');
  apply.disabled=false;apply.textContent='Apply';
  toast('Registered '+okN+' of '+picks.length+' agent'+(picks.length>1?'s':''), okN===picks.length?'ok':(okN===0?'err':'warn'), 8000);
  openAgentsDlg(AGSRC,true);  // re-render so the registry tags show the new alias/port
  pollStatus();
});

/* ============================== strata ============================== */
let STLOGTEXT='',STPRESETS=[];
async function loadStrata(){
  try{
    const s=await api('/api/strata/status');STRATA=s;drawStrata(s);drawHeader();drawChatTarget();
    if(s.running)loadStrataKey();
    else $('#stratakeychip').classList.add('hide');
  }catch(e){}
}
function drawStrata(s){
  const chip=$('#stratchip');
  chip.textContent=!s.installed?'not installed':s.running?(s.health==='ready'?'serving · ready':'starting…'):'stopped';
  chip.className='tag '+(s.running?(s.health==='ready'?'ok':'warn'):(s.installed?'mut':'err'));
  $('#stratainstall').classList.toggle('hide',!!s.installed);
  if(!s.installed)$('#stratainstcmd').textContent=s.install_cmd||'';
  $('#stratadetail').innerHTML=s.installed?
    [['bin',s.bin||''],['health',s.health||''],['port',s.port?':'+s.port:'—']]
      .concat(s.model?[['model',s.model]]:[],s.preset?[['preset',s.preset]]:[],s.version?[['version',s.version]]:[])
      .map(kv=>'<span class="tag">'+esc(kv[0])+' <b>'+esc(kv[1])+'</b></span>').join('')
    +(s.raw?'<details style="margin-top:6px"><summary class="hint">raw strata launch --status output</summary><pre class="log" style="max-height:200px">'+esc(s.raw)+'</pre></details>':'')
    :'<span class="hint">'+esc(s.note||'')+'</span>';
  $('#stratastopbtn').disabled=!(s.running);
  const p=stLastPreset(),sb=$('#st-start');
  sb.classList.toggle('hide',!(s.installed&&!s.running&&p));
  if(p)sb.textContent='Start '+p.name;
}
function stLastPreset(){
  return STPRESETS.length?[...STPRESETS].sort((a,b)=>String(b.last_used||'').localeCompare(String(a.last_used||'')))[0]:null;
}

async function pollStrataTelemetry(){
  const card=$('#stratametricscard');
  if(!(STRATA&&STRATA.running)){card.classList.add('hide');return;}
  try{
    const d=await api('/api/strata/telemetry');
    if(!d.ready||!d.metric_keys||!d.metric_keys.length){card.classList.add('hide');return;}
    card.classList.remove('hide');
    $('#st-metrics-chip').textContent=':'+d.port+' · '+d.metric_keys.length+' metrics';
    const keys=d.metric_keys.slice(0,18);
    $('#st-metrics').innerHTML=keys.map(k=>{
      const v=d.metrics[k];
      const fmt=Number.isInteger(v)?n0(v):Number(v).toFixed(2);
      return '<span class="tag">'+esc(k)+' <b>'+esc(fmt)+'</b></span>';
    }).join('');
  }catch(e){card.classList.add('hide')}
}
function stForm(){
  const sets=$('#st-set').value.trim().split(/\s+/).filter(x=>x.includes('='));
  return {
    preset:$('#st-preset').value||null,family:$('#st-family').value||null,
    model:$('#st-model').value.trim()||null,model_path:$('#st-modelpath').value.trim()||null,
    context:$('#st-context').value||null,kv:$('#st-kv').value||null,
    parallel:Number($('#st-parallel').value)||null,vision:$('#st-vision').value||null,
    mtp:$('#st-mtp').value||null,drafting:$('#st-drafting').value||null,
    gpu:$('#st-gpu').value.trim()||null,tune:$('#st-tune').value||null,
    retune:$('#st-retune').checked,access:$('#st-access').value||null,
    port:Number($('#st-port').value)||null,no_api_key:$('#st-nokey').checked,
    new_key:$('#st-newkey').checked,save_preset:$('#st-savepreset').value.trim()||null,
    restart:$('#st-restart').checked,set_:sets.length?sets:null
  };
}
// POSIX shell quoting for the copyable preview (model paths often contain spaces).
function shq(v){
  v=String(v);
  if(v==='')return "''";
  if(/^[A-Za-z0-9_@%+=:,.\/-]+$/.test(v))return v;
  return "'"+v.replace(/'/g,"'\\''")+"'";
}
function stPreview(){
  const f=stForm();let c='strata launch';
  if(!f.access&&MODEL_HOST_STATE.lan)f.access='lan';
  const map={preset:'--preset',family:'--family',model:'--model',model_path:'--model-path',
             context:'--context',kv:'--kv',vision:'--vision',mtp:'--mtp',drafting:'--drafting',
             gpu:'--gpu',tune:'--tune',access:'--access',save_preset:'--save-preset'};
  for(const k in map)if(f[k])c+=' '+map[k]+' '+shq(f[k]);
  if(f.parallel)c+=' --parallel '+f.parallel;
  if(f.port)c+=' --port '+f.port;
  (f.set_||[]).forEach(kv=>c+=' --set '+shq(kv));
  if(f.retune)c+=' --retune';
  if(f.no_api_key)c+=' --no-api-key';
  if(f.new_key)c+=' --new-key';
  if(f.restart)c+=' --restart';
  c+=' --yes --no-tui';
  $('#st-cmd').textContent=c;
}
$$('#strataformcard input,#strataformcard select').forEach(el=>el.addEventListener('input',stPreview));
function ctxWord(n){n=Number(n);if(!n||n<=0)return '';
  if(n%(1024*1024)===0)return (n/(1024*1024))+'m';
  if(n%1024===0)return (n/1024)+'k';
  return String(n)}
function stApplyPreset(p){
  // Fill the form from a preset's own saved fields so "Launch options…" reflects the setup
  // that exists, instead of starting blank and letting strata pick a model to download.
  if(!p||!p.name)return;
  const setV=(id,v)=>{if(v!==undefined&&v!==null&&v!=='')$(id).value=String(v)};
  const setSel=(id,v)=>{const el=$(id);if(v===undefined||v===null||v==='')return;
    if([...el.options].some(o=>o.value===String(v)))el.value=String(v)};
  $('#st-preset').value=p.name;
  setSel('#st-family',p.family);
  setV('#st-model',p.model);
  setV('#st-modelpath',p.model_path);
  setSel('#st-context',ctxWord(p.context));
  setSel('#st-kv',p.kv);
  setSel('#st-parallel',p.parallel);
  setSel('#st-vision',p.vision);
  setSel('#st-mtp',p.mtp);
  setSel('#st-drafting',p.drafting);
  setV('#st-gpu',typeof p.gpus==='string'||typeof p.gpus==='number'?p.gpus:(p.gpus&&p.gpus.join?p.gpus.join(','):''));
  setSel('#st-tune',p.tune);
  setSel('#st-access',p.access);
  setV('#st-port',p.port);
  stPreview();
}
const stApplyPresetByName=n=>stApplyPreset(STPRESETS.find(p=>p.name===n));
$('#st-preset').addEventListener('change',()=>stApplyPresetByName($('#st-preset').value));
$('#st-toggleform').addEventListener('click',()=>{
  $('#strataformcard').classList.toggle('hide');
  if(!$('#strataformcard').classList.contains('hide')&&!$('#st-preset').value)
    stApplyPreset(stLastPreset());
  else stPreview();
});
$('#st-copycmd').addEventListener('click',()=>copy($('#st-cmd').textContent,'Strata command'));
$('#stratacopyinst').addEventListener('click',()=>copy($('#stratainstcmd').textContent,'Install command'));
async function loadStrataPresets(){
  if(!$('#st-presets'))return;
  try{
    const d=await api('/api/strata/presets');
    const ps=(d.presets||[]).map(p=>typeof p==='string'?{name:p}:(p&&p.name?p:null)).filter(Boolean);
    STPRESETS=ps;
    const xSvg='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:11px;height:11px"><path d="M18 6L6 18M6 6l12 12"/></svg>';
    $('#st-presets').innerHTML=ps.length?ps.map(p=>'<span class="tag">'+esc(p.name)
      +(p.context?' · '+esc(p.context):'')+(p.model?' · '+esc(p.model):'')
      +' <button class="btn xs" data-stp="'+esc(p.name)+'" data-act="use">Use</button>'
      +' <button class="btn xs danger" data-stp="'+esc(p.name)+'" data-act="del" title="Delete preset" aria-label="Delete preset">'+xSvg+'</button></span>').join('')
      :'<span class="hint">'+(d.error?(/not found/i.test(d.error)?'Install Strata to see its presets here.':'Could not list Strata presets: '+esc(d.error)):'No saved presets yet. Name one in the launch form to save this exact configuration.')+'</span>';
    const sel=$('#st-preset'),cur=sel.value;
    sel.value=cur;
    if(STRATA)drawStrata(STRATA);
  }catch(e){}
}
$('#st-refreshpresets').addEventListener('click',loadStrataPresets);
$('#st-presets').addEventListener('click',async e=>{
  const b=e.target.closest('[data-stp]');if(!b)return;
  if(b.dataset.act==='use'){stApplyPresetByName(b.dataset.stp);toast('Preset '+b.dataset.stp+' loaded','ok')}
  else{
    if(!await confirmDlg('Delete preset','Delete Strata preset <b>'+esc(b.dataset.stp)+'</b>?','Delete',true))return;
    try{await post('/api/strata/presets/delete',{name:b.dataset.stp});loadStrataPresets();toast('Preset deleted','ok')}
    catch(err){toast('Delete failed: '+err.message,'err',8000)}
  }
});
function stOut(txt){const o=$('#st-out');o.classList.remove('hide');o.textContent=txt}
$('#st-plan').addEventListener('click',async()=>{
  const b=$('#st-plan');b.disabled=true;b.textContent='Planning…';
  try{
    const r=await post('/api/strata/launch',Object.assign(stForm(),{plan:true}));
    stOut(r.json?JSON.stringify(r.json,null,1):(r.raw||r.error||'(empty plan)'));
  }catch(e){stOut('Plan failed: '+e.message)}
  b.disabled=false;b.textContent='Preview plan (read-only)';
});
async function stLaunchConfirm(form,btn){
  const old=btn.textContent;
  // Read-only plan first, so the confirm states what strata will actually do with the
  // files on this machine instead of warning about a download that is not coming.
  btn.disabled=true;btn.textContent='Checking plan…';
  let msg='Strata may download model files (tens of GB) and load a server into memory. Continue?';
  let local=false;
  try{
    const r=await post('/api/strata/launch',Object.assign({},form,{plan:true}));
    const m=r.json&&r.json.plan&&r.json.plan.model;
    if(m&&m.own_files)local=true;   // nothing to fetch: no download warning, just launch
    else if(m)msg=esc(m.title||'The model')+' is not on this machine, so Strata will download '
      +(m.model_gb!=null?m.model_gb+' GB':'it')+'. Load the server into memory?';
  }catch(e){}
  btn.disabled=false;btn.textContent=old;
  if(!local&&!await confirmDlg('Launch Strata',msg,'Launch',true))return;
  btn.disabled=true;btn.textContent='Launching…';
  try{
    const r=await post('/api/strata/launch',form);
    toast('Strata launch accepted — loading…','ok',4000);
    if(r.state){STRATA=r.state;drawStrata(STRATA)}
    pollStatus(true);loadStrataPresets();
  }catch(e){toast('Strata launch failed: '+e.message,'err',15000)}
  btn.disabled=false;btn.textContent=old;
}
$('#st-launch').addEventListener('click',()=>stLaunchConfirm(stForm(),$('#st-launch')));
$('#st-start').addEventListener('click',()=>{
  const p=stLastPreset();
  if(p)stLaunchConfirm({preset:p.name},$('#st-start'));
});
$('#stratastopbtn').addEventListener('click',async()=>{
  if(!await confirmDlg('Stop Strata','Unload the Strata model?','Stop',true))return;
  try{const r=await post('/api/strata/stop');STRATA=r.state;drawStrata(STRATA);pollStatus(true);toast('Strata stopped','ok')}
  catch(e){toast('Stop failed: '+e.message,'err',8000)}
});
$('#stratadoctor').addEventListener('click',async()=>{
  const b=$('#stratadoctor');b.disabled=true;b.textContent='Doctor running…';
  try{const d=await api('/api/strata/doctor');$('#strataformcard').classList.remove('hide');stOut(d.raw||d.error||'(no output)')}
  catch(e){toast('Doctor failed: '+e.message,'err')}
  b.disabled=false;b.textContent='Run doctor';
});
$('#strataupdate').addEventListener('click',async()=>{
  const b=$('#strataupdate');b.disabled=true;b.textContent='Checking…';
  try{
    const d=await api('/api/strata/update');
    $('#strataformcard').classList.remove('hide');
    stOut(d.json?JSON.stringify(d.json,null,1):(d.raw||d.error||'(no output)'));
  }catch(e){toast('Update check failed: '+e.message,'err')}
  b.disabled=false;b.textContent='Check update';
});
$('#stratakeychip').addEventListener('click',async()=>{
  const c=$('#stratakeychip');
  if(c.dataset.revealed==='1'){c.textContent='key '+(c.dataset.masked||'');c.dataset.revealed='0';return}
  try{const k=await api('/api/strata/key?reveal=1');if(k.key){c.textContent='key '+k.key;c.dataset.revealed='1'}}
  catch(e){toast('Could not read key: '+e.message,'err')}
});
async function loadStrataKey(){
  try{
    const k=await api('/api/strata/key');
    const c=$('#stratakeychip');
    if(k.key_set){
      c.dataset.masked=k.masked;
      if(c.dataset.revealed!=='1')c.textContent='key '+k.masked+' (click to reveal)';
      c.classList.remove('hide');
    }else c.classList.add('hide');
  }catch(e){}
}
function paintFilteredLog(el,text,filterId,autoId,countId){
  const f=($(filterId)&&$(filterId).value||'').trim().toLowerCase();
  const lines=text?text.split('\n'):[];
  const shown=lines.filter(l=>!f||l.toLowerCase().includes(f));
  const html=shown.map(l=>{
    const e=esc(l);
    if(/error|failed|exception|abort|refused/i.test(l))return '<span class="e">'+e+'</span>';
    if(/warn/i.test(l))return '<span class="w">'+e+'</span>';
    return e;
  }).join('\n');
  if(el.innerHTML!==html){const nb=nearBottom(el);el.innerHTML=html;if((!autoId||$(autoId).checked)&&nb)el.scrollTop=1e9;}
  if(countId&&$(countId))$(countId).textContent=lines.length?shown.length+' / '+lines.length+' lines':'';
}
async function refreshStrataLog(){
  try{const d=await api('/api/strata/log');STLOGTEXT=d.log||'';paintFilteredLog($('#stratalog'),STLOGTEXT,'#stlogfilter','#stlogauto','#stlogn')}catch(e){}
}
$('#stlogfilter').addEventListener('input',()=>paintFilteredLog($('#stratalog'),STLOGTEXT,'#stlogfilter','#stlogauto','#stlogn'));
$('#stlogauto').addEventListener('change',()=>{if($('#stlogauto').checked)$('#stratalog').scrollTop=1e9});
$('#stlogcopy').addEventListener('click',()=>copy(STLOGTEXT,'Strata log'));

/* ============================== avalon & optimizer ============================== */
let ASEL=null,ALIST=[],AVSNAPS=[],AVLOGTEXT='',AV_PROF_SIG='',AV_TGT_SIG='',AV_SNAP_SIG='';
async function loadAvalon(forceAux){
  try{
    ALIST=await api('/api/avalon/profiles');AV=await api('/api/avalon/status');
    if(!ASEL||!ALIST.some(p=>p.key===ASEL))ASEL=(AV&&AV.running&&AV.profile)||'';
    if(!ASEL&&ALIST.length)ASEL=(ALIST.find(p=>p.available)||ALIST[0]).key;
    const pSig=JSON.stringify({s:ASEL,r:AV.running,p:AV.profile,a:ALIST.map(x=>[x.key,x.available,x.label])});
    if(pSig!==AV_PROF_SIG){
      AV_PROF_SIG=pSig;
      $('#avalonprofiles').innerHTML=ALIST.map(p=>'<label class="frow" style="align-items:flex-start;padding:10px 11px">'
        +'<input type="radio" name="sprof" value="'+esc(p.key)+'"'+(p.key===ASEL?' checked':'')+(p.available?'':' disabled')+'>'
        +'<span style="flex:1;min-width:0"><b>'+esc(p.label)+'</b>'
        +(AV.running&&AV.profile===p.key?' <span class="tag ok">running</span>':'')
        +(p.available?'':' <span class="tag err">config missing</span>')
        +'<br><span class="hint">'+esc(p.desc)+'</span><br><span class="tag ok" style="margin-top:4px">'+esc(p.speed)+'</span></span></label>').join('');
      $$('#avalonprofiles input[name=sprof]').forEach(r=>r.addEventListener('change',()=>{ASEL=r.value;loadAvalon();previewAvalonTune()}));
    }
    const c=$('#avalonchip');
    c.textContent=AV.running?(AV.state==='ready'?'avalon · ready':'avalon · loading'):'avalon · stopped';
    c.className='tag '+(AV.running?(AV.state==='ready'?'ok':'warn'):'mut');
    $('#avalondetail').innerHTML=AV.running
      ?[['pid',AV.pid||'?'],AV.adopted?['source','adopted']:null,['up',fmtUp(AV.uptime||0)],
        ['ctx',AV.max_context?n0(AV.max_context):'…'],['port',':'+(AV.port||8086)]]
        .filter(Boolean).map(kv=>'<span class="tag">'+esc(kv[0])+' <b>'+esc(kv[1])+'</b></span>').join('')
        +(AV.model?'<span class="tag mut">'+esc(AV.model)+'</span>':'')
      :'<span class="hint">Avalon is stopped. Choose a profile below or open Config Optimizer &amp; Tuning.</span>';
    $('#avalonstart').disabled=!ASEL||!ALIST.some(p=>p.key===ASEL&&p.available);
    $('#avalonstop').disabled=!AV.running;
    const tp=ALIST.find(p=>p.key===ASEL);
    if(tp&&tp.saved&&!$('#avalontunebox').dataset.loaded){
      $('#avalontunebox').dataset.loaded='1';
      setAvalonTuneForm(tp.saved);
    }
    const selProf=ALIST.find(p=>p.key===ASEL);
    if(selProf&&selProf.cmd_preview&&!$('#avcmdpreview').textContent)$('#avcmdpreview').textContent=selProf.cmd_preview;
    drawHeader();drawChatTarget();
    if(forceAux||!AV_SNAP_SIG)loadAvalonSnaps();
    if(forceAux||!AV_TGT_SIG)loadAvalonTargets();
  }catch(e){}
}
function syncAvCtxLabel(){
  const v=Number($('#av-ctx').value)||0;
  $('#av-ctx-lbl').textContent=v?n0(v)+' tok':'default';
}
function getAvalonTuneForm(){
  const num=v=>{const s=String(v).trim();if(s==='')return null;const n=Number(s);return isNaN(n)?null:n};
  return {
    profile:ASEL||'flagship',
    ctx:Number($('#av-ctx').value)||0,
    batch:num($('#av-batch').value),
    ubatch:num($('#av-ubatch').value),
    ctk:$('#av-ctk').value,
    ctv:$('#av-ctv').value,
    draft_n:num($('#av-draft').value),
    ubd:num($('#av-ubd').value),
    parallel:Number($('#av-np').value)||0,
    device:$('#av-device').value||null,
    ngl:num($('#av-ngl').value),
    n_cmoe:num($('#av-cmoe').value),
    fa:$('#av-fa').value||null,
    threads:num($('#av-threads').value),
    mlock:$('#av-mlock').value==='on'?true:null
  };
}
function setAvalonTuneForm(t){
  const v=x=>(x==null||x==='')?'':String(x);
  $('#av-ctx').value=String(t.ctx||0);
  syncAvCtxLabel();
  $('#av-batch').value=v(t.batch);
  $('#av-ubatch').value=v(t.ubatch);
  $('#av-ctk').value=t.ctk||'';
  $('#av-ctv').value=t.ctv||'';
  $('#av-draft').value=v(t.draft_n);
  $('#av-ubd').value=v(t.ubd);
  $('#av-np').value=String(t.parallel||0);
  $('#av-device').value=t.device||'ROCm0';
  $('#av-ngl').value=v(t.ngl);
  $('#av-cmoe').value=v(t.n_cmoe);
  $('#av-fa').value=t.fa||'';
  $('#av-threads').value=v(t.threads);
  $('#av-mlock').value=t.mlock?'on':'';
}
async function previewAvalonTune(){
  syncAvCtxLabel();
  try{
    const r=await post('/api/avalon/tune',Object.assign(getAvalonTuneForm(),{preview:true}));
    $('#avcmdpreview').textContent=r.cmd_preview||'';
  }catch(e){}
}
$('#avalontunebtn').addEventListener('click',()=>{
  const box=$('#avalontunebox');box.classList.toggle('hide');
  if(!box.classList.contains('hide'))previewAvalonTune();
});
$$('#avalontunebox input, #avalontunebox select').forEach(el=>el.addEventListener('change',previewAvalonTune));
$$('#avalontunebox [data-avopt]').forEach(b=>b.addEventListener('click',()=>{
  const k=b.dataset.avopt;
  if(k==='speed'){ASEL='prefast';setAvalonTuneForm({ctx:65536,batch:2048,ubatch:512,ctk:'q8_0',ctv:'q8_0',draft_n:4,ubd:512,parallel:1});}
  else if(k==='balanced'){ASEL='compact';setAvalonTuneForm({ctx:65536,batch:2048,ubatch:512,ctk:'q8_0',ctv:'q8_0',draft_n:3,ubd:512,parallel:1});}
  else if(k==='max_ctx'){ASEL='flagship';setAvalonTuneForm({ctx:131072,batch:2048,ubatch:512,ctk:'q8_0',ctv:'q8_0',draft_n:0,ubd:0,parallel:1});}
  else{setAvalonTuneForm({});}
  previewAvalonTune();loadAvalon();
}));
$('#avcopycmd').addEventListener('click',()=>copy($('#avcmdpreview').textContent,'Avalon command'));
$('#avsavetune').addEventListener('click',async()=>{
  try{await post('/api/avalon/tune',getAvalonTuneForm());toast('Avalon tuning saved','ok');loadAvalon();}
  catch(e){toast('Failed: '+e.message,'err')}
});
$('#avapplystart').addEventListener('click',async()=>{
  try{await post('/api/avalon/tune',getAvalonTuneForm());$('#avalonstart').click();}
  catch(e){toast('Failed: '+e.message,'err')}
});
/* ---- avalon target picker ---- */
async function loadAvalonTargets(){
  try{
    const d=await api('/api/avalon/targets');
    const sig=JSON.stringify(d);
    if(sig===AV_TGT_SIG||document.activeElement===$('#avtargetsel'))return;
    AV_TGT_SIG=sig;
    const sel=$('#avtargetsel');
    sel.innerHTML=(d.targets||[]).map(t=>'<option value="'+esc(t.path)+'"'+(t.current?' selected':'')+'>'
      +esc(t.base)+(t.size_h?' · '+esc(t.size_h):'')+(t.shards>1?' · '+t.shards+' shards':'')+(t.draft?' · MTP':'')+'</option>').join('');
    $('#avtargetdraft').textContent=d.has_draft?'MTP draft available':'no MTP draft for this pack';
  }catch(e){}
}
$('#avtargetsel').addEventListener('change',async()=>{
  const v=$('#avtargetsel').value;
  try{
    const r=await post('/api/avalon/target',{model:v});
    toast('Avalon target: '+(r.base||'auto'),'ok');
    AV_TGT_SIG='';loadAvalon(true);
  }catch(e){toast('Target change failed: '+e.message,'err');AV_TGT_SIG='';loadAvalonTargets();}
});
/* ---- one-click snapshots ---- */
async function loadAvalonSnaps(){
  try{
    const d=await api('/api/avalon/snapshots');
    AVSNAPS=d.snapshots||[];
    const sig=JSON.stringify(AVSNAPS);
    if(sig===AV_SNAP_SIG)return;
    AV_SNAP_SIG=sig;
    const el=$('#avsnaps');
    if(!AVSNAPS.length){el.innerHTML='<span class="hint">No saved launches yet. Tune the server above, then “Save current”.</span>';return;}
    const xSvg='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:12px;height:12px"><path d="M18 6L6 18M6 6l12 12"/></svg>';
    el.innerHTML=AVSNAPS.map(s=>'<div class="frow" style="padding:8px 10px;align-items:center;gap:10px">'
      +'<span style="flex:1;min-width:0"><b>'+esc(s.name)+'</b> <span class="tag mut">'+esc(s.profile)+'</span><br>'
      +'<span class="hint mono">'+esc(s.cmd||'')+'</span></span>'
      +'<button class="btn sm primary" data-snaplaunch="'+esc(s.id)+'">Launch</button>'
      +'<button class="btn xs danger" data-snapdel="'+esc(s.id)+'" title="Delete snapshot" aria-label="Delete snapshot">'+xSvg+'</button></div>').join('');
    $$('[data-snaplaunch]').forEach(b=>b.addEventListener('click',async()=>{
      b.disabled=true;
      try{await post('/api/avalon/snapshots/launch',{id:b.dataset.snaplaunch});toast('Avalon starting (125B load takes a while)','ok');loadAvalon();}
      catch(e){toast('Launch failed: '+e.message,'err',12000);b.disabled=false;}
    }));
    $$('[data-snapdel]').forEach(b=>b.addEventListener('click',async()=>{
      const sn=AVSNAPS.find(x=>x.id===b.dataset.snapdel);
      if(!await confirmDlg('Delete launch','Delete saved launch <b>'+esc(sn?sn.name:b.dataset.snapdel)+'</b>?','Delete',true))return;
      try{await api('/api/avalon/snapshots/'+b.dataset.snapdel,{method:'DELETE'});AV_SNAP_SIG='';loadAvalonSnaps();}
      catch(e){toast('Delete failed: '+e.message,'err')}
    }));
  }catch(e){}
}
$('#avsnapsave').addEventListener('click',async()=>{
  const name=$('#avsnapname').value.trim();
  const f=getAvalonTuneForm();
  const prof=f.profile||ASEL||'flagship';
  delete f.profile;
  try{
    const r=await post('/api/avalon/snapshots',{name:name,profile:prof,tune:f});
    $('#avsnapname').value='';
    toast('Saved launch “'+(r.name||name)+'”','ok');
    AV_SNAP_SIG='';loadAvalonSnaps();
  }catch(e){toast('Save failed: '+e.message,'err')}
});
function paintInto(el,text){
  if(el.dataset.raw===text)return;el.dataset.raw=text;
  const nb=nearBottom(el);
  el.innerHTML=text.split('\n').map(l=>{
    const e=esc(l);
    if(/error|failed|exception|abort/i.test(l))return '<span class="e">'+e+'</span>';
    if(/warn/i.test(l))return '<span class="w">'+e+'</span>';
    return e}).join('\n');
  if(nb)el.scrollTop=1e9;
}
$('#avlogfilter').addEventListener('input',()=>paintFilteredLog($('#avalonlog'),AVLOGTEXT,'#avlogfilter','#avlogauto','#avlogn'));
$('#avlogauto').addEventListener('change',()=>{if($('#avlogauto').checked)$('#avalonlog').scrollTop=1e9});
$('#avlogcopy').addEventListener('click',()=>copy(AVLOGTEXT,'Avalon log'));
$('#avalonstart').addEventListener('click',async()=>{
  $('#avalonstart').disabled=true;
  try{await post('/api/avalon/start',{profile:ASEL,tune:getAvalonTuneForm()});toast('Avalon starting — a 125B load takes a while','ok')}
  catch(e){
    const t=e.message;
    if(t.indexOf('Stop the llama.cpp server')>=0){
      if(await confirmDlg('VRAM conflict','This profile needs the VRAM the llama.cpp server is holding.<br><br>Stop the llama.cpp server and start Avalon?','Stop llama.cpp & start Avalon',true)){
        try{await post('/api/server/stop');pollStatus(true);$('#avalonstart').click()}
        catch(e2){toast('Could not stop the llama.cpp server: '+e2.message,'err')}}
    }else toast('Start failed: '+t,'err',12000);
  }
  loadAvalon();
});
$('#avalonstop').addEventListener('click',async()=>{
  if(!await confirmDlg('Stop Avalon','Stop the Avalon server? Running requests will be interrupted.','Stop',true))return;
  $('#avalonstop').disabled=true;
  try{const r=await post('/api/avalon/stop');toast(r.stopped?'Avalon stopped':'Stop requested — port still busy, check the log',r.stopped?'ok':'warn')}
  catch(e){toast('Stop failed: '+e.message,'err')}
  loadAvalon();
});
async function loadAvalonAccess(){
  try{
    const a=await api('/api/avalon/access');
    $('#avalonlan').checked=!!a.lan;
    const port=a.port||8086;
    const lanUrl='http://'+a.ip+':'+port+'/v1';
    const hasKey=!!a.api_key;
    $('#avalonaccess').innerHTML=a.lan
      ?'<span class="tag ok">LAN (0.0.0.0) · '+esc(lanUrl)+'</span>'
        +'<button class="btn sm" data-copy="'+esc(lanUrl)+'" data-copylabel="LAN URL">Copy LAN URL</button>'
        +(hasKey
          ?'<button class="btn sm" data-copy="'+esc(a.api_key)+'" data-copylabel="API key">Copy key</button>'
            +'<span class="tag mut mono" title="API key">'+esc(a.api_key.slice(0,6))+'…'+esc(a.api_key.slice(-4))+'</span>'
            +'<button class="btn sm" id="regen">New key</button>'
            +'<span class="hint">send as <code>Authorization: Bearer &lt;key&gt;</code></span>'
          :'<button class="btn sm" id="regen">Add API key</button>'
            +'<span class="hint">no API key required · click to protect LAN access with a bearer token</span>')
      :'<span class="tag mut">this machine only · http://127.0.0.1:'+port+'/v1</span>'
        +'<span class="hint">Turn on the switch above to expose it on the LAN.</span>';
    const rg=$('#regen');
    if(rg)rg.addEventListener('click',async()=>{
      if(hasKey&&!await confirmDlg('Rotate API key','Every LAN client must be updated with the new key.','Rotate',true))return;
      try{await post('/api/avalon/access/regenerate');loadAvalonAccess();toast(hasKey?'New key issued':'API key generated','ok')}
      catch(e){toast('Failed: '+e.message,'err')}});
  }catch(e){}
}
$('#avalonaccess').addEventListener('click',e=>{const b=e.target.closest('[data-copy]');if(b)copy(b.dataset.copy,b.dataset.copylabel||'API key')});
$('#avalonlan').addEventListener('change',async e=>{
  const on=e.target.checked;e.target.disabled=true;
  try{await post('/api/avalon/access',{lan:on});
    toast(on?'Avalon exposed on 0.0.0.0 (LAN) with an API key':'Avalon back to this machine only (127.0.0.1)','ok')}
  catch(err){toast('Failed: '+err.message,'err');e.target.checked=!on}
  e.target.disabled=false;loadAvalonAccess();loadAvalon();loadModelHost();
});

/* ============================== maya ============================== */
let MLIST=[],MSEL='';
function drawMaya(s,list){
  const chip=$('#mayachip');
  chip.textContent=s.running?(s.state==='ready'?'maya · ready':'maya · loading'):'maya · stopped';
  chip.className='tag '+(s.running?(s.state==='ready'?'ok':'warn'):'mut');
  const tel=s.telemetry||{};
  $('#m-state-tag').textContent=tel.active?'answering':(s.running?(s.state==='ready'?'ready':'loading'):'idle');
  $('#m-state-tag').className='tag '+(tel.active?'ok':(s.running&&s.state==='ready'?'acc':'mut'));
  $('#m-dec-tps').textContent=tel.decode_tps!=null?tel.decode_tps:'—';
  $('#m-dec-sub').textContent=tel.last_tokens?n0(tel.last_tokens)+' tokens last turn':'Waiting for log telemetry';
  $('#m-pre-tps').textContent=tel.prefill_tps!=null?tel.prefill_tps:'—';
  $('#m-vram').textContent=tel.vram_gb!=null?tel.vram_gb:'—';
  $('#m-exp-sub').textContent=tel.experts_vram!=null&&tel.experts_total
    ?'Experts in VRAM: '+n0(tel.experts_vram)+' / '+n0(tel.experts_total)+' ('+tel.experts_vram_pct+'%)'
    :'Experts in VRAM: —';
  const ctxVal=tel.context||s.ctx;
  $('#m-ctx').textContent=ctxVal?n0(ctxVal):'—';
  const loadParts=[];
  if(tel.load_s!=null)loadParts.push('loaded '+tel.load_s+'s');
  if(tel.warmup_s!=null)loadParts.push('warmup '+tel.warmup_s+'s');
  $('#m-load-sub').textContent=loadParts.length?loadParts.join(' · '):'Load / warmup: —';

  if(s.running){
    const mHost=s.host||'127.0.0.1';
    const mLanUrl=(mHost==='0.0.0.0'&&MODEL_HOST_STATE.ip&&MODEL_HOST_STATE.ip!=='127.0.0.1')
      ?('http://'+MODEL_HOST_STATE.ip+':'+s.port+'/v1'):'';
    const kvs=[
      ['alias',s.alias||s.model_name],
      ['engine',s.engine||'maya'],
      ['host',mHost],
      ['port',':'+s.port],
      s.pid?['pid',s.pid]:null,
      s.ctx?['ctx',n0(s.ctx)]:null,
      s.adopted?['source','adopted']:['up',fmtUp(s.uptime||0)],
      s.key_set?['key',s.key_masked]:null,
    ].filter(Boolean);
    $('#mayadetail').innerHTML=kvs.map(kv=>'<span class="tag'+(kv[0]==='host'&&kv[1]==='0.0.0.0'?' ok':'')+'">'+esc(kv[0])+' <b>'+esc(kv[1])+'</b></span>').join('')
      +(s.engine==='hy4'?'<span class="tag warn" title="Hy4 serves one request at a time">1 req/time</span>':'')
      +'<button class="btn xs" data-copy="http://127.0.0.1:'+s.port+'/v1">Copy base URL</button>'+proxyCopyBtn()
      +(mLanUrl?'<span class="tag ok">LAN · '+esc(mLanUrl)+'</span><button class="btn xs" data-copy="'+esc(mLanUrl)+'">Copy LAN URL</button>':'');
  }else{
    $('#mayadetail').innerHTML='<span class="hint">Maya is stopped. Choose a config below to start serving.</span>';
  }

  if(list){
    if(!MSEL||!list.some(c=>c.path===MSEL))MSEL=(s.running&&s.config_path)||'';
    if(!MSEL&&list.length)MSEL=(list.find(c=>c.available)||list[0]).path;
    if(!list.length){
      $('#mayaconfigs').innerHTML='<div class="empty"><b>No Project Maya configs found</b>Expected JSON configs in <code>~/project-maya/</code> (e.g. <code>maya-hy4-flash-maya-xs.json</code>).</div>';
    }else{
      $('#mayaconfigs').innerHTML=list.map(c=>{
        const isRun=s.running&&(s.config_path===c.path||s.config_id===c.id);
        const tags=[
          '<span class="tag">'+esc(c.engine.toUpperCase())+'</span>',
          c.quant?'<span class="tag acc">'+esc(c.quant)+'</span>':'',
          '<span class="tag mut">'+n0(c.ctx)+' ctx</span>',
          '<span class="tag mut">:'+esc(c.port)+'</span>',
          c.dir_size_h?'<span class="tag mut">'+esc(c.dir_size_h)+'</span>':'',
          c.mtp?'<span class="tag ok">MTP</span>':'',
          c.reasoning_effort?'<span class="tag mut">think:'+esc(c.reasoning_effort)+'</span>':'',
          c.key_set?'<span class="tag mut mono" title="API key set (server-side)">key '+esc(c.key_masked)+'</span>':'',
          c.concurrency_note?'<span class="tag warn">'+esc(c.concurrency_note)+'</span>':'',
          isRun?'<span class="tag ok">running</span>':'',
          !c.available?'<span class="tag err">binary missing</span>':'',
        ].filter(Boolean).join(' ');
        return '<label class="frow" style="align-items:flex-start;padding:10px 11px">'
          +'<input type="radio" name="mcfg" value="'+esc(c.path)+'"'+(c.path===MSEL?' checked':'')+'>'
          +'<span style="flex:1;min-width:0"><b>'+esc(c.model_name)+'</b> <span class="hint mono">'+esc(c.filename)+'</span>'
          +'<div class="kvs" style="margin-top:4px">'+tags+'</div></span></label>';
      }).join('');
      $$('#mayaconfigs input[name=mcfg]').forEach(r=>r.addEventListener('change',()=>{MSEL=r.value;drawMaya(MAYA||s,MLIST)}));
    }
  }
  const selObj=(MLIST||[]).find(c=>c.path===MSEL);
  const selRunning=!!(s.running&&selObj&&(s.config_path===selObj.path||s.config_id===selObj.id));
  $('#mayastart').disabled=!MSEL||!!s.running;
  $('#mayaswitch').disabled=!MSEL||!s.running||selRunning;
  $('#mayastop').disabled=!s.running;
  $('#mayakeybtn').disabled=!s.key_set&&!(selObj&&selObj.key_set);
}
async function loadMaya(){
  try{
    const [cfgs,st]=await Promise.all([api('/api/maya/configs'),api('/api/maya/status')]);
    MLIST=(cfgs&&cfgs.configs)||[];
    MAYA=st;
    drawMaya(st,MLIST);
    drawHeader();drawChatTarget();
  }catch(e){}
}
async function refreshMayaLog(){
  try{
    const d=await api('/api/maya/log');
    if(d.path)$('#mayalogpath').textContent=d.path;
    MAYALOGTEXT=d.log||'';
    paintFilteredLog($('#mayalog'),MAYALOGTEXT,'#mayalogfilter','#mayalogauto','#mayalogn');
  }catch(e){}
}
$('#mayadetail').addEventListener('click',e=>{const b=e.target.closest('[data-copy]');if(b)copy(b.dataset.copy,'Base URL')});
$('#mayalogref').addEventListener('click',refreshMayaLog);
let MAYALOGTEXT='';
$('#mayalogfilter').addEventListener('input',()=>paintFilteredLog($('#mayalog'),MAYALOGTEXT,'#mayalogfilter','#mayalogauto','#mayalogn'));
$('#mayalogauto').addEventListener('change',()=>{if($('#mayalogauto').checked)$('#mayalog').scrollTop=1e9});
$('#mayalogcopy').addEventListener('click',()=>copy(MAYALOGTEXT,'Maya log'));
$('#mayastart').addEventListener('click',async()=>{
  if(!MSEL)return;
  $('#mayastart').disabled=true;
  try{
    await post('/api/maya/start',{config:MSEL,switch:false});
    toast('Maya starting — cold start takes 30–60 s','ok');
  }catch(e){toast('Start failed: '+e.message,'err',12000)}
  loadMaya();refreshMayaLog();
});
$('#mayaswitch').addEventListener('click',async()=>{
  if(!MSEL)return;
  if(!await confirmDlg('Switch Maya config','Stop the running Maya server and start the selected config?','Switch',true))return;
  $('#mayaswitch').disabled=true;
  try{
    await post('/api/maya/switch',{config:MSEL,switch:true});
    toast('Switching Maya config — cold start takes 30–60 s','ok');
  }catch(e){toast('Switch failed: '+e.message,'err',12000)}
  loadMaya();refreshMayaLog();
});
$('#mayastop').addEventListener('click',async()=>{
  if(!await confirmDlg('Stop Maya','Stop the running Project Maya server and release VRAM?','Stop',true))return;
  $('#mayastop').disabled=true;
  try{
    const r=await post('/api/maya/stop');
    toast(r.stopped?'Maya stopped & VRAM released':'Stop requested — check log',r.stopped?'ok':'warn');
  }catch(e){toast('Stop failed: '+e.message,'err')}
  loadMaya();refreshMayaLog();
});
$('#mayakeybtn').addEventListener('click',async()=>{
  try{
    const q=MSEL?('&config='+encodeURIComponent(MSEL)):'';
    const d=await api('/api/maya/key?reveal=1'+q);
    if(!d.key_set||!d.key)return toast('No API key configured','warn');
    await copy(d.key,'Maya API key');
  }catch(e){toast('Failed: '+e.message,'err')}
});

/* ============================== HF pull (resumable) ============================== */
let HFREPO='',DLPREV={},DLTIMER=null;
async function hfSearch(){
  const q=$('#hfq').value.trim();if(!q)return;
  $('#hfinfo').textContent='searching…';
  let res;try{res=await api('/api/hf/search?q='+encodeURIComponent(q))}
  catch(e){$('#hfinfo').textContent='';return toast('Search failed: '+e.message,'err')}
  $('#hfinfo').textContent=res.length+' repos';
  $('#hfresults').innerHTML=res.length?res.map(m=>'<div class="frow" data-repo="'+esc(m.id)+'">'
    +'<span style="flex:1;min-width:0"><b>'+esc(m.id)+'</b><br><span class="hint">downloads '
    +n0(m.downloads)+' · likes '+n0(m.likes)+'</span></span><span class="tag">Inspect files</span></div>').join('')
    :'<div class="empty"><b>No repos found</b>Try a broader search term.</div>';
}
$('#hfsearch').addEventListener('click',hfSearch);
$('#hfq').addEventListener('keydown',e=>{if(e.key==='Enter')hfSearch()});
$('#hfresults').addEventListener('click',e=>{const r=e.target.closest('[data-repo]');if(r)hfFiles(r.dataset.repo)});
async function hfFiles(repo){
  HFREPO=repo;
  let files;try{files=await api('/api/hf/files?repo='+encodeURIComponent(repo))}
  catch(e){return toast('Repo lookup failed: '+e.message,'err')}
  $('#hfrepo').textContent=repo;
  const budgetBytes=((MODELS[0]&&MODELS[0].fit&&MODELS[0].fit.budget_mb)||24000)*1048576;
  $('#hffiles').innerHTML=files.length?files.map(f=>{
    const fits=f.size&&f.size*1.12<=budgetBytes;
    return '<label class="frow"><input type="checkbox" value="'+esc(f.path)+'" data-size="'+(f.size||0)+'">'
      +'<span class="p" title="'+esc(f.path)+'">'+esc(f.path)+'</span>'
      +(f.size?'<span class="tag '+(fits?'ok':'warn')+'">'+(fits?'fits VRAM':'large')+'</span>':'')
      +'<span class="tag mut">'+esc(f.size_h)+'</span></label>';
  }).join(''):'<div class="empty"><b>No GGUF files</b>This repo has no .gguf in its root tree.</div>';
  $('#hffilesbox').classList.remove('hide');
  totsize();
}
function totsize(){
  const s=$$('#hffiles input:checked').reduce((a,i)=>a+(+i.dataset.size||0),0);
  const n=$$('#hffiles input:checked').length;
  $('#hftotal').textContent=n?n+' files · '+gib(s):'nothing selected';
}
$('#hffiles').addEventListener('change',totsize);
$('#hfnone').addEventListener('click',()=>{$$('#hffiles input').forEach(i=>i.checked=false);totsize()});
$('#hfpull').addEventListener('click',async()=>{
  const checked=$$('#hffiles input:checked');
  const sel=checked.map(i=>i.value);
  const sizes={};checked.forEach(i=>{sizes[i.value]=Number(i.dataset.size)||0;});
  if(!sel.length)return toast('Select at least one file','warn');
  try{await post('/api/hf/pull',{repo:HFREPO,files:sel,sizes});
    toast('Queued '+sel.length+' file'+(sel.length>1?'s':''),'ok');ensureDl(true);pollDownloads()}
  catch(e){toast('Pull failed: '+e.message,'err',10000)}
});
function ensureDl(on){
  if(on&&!DLTIMER)DLTIMER=setInterval(()=>{if(!document.hidden)poll('downloads',pollDownloads)},1200);
  if(!on&&DLTIMER){clearInterval(DLTIMER);DLTIMER=null}
}
let DL_DONE_IDS=new Set(),DL_SEEDED=false,DL_ACTIVE=0;
async function pollDownloads(){
  let ds;try{ds=await api('/api/downloads')}catch(e){return}
  if(!DL_SEEDED){DL_SEEDED=true;ds.forEach(d=>{if(d.status==='done')DL_DONE_IDS.add(d.id)});}  // finished before this page load
  const activeCount=ds.filter(d=>d.status==='downloading'||d.status==='queued').length;
  DL_ACTIVE=activeCount;DL_LAST=ds;drawJobs();
  const nb=$('#nb-dl');
  if(nb){nb.textContent=String(activeCount);nb.classList.toggle('hide',activeCount===0);}
  let newlyDone=false;
  ds.forEach(d=>{if(d.status==='done'&&!DL_DONE_IDS.has(d.id)){DL_DONE_IDS.add(d.id);newlyDone=true;}});
  if(newlyDone){loadModels();toast('Download finished · model library updated','ok',3200);}
  if(!ds.length){$('#downloads').innerHTML='<span class="hint">No downloads queued.</span>';$('#dlinfo').textContent='';ensureDl(false);return}
  const live=activeCount>0;
  $('#dlinfo').textContent=ds.length+' job'+(ds.length>1?'s':'')+(live?' · active':'');
  $('#downloads').innerHTML=ds.map(d=>{
    const pct=d.total?Math.round(100*d.done/d.total):0;
    const now=Date.now(),p=DLPREV[d.id]||{d:d.done,t:now};
    const dt=(now-p.t)/1000,spd=dt>0.4?(d.done-p.d)/dt:null;
    if(d.status==='downloading'&&dt>0.4)DLPREV[d.id]={d:d.done,t:now};
    const eta=(spd>0&&d.total&&d.done<d.total)?fmtUp((d.total-d.done)/spd):null;
    const kind=d.status==='done'?'ok':d.status==='error'?'err':(d.status==='paused'||d.status==='cancelled')?'warn':'acc';
    const canResume=d.status==='paused'||d.status==='error'||d.status==='cancelled';
    const dis=DL_BUSY.has(d.id)?' disabled':'';
    return '<div class="dl"><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">'
      +'<span style="flex:1;min-width:0;font-family:var(--mono);font-size:12px" title="'+esc(d.dest)+'">'+esc(d.file)+'</span>'
      +'<span class="tag '+kind+'">'+esc(d.status)+'</span>'
      +(d.total?'<span class="tag mut">'+pct+'% · '+gib(d.done)+' / '+gib(d.total)+'</span>':'')
      +(d.status==='downloading'&&spd!=null?'<span class="tag mut">'+(spd/1048576).toFixed(1)+' MB/s</span>':'')
      +(d.status==='downloading'&&eta?'<span class="tag mut">ETA '+eta+'</span>':'')
      +(d.status==='downloading'?'<button class="btn xs" data-pause="'+esc(d.id)+'"'+dis+'>Pause</button>':'')
      +(canResume?'<button class="btn xs primary" data-resume="'+esc(d.id)+'"'+dis+'>Resume</button>':'')
      +(d.status!=='done'?'<button class="btn xs danger" data-cancel="'+esc(d.id)+'"'+dis+'>Cancel</button>':'')
      +'</div>'+(d.total?'<div class="meter"><i style="width:'+pct+'%"></i></div>':'')
      +(d.error?'<p class="hint" style="color:var(--err);margin:5px 0 0">'+esc(d.error)+'</p>':'')+'</div>';
  }).join('');
  ensureDl(live);
}
let DL_LAST=[];
const DL_BUSY=new Set();  // ids with a pause/resume/cancel in flight (survives the 1.2 s re-render)
async function dlAction(btn,verb,url,body,after){
  if(DL_BUSY.has(body.id))return;
  DL_BUSY.add(body.id);btn.disabled=true;
  try{await post(url,body);if(after)after();}
  catch(err){toast(verb+' failed: '+err.message,'err');}
  finally{DL_BUSY.delete(body.id);btn.disabled=false;pollDownloads();}
}
$('#downloads').addEventListener('click',async e=>{
  const p=e.target.closest('[data-pause]');
  if(p)return dlAction(p,'Pause','/api/downloads/cancel',{id:p.dataset.pause,delete_part:false});
  const r=e.target.closest('[data-resume]');
  if(r)return dlAction(r,'Resume','/api/downloads/resume',{id:r.dataset.resume},()=>ensureDl(true));
  const c=e.target.closest('[data-cancel]');
  if(c){
    const d=DL_LAST.find(x=>x.id===c.dataset.cancel)||{};
    const part=d.done?gib(d.done):'the';
    if(!await confirmDlg('Cancel download','Cancel <b>'+esc(d.file||'this download')+'</b> and delete '+esc(part)
      +' partial <code>.part</code> file? It cannot be resumed afterwards.<br><br>Use <b>Pause</b> to keep it.','Delete partial',true))return;
    return dlAction(c,'Cancel','/api/downloads/cancel',{id:c.dataset.cancel,delete_part:true});
  }
});

/* ============================== settings ============================== */
/* ============================== engine setup ============================== */
let SETUP=null,SETUPTIMER=null,SETUP_SEEN=null;
async function loadSetup(){
  try{SETUP=await api('/api/setup/status');drawSetup()}catch(e){}
}
function drawSetup(){
  if(!SETUP)return;
  const L=SETUP.llama||{},S=SETUP.strata||{},A=SETUP.avalon||{},J=SETUP.job||{};
  const chip=(id,ok,txt)=>{const c=$(id);c.textContent=txt;c.className='tag '+(ok?'ok':'err')};
  chip('#setup-llama-chip',L.installed,L.installed?(L.update_available?'update available':'installed'):'not installed');
  $('#setup-llama-detail').innerHTML=[L.version?('version '+L.version):null,L.binary?('bin '+L.binary):null,
    L.update_available?('latest release '+(L.latest||'')):null,L.platform?('target '+L.platform):null]
    .filter(Boolean).map(x=>'<span class="tag">'+esc(x)+'</span>').join('');
  $('#setup-llama-btn').textContent=L.installed?(L.update_available?'Update to '+(L.latest||'latest'):'Reinstall latest'):'Install latest';
  chip('#setup-strata-chip',S.installed,S.installed?'installed':'not installed');
  $('#setup-strata-detail').innerHTML=S.binary?'<span class="tag">bin '+esc(S.binary)+'</span>':'<span class="hint">official one-line installer</span>';
  chip('#setup-avalon-chip',A.installed,A.installed?'built':(A.source_exists?'source present':'no source'));
  $('#setup-avalon-detail').innerHTML=[A.source?('src '+A.source):null,A.installed?('bin '+A.binary):null]
    .filter(Boolean).map(x=>'<span class="tag">'+esc(x)+'</span>').join('')||'<span class="hint">clone Avalon into ~/avalon first</span>';
  $('#setup-avalon-btn').disabled=!A.source_exists;
  const jc=$('#setupjobchip');
  jc.textContent=J.state==='running'?(J.name||'job')+'…':J.state;
  jc.className='tag '+(J.state==='running'?'warn':J.state==='failed'?'err':J.state==='done'?'ok':'mut');
  const box=$('#setuplog');
  if(J.log&&J.log.length){box.classList.remove('hide');paintInto(box,J.log.join('\n'))}
  const running=J.state==='running';
  $$('#t-settings button[id^="setup-"][id$="-btn"]').forEach(b=>b.disabled=running);
  if(!A.source_exists)$('#setup-avalon-btn').disabled=true;
  if(running&&!SETUPTIMER)SETUPTIMER=setInterval(()=>{if(!document.hidden)poll('setup',loadSetup);if(tab!=='settings'){clearInterval(SETUPTIMER);SETUPTIMER=null}},1500);
  if(!running&&SETUPTIMER){clearInterval(SETUPTIMER);SETUPTIMER=null}
  // SETUP is replaced on every load, so remember which job outcome was already announced;
  // the first load only records it (a job that finished before this page load is not news).
  const jk=(J.name||'')+':'+(J.started||0)+':'+(J.state||'');
  if(SETUP_SEEN===null)SETUP_SEEN=jk;
  else if(jk!==SETUP_SEEN){
    SETUP_SEEN=jk;
    if(J.state==='done'){toast('Engine setup finished','ok');loadSettings();loadModels();pollStatus(true)}
    if(J.state==='failed')toast('Engine setup failed. See the log in Settings.','err',8000,{actions:[{label:'Open log',run:()=>setTab('settings')}]});
  }
  drawJobs();
}
async function setupInstall(engine,variant,msg){
  if(!await confirmDlg('Engine setup',msg,'Install',false))return;
  try{await post('/api/setup/install',{engine,variant,confirm:true});toast('Setup started: '+engine,'ok');loadSetup()}
  catch(e){toast('Setup failed: '+e.message,'err',8000)}
}
$('#setup-llama-btn').addEventListener('click',()=>{
  const v=$('#setup-llama-variant').value;
  setupInstall('llama',v,'Download the latest official llama.cpp release build for this machine ('+(SETUP&&SETUP.llama.platform||'')+'), unpack it under the panel data dir, and point server_binary at it?');
});
$('#setup-strata-btn').addEventListener('click',()=>{
  setupInstall('strata','auto','Run the official Strata installer script on this machine? It downloads the engine for your GPU.');
});
$('#setup-avalon-btn').addEventListener('click',()=>{
  setupInstall('avalon','auto','Configure and build llama-server from ~/avalon (cmake, full target)? This can take a while.');
});

async function loadSettings(){
  try{
    const s=await api('/api/settings');
    $('#set-dirs').value=(s.model_dirs||[]).join('\n');
    $('#set-bin').value=s.server_binary||'';
    $('#set-ctx').value=s.ctx||16384;
    $('#set-port').value=s.port_base||8081;
    const mLan=!!s.model_server_lan;
    $('#set-modelhost').checked=mLan;
    $('#sethostwrap').classList.toggle('on',mLan);
    $('#set-modelhost-hint').textContent=mLan
      ?('Binds 0.0.0.0 · reachable on LAN at '+(s.lan_ip||'127.0.0.1'))
      :'Binds 127.0.0.1 (this machine only)';
    $('#set-idle').value=s.idle_unload_min||0;
    $('#set-reserve').value=s.vram_reserve_mb!=null?s.vram_reserve_mb:512;
    $('#set-hftok').value='';
    $('#set-hf-status').textContent=s.hf_token_set?'configured ('+s.hf_token_preview+')':'not set';
    $('#set-stratabin').value=s.strata_bin||'';
    $('#set-strata-status').textContent=s.strata_installed?'found: '+(s.strata_bin_resolved||''):'not found';
    $('#set-strataalias').value=s.strata_alias||'';
    $('#set-stratakey').value='';
    $('#set-stratakey-status').textContent=s.strata_api_key_set?'overridden ('+s.strata_api_key_masked+')':'not set (Strata owns its key)';
    if($('#set-agenturl')){$('#set-agenturl').value=s.agent_llm_url||'';}
    if($('#set-agentmodel')){$('#set-agentmodel').value=s.agent_llm_model||'';}
    if($('#set-agentkey')){$('#set-agentkey').value='';}
    if($('#set-agentkey-status')){$('#set-agentkey-status').textContent=s.agent_llm_key_set?'saved ('+s.agent_llm_key_masked+')':'not set';}
    if($('#set-agentfallback')){$('#set-agentfallback').checked=s.agent_llm_fallback_local!==false;}
    const c=s.caps||{};
    $('#set-caps-badge').textContent=c.exists?'binary verified':'binary missing';
    $('#set-caps-badge').className='tag '+(c.exists?'ok':'err');
    $('#set-bin-ver').textContent=c.version||'';
    const FLAGS={fa_value:'-fa on|off',ncmoe:'--n-cpu-moe',metrics:'--metrics',fit:'--fit',ctk:'-ctk / -ctv',mlock:'--mlock',no_mmap:'--no-mmap',
      parallel:'--parallel',draft:'--model-draft',draft_max:'--draft-max',ot:'-ot',tensor_split:'--tensor-split',tbatch:'--threads-batch',keep:'--keep',jinja:'--jinja'};
    $('#set-bin-flags').innerHTML=c.exists
      ?'<span class="hint">Supported flags:</span>'+Object.keys(FLAGS)
        .map(k=>'<span class="tag '+(c[k]?'ok':'mut')+'" title="'+(c[k]?'Supported by this build':'Not supported by this build')+'">'+esc(FLAGS[k])+(c[k]?' ✓':' –')+'</span>').join('')
      :'<span class="hint">Flag support is checked once the llama-server binary is found (install it under Engine setup above).</span>';
    $('#set-disks').innerHTML=(s.disks||[]).map(d=>d.exists?d.path+': '+d.free_gb+' GB free':d.path+': missing').join(' · ');
    loadPanelProc();
  }catch(e){toast('Failed to load settings: '+e.message,'err')}
}
$('#set-modelhost').addEventListener('change',e=>{
  const on=e.target.checked;
  $('#sethostwrap').classList.toggle('on',on);
  $('#set-modelhost-hint').textContent=on
    ?('Will bind 0.0.0.0 (LAN: '+(MODEL_HOST_STATE.ip||'127.0.0.1')+'). Click Save settings to apply.')
    :'Will bind 127.0.0.1 (this machine only). Click Save settings to apply.';
});
$('#set-reload').addEventListener('click',loadSettings);
$('#set-save').addEventListener('click',async()=>{
  const btn=$('#set-save');btn.disabled=true;
  try{
    const dirs=$('#set-dirs').value.split('\n').map(x=>x.trim()).filter(Boolean);
    await post('/api/settings',{
      model_dirs:dirs,
      server_binary:$('#set-bin').value.trim(),
      ctx:Number($('#set-ctx').value)||16384,
      port_base:Number($('#set-port').value)||8081,
      model_server_host:$('#set-modelhost').checked?'0.0.0.0':'127.0.0.1',
      idle_unload_min:Number($('#set-idle').value)||0,
      vram_reserve_mb:Number($('#set-reserve').value)||0,
      hf_token:$('#set-hftok').value.trim(),
      strata_bin:$('#set-stratabin').value.trim(),
      strata_alias:$('#set-strataalias').value.trim(),
      strata_api_key:$('#set-stratakey').value.trim(),
      agent_llm_url:$('#set-agenturl')?$('#set-agenturl').value.trim():undefined,
      agent_llm_model:$('#set-agentmodel')?$('#set-agentmodel').value.trim():undefined,
      agent_llm_key:$('#set-agentkey')?$('#set-agentkey').value.trim():undefined,
      agent_llm_fallback_local:$('#set-agentfallback')?$('#set-agentfallback').checked:undefined
    });
    toast('Settings saved','ok');
    await Promise.all([loadSettings(),loadModels(),loadModelHost(),loadAvalonAccess(),loadAvalon(),pollStatus(true),loadAgentProvider(),loadAgentStatus()]);
  }catch(e){toast('Save failed: '+e.message,'err')}
  btn.disabled=false;
});

/* ============================== panel process ============================== */
const panelPing=()=>api('/api/panel/ping');
async function loadPanelProc(){
  try{
    const p=await panelPing();
    $('#panel-proc-chip').textContent='pid '+p.pid;
    $('#panel-proc-chip').className='tag ok';
    $('#panel-proc-detail').textContent='up '+fmtUp(p.uptime_s)+' · port '+p.port+(p.restartable?'':' · restart unavailable');
    $('#panelrestart').disabled=!p.restartable;
  }catch(e){
    $('#panel-proc-chip').textContent='unreachable';
    $('#panel-proc-chip').className='tag err';
  }
}
async function waitForPanelRestart(before){
  // execv keeps the PID, so watch started_at instead; every poll during the swap fails.
  for(let i=0;i<120;i++){
    await new Promise(r=>setTimeout(r,500));
    try{
      const p=await panelPing();
      if(p.ok&&p.started_at!==before){location.reload();return}
    }catch(e){}
  }
  toast('Panel never answered after restart. Check the service log.','err',15000);
}
$('#panelrestart').addEventListener('click',async()=>{
  if(!await confirmDlg('Restart panel','Re-exec the panel process now? Running models are not stopped, and this tab reconnects automatically.','Restart',true))return;
  const btn=$('#panelrestart');
  let before=null;
  try{before=(await panelPing()).started_at}catch(e){}
  btn.disabled=true;btn.textContent='Restarting…';
  try{await post('/api/panel/restart',{delay_ms:600})}
  catch(e){btn.disabled=false;btn.textContent='Restart panel';return toast('Restart failed: '+e.message,'err')}
  toast('Panel restarting…','warn',4000);
  waitForPanelRestart(before);
});

/* ============================== command palette (Ctrl/Cmd+K) ============================== */
let PAL_ITEMS=[],PAL_IDX=0;
function buildPaletteItems(){
  const items=[];
  TABS.forEach((t,i)=>items.push({label:'Go to '+(TAB_TITLES[t]||t),sub:tabKey(i)?'Shortcut '+tabKey(i):'',run:()=>setTab(t)}));
  items.push({label:'Run one-click benchmark on active server',sub:'llama.cpp',run:()=>{setTab('server');$('#benchrun').click()}});
  if(ACTIVE&&ACTIVE.running){
    items.push({label:'Stop active llama-server ('+ACTIVE.alias+')',sub:':'+ACTIVE.port,run:()=>$('#srvstop').click()});
  }
  if(AV&&AV.running){
    items.push({label:'Stop Avalon ('+(AV.profile||'running')+')',sub:':'+(AV.port||8086),run:()=>$('#avalonstop').click()});
  }else if(ALIST&&ALIST.some(p=>p.available)){
    items.push({label:'Start Avalon ('+(ASEL||'flagship')+')',sub:'Avalon',run:()=>{setTab('avalon');$('#avalonstart').click()}});
  }
  (AVSNAPS||[]).forEach(s=>{
    items.push({label:'Launch Avalon snapshot: '+s.name,sub:s.profile||'snapshot',run:async()=>{
      try{await post('/api/avalon/snapshots/launch',{id:s.id});toast('Avalon starting: '+s.name,'ok');setTab('avalon');loadAvalon();}
      catch(e){toast('Launch failed: '+e.message,'err',10000)}
    }});
  });
  if(STRATA&&STRATA.running){
    items.push({label:'Stop Strata ('+(STRATA.model||'model')+')',sub:':'+(STRATA.port||''),run:()=>$('#stratastopbtn').click()});
  }
  if(MAYA&&MAYA.running){
    items.push({label:'Stop Maya ('+(MAYA.alias||MAYA.model_name||'maya')+')',sub:':'+(MAYA.port||''),run:()=>$('#mayastop').click()});
  }
  items.push({label:'Strata launch options…',sub:'Strata',run:()=>{setTab('strata');if($('#strataformcard').classList.contains('hide'))$('#st-toggleform').click()}});
  items.push({label:'Engine setup (llama.cpp / Strata / Avalon)',sub:'Settings',run:()=>{setTab('settings');loadSetup()}});
  items.push({label:'Restart the panel process',sub:'Panel',run:()=>{setTab('settings');loadPanelProc();$('#panelrestart').click()}});
  items.push({
    label:MODEL_HOST_STATE.lan?'Switch model servers to 127.0.0.1 (this machine only)':'Host model servers on 0.0.0.0 (LAN)',
    sub:'currently '+(MODEL_HOST_STATE.host||'127.0.0.1'),
    run:()=>toggleModelHost(!MODEL_HOST_STATE.lan)
  });
  items.push({label:'Toggle light / dark theme',sub:'Appearance',run:()=>$('#theme').click()});
  items.push({label:'Rescan model directories',sub:'Models',run:()=>$('#rescan').click()});
  MODELS.forEach(m=>{
    items.push({
      label:'Load model: '+m.name,
      sub:m.arch+' · '+m.quant+' · '+m.size_h+(m.fit?' · '+m.fit.label:''),
      run:async()=>{
        try{await launchWithConflictRetry(Object.assign({},m.saved_profile||{},{model:m.path}),m.name);
          toast('Loading '+m.name+'…','ok');pollStatus(true)}
        catch(e){if(!e.cancelled)toast('Start failed: '+e.message,'err')}
      }
    });
    items.push({
      label:'Tune & Optimize: '+m.name,
      sub:'Open Launch & Config Optimizer',
      run:()=>openLaunchModal(m)
    });
  });
  return items;
}
function renderPalette(){
  const q=($('#pal-q').value||'').trim().toLowerCase();
  const matched=PAL_ITEMS.filter(it=>!q||(it.label+' '+it.sub).toLowerCase().includes(q)).slice(0,24);
  if(PAL_IDX>=matched.length)PAL_IDX=0;
  $('#pal-list').innerHTML=matched.length?matched.map((it,i)=>
    '<button type="button" class="pal-item'+(i===PAL_IDX?' sel':'')+'" data-pi="'+i+'">'
    +'<span class="pi-main">'+esc(it.label)+'</span><span class="pi-sub">'+esc(it.sub)+'</span></button>'
  ).join(''):'<div class="empty">No matching commands or models</div>';
  $('#pal-list')._matched=matched;
  const selEl=$('#pal-list .pal-item.sel');
  if(selEl)selEl.scrollIntoView({block:'nearest'});
}
function openPalette(){
  PAL_ITEMS=buildPaletteItems();PAL_IDX=0;
  $('#pal-q').value='';
  renderPalette();
  $('#cmdpal').showModal();
  $('#pal-q').focus();
}
$('#cmdbtn').addEventListener('click',openPalette);
$('#pal-q').addEventListener('input',()=>{PAL_IDX=0;renderPalette()});
$('#pal-q').addEventListener('keydown',e=>{
  const m=$('#pal-list')._matched||[];
  if(e.key==='ArrowDown'){e.preventDefault();PAL_IDX=(PAL_IDX+1)%Math.max(1,m.length);renderPalette();}
  else if(e.key==='ArrowUp'){e.preventDefault();PAL_IDX=(PAL_IDX-1+Math.max(1,m.length))%Math.max(1,m.length);renderPalette();}
  else if(e.key==='Enter'&&m[PAL_IDX]){e.preventDefault();$('#cmdpal').close();m[PAL_IDX].run();}
});
$('#pal-list').addEventListener('click',e=>{
  const b=e.target.closest('[data-pi]');if(!b)return;
  const m=($('#pal-list')._matched||[])[Number(b.dataset.pi)];
  if(m){$('#cmdpal').close();m.run();}
});

/* ============================== optimization agent & sidebar ============================== */
let AG_LAST_RESULT=null,AG_PROV_PRESETS={},AG_MAYA_CFGS=[];
async function syncAgentModelOptions(){
  const sel=$('#ag-model');if(!sel)return;
  const eng=$('#ag-engine').value;
  if(eng==='llama'){
    sel.innerHTML='<option value="">(auto-select active / pinned)</option>'
      +MODELS.map(m=>'<option value="'+esc(m.path)+'">'+esc(m.name)+' ('+esc(m.quant)+(m.moe?' · MoE':'')+')</option>').join('');
  }else if(eng==='avalon'){
    sel.innerHTML='<option value="flagship">flagship</option><option value="prefast">prefast</option><option value="compact">compact</option>';
  }else if(eng==='maya'){
    try{const d=await api('/api/maya/configs');AG_MAYA_CFGS=d.configs||[];}catch(e){}
    sel.innerHTML='<option value="">(auto-select best Maya config)</option>'
      +AG_MAYA_CFGS.map(c=>'<option value="'+esc(c.id)+'">'+esc(c.model_name)+' ('+esc(c.engine)+(c.quant?' · '+esc(c.quant):'')+(c.mtp?' · MTP':'')+')</option>').join('');
  }else{
    sel.innerHTML='<option value="">(Strata default / active)</option>'
      +MODELS.map(m=>'<option value="'+esc(m.path)+'">'+esc(m.name)+'</option>').join('');
  }
}
$('#ag-engine')?.addEventListener('change',syncAgentModelOptions);

/* Agent LLM Provider (Hermes-style presets + Custom + Always-On Model Polling) */
async function loadAgentProvider(){
  try{
    const d=await api('/api/agent/provider');
    AG_PROV_PRESETS=d.presets||{};
    const sel=$('#ag-prov-select');
    if(sel&&!sel.options.length){
      sel.innerHTML=Object.entries(AG_PROV_PRESETS).map(([k,v])=>'<option value="'+esc(k)+'">'+esc(v.label)+'</option>').join('');
    }
    if(sel)sel.value=d.provider||'custom';
    if($('#ag-prov-url'))$('#ag-prov-url').value=d.url||(AG_PROV_PRESETS[d.provider]?.url||'');
    if($('#ag-prov-model'))$('#ag-prov-model').value=d.model||'';
    if($('#ag-prov-headers'))$('#ag-prov-headers').value=d.headers||'';
    if($('#ag-prov-key'))$('#ag-prov-key').value='';
    if($('#ag-prov-key-status'))$('#ag-prov-key-status').textContent=d.key_set?'saved ('+d.key_masked+')':'not set';
    if($('#ag-prov-fallback'))$('#ag-prov-fallback').checked=d.fallback_local!==false;
    pollAgentProviderModels(true);
  }catch(e){}
}
async function pollAgentProviderModels(silent){
  const chip=$('#ag-prov-models-chip'),msg=$('#ag-prov-msg');
  if(chip)chip.textContent='polling models…';
  try{
    const prov=$('#ag-prov-select')?.value||'custom';
    const url=($('#ag-prov-url')?.value||'').trim();
    const api_key=($('#ag-prov-key')?.value||'').trim();
    const r=await post('/api/agent/provider/models',{provider:prov,url,api_key});
    const list=r.models||[];
    if(chip){chip.textContent='models: '+list.length;chip.className='tag '+(list.length?'ok':'mut');}
    const dl=$('#ag-prov-models-dl'),pk=$('#ag-prov-model-pick');
    if(dl)dl.innerHTML=list.map(m=>'<option value="'+esc(m)+'"></option>').join('');
    if(pk){
      const cur=$('#ag-prov-model')?.value||'';
      pk.innerHTML='<option value="">— '+(list.length?list.length+' polled models':'no models polled')+' —</option>'
        +list.map(m=>'<option value="'+esc(m)+'"'+(m===cur?' selected':'')+'>'+esc(m)+'</option>').join('');
    }
    if(msg)msg.textContent=r.error?r.error:(list.length?'Polled '+list.length+' model(s) from '+r.url:'');
  }catch(e){
    if(chip){chip.textContent='models: err';chip.className='tag warn';}
    if(!silent)toast('Model poll failed: '+e.message,'warn');
  }
}
$('#ag-prov-select')?.addEventListener('change',()=>{
  const p=AG_PROV_PRESETS[$('#ag-prov-select').value];
  if(p&&typeof p.url==='string')$('#ag-prov-url').value=p.url;
  pollAgentProviderModels(true);
});
$('#ag-prov-url')?.addEventListener('blur',()=>pollAgentProviderModels(true));
$('#ag-prov-key')?.addEventListener('blur',()=>pollAgentProviderModels(true));
$('#ag-prov-model-pick')?.addEventListener('change',()=>{
  const v=$('#ag-prov-model-pick').value;if(v)$('#ag-prov-model').value=v;
});
$('#ag-prov-poll')?.addEventListener('click',()=>pollAgentProviderModels(false));
$('#ag-prov-save')?.addEventListener('click',async()=>{
  const btn=$('#ag-prov-save');btn.disabled=true;
  try{
    const prov=$('#ag-prov-select').value;
    const url=$('#ag-prov-url').value.trim();
    const model=$('#ag-prov-model').value.trim();
    const fallback=$('#ag-prov-fallback').checked;
    const res=await post('/api/agent/provider',{
      provider:prov,
      url:url,
      model:model,
      api_key:$('#ag-prov-key').value.trim(),
      headers:$('#ag-prov-headers').value.trim(),
      fallback_local:fallback
    });
    if($('#set-agenturl'))$('#set-agenturl').value=res.url||'';
    if($('#set-agentmodel'))$('#set-agentmodel').value=res.model||'';
    if($('#set-agentfallback'))$('#set-agentfallback').checked=res.fallback_local!==false;
    if(res.status)renderAgentLlmChip(res.status);
    if(prov!=='local_fallback'&&!model){
      toast('Saved, but Model ID is empty — pick or enter a model to enable LLM mode','warn',8000);
    }else{
      toast('Agent LLM provider saved','ok');
    }
    await Promise.all([loadAgentProvider(),loadAgentStatus()]);
  }catch(e){toast('Save provider failed: '+e.message,'err')}
  btn.disabled=false;
});
$('#ag-prov-test')?.addEventListener('click',async()=>{
  const btn=$('#ag-prov-test');btn.disabled=true;
  try{
    const r=await post('/api/agent/provider/test',{});
    if(r.ok){toast('Provider OK ('+r.latency_ms+'ms): '+r.reply,'ok');if($('#ag-prov-msg'))$('#ag-prov-msg').textContent='Connected ('+r.latency_ms+' ms): '+r.reply;}
    else{toast('Provider test failed: '+(r.error||'check config'),'err');if($('#ag-prov-msg'))$('#ag-prov-msg').textContent=r.error||'Test failed';}
  }catch(e){toast('Test failed: '+e.message,'err')}
  btn.disabled=false;
});

function buildAgentPayload(){
  const eng=$('#ag-engine').value;
  const constraints={};
  const mc=Number($('#ag-minctx').value)||0;if(mc>0)constraints.min_ctx=mc;
  const hr=Number($('#ag-headroom').value)||0;if(hr>0)constraints.vram_headroom_mb=hr;
  return {
    engine:eng,
    goal:$('#ag-goal').value,
    model:eng==='avalon'?'':$('#ag-model').value,
    profile:eng==='avalon'?($('#ag-model').value||'flagship'):'flagship',
    constraints,
    user_prompt:$('#ag-prompt').value.trim(),
    max_trials:Number($('#ag-trials').value)||5
  };
}

function renderAgentResult(title,data){
  AG_LAST_RESULT=data;
  $('#ag-result-card').classList.remove('hide');
  $('#ag-result-title').textContent=title;
  const moe=data.moe;
  $('#ag-result-moe').innerHTML=moe
    ?('<span class="tag '+(moe.feasible?'ok':'err')+'">'+(moe.is_moe?'MoE · '+esc(moe.strategy):esc(moe.strategy))+'</span>'
      +(moe.gpu_hot_path_mb?'<span class="tag mut">GPU hot: '+moe.gpu_hot_path_mb+' MB</span>':'')
      +(moe.cpu_cold_experts_mb?'<span class="tag mut">CPU experts: '+moe.cpu_cold_experts_mb+' MB</span>':'')
      +(data.fit?'<span class="tag '+(data.fit.status==='fit'?'ok':data.fit.status==='tight'?'warn':'err')+'">'+esc(data.fit.badge)+' ('+data.fit.pct+'%)</span>':''))
    :'';
  const notes=data.notes||data.remediation_steps||[];
  const extra=data.llm_analysis||data.llm_diagnosis||'';
  $('#ag-result-notes').innerHTML=(notes.map(n=>'<div>• '+esc(n)+'</div>').join(''))
    +(extra?'<div style="margin-top:8px;padding:8px;border-left:2px solid var(--acc);background:var(--bg-2)">'+esc(extra)+'</div>':'');
  const cfg=data.config||data.fix_config;
  $('#ag-result-cfg').textContent=cfg?JSON.stringify(cfg,null,2):(data.cause||'No config changes proposed.');
  $('#ag-apply-btn').classList.toggle('hide',!cfg);
  $('#ag-save-preset-btn').classList.toggle('hide',!cfg);
}

function renderAgentLlmChip(lm){
  lm=lm||{};
  const ltxt=lm.mode==='external'?'LLM: '+lm.model:(lm.mode==='local_fallback'?'LLM: local fallback':'rules only');
  if($('#ag-llm-chip')){$('#ag-llm-chip').textContent=ltxt;$('#ag-llm-chip').className='tag '+(lm.available?'ok':'mut');}
  if($('#ag-sb-llm')){$('#ag-sb-llm').textContent=ltxt;$('#ag-sb-llm').className='tag '+(lm.available?'ok':'mut');}
}

async function loadAgentStatus(){
  try{
    const d=await api('/api/agent/status');
    renderAgentLlmChip(d.llm);
    renderTuneStatus(d.tune);
  }catch(e){}
}

function renderTuneStatus(t){
  TUNE_ST=t||null;drawJobs();
  const running=!!(t&&t.running);
  if($('#ag-tune-chip')){$('#ag-tune-chip').textContent=running?'tuning…':(t&&t.session?t.session.state:'idle');$('#ag-tune-chip').className='tag '+(running?'acc':'mut');}
  if(!t||!t.session){$('#ag-tune-card')?.classList.add('hide');return;}
  const s=t.session;
  $('#ag-tune-card').classList.remove('hide');
  $('#ag-tune-state').textContent=s.state+' · '+s.completed_trials+'/'+s.max_trials+' trials';
  $('#ag-tune-trials').innerHTML=(s.trials||[]).map(tr=>
    '<div class="kvs" style="margin-bottom:4px">'
    +'<span class="tag '+(tr.ok?'ok':'err')+'">#'+tr.index+' '+esc(tr.label)+'</span>'
    +(tr.ok?'<span class="tag acc">'+tr.metrics.tok_s+' tok/s</span><span class="tag mut">TTFT '+tr.metrics.ttft_ms+'ms</span><span class="tag mut">VRAM '+tr.metrics.vram_mb+' MB</span><span class="tag mut">score '+tr.score+'</span>'
      :'<span class="hint">'+esc(tr.error||'failed')+'</span>')
    +'</div>'
  ).join('')||'<span class="hint">Starting first trial…</span>';
  $('#ag-tune-log').textContent=(s.log||[]).join('\n');
}

async function loadAgentCheckpoints(){
  try{
    const d=await api('/api/agent/checkpoints');
    const cps=d.checkpoints||[];
    $('#ag-checkpoints').innerHTML=cps.length?cps.map(c=>
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid var(--bd)">'
      +'<div><div style="font-weight:600;font-size:12.5px">'+esc(c.label)+'</div><div class="hint">'+esc(c.id)+' · '+esc(c.engine)+' · '+new Date(c.ts*1000).toLocaleString()+'</div></div>'
      +'<div style="display:flex;gap:4px">'
      +'<button class="btn xs" data-cp-restore="'+esc(c.id)+'" data-cp-engine="'+esc(c.engine)+'">Restore</button>'
      +'<button class="btn xs danger" data-cp-del="'+esc(c.id)+'" aria-label="Delete checkpoint">×</button>'
      +'</div></div>'
    ).join(''):'<span class="hint">No checkpoints yet. One is auto-created before any Apply or Auto-Tune.</span>';
  }catch(e){}
}

async function loadAgentPresets(){
  try{
    const d=await api('/api/agent/presets');
    const ps=d.presets||[];
    $('#ag-presets').innerHTML=ps.length?ps.map(p=>
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid var(--bd)">'
      +'<div><div style="font-weight:600;font-size:12.5px">'+esc(p.name)+' <span class="tag mut">'+esc(p.engine)+'</span></div>'
      +'<div class="hint">'+esc(p.notes||p.goal)+'</div></div>'
      +'<div style="display:flex;gap:4px">'
      +'<button class="btn xs primary" data-pre-apply="'+esc(p.id)+'">Apply</button>'
      +(p.builtin?'':'<button class="btn xs danger" data-pre-del="'+esc(p.id)+'" aria-label="Delete preset">×</button>')
      +'</div></div>'
    ).join(''):'<span class="hint">No presets.</span>';
    $('#ag-presets')._items=ps;
  }catch(e){}
}

async function loadAgentMemory(){
  try{
    const m=await api('/api/agent/memory');
    const cal=m.vram_calibration||{};
    const best=m.best||[];
    $('#ag-memory').innerHTML=
      '<div class="kvs" style="margin-bottom:8px">'
      +'<span class="tag mut">Trials: '+m.trial_count+'</span>'
      +'<span class="tag ok">Winners: '+m.best_count+'</span>'
      +'<span class="tag mut">Failure signatures: '+m.failure_count+'</span>'
      +'<span class="tag acc">VRAM calibration samples: '+(cal.total_samples||0)+'</span>'
      +'</div>'
      +(best.length?best.slice(0,8).map(b=>
        '<div class="hint" style="padding:3px 0">• <b>'+esc(b.engine)+'</b> / '+esc(b.model_key)+' ('+esc(b.goal)+'): '
        +((b.metrics&&b.metrics.tok_s)?b.metrics.tok_s+' tok/s, '+b.metrics.vram_mb+' MB VRAM':'recorded')+'</div>'
      ).join(''):'<span class="hint">Run Active Auto-Tune to record empirically verified winners & calibrate VRAM estimates.</span>');
  }catch(e){}
}

async function loadAgentAll(){
  syncAgentModelOptions();
  const sm=$('#ag-spec-model');
  if(sm)sm.innerHTML='<option value="">(auto-select active / pinned)</option>'+MODELS.map(m=>'<option value="'+esc(m.path)+'">'+esc(m.name)+'</option>').join('');
  await Promise.all([loadAgentStatus(),loadAgentProvider(),loadAgentCheckpoints(),loadAgentPresets(),loadAgentMemory(),loadThermalGuard()]);
}

/* Phase 2 UI: Thermal Guard */
async function loadThermalGuard(){
  try{
    const d=await api('/api/agent/thermal');
    const c=d.config||{};
    if($('#tg-warn'))$('#tg-warn').value=c.warn_temp_c||80;
    if($('#tg-throttle'))$('#tg-throttle').value=c.throttle_temp_c||88;
    if($('#tg-kill'))$('#tg-kill').value=c.kill_temp_c||95;
    if($('#tg-cool'))$('#tg-cool').value=c.cool_temp_c||70;
    if($('#tg-pwrpct'))$('#tg-pwrpct').value=c.power_throttle_pct||15;
    if($('#tg-vrampct'))$('#tg-vrampct').value=c.vram_pressure_pct||92;
    if($('#tg-enabled'))$('#tg-enabled').checked=!!c.enabled;
    if($('#tg-autoact'))$('#tg-autoact').checked=!!c.auto_act;
    const ch=$('#tg-state-chip');
    if(ch){
      ch.textContent=d.state+(d.hw_override_active?' · hw override':'');
      ch.className='tag '+(d.level===0?'ok':d.level===1?'warn':'err');
    }
    const hc=d.hw_caps||{};
    if($('#tg-hw-hint')&&hc.setup_hint){
      $('#tg-hw-hint').textContent=(hc.vendor&&hc.vendor!=='none'
        ?'GPU: '+hc.vendor+' · fan control '+(hc.fan_writable?'available':'unavailable')+' · power limit '+(hc.power_writable?'available':'unavailable')+'. '
        :'')+(hc.setup_hint||'');
    }
    const evs=d.events||[];
    if($('#tg-events')){
      $('#tg-events').innerHTML=evs.length?evs.slice(0,6).map(e=>'<div>• ['+new Date(e.ts*1000).toLocaleTimeString()+'] <b>'+esc(e.action)+'</b>: '+esc(e.detail)+'</div>').join(''):'No thermal events recorded.';
    }
  }catch(e){}
}
$('#tg-save')?.addEventListener('click',async()=>{
  try{
    await post('/api/agent/thermal/config',{
      enabled:$('#tg-enabled').checked,auto_act:$('#tg-autoact').checked,
      warn_temp_c:Number($('#tg-warn').value),throttle_temp_c:Number($('#tg-throttle').value),
      kill_temp_c:Number($('#tg-kill').value),cool_temp_c:Number($('#tg-cool').value),
      power_throttle_pct:Number($('#tg-pwrpct').value),vram_pressure_pct:Number($('#tg-vrampct').value)
    });
    toast('Thermal guard policy saved','ok');loadThermalGuard();
  }catch(e){toast('Save failed: '+e.message,'err')}
});
$('#tg-eval-now')?.addEventListener('click',async()=>{
  try{const r=await post('/api/agent/thermal/evaluate',{});toast('Thermal eval: '+r.state+' ('+(r.eff_temp_c||0)+'°C)','ok');loadThermalGuard();}
  catch(e){toast('Eval failed: '+e.message,'err')}
});
$$('[data-tg-act]').forEach(b=>b.addEventListener('click',async()=>{
  try{const r=await post('/api/agent/thermal/action',{action:b.dataset.tgAct});toast(r.ok?(r.detail||'Action executed'):(r.error||'Action failed'),r.ok?'ok':'warn');loadThermalGuard();}
  catch(e){toast('Action failed: '+e.message,'err')}
}));

/* Phase 2 UI: Workload Router */
async function runWorkloadRoute(apply){
  const out=$('#ag-route-out');
  try{
    if(apply){
      // Preview first so the confirm can name the engine that is about to restart.
      const pv=await post('/api/agent/route',{task:$('#ag-route-task').value,apply:false,sync_agents:false});
      const eng=pv&&pv.selected&&pv.selected.engine;
      if(!await confirmRelaunch('Launch '+((pv&&pv.selected&&pv.selected.model_key)||'the selected model'),eng))return;
    }
    const r=await post('/api/agent/route',{task:$('#ag-route-task').value,apply,sync_agents:$('#ag-route-sync').checked});
    const s=r.selected;
    out.innerHTML='<div><b>Selected:</b> '+esc(s.engine)+' · <code>'+esc(s.model_key)+'</code> (score '+s.score+')</div>'
      +'<div class="hint">'+(s.reasons||[]).map(esc).join(' · ')+'</div>'
      +(r.applied?'<div class="tag ok" style="margin-top:6px">Launched (checkpoint '+esc(r.applied.checkpoint_id)+')</div>':'')
      +(r.synced_agents?'<div class="tag acc" style="margin-top:6px">Synced coding agents</div>':'');
    if(apply){loadAgentCheckpoints();pollStatus(true);}
  }catch(e){toast('Route failed: '+e.message,'err')}
}
$('#ag-route-preview')?.addEventListener('click',()=>runWorkloadRoute(false));
$('#ag-route-apply')?.addEventListener('click',()=>runWorkloadRoute(true));

/* Phase 2 UI: Speculative Decoding Tuner */
$('#ag-spec-run')?.addEventListener('click',async()=>{
  const btn=$('#ag-spec-run');
  const nDraft=MODELS.filter(m=>/mtp|draft/i.test(m.name)&&!/mmproj/i.test(m.name)).length;
  if(!await confirmDlg('Auto-pair speculative decoding','This relaunches the llama.cpp server about '+(nDraft+1)
    +' times (a baseline plus one run per candidate draft model), benchmarks each, and applies the fastest.<br><br>'
    +'Requests on the current server are interrupted while it runs. Keep this tab open.','Start tuning',true))return;
  const old=btn.textContent;btn.disabled=true;btn.textContent='Tuning... (do not close)';
  try{
    const r=await post('/api/agent/speculate',{model:$('#ag-spec-model').value,apply_best:true});
    $('#ag-spec-out').innerHTML='<div><b>'+esc(r.verdict)+'</b></div>'
      +(r.trials||[]).map(t=>'<div class="hint">• '+esc(t.label)+': '+(t.ok?t.tok_s+' tok/s ('+(t.speedup_pct>=0?'+':'')+t.speedup_pct+'%)':esc(t.error))+'</div>').join('');
    loadAgentCheckpoints();loadAgentMemory();
  }catch(e){toast('Speculation tuner failed: '+e.message,'err')}
  btn.disabled=false;btn.textContent=old;
});

/* Phase 2 UI: HF Recommender */
$('#ag-hf-go')?.addEventListener('click',async()=>{
  const q=($('#ag-hf-q').value||'').trim();if(!q)return;
  const btn=$('#ag-hf-go');btn.disabled=true;
  try{
    const r=await post('/api/agent/hf/recommend',{query:q,goal:$('#ag-hf-goal').value});
    const recs=r.recommendations||[];
    $('#ag-hf-out').innerHTML=recs.length?recs.map((x,i)=>
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:7px 0;border-bottom:1px solid var(--bd)">'
      +'<div><div style="font-weight:600;font-size:12.5px">'+esc(x.repo)+' · <span class="tag acc">'+esc(x.quant)+'</span> <span class="tag '+(x.is_moe?'warn':'ok')+'">'+esc(x.fit_label)+'</span></div>'
      +'<div class="hint">'+x.size_gb+' GB · GPU ~'+x.gpu_est_mb+' MB'+(x.ram_est_mb?' · RAM experts ~'+x.ram_est_mb+' MB':'')+(x.mmproj?' · +mmproj':'')+(x.draft?' · +draft':'')+'</div></div>'
      +'<button class="btn xs primary" data-hf-rec-pull="'+i+'">Queue Pull</button></div>'
    ).join(''):'<span class="hint">No fitting GGUF quants found for that query.</span>';
    $('#ag-hf-out')._recs=recs;
  }catch(e){toast('Hugging Face recommendation failed: '+e.message,'err')}
  btn.disabled=false;
});
$('#ag-hf-out')?.addEventListener('click',async e=>{
  const b=e.target.closest('[data-hf-rec-pull]');if(!b)return;
  const rec=($('#ag-hf-out')._recs||[])[Number(b.dataset.hfRecPull)];if(!rec)return;
  try{await post('/api/hf/pull',{repo:rec.repo,files:rec.pull_files});toast('Queued '+rec.pull_files.length+' file(s) from '+rec.repo,'ok');pollDownloads();}
  catch(err){toast('Pull failed: '+err.message,'err')}
});

$('#ag-advise')?.addEventListener('click',async()=>{
  const btn=$('#ag-advise');btn.disabled=true;
  try{
    const d=await post('/api/agent/advise',buildAgentPayload());
    renderAgentResult('Dry-Run Recommendation ('+d.engine+' · '+d.goal+')',d);
  }catch(e){toast('Advise failed: '+e.message,'err')}
  btn.disabled=false;
});
$('#ag-tune-start')?.addEventListener('click',async()=>{
  const btn=$('#ag-tune-start');btn.disabled=true;
  try{
    const d=await post('/api/agent/tune/start',buildAgentPayload());
    renderTuneStatus(d);loadAgentCheckpoints();toast('Auto-tune started (safety checkpoint created)','ok');
  }catch(e){toast('Auto-tune failed: '+e.message,'err')}
  btn.disabled=false;
});
const ENGINE_LABEL={llama:'llama.cpp',avalon:'Avalon',strata:'Strata',maya:'Project Maya'};
const engName=e=>ENGINE_LABEL[e]||e||'the engine';
const confirmRelaunch=(what,eng)=>confirmDlg(what,esc(what)+'?<br><br>This restarts <b>'+esc(engName(eng))
  +'</b>; requests in flight are interrupted.','Continue',true);
$('#ag-tune-stop')?.addEventListener('click',async()=>{
  try{await post('/api/agent/tune/stop',{rollback:false});toast('Stopping auto-tune…','ok')}
  catch(e){toast('Stop failed: '+e.message,'err')}
  loadAgentStatus();
});
$('#ag-tune-rollback')?.addEventListener('click',async()=>{
  const eng=TUNE_ST&&TUNE_ST.session&&TUNE_ST.session.engine;
  if(!await confirmRelaunch('Stop auto-tune and roll back to the checkpoint',eng))return;
  try{await post('/api/agent/tune/stop',{rollback:true});toast('Stopped and rolled back to checkpoint','ok')}
  catch(e){toast('Rollback failed: '+e.message,'err')}
  loadAgentStatus();
});
$('#ag-diagnose')?.addEventListener('click',async()=>{
  const btn=$('#ag-diagnose');btn.disabled=true;
  try{
    const d=await post('/api/agent/diagnose',{engine:$('#ag-engine').value});
    renderAgentResult('Failure Diagnosis ('+d.engine+'): '+d.title,d);
  }catch(e){toast('Diagnose failed: '+e.message,'err')}
  btn.disabled=false;
});
$('#ag-cp-now')?.addEventListener('click',async()=>{
  try{
    const cp=await post('/api/agent/checkpoints',{engine:$('#ag-engine').value,label:'Manual checkpoint ('+$('#ag-engine').value+')'});
    toast('Created checkpoint '+cp.id,'ok');loadAgentCheckpoints();
  }catch(e){toast('Checkpoint failed: '+e.message,'err')}
});
$('#ag-apply-btn')?.addEventListener('click',async()=>{
  if(!AG_LAST_RESULT)return;
  const cfg=AG_LAST_RESULT.config||AG_LAST_RESULT.fix_config;if(!cfg)return;
  if(!await confirmRelaunch('Checkpoint, apply and launch this config',AG_LAST_RESULT.engine))return;
  const btn=$('#ag-apply-btn');btn.disabled=true;
  try{
    const r=await post('/api/agent/apply',{engine:AG_LAST_RESULT.engine,config:cfg,launch:true,goal:AG_LAST_RESULT.goal||'balanced'});
    toast('Applied & launched (checkpoint '+r.checkpoint_id+')','ok');
    loadAgentCheckpoints();pollStatus(true);
  }catch(e){toast('Apply failed: '+e.message,'err')}
  btn.disabled=false;
});
$('#ag-save-preset-btn')?.addEventListener('click',async()=>{
  if(!AG_LAST_RESULT)return;
  const cfg=AG_LAST_RESULT.config||AG_LAST_RESULT.fix_config;if(!cfg)return;
  const nm=prompt('Preset name:',(AG_LAST_RESULT.engine||'llama')+' · '+(AG_LAST_RESULT.goal||'custom'));
  if(!nm)return;
  try{
    await post('/api/agent/presets',{name:nm,engine:AG_LAST_RESULT.engine,goal:AG_LAST_RESULT.goal||'balanced',config:cfg,notes:(AG_LAST_RESULT.notes||[])[0]||''});
    toast('Preset saved','ok');loadAgentPresets();
  }catch(e){toast('Save preset failed: '+e.message,'err')}
});
$('#ag-cp-refresh')?.addEventListener('click',loadAgentCheckpoints);
$('#ag-pre-refresh')?.addEventListener('click',loadAgentPresets);
$('#ag-mem-refresh')?.addEventListener('click',loadAgentMemory);
$('#ag-mem-clear')?.addEventListener('click',async()=>{
  if(!await confirmDlg('Clear agent memory','Delete every recorded trial, winner and VRAM calibration sample? The agent falls back to estimates until it learns again.','Clear memory',true))return;
  try{await api('/api/agent/memory',{method:'DELETE'});toast('Agent memory cleared','ok')}
  catch(e){toast('Clear failed: '+e.message,'err')}
  loadAgentMemory();
});
$('#ag-checkpoints')?.addEventListener('click',async e=>{
  const r=e.target.closest('[data-cp-restore]');
  if(r){
    if(!await confirmRelaunch('Restore checkpoint '+r.dataset.cpRestore,r.dataset.cpEngine))return;
    r.disabled=true;
    try{await post('/api/agent/checkpoints/'+r.dataset.cpRestore+'/restore',{relaunch:true});toast('Checkpoint restored','ok');pollStatus(true);}
    catch(err){toast('Restore failed: '+err.message,'err')}
    r.disabled=false;
    return;
  }
  const d=e.target.closest('[data-cp-del]');
  if(d){
    if(!await confirmDlg('Delete checkpoint','Delete checkpoint <b>'+esc(d.dataset.cpDel)+'</b>? You will not be able to roll back to it.','Delete',true))return;
    try{await api('/api/agent/checkpoints/'+encodeURIComponent(d.dataset.cpDel),{method:'DELETE'});toast('Checkpoint deleted','ok')}
    catch(err){toast('Delete failed: '+err.message,'err')}
    loadAgentCheckpoints();
  }
});
$('#ag-presets')?.addEventListener('click',async e=>{
  const a=e.target.closest('[data-pre-apply]');
  if(a){
    const p=($('#ag-presets')._items||[]).find(x=>x.id===a.dataset.preApply);
    if(!p)return;
    if(!await confirmRelaunch('Apply preset '+p.name,p.engine))return;
    try{const r=await post('/api/agent/apply',{engine:p.engine,config:p.config,launch:true,goal:p.goal||'balanced'});toast('Applied preset '+p.name+' (checkpoint '+r.checkpoint_id+')','ok');loadAgentCheckpoints();pollStatus(true);}
    catch(err){toast('Apply preset failed: '+err.message,'err')}
    return;
  }
  const d=e.target.closest('[data-pre-del]');
  if(d){
    const p=($('#ag-presets')._items||[]).find(x=>x.id===d.dataset.preDel);
    if(!await confirmDlg('Delete preset','Delete preset <b>'+esc(p?p.name:d.dataset.preDel)+'</b>?','Delete',true))return;
    try{await api('/api/agent/presets/'+encodeURIComponent(d.dataset.preDel),{method:'DELETE'});toast('Preset deleted','ok')}
    catch(err){toast('Delete failed: '+err.message,'err')}
    loadAgentPresets();
  }
});

/* Quick triggers on llama.cpp / Strata / Avalon tabs */
document.addEventListener('click',e=>{
  const q=e.target.closest('[data-agent-quick]');if(!q)return;
  const [eng,act]=q.dataset.agentQuick.split(':');
  setTab('agent');
  if($('#ag-engine')){$('#ag-engine').value=eng;syncAgentModelOptions();}
  if(act==='diagnose')$('#ag-diagnose')?.click();
  else $('#ag-advise')?.click();
});

/* Collapsible Agent Chat Sidebar + Comprehensive Clickable Action Menu */
let AG_ACTIONS=[];
let AG_ACTIVE_TPL=null;

function currentAgentEngine(){
  return (tab==='strata'||tab==='avalon'||tab==='maya')?tab:($('#ag-engine')?.value||'llama');
}
/* The model picked in the Agent panel, sent with drawer chats so "optimize"/"restart" act on it
   rather than on whatever the server would guess. Only valid while it belongs to this engine. */
function agentSelectedModel(eng){
  return eng===($('#ag-engine')?.value||'llama')?($('#ag-model')?.value||''):'';
}
function toggleAgentMenu(force){
  const p=$('#ag-menu-panel'),btn=$('#ag-menu-toggle');if(!p||!btn)return;
  const open=typeof force==='boolean'?force:p.hidden;
  p.hidden=!open;
  btn.setAttribute('aria-expanded',String(open));
  if(open){loadAgentActions();$('#ag-menu-filter')?.focus();}
}
function syncMenuExpandBtn(){
  const acc=$('#ag-menu-acc'),btn=$('#ag-menu-expand-all');if(!acc||!btn)return;
  const items=[...acc.querySelectorAll(':scope > details')];
  const allOpen=items.length>0&&items.every(d=>d.open);
  btn.setAttribute('aria-expanded',String(allOpen));
}
function renderAgentActionMenu(filterText=''){
  const acc=$('#ag-menu-acc');if(!acc)return;
  const q=(filterText||'').trim().toLowerCase();
  const byCat=new Map();
  AG_ACTIONS.forEach(a=>{
    const hay=(a.label+' '+a.description+' '+a.category+' '+a.id).toLowerCase();
    if(q&&!hay.includes(q))return;
    if(!byCat.has(a.category))byCat.set(a.category,[]);
    byCat.get(a.category).push(a);
  });
  acc.innerHTML='';
  if(!byCat.size){
    const empty=document.createElement('div');empty.className='hint';empty.style.padding='8px';
    empty.textContent='No matching actions.';acc.appendChild(empty);syncMenuExpandBtn();return;
  }
  let idx=0;
  for(const [cat,items] of byCat.entries()){
    const det=document.createElement('details');
    if(q||idx===0)det.open=true;
    const sum=document.createElement('summary');
    sum.textContent=cat+' ('+items.length+')';
    det.appendChild(sum);
    const grid=document.createElement('div');grid.className='ag-menu-grid';
    items.forEach(a=>{
      const b=document.createElement('button');b.type='button';b.className='ag-act-item';
      b.dataset.agMenuAct=a.id;
      const top=document.createElement('span');top.className='ag-act-item-top';
      const lbl=document.createElement('span');lbl.textContent=a.label;
      const badge=document.createElement('span');badge.className='tag '+(a.instant?'ok':'acc');
      badge.textContent=a.instant?'1-click':'template';
      top.appendChild(lbl);top.appendChild(badge);
      const desc=document.createElement('span');desc.className='ag-act-item-desc';desc.textContent=a.description||'';
      b.appendChild(top);b.appendChild(desc);
      grid.appendChild(b);
    });
    det.appendChild(grid);
    acc.appendChild(det);
    idx++;
  }
  syncMenuExpandBtn();
}
async function loadAgentActions(force=false){
  if(AG_ACTIONS.length&&!force){renderAgentActionMenu($('#ag-menu-filter')?.value||'');return;}
  try{
    const d=await api('/api/agent/actions');
    AG_ACTIONS=d.actions||[];
    renderAgentActionMenu($('#ag-menu-filter')?.value||'');
  }catch(e){toast('Failed to load agent actions: '+e.message,'err')}
}
function closeAgentTemplateForm(){
  AG_ACTIVE_TPL=null;
  const f=$('#ag-tpl-form');if(f)f.hidden=true;
}
function formatTemplatePrompt(tpl,vals){
  let s=tpl.prompt_template||tpl.label;
  Object.entries(vals).forEach(([k,v])=>{s=s.replaceAll('{'+k+'}',String(v));});
  return s;
}
function readTemplateFormValues(){
  const vals={};
  if(!AG_ACTIVE_TPL)return vals;
  (AG_ACTIVE_TPL.fields||[]).forEach(f=>{
    const el=$('#ag-tf-'+f.name);if(!el)return;
    if(f.type==='checkbox')vals[f.name]=!!el.checked;
    else if(f.type==='number')vals[f.name]=Number(el.value||f.default||0);
    else vals[f.name]=(el.value||'').trim();
  });
  return vals;
}
function openAgentTemplate(actionId){
  const tpl=AG_ACTIONS.find(a=>a.id===actionId);
  if(!tpl){
    loadAgentActions().then(()=>{const t=AG_ACTIONS.find(a=>a.id===actionId);if(t)openAgentTemplate(actionId);});
    return;
  }
  if(tpl.instant||!(tpl.fields&&tpl.fields.length)){
    toggleAgentMenu(false);
    closeAgentTemplateForm();
    // one-click "Free GPU" unloads every engine: ask first like every other stop in the app
    if(tpl.id==='stop_all_engines'){
      confirmDlg('Stop all engines','Stop every running engine and unload its model?<br><br>A checkpoint is saved first so you can restore them.','Stop all',true)
        .then(ok=>{if(ok){USER_STOP_AT=Date.now();runAgentActionTemplate(tpl,{});}});
      return;
    }
    runAgentActionTemplate(tpl,{});
    return;
  }
  AG_ACTIVE_TPL=tpl;
  toggleAgentMenu(false);
  const form=$('#ag-tpl-form'),fieldsBox=$('#ag-tpl-fields');if(!form||!fieldsBox)return;
  $('#ag-tpl-title').textContent=tpl.label;
  $('#ag-tpl-desc').textContent=tpl.description||'';
  fieldsBox.innerHTML='';
  const curEng=currentAgentEngine();
  (tpl.fields||[]).forEach(f=>{
    const wrap=document.createElement('label');
    wrap.className='ag-tpl-field'+(f.type==='checkbox'?' chk':'');
    const id='ag-tf-'+f.name;
    let inp;
    if(f.type==='checkbox'){
      inp=document.createElement('input');inp.type='checkbox';inp.id=id;inp.checked=!!f.default;
      const sp=document.createElement('span');sp.textContent=f.label;
      wrap.appendChild(inp);wrap.appendChild(sp);
    }else if(f.type==='select'){
      const sp=document.createElement('span');sp.textContent=f.label;
      inp=document.createElement('select');inp.id=id;
      const defVal=(f.name==='engine')?curEng:(f.default||'');
      (f.options||[]).forEach(opt=>{
        const o=document.createElement('option');o.value=opt;o.textContent=opt;
        if(opt===defVal)o.selected=true;
        inp.appendChild(o);
      });
      wrap.appendChild(sp);wrap.appendChild(inp);
    }else if(f.type==='model_select'){
      const sp=document.createElement('span');sp.textContent=f.label;
      inp=document.createElement('select');inp.id=id;
      const autoOpt=document.createElement('option');autoOpt.value='';autoOpt.textContent='(auto / active model)';
      inp.appendChild(autoOpt);
      (typeof MODELS!=='undefined'&&Array.isArray(MODELS)?MODELS:[]).forEach(m=>{
        const o=document.createElement('option');o.value=m.path||m.name;o.textContent=m.name+(m.quant?' ('+m.quant+')':'');
        inp.appendChild(o);
      });
      wrap.appendChild(sp);wrap.appendChild(inp);
    }else if(f.type==='number'){
      const sp=document.createElement('span');sp.textContent=f.label;
      inp=document.createElement('input');inp.type='number';inp.id=id;inp.value=f.default!=null?f.default:'';
      if(f.min!=null)inp.min=f.min;if(f.max!=null)inp.max=f.max;
      wrap.appendChild(sp);wrap.appendChild(inp);
    }else{
      const sp=document.createElement('span');sp.textContent=f.label;
      inp=document.createElement('input');inp.type='text';inp.id=id;inp.placeholder=f.placeholder||'';
      if(f.default)inp.value=f.default;
      if(f.required)inp.required=true;
      wrap.appendChild(sp);wrap.appendChild(inp);
    }
    fieldsBox.appendChild(wrap);
  });
  form.hidden=false;
  const firstInp=fieldsBox.querySelector('input[type="text"],input[type="number"],select');
  firstInp?.focus();
}
async function runAgentActionTemplate(tpl,params){
  const displayMsg=formatTemplatePrompt(tpl,params);
  appendAgentBubble('user',displayMsg);
  try{
    const eng=params.engine||currentAgentEngine();
    const r=await post('/api/agent/chat',{message:displayMsg,engine:eng,model:params.model||agentSelectedModel(eng),action_id:tpl.id,params,tab});
    if(r.llm)renderAgentLlmChip(r.llm);
    appendAgentBubble('bot',r.reply,r.actions||[]);
  }catch(e){appendAgentBubble('bot','Error: '+e.message);}
}

function toggleAgentDrawer(force){
  const dr=$('#agentdrawer');if(!dr)return;
  const wasFocusedInside=dr.contains(document.activeElement);
  dr.classList.toggle('open',typeof force==='boolean'?force:!dr.classList.contains('open'));
  const open=dr.classList.contains('open');
  $('#agentdrawerbtn')?.setAttribute('aria-expanded',String(open));
  if(open){$('#ag-sb-in')?.focus();loadAgentStatus();loadAgentActions();}
  else if(wasFocusedInside)$('#agentdrawerbtn')?.focus();
}
$('#agentdrawerbtn')?.addEventListener('click',()=>toggleAgentDrawer());
$('#ag-open-sidebar')?.addEventListener('click',()=>toggleAgentDrawer(true));
$('#ag-sb-close')?.addEventListener('click',()=>toggleAgentDrawer(false));
$('#ag-menu-toggle')?.addEventListener('click',()=>toggleAgentMenu());
$('#ag-sb-clear')?.addEventListener('click',async()=>{
  const box=$('#ag-sb-msgs');if(!box)return;
  try{await api('/api/agent/chat',{method:'DELETE'});}catch(e){toast('Clear failed: '+e.message,'err');return}
  box.innerHTML='<div class="agent-msg bot">Chat cleared. Pick any workflow from <b>Actions Menu</b> or type below.</div>';
});
$('#ag-menu-filter')?.addEventListener('input',e=>renderAgentActionMenu(e.target.value));
$('#ag-menu-expand-all')?.addEventListener('click',e=>{
  const btn=e.currentTarget,acc=$('#ag-menu-acc');if(!acc)return;
  const expand=btn.getAttribute('aria-expanded')!=='true';
  acc.querySelectorAll(':scope > details').forEach(d=>{d.open=expand;});
  btn.setAttribute('aria-expanded',String(expand));
});
$('#ag-menu-acc')?.addEventListener('toggle',e=>{
  if(e.target.matches('.ag-menu-acc > details'))syncMenuExpandBtn();
},{capture:true});
$('#ag-menu-acc')?.addEventListener('click',e=>{
  const b=e.target.closest('[data-ag-menu-act]');if(!b)return;
  openAgentTemplate(b.dataset.agMenuAct);
});
$('#ag-tpl-cancel')?.addEventListener('click',closeAgentTemplateForm);
$('#ag-tpl-insert')?.addEventListener('click',()=>{
  if(!AG_ACTIVE_TPL)return;
  const vals=readTemplateFormValues();
  $('#ag-sb-in').value=formatTemplatePrompt(AG_ACTIVE_TPL,vals);
  closeAgentTemplateForm();
  $('#ag-sb-in').focus();
});
$('#ag-tpl-form')?.addEventListener('submit',async e=>{
  e.preventDefault();
  if(!AG_ACTIVE_TPL)return;
  const tpl=AG_ACTIVE_TPL;
  const vals=readTemplateFormValues();
  closeAgentTemplateForm();
  await runAgentActionTemplate(tpl,vals);
});

function appendAgentBubble(role,text,actions){
  const box=$('#ag-sb-msgs');if(!box)return;
  const div=document.createElement('div');
  div.className='agent-msg '+(role==='user'?'usr':'bot');
  // agent replies are markdown (**bold**, `code`, lists): render them instead of showing the markup
  if(role==='user')div.textContent=text;else div.innerHTML=md(text);
  if(actions&&actions.length){
    const acts=document.createElement('div');acts.className='agent-acts';
    actions.forEach((a,idx)=>{
      const b=document.createElement('button');b.type='button';
      b.className='btn xs'+(idx===0?' primary':'');
      b.textContent=a.label;
      b.addEventListener('click',async()=>{
        b.disabled=true;
        try{
          if((a.type==='apply'||a.type==='restore_checkpoint')
             &&!await confirmRelaunch(a.type==='apply'?'Apply this config':'Restore checkpoint '+a.checkpoint_id,a.engine)){b.disabled=false;return;}
          if(a.type==='apply'){
            const r=await post('/api/agent/apply',{engine:a.engine,config:a.config,launch:true,goal:a.goal||'balanced'});
            toast('Applied (checkpoint '+r.checkpoint_id+')','ok');pollStatus(true);
          }else if(a.type==='start_tune'){
            await post('/api/agent/tune/start',{engine:a.engine,goal:a.goal||'fastest',model:a.model||''});
            setTab('agent');loadAgentStatus();toast('Auto-tune started','ok');
          }else if(a.type==='stop_tune'){
            await post('/api/agent/tune/stop',{rollback:!!a.rollback});
            loadAgentStatus();toast(a.rollback?'Stopped & rolled back':'Auto-tune stopped','ok');
          }else if(a.type==='restore_checkpoint'){
            await post('/api/agent/checkpoints/'+a.checkpoint_id+'/restore',{relaunch:true});
            toast('Restored '+a.checkpoint_id,'ok');pollStatus(true);
          }else if(a.type==='create_checkpoint'){
            const cp=await post('/api/agent/checkpoints',{engine:a.engine||currentAgentEngine(),label:'Chat checkpoint'});
            toast('Created checkpoint '+cp.id,'ok');loadAgentCheckpoints();
          }else if(a.type==='hf_pull'){
            await post('/api/hf/pull',{repo:a.repo,files:a.files||[],sizes:a.sizes||{}});
            toast('Queued '+(a.files||[]).length+' file(s) from '+a.repo,'ok');pollDownloads();
          }else if(a.type==='stop_engine'){
            const ep=a.engine==='avalon'?'/api/avalon/stop':(a.engine==='strata'?'/api/strata/stop':(a.engine==='maya'?'/api/maya/stop':'/api/server/stop'));
            USER_STOP_AT=Date.now();await post(ep,{});toast('Stopped '+a.engine,'ok');pollStatus(true);
          }else if(a.type==='stop_all'){
            USER_STOP_AT=Date.now();const r=await post('/api/agent/chat',{message:'Stop all engines',engine:currentAgentEngine(),action_id:'stop_all_engines',tab});
            appendAgentBubble('bot',r.reply,r.actions||[]);pollStatus(true);
          }else if(a.type==='killswitch'){
            USER_STOP_AT=Date.now();const r=await post('/api/agent/thermal/action',{action:'killswitch'});
            toast(r.detail||'Stopped all engines','ok');pollStatus(true);
          }else if(a.type==='downshift'){
            const r=await post('/api/agent/thermal/action',{action:'downshift'});
            toast(r.detail||'Downshifted active engine','ok');pollStatus(true);
          }else if(a.type==='thermal_evaluate'){
            const r=await post('/api/agent/thermal/evaluate',{});
            toast('Thermal: '+r.state+' ('+(r.eff_temp_c||0)+'°C)','ok');
          }else if(a.type==='benchmark'){
            const r=await post('/api/benchmarks/run',{prompt_key:a.prompt_key||'short',max_tokens:a.max_tokens||128});
            toast('Benchmark: '+(r.gen_tps||r.tok_s||0)+' tok/s','ok');
          }else if(a.type==='sync_agents'){
            const agd=await api('/api/agents');
            const ids=(agd.agents||[]).map(x=>x.id);
            await post('/api/agents/sync',{agents:ids,source:a.source||'auto'});
            toast('Synced '+ids.length+' coding agents','ok');
          }else if(a.type==='heal'){
            const r=await post('/api/agent/heal',{engine:a.engine||currentAgentEngine()});
            toast(r.healed?'Engine healed & relaunched':(r.detail||'No fix applied'),r.healed?'ok':'warn');pollStatus(true);
          }else if(a.type==='open_tab'){
            setTab(a.tab||'agent');
          }else if(a.type==='open_template'){
            openAgentTemplate(a.action_id);
          }else if(a.type==='send_chat'){
            await sendAgentChat(a.message||'');
          }
        }catch(err){toast('Action failed: '+err.message,'err')}
        b.disabled=false;
      });
      acts.appendChild(b);
    });
    div.appendChild(acts);
  }
  box.appendChild(div);
  box.scrollTop=box.scrollHeight;
}
async function sendAgentChat(text){
  const msg=(text||$('#ag-sb-in').value||'').trim();if(!msg)return;
  $('#ag-sb-in').value='';
  closeAgentTemplateForm();
  appendAgentBubble('user',msg);
  try{
    const eng=currentAgentEngine();
    const r=await post('/api/agent/chat',{message:msg,engine:eng,model:agentSelectedModel(eng),tab});
    if(r.llm)renderAgentLlmChip(r.llm);
    appendAgentBubble('bot',r.reply,r.actions||[]);
  }catch(e){appendAgentBubble('bot','Error: '+e.message);}
}
$('#ag-sb-form')?.addEventListener('submit',e=>{e.preventDefault();sendAgentChat();});
$('#ag-sb-in')?.addEventListener('keydown',e=>{
  if(e.key==='Enter'){
    e.preventDefault();
    if(e.isComposing||e.keyCode===229)return;
    $('#ag-sb-form')?.requestSubmit();
  }
});
$$('[data-ag-tpl]').forEach(b=>b.addEventListener('click',()=>openAgentTemplate(b.dataset.agTpl)));

/* ============================== global jobs chip ============================== */
function drawJobs(){
  const box=$('#jobs');if(!box)return;
  const jobs=[];
  const ts=TUNE_ST&&TUNE_ST.running&&TUNE_ST.session;
  if(ts)jobs.push({t:'agent',txt:'tuning '+(ts.completed_trials||0)+'/'+(ts.max_trials||'?')});
  if(EVAL_PROG&&EVAL_PROG.running)jobs.push({t:'server',txt:'eval '+(EVAL_PROG.task||'running')});
  const J=SETUP&&SETUP.job;
  if(J&&J.state==='running')jobs.push({t:'settings',txt:(J.name||'setup')+' running'});
  if(DL_ACTIVE>0)jobs.push({t:'hf',txt:DL_ACTIVE+' download'+(DL_ACTIVE>1?'s':'')});
  if(typeof lgJobPill==='function'){const lj=lgJobPill();if(lj)jobs.push(lj);}
  box.innerHTML=jobs.map(j=>'<button type="button" class="pill warn job" data-jobtab="'+j.t+'" title="Open '+esc(TAB_TITLES[j.t]||j.t)+'">'
    +'<span class="dot"></span>'+esc(j.txt)+'</button>').join('');
  box.classList.toggle('hide',!jobs.length);
}
$('#jobs').addEventListener('click',e=>{const b=e.target.closest('[data-jobtab]');if(b)setTab(b.dataset.jobtab)});
async function pollJobs(){
  const tasks=[];
  if(tab!=='agent')tasks.push(api('/api/agent/status').then(d=>{renderAgentLlmChip(d.llm);renderTuneStatus(d.tune)}).catch(()=>{}));
  if(!EVALPOLL)tasks.push(api('/api/eval/status').then(p=>{paintEvalStatus(p);if(p&&p.running)startEvalPoll()}).catch(()=>{}));
  if(!DLTIMER)tasks.push(pollDownloads());
  if(SETUP&&SETUP.job&&SETUP.job.state==='running'&&!SETUPTIMER)tasks.push(loadSetup());
  if(typeof lgPollJob==='function')tasks.push(lgPollJob());
  await Promise.all(tasks);
  drawJobs();
}

/* ============================== polling & keys ============================== */
let TICKS=0,VITALS_AT=0;
function tick(){
  if(document.hidden)return;
  TICKS++;
  poll('status',()=>pollStatus());
  poll('telemetry',pollTelemetry);
  if(tab==='strata'){poll('strata',loadStrata);poll('strataTele',pollStrataTelemetry);}
  if(tab==='avalon')poll('avalon',()=>loadAvalon());
  if(tab==='agent')poll('agent',loadAgentStatus);
  if(tab==='maya')poll('maya',loadMaya);
  if(TICKS%2===0)poll('jobs',pollJobs);
}
setInterval(tick,2500);
// One vitals timer: 2 s while the Vitals tab is open, 5 s otherwise (feeds the rail meter).
setInterval(()=>{
  if(document.hidden)return;
  const every=tab==='vitals'?2000:5000;
  if(Date.now()-VITALS_AT<every-200)return;
  VITALS_AT=Date.now();poll('vitals',refreshVitals);
},1000);
setInterval(()=>{if(!document.hidden&&tab==='server')poll('log',refreshLog)},1500);
setInterval(()=>{if(!document.hidden&&tab==='strata')poll('stlog',refreshStrataLog)},1500);
setInterval(()=>{if(!document.hidden&&tab==='avalon')poll('avlog',refreshAvalonLog)},1500);
setInterval(()=>{if(!document.hidden&&tab==='maya')poll('mayalog',refreshMayaLog)},1500);
async function refreshAvalonLog(){
  try{const d=await api('/api/avalon/log');AVLOGTEXT=d.log||'';paintFilteredLog($('#avalonlog'),AVLOGTEXT,'#avlogfilter','#avlogauto','#avlogn')}catch(e){}
}
document.addEventListener('visibilitychange',()=>{if(!document.hidden){pollStatus();pollTelemetry();refreshVitals()}});
document.addEventListener('keydown',e=>{
  if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){
    e.preventDefault();
    if($('#cmdpal').open)$('#cmdpal').close();else openPalette();
    return;
  }
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  if($$('dialog[open]').length)return;
  if(e.key==='Escape'&&$('#agentdrawer')?.classList.contains('open')){
    const menu=$('#ag-menu-panel');
    if(menu&&!menu.hidden&&$('#agentdrawer').contains(document.activeElement)){toggleAgentMenu(false);$('#ag-menu-toggle')?.focus();return;}
    toggleAgentDrawer(false);$('#agentdrawerbtn')?.focus();return;
  }
  const t=e.target,typing=t&&(t.tagName==='INPUT'||t.tagName==='TEXTAREA'||t.tagName==='SELECT'||t.isContentEditable);
  if(e.key==='Escape'&&document.body.classList.contains('nav-open')){closeNav();return;}
  if(e.key==='/'&&!typing){
    e.preventDefault();
    if(tab==='hf')$('#hfq').focus();else if(tab==='server')$('#logfilter').focus();else if(tab==='strata')$('#stlogfilter').focus();else if(tab==='avalon')$('#avlogfilter').focus();else if(tab==='maya')$('#mayalogfilter').focus();else if(tab==='chat')$('#csearch').focus();else{setTab('models');$('#msearch').focus()}
    return;
  }
  if(!typing&&/^[0-9]$/.test(e.key)){const i=e.key==='0'?TABS.indexOf('settings'):Number(e.key)-1;if(TABS[i]&&tabKey(i)===e.key)setTab(TABS[i]);}
});

/* ==== feature:launch-knobs ==== */
// llama.cpp launch knobs (Advanced group in the launch dialog), slot save/restore, template
// preview and config export. Backend: launch_knobs.py (/api/launch-knobs/*).
let LK_CAPS=null,LK_TIMER=null,LK_SEQ=0;
async function lkLoadCaps(){
  if(LK_CAPS)return LK_CAPS;
  try{LK_CAPS=await api('/api/launch-knobs/caps')}catch(e){LK_CAPS={supported:{},spec_types:[],chat_templates:[],tools:[]}}
  const opts=(sel,vals,keep)=>{const el=$(sel);if(!el)return;const first=el.options[0]?el.options[0].outerHTML:'';
    el.innerHTML=(keep?first:'')+(vals||[]).map(v=>'<option value="'+esc(v)+'">'+esc(v)+'</option>').join('')};
  opts('#lk-spec_type',(LK_CAPS.spec_types||[]).filter(v=>v!=='none').concat((LK_CAPS.spec_types||[]).includes('none')?['none']:[]),true);
  opts('#lk-ctk_draft',LK_CAPS.draft_kv_types,true);opts('#lk-ctv_draft',LK_CAPS.draft_kv_types,true);
  opts('#lk-reasoning',LK_CAPS.reasoning,true);opts('#lk-reasoning_format',LK_CAPS.reasoning_formats,true);
  opts('#lk-reasoning_effort',LK_CAPS.reasoning_efforts,true);opts('#lk-chat_template',LK_CAPS.chat_templates,true);
  $('#lk-toollist').innerHTML=['all'].concat(LK_CAPS.tools||[]).map(v=>'<option value="'+esc(v)+'">').join('');
  const sup=LK_CAPS.supported||{};
  $$('#lk-adv [data-lk]').forEach(el=>{
    const ok=sup[el.dataset.lk]!==false;el.disabled=!ok;
    const f=el.closest('.field');if(f&&el.type!=='checkbox')f.title=ok?'':'not supported by this llama-server build';
    if(el.type==='checkbox'){const l=el.closest('label');if(l){l.title=ok?'':'not supported by this llama-server build';l.style.opacity=ok?'':'.45'}}
  });
  return LK_CAPS;
}
function lkCollect(){
  const k={};
  $$('#lk-adv [data-lk]').forEach(el=>{
    if(el.disabled)return;
    if(el.type==='checkbox'){if(el.checked)k[el.dataset.lk]=true;return}
    const v=String(el.value||'').trim();if(v==='')return;
    k[el.dataset.lk]=el.type==='number'?Number(v):v;
  });
  return k;
}
function lkApply(k){
  k=k||{};
  $$('#lk-adv [data-lk]').forEach(el=>{
    const v=k[el.dataset.lk];
    if(el.type==='checkbox')el.checked=!!v;
    else{
      if(el.tagName==='SELECT'&&v!=null&&v!==''&&![...el.options].some(o=>o.value===String(v)))
        el.insertAdjacentHTML('beforeend','<option value="'+esc(v)+'">'+esc(v)+'</option>');
      el.value=v==null?'':String(v);
    }
  });
  const n=Object.keys(lkCollect()).length;$('#lk-count').textContent=n?n+' set':'';
}
const _lkGetForm=getLaunchForm;
getLaunchForm=function(){const f=_lkGetForm();f.knobs=lkCollect();return f};
const _lkApplyForm=applyLaunchForm;
applyLaunchForm=function(p){_lkApplyForm(p);lkApply((p&&p.knobs)||{});lkLoadCaps().then(()=>{lkApply((p&&p.knobs)||{});lkSched()})};
function lkSched(){if(LK_TIMER)clearTimeout(LK_TIMER);LK_TIMER=setTimeout(lkCheck,250)}
async function lkCheck(){
  if(!LD_MODEL)return;
  const f=getLaunchForm(),seq=++LK_SEQ;
  $('#lk-count').textContent=Object.keys(f.knobs).length?Object.keys(f.knobs).length+' set':'';
  try{
    const r=await post('/api/launch-knobs/preview',{model:f.model,draft:f.draft,knobs:f.knobs});
    if(seq!==LK_SEQ)return;
    const out=[];
    if(r.error)out.push('<span class="tag err">'+esc(r.error)+'</span>');
    (r.warnings||[]).forEach(w=>out.push('<span class="tag warn">'+esc(w)+'</span>'));
    const pk=(r.propose&&r.propose.knobs)||{};
    const pend=Object.keys(pk).filter(k=>String(f.knobs[k]||'')!==String(pk[k]));
    if(pend.length){
      (r.propose.notes||[]).forEach(n=>out.push('<span class="tag acc">Suggested: '+esc(n)+'</span>'));
      out.push('<button type="button" class="btn xs" id="lk-apply-prop" data-prop="'+esc(JSON.stringify(pk))+'">Apply suggestion</button>');
    }
    $('#lk-notes').innerHTML=out.join('');
  }catch(e){if(seq===LK_SEQ)$('#lk-notes').innerHTML='<span class="tag err">'+esc(e.message)+'</span>'}
}
$('#lk-adv').addEventListener('input',lkSched);
$('#lk-adv').addEventListener('toggle',()=>{if($('#lk-adv').open){lkLoadCaps();lkSched()}});
$('#lk-notes').addEventListener('click',e=>{
  const b=e.target.closest('#lk-apply-prop');if(!b)return;
  let pk={};try{pk=JSON.parse(b.dataset.prop)}catch(_){}
  lkApply(Object.assign(lkCollect(),pk));schedLaunchPreview();lkSched();
});
function lkDialog(){
  let d=$('#lkdlg');if(d)return d;
  document.body.insertAdjacentHTML('beforeend',
    '<dialog id="lkdlg" closedby="any" style="max-width:min(820px,96vw);width:820px">'
    +'<div class="dlg-hd"><div><div class="dlg-eyebrow">llama.cpp</div><h2 id="lkdlg-title">Export</h2></div>'
    +'<button class="icon" data-close="lkdlg" aria-label="Close"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg></button></div>'
    +'<div class="dlg-bd"><div class="kvs" id="lkdlg-opts" style="margin-bottom:8px"></div>'
    +'<pre class="cmdbox" id="lkdlg-text" style="white-space:pre-wrap;max-height:60vh;overflow:auto"></pre></div>'
    +'<div class="dlg-ft"><button type="button" class="btn" id="lkdlg-copy">Copy</button>'
    +'<button type="button" class="btn" id="lkdlg-dl">Download</button>'
    +'<button type="button" class="btn primary" data-close="lkdlg">Close</button></div></dialog>');
  d=$('#lkdlg');
  $('#lkdlg-copy').addEventListener('click',()=>copy($('#lkdlg-text').textContent,$('#lkdlg-title').textContent));
  $('#lkdlg-dl').addEventListener('click',()=>{
    const fn=d.dataset.filename||'export.txt';
    const url=URL.createObjectURL(new Blob([$('#lkdlg-text').textContent],{type:'text/plain'}));
    const a=document.createElement('a');a.href=url;a.download=fn;document.body.appendChild(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  });
  return d;
}
function lkShow(title,text,filename,optsHtml){
  const d=lkDialog();
  $('#lkdlg-title').textContent=title;$('#lkdlg-text').textContent=text||'';
  $('#lkdlg-opts').innerHTML=optsHtml||'';d.dataset.filename=filename||'';
  $('#lkdlg-dl').classList.toggle('hide',!filename);
  if(!d.open)d.showModal();
}
const LK_FMT={sh:'bash script',systemd:'systemd --user unit',docker:'docker run',ini:'--models-preset INI section'};
async function lkExport(fmt,source,backend){
  backend=backend||localStorage.getItem('ic.lk.backend')||'rocm';
  const body={format:fmt,source:source,backend:backend};
  if(source==='form'){if(!LD_MODEL)return;body.form=getLaunchForm()}
  try{
    const r=await post('/api/launch-knobs/export',body);
    const opts=fmt==='docker'?'<span class="hint">Image:</span> <select id="lk-backend"><option value="rocm">server-rocm</option><option value="vulkan">server-vulkan</option></select>':'';
    lkShow('Export: '+LK_FMT[fmt],r.text,r.filename,opts);
    const sel=$('#lk-backend');
    if(sel){sel.value=backend;sel.onchange=()=>{localStorage.setItem('ic.lk.backend',sel.value);lkExport(fmt,source,sel.value)}}
  }catch(e){toast('Export failed: '+e.message,'err')}
}
$$('#lk-adv [data-lk-export]').forEach(b=>b.addEventListener('click',()=>lkExport(b.dataset.lkExport,'form')));
async function lkPreviewTemplate(){
  try{
    const r=await post('/api/launch-knobs/apply-template',{});
    lkShow('Chat template preview (running server)',r.prompt||'(empty prompt)','',
      '<span class="hint">Rendered by the running server for a sample 4-turn conversation; relaunch to see template changes.</span>');
  }catch(e){toast('Template preview failed: '+e.message,'err')}
}
$('#lk-tpl-preview').addEventListener('click',lkPreviewTemplate);
/* ---- llama.cpp tab: speculation/cache stats, slots and slot library ---- */
(function lkSlotsCard(){
  const grid=$('#t-server .grid4');if(!grid)return;
  grid.insertAdjacentHTML('afterend',
    '<div class="card" id="lk-slots-card"><div class="hd"><h2>Slots, cache &amp; export</h2><div class="meta">'
    +'<span class="tag mut" id="lk-spec-tag" title="Speculative decoding: draft tokens accepted / drafted (from /metrics)">draft accept: n/a</span>'
    +'<a class="btn xs hide" id="lk-webui" target="_blank" rel="noopener">Built-in web UI</a>'
    +'<button class="btn xs" id="lk-tpl-run">Preview template</button>'
    +'<select id="lk-run-export" aria-label="Export running config"><option value="">Export…</option>'
    +'<option value="sh">bash script</option><option value="systemd">systemd unit</option>'
    +'<option value="docker">docker run</option><option value="ini">preset INI</option></select>'
    +'<button class="btn xs" id="lk-slots-refresh">Refresh</button></div></div>'
    +'<div class="kvs" style="margin-bottom:8px"><span class="hint">Slot file name</span>'
    +'<input id="lk-slot-name" type="text" placeholder="e.g. repo-context" style="max-width:220px"></div>'
    +'<div id="lk-slots"><span class="hint">Start a llama.cpp server to manage its slots.</span></div>'
    +'<div class="hd" style="margin-top:10px"><h2 style="font-size:13px">Saved slot library</h2></div>'
    +'<div id="lk-lib"></div></div>');
  $('#lk-slots-refresh').addEventListener('click',()=>lkLoadSlots(true));
  $('#lk-tpl-run').addEventListener('click',lkPreviewTemplate);
  $('#lk-run-export').addEventListener('change',e=>{const v=e.target.value;e.target.value='';if(v)lkExport(v,'running')});
  $('#lk-slots-card').addEventListener('click',lkSlotClick);
  setInterval(()=>{if(tab==='server'&&!document.hidden)poll('lkslots',()=>lkLoadSlots(false))},6000);
})();
const lkSize=b=>b>=1073741824?(b/1073741824).toFixed(2)+' GB':b>=1048576?(b/1048576).toFixed(1)+' MB':Math.round((b||0)/1024)+' KB';
let LK_SLOTS=null;
async function lkLoadSlots(loud){
  let st;
  try{st=await api('/api/launch-knobs/stats')}catch(e){if(loud)toast(e.message,'err');return}
  const tag=$('#lk-spec-tag'),wl=$('#lk-webui');
  if(!st.running){$('#lk-slots').innerHTML='<span class="hint">Start a llama.cpp server to manage its slots.</span>';
    tag.textContent='draft accept: n/a';wl.classList.add('hide');lkRenderLib([],null);return}
  const sp=st.spec||{};
  tag.textContent=sp.accept_rate!=null?'draft accept '+sp.accept_rate+'% ('+n0(sp.accepted_tokens)+'/'+n0(sp.draft_tokens)+')':'draft accept: none yet';
  tag.className='tag '+(sp.accept_rate==null?'mut':sp.accept_rate>=60?'ok':sp.accept_rate>=35?'warn':'err');
  wl.classList.toggle('hide',!st.webui);wl.href=location.protocol+'//'+location.hostname+':'+st.port+'/';
  try{LK_SLOTS=await api('/api/launch-knobs/slots')}catch(e){if(loud)toast(e.message,'err');return}
  const d=LK_SLOTS,canSave=!!d.slot_dir;
  const mine=(d.library||[]).filter(x=>x.model===d.model);
  const restoreOpts=mine.map(x=>'<option value="'+esc(x.file)+'">'+esc(x.name)+'</option>').join('');
  $('#lk-slots').innerHTML=(canSave?'':'<p class="hint">This server has no --slot-save-path; set one under Advanced &gt; Cache and relaunch to save or restore.</p>')
    +'<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Slot</th><th>State</th><th>ctx</th><th></th></tr></thead><tbody>'
    +(d.slots||[]).map(s=>'<tr><td>#'+esc(s.id)+'</td><td>'+(s.busy?'<span class="tag warn">busy</span>':'<span class="tag mut">idle</span>')+'</td><td>'+n0(s.n_ctx)+'</td><td style="text-align:right;white-space:nowrap">'
      +'<button class="btn xs" data-lk-slot="save" data-id="'+esc(s.id)+'"'+(canSave?'':' disabled')+'>Save</button> '
      +'<select data-lk-restore-sel="'+esc(s.id)+'"'+(canSave&&mine.length?'':' disabled')+'>'+(restoreOpts||'<option value="">nothing saved for this model</option>')+'</select> '
      +'<button class="btn xs" data-lk-slot="restore" data-id="'+esc(s.id)+'"'+(canSave&&mine.length?'':' disabled')+'>Restore</button> '
      +'<button class="btn xs danger" data-lk-slot="erase" data-id="'+esc(s.id)+'">Erase</button></td></tr>').join('')
    +'</tbody></table></div>';
  lkRenderLib(d.library||[],d.model);
}
function lkRenderLib(items,model){
  $('#lk-lib').innerHTML=items.length?'<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Name</th><th>Model</th><th>Tokens</th><th>Size</th><th>Saved</th><th></th></tr></thead><tbody>'
    +items.map(x=>'<tr><td>'+esc(x.name)+'</td><td>'+esc(String(x.model||'').split('/').pop())+(model&&x.model!==model?' <span class="tag mut">other model</span>':'')+'</td><td>'+n0(x.n_tokens)+'</td><td>'+lkSize(x.size)
      +'</td><td>'+esc(new Date((x.date||0)*1000).toLocaleString())+'</td><td style="text-align:right"><button class="btn xs danger" data-lk-del="'+esc(x.file)+'">Delete</button></td></tr>').join('')
    +'</tbody></table></div>':'<span class="hint">No saved slots yet.</span>';
}
async function lkSlotClick(e){
  const del=e.target.closest('[data-lk-del]');
  if(del){
    if(!await confirmDlg('Delete saved slot','Delete <b>'+esc(del.dataset.lkDel)+'</b> from disk?','Delete',true))return;
    try{await api('/api/launch-knobs/slots/library/'+encodeURIComponent(del.dataset.lkDel),{method:'DELETE'});lkLoadSlots(true)}
    catch(err){toast('Delete failed: '+err.message,'err')}
    return;
  }
  const b=e.target.closest('[data-lk-slot]');if(!b)return;
  const id=b.dataset.id,act=b.dataset.lkSlot;let filename='';
  if(act==='save'){
    filename=($('#lk-slot-name').value||'').trim()||('slot'+id+'-'+new Date().toISOString().slice(0,16).replace(/[:T]/g,'-'));
  }else if(act==='restore'){
    const sel=$('[data-lk-restore-sel="'+id+'"]');filename=sel?sel.value:'';
    if(!filename)return;
  }else if(!await confirmDlg('Erase slot','Erase the KV cache of slot #'+esc(id)+'?','Erase',true))return;
  b.disabled=true;
  try{
    const r=await post('/api/launch-knobs/slots/'+encodeURIComponent(id),{action:act,filename:filename});
    toast(act==='save'?'Saved slot #'+id+' ('+n0(r.n_saved)+' tokens)':act==='restore'?'Restored '+n0(r.n_restored)+' tokens into slot #'+id:'Erased slot #'+id,'ok');
    lkLoadSlots(false);
  }catch(err){toast('Slot '+act+' failed: '+err.message,'err')}
  finally{b.disabled=false}
}
/* ==== end feature:launch-knobs ==== */

/* ==== feature:router ==== */
// F3 router mode: one llama-server (--models-preset) serving the whole library.
const RT={st:null,filled:false,es:null,ssePort:null,sseFailed:false,timer:null,tick:0,debounce:null,ini:''};
function rtRunning(){return !!(RT.st&&RT.st.running)}
function rtFillCfg(c){
  $('#rt-on').checked=!!c.enabled;$('#rt-max').value=c.models_max;
  $('#rt-margin').value=String(c.memory_margin_mb);$('#rt-stopto').value=c.stop_timeout;
  $('#rt-autoload').checked=!!c.autoload;
}
function rtCfgBody(){
  return {models_max:Math.max(0,Number($('#rt-max').value)||0),memory_margin_mb:($('#rt-margin').value.trim()||'auto'),
    autoload:$('#rt-autoload').checked,stop_timeout:Math.max(0,Number($('#rt-stopto').value)||0)};
}
const RT_TONE={loaded:'ok',loading:'warn',sleeping:'acc',downloading:'warn',unloaded:'mut'};
function rtDraw(){
  const s=RT.st||{},c=s.cfg||{},caps=s.caps||{};
  const chip=$('#rt-chip');
  chip.textContent=s.running?('running · :'+s.port):(c.enabled?'on · not started':'off');
  chip.className='tag '+(s.running?'ok':(c.enabled?'warn':'mut'));
  $('#rt-start').textContent=s.running?'Restart router':'Start router';
  $('#rt-start').classList.toggle('hide',!c.enabled&&!s.running);
  const ms=s.models||[];
  let h='';
  if(caps.exists!==false&&caps.router===false)h+='<span class="tag err">this llama-server build has no router mode: update llama.cpp in Settings</span>';
  if(!s.running){
    if(c.enabled)h+='<span class="hint">Router not running. <b>Start router</b>, or press <b>Load</b> on a library model to start it with that model.</span>';
  }else if(!ms.length){
    h+='<span class="hint">Router is starting or lists no models yet…</span>';
  }else{
    h+=ms.map(m=>{
      const st=m.failed?'failed':m.state,tone=m.failed?'err':(RT_TONE[m.state]||'mut');
      const busy=m.state==='loading';
      return '<div class="rt-row" data-id="'+esc(m.id)+'" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;width:100%;padding:4px 0">'
        +'<b style="flex:1;min-width:12rem;overflow-wrap:anywhere">'+esc(m.id)+'</b>'
        +'<span class="tag '+tone+'">'+esc(st)+(m.progress!=null?' '+Math.round(100*m.progress)+'%':'')+(m.failed&&m.exit_code!=null?' (exit '+esc(m.exit_code)+')':'')+'</span>'
        +(s.chat_model===m.id?'<span class="tag acc" title="Panel chat, benchmark and eval route here">chat</span>':'<button class="btn xs" data-rt-act="select">Use for chat</button>')
        +(m.state==='loaded'||m.state==='sleeping'
          ?'<button class="btn xs" data-rt-act="unload">Unload</button>'
          :'<button class="btn xs primary" data-rt-act="load"'+(busy?' disabled':'')+'>'+(busy?'Loading…':'Load')+'</button>')
        +'</div>';
    }).join('');
  }
  $('#rt-models').innerHTML=h;
  rtRelabel();
}
function rtRelabel(){
  $$('#modellist [data-act="start"]').forEach(b=>{
    if(rtRunning()){if(!b.dataset.rtOrig)b.dataset.rtOrig=b.textContent;b.textContent='Load in router';b.title='Load into the running router (no restart)'}
    else if(b.dataset.rtOrig){b.textContent=b.dataset.rtOrig;delete b.dataset.rtOrig;b.removeAttribute('title')}
  });
}
function rtSse(){
  const s=RT.st||{};
  if(!s.running||RT.ssePort!==s.port){
    if(RT.es){RT.es.close();RT.es=null}
    if(!s.running){RT.ssePort=null;RT.sseFailed=false;return}
  }
  if(RT.es||RT.sseFailed||typeof EventSource==='undefined')return;
  RT.ssePort=s.port;
  const es=new EventSource('/api/router/events');RT.es=es;
  const bump=()=>{clearTimeout(RT.debounce);RT.debounce=setTimeout(()=>poll('router',rtLoad),250)};
  es.onmessage=bump;
  es.addEventListener('unavailable',()=>{RT.sseFailed=true;es.close();if(RT.es===es)RT.es=null});
  es.onerror=()=>{RT.sseFailed=true;es.close();if(RT.es===es)RT.es=null};   // fall back to 3s polling
}
async function rtLoad(){
  try{
    RT.st=await api('/api/router/state');
    if(!RT.filled){rtFillCfg(RT.st.cfg||{});RT.filled=true}
    rtDraw();rtSse();
  }catch(e){}
}
async function rtPreset(){const r=await api('/api/router/preset');RT.ini=r.ini||'';return r}
function rtInit(){
  new MutationObserver(rtRelabel).observe($('#modellist'),{childList:true});
  // Library "Load" becomes a router load while the router runs (capture beats the row handler).
  $('#modellist').addEventListener('click',async e=>{
    const b=e.target.closest('[data-act="start"]');
    if(!b||!rtRunning())return;
    e.stopPropagation();e.preventDefault();
    const row=b.closest('.mrow');if(!row)return;
    b.disabled=true;b.textContent='Loading…';
    try{const r=await post('/api/router/load',{model:row.dataset.path});toast('Router loaded '+r.model,'ok')}
    catch(err){toast('Router load failed: '+err.message,'err',12000)}
    b.disabled=false;b.textContent='Load in router';rtLoad();
  },true);
  $('#rt-on').addEventListener('change',async e=>{
    const on=e.target.checked;
    try{
      await post('/api/router/config',{enabled:on});
      toast(on?'Router mode on: Load and Start router now start one llama-server that serves the whole library'
        :(rtRunning()?'Router mode off: the running router stays up until you stop it':'Router mode off'),'ok',5000);
    }catch(err){e.target.checked=!on;toast('Save failed: '+err.message,'err')}
    rtLoad();
  });
  $('#rt-save').addEventListener('click',async()=>{
    try{await post('/api/router/config',rtCfgBody());RT.filled=false;toast('Router settings saved'+(rtRunning()?' (restart the router to apply)':''),'ok')}
    catch(err){toast('Save failed: '+err.message,'err')}
    rtLoad();
  });
  $('#rt-suggest').addEventListener('click',async()=>{
    try{
      const r=await api('/api/router/suggest');
      $('#rt-max').value=r.suggested;
      $('#rt-suggest-out').textContent=r.models.length
        ?('suggested '+r.suggested+': '+r.models.filter(m=>m.fits).map(m=>m.id+' '+n0(m.vram_mb)+' MB').join(' + ')+' of '+n0(r.usable_mb)+' MB usable')
        :'no launch history yet: suggested 1';
      toast('Suggested models max: '+r.suggested+' (press Save settings to keep it)','info',5000);
    }catch(err){toast('Suggestion failed: '+err.message,'err')}
  });
  $('#rt-start').addEventListener('click',async()=>{
    if(rtRunning()&&!await confirmDlg('Restart router','Restart the router? Loaded models are unloaded and in-flight requests are interrupted.','Restart',true))return;
    const b=$('#rt-start');b.disabled=true;
    try{await withConflictRetry(()=>post('/api/router/start',{}));toast('Router starting…','ok')}
    catch(err){if(!err.cancelled)toast('Router start failed: '+err.message,'err',12000)}
    b.disabled=false;pollStatus(true);rtLoad();
  });
  $('#rt-preview').addEventListener('click',async()=>{
    const box=$('#rt-ini');
    if(!box.classList.contains('hide')){box.classList.add('hide');return}
    try{await rtPreset();box.textContent=RT.ini;box.classList.remove('hide')}
    catch(err){toast('Preview failed: '+err.message,'err')}
  });
  $('#rt-copy').addEventListener('click',async()=>{
    try{if(!RT.ini)await rtPreset();copy(RT.ini,'Preset INI')}catch(err){toast('Copy failed: '+err.message,'err')}
  });
  $('#rt-write').addEventListener('click',async()=>{
    try{const r=await post('/api/router/preset',{});RT.ini=r.ini||RT.ini;toast('Wrote '+r.path,'ok')}
    catch(err){toast('Write failed: '+err.message,'err')}
  });
  $('#rt-models').addEventListener('click',async e=>{
    const b=e.target.closest('[data-rt-act]');if(!b)return;
    const id=b.closest('.rt-row').dataset.id,act=b.dataset.rtAct;
    b.disabled=true;
    try{
      if(act==='select'){await post('/api/router/select',{model:id});toast('Chat now routes to '+id,'ok')}
      else{const r=await post('/api/router/'+act,{model:id});toast((act==='load'?'Loaded ':'Unloaded ')+r.model,'ok')}
    }catch(err){toast('Router '+act+' failed: '+err.message,'err',12000)}
    b.disabled=false;rtLoad();pollStatus(true);
  });
  rtLoad();
  RT.timer=setInterval(()=>{
    if(document.hidden)return;
    const onTab=(typeof tab!=='undefined'&&tab==='server');
    if(!onTab&&!rtRunning()&&(RT.tick++%10))return;     // idle: check every 30s
    if(RT.es&&(RT.tick++%5))return;                        // live via SSE: light refresh only
    poll('router',rtLoad);
  },3000);
}
/* ==== end feature:router ==== */
/* ==== feature:lastgood ==== */
// Last-good badges + relaunch, crash-toast relaunch, A/B compare job, regression-check
// offer, HF fit-ranked quants, and the Notifications settings card.
let LG={by_model:{},entries:[],offer:null,job:null,build_id:'',config:{}},LG_JOB=null,LG_JOB_PREV=null,LG_OFFER_SHOWN=null,AB_SRC=null,HFR_TOKEN=0,NT=null;
const lgName=p=>String(p||'').split('/').pop().replace(/\.gguf$/i,'');
const lgUrl=(m,tail)=>'/api/lastgood/'+encodeURIComponent(m)+(tail||'');
function lgHas(model){return !!(model&&LG.by_model&&LG.by_model[model])}
async function lgLoad(){
  try{LG=await api('/api/lastgood')}catch(e){return}
  $('#lg-build').textContent='build '+(LG.build_id||'unknown');
  $('#lg-autoreg').checked=!!(LG.config&&LG.config.auto_regress_check);
  lgPaintList();lgPaintRegress();lgDecorateModels(true);lgOffer();
  if(LG.job)lgPaintJob(LG.job);
}
async function lgLaunch(model){
  try{await post(lgUrl(model,'/launch'),{});toast('Launching last-good config · '+lgName(model),'ok');pollStatus(true)}
  catch(e){toast('Last-good launch failed: '+e.message,'err')}
}
function lgCrashActions(model){return lgHas(model)?[{label:'Relaunch last-good',run:()=>lgLaunch(model)}]:[]}
function lgPaintList(){
  const es=LG.entries||[];
  if(!es.length){$('#lg-list').innerHTML='<div class="empty"><b>No last-good configs yet</b>Load a model and run a benchmark: a clean run is saved here per model and build.</div>';return}
  $('#lg-list').innerHTML='<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Model</th><th>Engine</th><th>Build</th><th>Decode</th><th>Prefill</th><th>When</th><th></th></tr></thead><tbody>'
    +es.map(e=>{const b=e.bench||{};const cur=e.build_id===LG.build_id;
      return '<tr><td><b title="'+esc(e.model)+'">'+esc(lgName(e.model))+'</b></td><td><span class="tag mut">'+esc(e.engine)+'</span></td>'
        +'<td><span class="tag '+(cur||e.engine!=='llama'?'ok':'warn')+'">'+esc(e.build_id)+'</span></td>'
        +'<td>'+(b.tok_s!=null?esc(b.tok_s)+' tok/s':'—')+'</td><td>'+(b.prefill_long_tps!=null?esc(b.prefill_long_tps):(b.prompt_s!=null?esc(b.prompt_s):'—'))+'</td>'
        +'<td class="hint">'+esc(ago(e.ts))+'</td>'
        +'<td style="white-space:nowrap"><button class="btn xs" data-lgl="'+esc(e.model)+'" data-eng="'+esc(e.engine)+'">Launch</button> '
        +'<button class="btn xs danger" data-lgd="'+esc(e.model)+'" data-build="'+esc(e.build_id)+'">Del</button></td></tr>'}).join('')
    +'</tbody></table></div>';
}
$('#lg-list').addEventListener('click',async e=>{
  const l=e.target.closest('[data-lgl]');
  if(l){if(l.dataset.eng==='avalon'){try{await post(lgUrl(l.dataset.lgl,'/launch?engine=avalon'),{});toast('Launching Avalon last-good','ok')}catch(x){toast('Launch failed: '+x.message,'err')}}else lgLaunch(l.dataset.lgl);return}
  const d=e.target.closest('[data-lgd]');if(!d)return;
  if(!await confirmDlg('Forget last-good','Forget the last-good config for <b>'+esc(lgName(d.dataset.lgd))+'</b> on build <code>'+esc(d.dataset.build)+'</code>?','Forget',true))return;
  try{await api(lgUrl(d.dataset.lgd,'?build='+encodeURIComponent(d.dataset.build)),{method:'DELETE'});lgLoad()}catch(x){toast('Delete failed: '+x.message,'err')}
});
$('#lg-autoreg').addEventListener('change',async e=>{
  try{await post('/api/lastgood/config',{auto_regress_check:e.target.checked});toast('Regression check '+(e.target.checked?'on':'off'),'ok',1800)}
  catch(x){toast('Save failed: '+x.message,'err');e.target.checked=!e.target.checked}
});
// model rows: badge + action, added after every renderModels() without touching modelRow()
function lgDecorateModels(force){
  $$('#modellist .mrow[data-path]').forEach(row=>{
    if(force){row.querySelectorAll('.lgx').forEach(x=>x.remove());delete row.dataset.lg}
    if(row.dataset.lg)return;row.dataset.lg='1';
    const m=LG.by_model&&LG.by_model[row.dataset.path];if(!m)return;
    const tags=row.querySelector('.tags'),acts=row.querySelector('.acts');
    if(tags)tags.insertAdjacentHTML('beforeend','<span class="tag '+(m.current_build||m.engine!=='llama'?'ok':'warn')+' lgx" title="Last-good on build '+esc(m.build_id)+(m.tok_s?' · '+esc(m.tok_s)+' tok/s':'')+'">last good'+(m.current_build||m.engine!=='llama'?'':' · old build')+'</span>');
    if(acts&&m.engine==='llama')acts.insertAdjacentHTML('afterbegin','<button class="btn xs lgx" data-lg-launch title="Relaunch the last-good config for this model">Launch last-good</button>');
  });
}
new MutationObserver(()=>lgDecorateModels(false)).observe($('#modellist'),{childList:true});
$('#modellist').addEventListener('click',e=>{const b=e.target.closest('[data-lg-launch]');if(!b)return;e.stopPropagation();lgLaunch(b.closest('.mrow').dataset.path)});
// regression offer (never automatic)
function lgOffer(){
  const o=LG.offer;if(!o||LG_OFFER_SHOWN===o.ts)return;LG_OFFER_SHOWN=o.ts;
  toast('llama.cpp build changed ('+o.old+' → '+o.new+'). Re-bench the last-good configs of '+(o.models||[]).length+' recent model(s)?','warn',0,
    {sticky:true,actions:[{label:'Re-bench',run:lgRegress},{label:'Dismiss',run:()=>post('/api/lastgood/regress/dismiss',{}).then(lgLoad).catch(()=>{})}]});
}
async function lgRegress(){
  if(!await confirmDlg('Regression check','This stops the running llama-server, relaunches each last-good config on the new build, benchmarks it and then restores the original config.','Re-bench'))return;
  try{const j=await post('/api/lastgood/regress/start',{});lgPaintJob(j);drawJobs();toast('Regression check started','ok')}
  catch(e){toast('Regression check failed to start: '+e.message,'err')}
}
function lgPaintRegress(){
  const r=LG.last_regress;if(!r||!r.rows){$('#lg-regress').innerHTML='';return}
  $('#lg-regress').innerHTML='<div class="hint" style="margin-bottom:4px">Last regression check · build '+esc(r.build)+' · '+esc(ago(r.ts))+'</div>'
    +'<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Model</th><th>Was</th><th>Decode</th><th>Prefill</th><th></th></tr></thead><tbody>'
    +r.rows.map(x=>{const mt=k=>{const m=(x.metrics||[]).find(y=>y.metric===k);return m&&m.new!=null?esc(m.old)+' → '+esc(m.new)+(m.drop_pct!=null?' ('+(m.drop_pct>0?'-':'+')+esc(Math.abs(m.drop_pct))+'%)':''):'—'};
      return '<tr><td><b>'+esc(lgName(x.model))+'</b></td><td><span class="tag mut">'+esc(x.old_build)+'</span></td><td>'+mt('decode')+'</td><td>'+mt('prefill')+'</td>'
        +'<td>'+(x.error?'<span class="tag err" title="'+esc(x.error)+'">failed</span>':x.flagged?'<span class="tag err">regression</span>':'<span class="tag ok">ok</span>')+'</td></tr>'}).join('')
    +'</tbody></table></div>';
}
// A/B
function abOpts(){
  const s=AB_SRC||{},o=[];
  if(s.current&&s.current.running)o.push(['current','Current launch · '+lgName(s.current.model)]);
  (s.lastgood||[]).forEach(x=>o.push(['lastgood:'+x.key,'Last-good · '+x.label]));
  (s.profiles||[]).forEach(x=>o.push(['profile:'+x.model,'Profile · '+x.name]));
  (s.checkpoints||[]).forEach(x=>o.push(['checkpoint:'+x.id,'Checkpoint · '+(x.label||x.id)+' · '+lgName(x.model)]));
  return o;
}
async function abLoadSources(){
  try{AB_SRC=await api('/api/abtest/sources')}catch(e){return}
  const o=abOpts();
  ['#ab-a','#ab-b'].forEach((id,i)=>{const sel=$(id),cur=sel.value;
    sel.innerHTML=o.length?o.map(x=>'<option value="'+esc(x[0])+'">'+esc(x[1])+'</option>').join(''):'<option value="">no configs: launch a model first</option>';
    if(cur&&o.some(x=>x[0]===cur))sel.value=cur;else if(o[i])sel.value=o[i][0];});
}
function abSpec(v){
  if(v==='current')return {source:'current'};
  const i=v.indexOf(':'),k=v.slice(0,i),r=v.slice(i+1);
  if(k==='lastgood')return {source:'lastgood',key:r};
  if(k==='profile')return {source:'profile',model:r};
  if(k==='checkpoint')return {source:'checkpoint',id:r};
  return {source:''};
}
$('#ab-reload').addEventListener('click',abLoadSources);
$('#ab-start').addEventListener('click',async()=>{
  const a=$('#ab-a').value,b=$('#ab-b').value;
  if(!a||!b)return toast('Pick two configs','warn');
  if(a===b&&!await confirmDlg('Same config twice','A and B are the same config. Run anyway (useful to measure noise)?','Run'))return;
  if(!await confirmDlg('Run A/B compare','The running llama-server is stopped, each config is launched and benchmarked in turn, and then the original config is restored.','Run A/B'))return;
  try{const j=await post('/api/abtest/start',{a:abSpec(a),b:abSpec(b),runs:Number($('#ab-runs').value)||3,prefill_tokens:Number($('#ab-prefill').value)||0});
    lgPaintJob(j);drawJobs();toast('A/B compare started','ok')}
  catch(e){toast('A/B failed to start: '+e.message,'err')}
});
$('#ab-cancel').addEventListener('click',async()=>{try{await post('/api/abtest/cancel',{});toast('Cancel requested: finishing the current step, then restoring','warn')}catch(e){toast(e.message,'err')}});
function abCell(s,ms){if(!s)return '—';const f=v=>ms?n0(Math.round(v)):(Math.abs(v)<10?Number(v).toFixed(2):Number(v).toFixed(1));
  return '<b>'+f(s.median)+'</b> <span class="hint">'+f(s.min)+'–'+f(s.max)+'</span>'}
function abPaintResult(res){
  if(!res||!res.rows){return}
  const side=x=>x?(x.error?'<span class="tag err" title="'+esc(x.error)+'">'+esc(x.label)+': '+esc(x.error.slice(0,80))+'</span>':'<span class="tag mut">'+esc(x.label)+(x.build_id?' · '+esc(x.build_id):'')+'</span>'):'';
  $('#ab-table').innerHTML='<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px">'+side(res.a)+side(res.b)
    +(res.restore&&res.restore.error?'<span class="tag warn">restore: '+esc(res.restore.error)+'</span>':'')+'</div>'
    +'<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Metric</th><th>A median (range)</th><th>B median (range)</th><th>B vs A</th><th>Verdict</th></tr></thead><tbody>'
    +res.rows.map(r=>{const pct=r.metric==='draft_accept'?false:true;const ms=r.metric==='ttft_ms'||r.metric==='vram_peak_mb';
      const v=r.within_noise==null?'<span class="hint">n/a</span>':r.within_noise?'<span class="tag mut">within noise</span>':'<span class="tag ok">'+esc(r.better)+' better</span>';
      return '<tr><td>'+esc(r.label)+(r.higher_is_better?'':' <span class="hint">(lower is better)</span>')+'</td><td>'+abCell(r.a,ms)+'</td><td>'+abCell(r.b,ms)+'</td>'
        +'<td>'+(pct&&r.delta_pct!=null?(r.delta_pct>0?'+':'')+esc(r.delta_pct)+'%':'—')+'</td><td>'+v+'</td></tr>'}).join('')
    +'</tbody></table></div><div class="hint" style="margin-top:4px">'+esc(res.runs)+' run(s) per config · prefill probe '+esc(res.prefill_tokens)+' tokens</div>';
}
function lgPaintJob(j){
  LG_JOB=j;const run=j&&j.state==='running';
  $('#ab-start').disabled=run;$('#ab-cancel').classList.toggle('hide',!run);
  $('#ab-progress').textContent=j&&j.state&&j.state!=='idle'?((j.kind==='regress'?'Regression check':'A/B')+' · '+(j.stage||j.state)+(j.error?' · '+j.error:'')):'';
  if(j&&j.kind==='ab'&&j.result)abPaintResult(j.result);
}
function lgJobPill(){const j=LG_JOB;return j&&j.state==='running'?{t:'server',txt:(j.kind==='regress'?'regress check':'A/B')+' '+(j.stage||'')}:null}
async function lgPollJob(){
  let j;try{j=await api('/api/abtest/status')}catch(e){return}
  const prev=LG_JOB_PREV;LG_JOB_PREV=j.state;lgPaintJob(j);
  if(prev==='running'&&j.state!=='running'){
    toast((j.kind==='regress'?'Regression check ':'A/B compare ')+j.state+(j.error?': '+j.error:''),j.state==='done'?'ok':'warn',6000);
    lgLoad();abLoadSources();pollStatus(true);
  }
}
// HF tab: fit labels, recommended star and grouped shards, added after every hfFiles() render
function hfrControls(){
  if($('#hfr-goal'))return;
  const meta=$('#hffilesbox .hd .meta');if(!meta)return;
  meta.insertAdjacentHTML('afterbegin','<select id="hfr-goal" aria-label="Recommend for"><option value="quality">★ quality</option><option value="speed">★ speed</option><option value="long_context">★ long context</option></select>'
    +'<input id="hfr-ctx" type="number" min="512" step="1024" style="width:96px" title="Context used for the fit estimate" aria-label="Fit context">'
    +'<span class="tag mut" id="hfr-chip"></span>');
  $('#hfr-ctx').value=DEF_CTX||8192;
  $('#hfr-goal').addEventListener('change',()=>hfRank());
  $('#hfr-ctx').addEventListener('change',()=>hfRank());
}
async function hfRank(){
  const box=$('#hffiles');if(!box||!HFREPO||!box.querySelector('input[type=checkbox]'))return;
  hfrControls();
  const tok=++HFR_TOKEN,repo=HFREPO,goal=($('#hfr-goal')||{}).value||'quality',ctx=Number(($('#hfr-ctx')||{}).value)||0;
  if($('#hfr-chip'))$('#hfr-chip').textContent='ranking…';
  let r;try{r=await api('/api/hf/rank?repo='+encodeURIComponent(repo)+'&goal='+goal+'&ctx='+ctx)}
  catch(e){if($('#hfr-chip'))$('#hfr-chip').textContent='fit unknown';return}
  if(tok!==HFR_TOKEN||repo!==HFREPO)return;
  if($('#hfr-chip')){$('#hfr-chip').textContent=n0(r.ctx)+' ctx'+(r.moe?' · MoE':'');$('#hfr-chip').title='Architecture from '+r.meta_source}
  box.querySelectorAll('.hfx').forEach(x=>x.remove());
  box.querySelectorAll('label.frow').forEach(l=>{l.style.display=''});
  box.querySelectorAll('label.frow').forEach(l=>{
    const inp=l.querySelector('input[type=checkbox]');if(!inp)return;
    const f=r.files[inp.value];if(!f)return;
    [...l.querySelectorAll('.tag')].forEach(t=>{if(/^(fits VRAM|large)$/.test(t.textContent))t.remove()});
    if(!f.head){l.style.display='none';return}
    const tone=f.fit==='vram'?'ok':f.fit==='hybrid'?'warn':'err';
    let h='';
    if(f.recommended&&f.recommended.includes(goal))h+='<span class="tag acc hfx" title="Recommended for '+esc(goal.replace('_',' '))+'">★ recommended</span>';
    if(f.fit)h+='<span class="tag '+tone+' hfx" title="'+(f.est_vram_mb?'~'+n0(f.est_vram_mb)+' MB VRAM at '+n0(r.ctx)+' ctx':'')+(f.fits_128k?' · fits at 128k':'')+'">'+esc(f.label)+'</span>';
    if(f.shards>1)h+='<span class="tag mut hfx" title="Selecting this pulls every shard">'+f.shards+' shards · '+gib(f.group_size)+(f.complete?'':' · incomplete')+'</span>';
    const p=l.querySelector('.p');if(p)p.insertAdjacentHTML('afterend',h);else l.insertAdjacentHTML('beforeend',h);
    inp.dataset.hfgroup=f.group;
  });
  box.querySelectorAll('label.frow input[type=checkbox]').forEach(i=>{const f=r.files[i.value];if(f)i.dataset.hfgroup=f.group});
}
$('#hffiles').addEventListener('change',e=>{
  const i=e.target;if(!i.dataset||!i.dataset.hfgroup)return;
  $$('#hffiles input[type=checkbox]').forEach(x=>{if(x!==i&&x.dataset.hfgroup===i.dataset.hfgroup)x.checked=i.checked});
  totsize();
});
new MutationObserver(()=>{if($('#hffiles').querySelector('label.frow:not([data-hfr])')){$$('#hffiles label.frow').forEach(l=>l.dataset.hfr='1');hfRank()}}).observe($('#hffiles'),{childList:true});
// Notifications card (Settings)
async function ntLoad(){
  try{NT=await api('/api/notify')}catch(e){return}
  $('#nt-tg-on').checked=!!NT.telegram.enabled;$('#nt-ntfy-on').checked=!!NT.ntfy.enabled;$('#nt-wh-on').checked=!!NT.webhook.enabled;
  $('#nt-tg-token').value='';$('#nt-tg-token').placeholder=NT.telegram.bot_token_set?'saved '+NT.telegram.bot_token:'bot token';
  $('#nt-tg-chat').value=NT.telegram.chat_id||'';
  $('#nt-ntfy-url').value=NT.ntfy.url||'';
  $('#nt-ntfy-topic').value='';$('#nt-ntfy-topic').placeholder=NT.ntfy.topic_set?'saved '+NT.ntfy.topic:'topic';
  $('#nt-wh-url').value='';$('#nt-wh-url').placeholder=NT.webhook.url_set?'saved '+NT.webhook.url:'https://example.com/hook';
  $('#nt-events').innerHTML=(NT.all_events||[]).map(ev=>'<label class="switch"><input type="checkbox" data-ntev="'+esc(ev)+'"'+((NT.events||[]).includes(ev)?' checked':'')+'><span class="track"></span><span class="hint">'+esc(ev.replace(/_/g,' '))+'</span></label>').join('');
  const on=['telegram','ntfy','webhook'].filter(b=>NT[b].enabled);
  $('#nt-chip').textContent=on.length?on.join(' + '):'off';
  const h=(NT.history||[])[0];
  $('#nt-last').textContent=h?'Last: '+h.event+' · '+ago(h.ts)+' · '+(h.results||[]).map(r=>r.backend+(r.ok?' ok':' failed')).join(', '):'';
}
function ntSecret(id){const v=$(id).value.trim();return v?v:undefined}
$('#nt-save').addEventListener('click',async()=>{
  const body={telegram:{enabled:$('#nt-tg-on').checked,chat_id:$('#nt-tg-chat').value.trim()},
    ntfy:{enabled:$('#nt-ntfy-on').checked,url:$('#nt-ntfy-url').value.trim()},
    webhook:{enabled:$('#nt-wh-on').checked},
    events:$$('#nt-events [data-ntev]').filter(i=>i.checked).map(i=>i.dataset.ntev)};
  const t=ntSecret('#nt-tg-token');if(t!==undefined)body.telegram.bot_token=t;
  const tp=ntSecret('#nt-ntfy-topic');if(tp!==undefined)body.ntfy.topic=tp;
  const w=ntSecret('#nt-wh-url');if(w!==undefined)body.webhook.url=w;
  try{await post('/api/notify',body);toast('Notification settings saved','ok',2000);ntLoad()}catch(e){toast('Save failed: '+e.message,'err')}
});
$('#nt-test').addEventListener('click',async()=>{
  const b=$('#nt-test');b.disabled=true;
  try{const r=await post('/api/notify/test',{});
    toast('Test: '+r.results.map(x=>x.backend+(x.ok?' ok':' failed ('+(x.error||'')+')')).join(', '),r.ok?'ok':'warn',7000)}
  catch(e){toast('Test failed: '+e.message,'err')}
  b.disabled=false;ntLoad();
});
function lgInit(){
  const nt=$('#nt-card'),st=$('#t-settings');
  if(nt&&st){st.appendChild(nt);nt.classList.remove('hide')}
  lgLoad();abLoadSources();ntLoad();lgPollJob();
  setInterval(()=>{if(!document.hidden)lgLoad()},30000);
}
/* ==== end feature:lastgood ==== */
/* ==== feature:proxy ==== */
// Requests tab: stable /v1 proxy settings, live queue (engine /slots + /metrics, proxy
// in-flight/queued) and the request inspector. Polls only while the tab is visible.
let RQ_STATUS=null,RQ_CFG=null,RQ_ROWS=[],RQ_TIMER=null;
function proxyCopyBtn(){
  const s=RQ_STATUS;
  if(!s||!s.running)return '';
  return '<button class="btn xs" data-copy="'+esc(s.base_url)+'" title="Stable proxy: routes to whichever engine is live">Copy proxy URL</button>';
}
function agProxyRow(p){
  const up=Boolean(p&&p.running);
  const on=up&&localStorage.getItem('ic.agproxy')==='1';
  return '<label class="switch" style="margin:0 0 8px"><input type="checkbox" id="ag-proxy"'+(on?' checked':'')+(up?'':' disabled')+'>'
    +'<span class="track"></span><span class="hint">Point agents at the stable proxy'
    +(up?' <b class="mono">'+esc(p.base_url)+'</b> (configs never need rewriting)':' (proxy not listening: enable it on the Requests tab)')+'</span></label>';
}
document.addEventListener('change',e=>{if(e.target&&e.target.id==='ag-proxy')localStorage.setItem('ic.agproxy',e.target.checked?'1':'0');});
const rqNum=(v,d)=>v==null?'—':(typeof v==='number'?(d!=null?v.toFixed(d):n0(v)):esc(v));
const rqMs=v=>v==null?'—':(v>=1000?(v/1000).toFixed(2)+' s':Math.round(v)+' ms');
function rqStatusTag(r){
  const st=r.status||0,bad=!(st>=200&&st<400)||r.error;
  return '<span class="tag '+(bad?(st===503?'warn':'err'):'ok')+'"'+(r.error?' title="'+esc(r.error)+'"':'')+'>'+(st||'…')+'</span>';
}
async function rqLoadStatus(){
  try{RQ_STATUS=await api('/api/proxy/status')}catch(e){return}
  const s=RQ_STATUS,chip=$('#rq-chip'),nd=$('#nd-requests');
  const cls=s.running?(s.exposed_without_key?'warn':'ok'):(s.enabled?'err':'mut');
  chip.className='tag '+cls;
  chip.textContent=s.running?('listening :'+s.port+(s.queued?' · '+s.queued+' queued':'')+(s.in_flight?' · '+s.in_flight+' in flight':'')):(s.enabled?'not listening':'disabled');
  if(nd){nd.className='ndot'+(s.running?(s.default_engine?' ok':' warn'):'');nd.title='Proxy '+chip.textContent;}
  $('#rq-baseurl').textContent=s.base_url;$('#rq-anthurl').textContent=s.anthropic_base_url;
  const rt=$('#rq-route');
  rt.textContent=s.default_engine?('default → '+s.default_engine):'no engine ready';
  rt.className='tag '+(s.default_engine?'acc':'warn');
  const err=$('#rq-err');
  const msg=s.error||(s.exposed_without_key?'Listening on '+s.bind+' without a client key: anyone on the network can use your engines. Set a key or bind 127.0.0.1.':'');
  err.textContent=msg;err.classList.toggle('hide',!msg);
  const sel=$('#rq-f-engine'),cur=sel.value;
  const names=(s.backends||[]).map(b=>b.name);
  sel.innerHTML='<option value="">all engines</option>'+names.map(n=>'<option'+(n===cur?' selected':'')+'>'+esc(n)+'</option>').join('');
}
async function rqLoadConfig(){
  try{RQ_CFG=await api('/api/proxy/config')}catch(e){return toast('Proxy config: '+e.message,'err')}
  const c=RQ_CFG;
  $('#rq-enabled').checked=Boolean(c.enabled);$('#rq-port').value=c.port;
  $('#rq-bind').value=c.bind_raw||'';$('#rq-bind').placeholder='empty = this machine only ('+(c.bind_default||'127.0.0.1')+')';
  $('#rq-qto').value=c.queue_timeout_s;$('#rq-key').value=c.require_key||'';$('#rq-capture').checked=Boolean(c.capture_bodies);
}
async function rqSave(extra){
  const btn=$('#rq-save');btn.disabled=true;
  try{
    await post('/api/proxy/config',Object.assign({enabled:$('#rq-enabled').checked,port:Number($('#rq-port').value)||8800,
      bind:$('#rq-bind').value.trim(),queue_timeout_s:Number($('#rq-qto').value)||0,
      require_key:$('#rq-key').value.trim(),capture_bodies:$('#rq-capture').checked},extra||{}));
    await rqLoadConfig();await rqLoadStatus();
    toast(RQ_STATUS&&RQ_STATUS.running?'Proxy listening at '+RQ_STATUS.base_url:(RQ_STATUS&&RQ_STATUS.error)||'Proxy disabled',RQ_STATUS&&RQ_STATUS.error?'err':'ok');
  }catch(e){toast('Proxy: '+e.message,'err')}
  finally{btn.disabled=false}
}
async function rqLoadQueue(){
  let d;try{d=await api('/api/proxy/queue')}catch(e){return}
  const p=d.proxy||{in_flight:[],queued:[]};
  $('#rq-qchip').textContent=p.in_flight.length+' in flight · '+p.queued.length+' queued';
  const cards=(d.engines||[]).map(e=>{
    const slots=e.slots||[],busy=slots.filter(s=>s.is_processing).length,m=e.metrics||{};
    return '<div class="card" style="margin:0"><div class="hd" style="margin-bottom:6px"><h2>'+esc(e.name)+'</h2>'
      +'<span class="tag '+(e.state==='ready'?'ok':'warn')+'">'+esc(e.state)+(e.kind==='remote'?' · remote':'')+'</span></div>'
      +(e.slots?'<div class="hint">slots '+busy+' / '+slots.length+' busy</div><div class="rq-slots">'
        +slots.map(s=>'<span class="rq-slot'+(s.is_processing?' busy':'')+'" title="slot '+esc(s.id)+(s.n_ctx?' · ctx '+n0(s.n_ctx):'')+(s.n_decoded!=null?' · decoded '+n0(s.n_decoded):'')+'">'+esc(s.id)+'</span>').join('')+'</div>'
        :'<div class="hint">slots: '+esc(e.slots_error||'n/a')+'</div>')
      +(e.metrics?'<div class="kvs"><span class="tag">processing <b>'+rqNum(m.requests_processing)+'</b></span><span class="tag">deferred <b>'+rqNum(m.requests_deferred)+'</b></span>'
        +(m.draft_acceptance!=null?'<span class="tag acc">draft acc <b>'+(m.draft_acceptance*100).toFixed(1)+'%</b></span>':'')+'</div>'
        :'<div class="hint">metrics: '+esc(e.metrics_error||'n/a')+'</div>')
      +'</div>';
  });
  const pl=p.in_flight.concat(p.queued);
  cards.push('<div class="card" style="margin:0"><div class="hd" style="margin-bottom:6px"><h2>Proxy</h2><span class="tag mut">'+pl.length+' open</span></div>'
    +(pl.length?pl.map(x=>'<div class="hint mono">'+esc(x.phase)+' · '+esc(x.route)+' · '+esc(x.model||'—')+' → '+esc(x.engine||'?')+' · '+x.age_s+'s</div>').join(''):'<div class="hint">idle</div>')+'</div>');
  $('#rq-queue').innerHTML=cards.join('');
}
async function rqLoadRequests(){
  const q=new URLSearchParams({limit:$('#rq-f-limit').value});
  if($('#rq-f-engine').value)q.set('engine',$('#rq-f-engine').value);
  if($('#rq-f-status').value)q.set('status',$('#rq-f-status').value);
  if($('#rq-f-q').value.trim())q.set('q',$('#rq-f-q').value.trim());
  let d;try{d=await api('/api/proxy/requests?'+q)}catch(e){return}
  RQ_ROWS=d.requests||[];
  $('#rq-count').textContent=RQ_ROWS.length+' shown · '+d.total+' logged';
  $('#rq-rows').innerHTML=RQ_ROWS.length?RQ_ROWS.map(r=>'<tr data-rq="'+esc(r.id)+'">'
    +'<td>'+esc(new Date(r.ts*1000).toLocaleTimeString())+'</td><td>'+esc(r.route)+(r.stream?' <span class="tag mut">sse</span>':'')+'</td>'
    +'<td>'+esc(r.model||'—')+'</td><td>'+esc(r.engine||'—')+'</td><td>'+rqStatusTag(r)+'</td>'
    +'<td>'+rqNum(r.prompt_tokens)+'</td><td>'+rqNum(r.cached_tokens)+'</td><td>'+rqNum(r.completion_tokens)+'</td>'
    +'<td>'+rqMs(r.ttft_ms)+'</td><td>'+rqNum(r.prefill_tps,1)+'</td><td>'+rqNum(r.decode_tps,1)+'</td>'
    +'<td>'+(r.draft_acceptance!=null?(r.draft_acceptance*100).toFixed(0)+'%':'—')+'</td><td>'+rqMs(r.duration_ms)+'</td></tr>').join('')
    :'<tr><td colspan="13" class="hint">No requests match. Point a client at '+esc(RQ_STATUS?RQ_STATUS.base_url:'the proxy')+'.</td></tr>';
}
async function rqOpen(id){
  let r;try{r=await api('/api/proxy/requests/'+encodeURIComponent(id))}catch(e){return toast(e.message,'err')}
  $('#rq-dlg-title').textContent=(r.method||'')+' '+r.route+' · '+(r.engine||'no engine');
  const kv=[['id',r.id],['time',new Date(r.ts*1000).toLocaleString()],['client',r.client],['model',r.model],['engine',r.engine],
    ['status',r.status],['stream',r.stream?'yes':'no'],['prompt',r.prompt_tokens],['cached',r.cached_tokens],['completion',r.completion_tokens],
    ['ttft',rqMs(r.ttft_ms)],['prefill t/s',r.prefill_tps],['decode t/s',r.decode_tps],['draft',r.draft_n!=null?(r.draft_accepted||0)+' / '+r.draft_n:null],
    ['queued',r.queued_ms!=null?rqMs(r.queued_ms)+(r.queued_for?' for '+r.queued_for:''):null],['duration',rqMs(r.duration_ms)],
    ['bytes',(r.req_bytes||0)+' in / '+(r.resp_bytes||0)+' out']].filter(x=>x[1]!=null&&x[1]!=='');
  const body=$('#rq-dlg-body');
  body.innerHTML='<div class="kvs" style="margin-bottom:10px">'+kv.map(x=>'<span class="tag">'+esc(x[0])+' <b>'+esc(x[1])+'</b></span>').join('')+'</div>'
    +(r.error?'<p class="hint" style="color:var(--warn,#c80)">'+esc(r.error)+'</p>':'')
    +'<h3 style="margin:8px 0 4px">Rendered prompt</h3><pre class="log" id="rq-tpl">'+(r.req_body?'rendering via /apply-template…':'Turn on body capture to see the request and its rendered prompt.')+'</pre>'
    +(r.req_body?'<h3 style="margin:8px 0 4px">Request body</h3><pre class="log">'+esc(r.req_body)+'</pre>':'')
    +(r.resp_body?'<h3 style="margin:8px 0 4px">Response body</h3><pre class="log">'+esc(r.resp_body)+'</pre>':'');
  const dlg=$('#rq-dlg');if(!dlg.open)dlg.showModal();
  if(r.req_body){
    try{const t=await api('/api/proxy/requests/'+encodeURIComponent(id)+'/template');
      const el=$('#rq-tpl');if(el)el.textContent=t.supported?t.prompt:('Not rendered: '+t.detail);}
    catch(e){const el=$('#rq-tpl');if(el)el.textContent='Not rendered: '+e.message;}
  }
}
let RQ_TICKS=0;
function rqTick(){
  if(document.hidden)return;
  RQ_TICKS++;
  if(tab!=='requests'){if(RQ_TICKS%4===0)poll('rqstatus',rqLoadStatus);return;}
  if(!RQ_CFG)poll('rqcfg',rqLoadConfig);
  poll('rqstatus',rqLoadStatus);poll('rqqueue',rqLoadQueue);
  if($('#rq-live').checked)poll('rqreqs',rqLoadRequests);
}
function rqInit(){
  $('#rq-copyurl').addEventListener('click',()=>RQ_STATUS&&copy(RQ_STATUS.base_url,'Proxy base URL'));
  $('#rq-copyanth').addEventListener('click',()=>RQ_STATUS&&copy(RQ_STATUS.anthropic_base_url,'Anthropic base URL'));
  $('#rq-copykey').addEventListener('click',()=>{const k=$('#rq-key').value.trim();if(!k)return toast('No client key set','warn');copy(k,'Proxy key')});
  $('#rq-genkey').addEventListener('click',async()=>{
    if(RQ_CFG&&RQ_CFG.require_key&&!(await confirmDlg('Replace proxy key?','Clients using the current key will get 401 until they are updated.','Replace',true)))return;
    rqSave({regenerate_key:true});
  });
  $('#rq-save').addEventListener('click',()=>rqSave());
  $('#rq-clear').addEventListener('click',async()=>{
    if(!(await confirmDlg('Clear request log?','Removes every logged proxy request.','Clear',true)))return;
    try{await api('/api/proxy/requests',{method:'DELETE'});rqLoadRequests();toast('Request log cleared','ok')}catch(e){toast(e.message,'err')}
  });
  ['#rq-f-engine','#rq-f-status','#rq-f-limit'].forEach(s=>$(s).addEventListener('change',rqLoadRequests));
  let qt=null;$('#rq-f-q').addEventListener('input',()=>{clearTimeout(qt);qt=setTimeout(rqLoadRequests,250)});
  $('#rq-rows').addEventListener('click',e=>{const tr=e.target.closest('tr[data-rq]');if(tr)rqOpen(tr.dataset.rq)});
  const nb=$('.nav button[data-t="requests"]');
  if(nb)nb.addEventListener('click',()=>{rqLoadConfig();rqLoadStatus().then(()=>{rqLoadQueue();rqLoadRequests();});});
  rqLoadStatus().then(()=>{if(tab==='requests'){rqLoadConfig();rqLoadQueue();rqLoadRequests();}});
  if(!RQ_TIMER)RQ_TIMER=setInterval(rqTick,2500);
}
/* ==== end feature:proxy ==== */

/* ==== feature:remote ==== */
TAB_TITLES.remote='Remote Engines';
let RM={hosts:[]},RM_AT=0,RM_EDIT=null,RM_LOGID=null;
const RM_TONE={up:'ok',loading:'warn',degraded:'warn',down:'err',unknown:'mut',disabled:'mut'};
const rmV=(v,suf)=>(v==null||v==='')?'—':esc(String(v))+(suf||'');
const rmHost=id=>(RM.hosts||[]).find(h=>h.id===id);
async function loadRemote(){
  RM_AT=Date.now();   // also on failure, so the 1 s ticker does not hammer a failing endpoint
  try{RM=await api('/api/remote')}
  catch(e){$('#rm-list').innerHTML='<p class="hint">Could not load remote hosts: '+esc(e.message)+'</p>';return}
  renderRemote();rmChatSync();
}
function rmCard(h){
  const s=h.status||{},st=s.state||'unknown';
  const hist=(s.history||[]).slice(-40),live=s.live_tok_s;
  const kv=[['model',s.model],['ctx',s.ctx],['build',s.build],['slots',s.total_slots!=null?(s.slots_busy||0)+'/'+s.total_slots+' busy':null],
    ['queue',s.requests_processing!=null?s.requests_processing+' running · '+s.requests_deferred+' deferred':null],['latency',s.latency_ms!=null?s.latency_ms+' ms':null]];
  const ssh=h.ssh&&h.ssh.unit;
  return '<div class="card sub" style="margin:0" data-rmid="'+esc(h.id)+'">'
    +'<div class="hd" style="margin-bottom:6px"><h2>'+esc(h.name)+'</h2><span class="tag '+(RM_TONE[st]||'mut')+'">'+esc(st)+(s.fails&&st!=='down'?' · '+s.fails+' fail':'')+'</span></div>'
    +'<div class="hint mono" style="margin-bottom:6px;word-break:break-all">'+esc(h.base_url)+(h.has_api_key?' · key '+esc(h.api_key):'')+'</div>'
    +'<div class="stat"><span>'+(live!=null?esc(live):'—')+'</span> <small>tok/s live</small>'
    +(s.avg_tok_s!=null?' <small class="hint">· avg '+esc(s.avg_tok_s)+'</small>':'')+'</div>'
    +(s.metrics_enabled===false?'<p class="hint" style="margin:2px 0">/metrics is off on this server (start it with --metrics for tok/s).</p>':'')
    +(hist.length?'<div style="color:var(--primary)">'+spark(hist)+'</div>':'')
    +(kv.some(x=>x[1]!=null&&x[1]!=='')?'<div class="kvs" style="margin:8px 0">'+kv.filter(x=>x[1]!=null&&x[1]!=='').map(x=>'<span class="tag">'+esc(x[0])+' <b>'+rmV(x[1])+'</b></span>').join('')+'</div>':'')
    +(s.auth_error?'<p class="hint" style="color:var(--err)">The server refused the API key (401).</p>':'')
    +(s.error&&st!=='up'?'<p class="hint" style="color:var(--err);word-break:break-word">Last check failed: '+esc(s.error)+'</p>':'')
    +(s.is_sleeping?'<p class="hint">Model is sleeping (unloads on idle; the next request reloads it).</p>':'')
    +'<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px">'
    +'<button type="button" class="btn xs primary" data-rm-act="bench"'+(st==='up'?'':' disabled')+'>Bench</button>'
    +'<button type="button" class="btn xs" data-rm-act="chat"'+(h.enabled&&st!=='down'?'':' disabled')+'>Chat</button>'
    +'<button type="button" class="btn xs" data-rm-act="refresh">Refresh</button>'
    +(ssh?'<button type="button" class="btn xs acc2" data-rm-act="ssh" data-a="start">Start</button>'
      +'<button type="button" class="btn xs acc2" data-rm-act="ssh" data-a="restart">Restart</button>'
      +'<button type="button" class="btn xs danger" data-rm-act="ssh" data-a="stop">Stop</button>'
      +'<button type="button" class="btn xs" data-rm-act="logs">Logs</button>':'')
    +'<button type="button" class="btn xs" data-rm-act="edit">Edit</button>'
    +'<button type="button" class="btn xs danger" data-rm-act="del">Delete</button>'
    +'</div></div>';
}
function renderRemote(){
  const hs=RM.hosts||[];
  $('#rm-list').innerHTML=hs.length?hs.map(rmCard).join(''):'<p class="hint">No remote hosts yet. Add one with <b>+ Add host</b>.</p>';
  const up=hs.filter(h=>(h.status||{}).state==='up').length,bad=hs.filter(h=>['down','degraded'].includes((h.status||{}).state)).length;
  $('#rm-sum').textContent=hs.length?up+'/'+hs.length+' up':'';
  const d=$('#nd-remote');if(d)d.className='ndot'+(bad?' warn':up?' ok':'');
}
function rmChatSync(){
  const sel=$('#chatremote'),hs=(RM.hosts||[]).filter(h=>h.enabled);
  const want=localStorage.getItem('ic.remotechat')||'';
  const h=want&&rmHost(want);
  if(want&&(!h||!h.enabled))localStorage.removeItem('ic.remotechat');
  window.RC_TARGET=(h&&h.enabled)?{alias:(h.status&&h.status.model)||h.name,port:h.name,src:'remote',target:'remote:'+h.id}:null;
  sel.innerHTML='<option value="">Local engine</option>'+hs.map(x=>'<option value="'+esc(x.id)+'">Remote · '+esc(x.name)+'</option>').join('');
  sel.value=window.RC_TARGET?h.id:'';
  sel.classList.toggle('hide',!hs.length);
  drawChatTarget();
}
$('#chatremote').addEventListener('change',e=>{
  if(e.target.value)localStorage.setItem('ic.remotechat',e.target.value);else localStorage.removeItem('ic.remotechat');
  rmChatSync();
});
async function loadRemoteRpc(){
  try{
    const d=await api('/api/remote/rpc/info');
    const on=!!(d.supported&&d.endpoints);
    $('#ld-rpc-field').classList.toggle('hide',!on);
    if(!on)$('#ld-rpc').checked=false;
    $('#ld-rpc-eps').textContent=d.endpoints||'';
  }catch(e){}
}
function rmOpenDlg(h){
  RM_EDIT=h||null;
  $('#rm-dlgtitle').textContent=h?'Edit '+h.name:'Add remote host';
  $('#rm-name').value=h?h.name:'';$('#rm-url').value=h?h.base_url:'';
  $('#rm-key').value=h&&h.has_api_key?h.api_key:'';
  $('#rm-key').placeholder=h&&h.has_api_key?'leave as-is to keep, clear to remove':'--api-key of the remote server';
  $('#rm-prio').value=h?(h.priority||0):0;$('#rm-enabled').checked=h?!!h.enabled:true;
  const ss=(h&&h.ssh)||{};$('#rm-sshhost').value=ss.host||'';$('#rm-sshuser').value=ss.user||'';$('#rm-sshunit').value=ss.unit||'';
  $('#rm-rpc').value=(h&&h.rpc_endpoint)||'';
  $('#rm-testres').textContent='';
  $('#rmdlg').showModal();$('#rm-name').focus();
}
function rmForm(){
  const b={name:$('#rm-name').value.trim(),base_url:$('#rm-url').value.trim(),api_key:$('#rm-key').value,
    priority:Number($('#rm-prio').value)||0,enabled:$('#rm-enabled').checked,rpc_endpoint:$('#rm-rpc').value.trim()};
  const sh=$('#rm-sshhost').value.trim(),su=$('#rm-sshuser').value.trim(),sn=$('#rm-sshunit').value.trim();
  if(sh||su||sn)b.ssh={host:sh,user:su,unit:sn||null};else if(RM_EDIT)b.clear_ssh=true;
  return b;
}
$('#rm-add').addEventListener('click',()=>rmOpenDlg(null));
$('#rm-test').addEventListener('click',async()=>{
  const b=rmForm(),box=$('#rm-testres'),btn=$('#rm-test');
  if(!b.base_url){box.textContent='Enter a base URL first.';return}
  btn.disabled=true;box.textContent='Testing…';
  try{
    const r=await post('/api/remote/test',{base_url:b.base_url,api_key:b.api_key,id:RM_EDIT?RM_EDIT.id:null});
    if(!r.reachable)box.innerHTML='<span style="color:var(--err)">Unreachable: '+esc(r.error||'no answer')+'</span>';
    else box.innerHTML='<span style="color:var(--'+(r.ok?'success':'err')+')">'+(r.health==='loading'?'Reachable, model still loading':'Reachable')
      +(r.auth_error?' · API key refused (401)':'')+'</span> · '+esc(r.latency_ms)+' ms'
      +(r.model?' · <b>'+esc(r.model)+'</b>':'')+(r.ctx?' · ctx '+esc(r.ctx):'')+(r.build?' · '+esc(r.build):'')
      +(r.metrics_enabled===false?' · /metrics off':'')+(r.slots_enabled===false?' · /slots off':'');
  }catch(e){box.innerHTML='<span style="color:var(--err)">'+esc(e.message)+'</span>'}
  btn.disabled=false;
});
$('#rm-form').addEventListener('submit',async e=>{
  e.preventDefault();
  const b=rmForm(),btn=$('#rm-save');btn.disabled=true;
  try{
    if(RM_EDIT)await api('/api/remote/'+encodeURIComponent(RM_EDIT.id),{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
    else await post('/api/remote',b);
    $('#rmdlg').close();toast('Saved '+(b.name||b.base_url),'ok');
    loadRemote();loadRemoteRpc();
  }catch(err){toast('Save failed: '+err.message,'err')}
  btn.disabled=false;
});
async function rmLogs(id){
  RM_LOGID=id;const h=rmHost(id);
  $('#rm-logcard').classList.remove('hide');$('#rm-logtitle').textContent='Remote log · '+(h?h.name:id);
  $('#rm-log').textContent='Fetching journalctl over ssh…';
  try{const r=await api('/api/remote/'+encodeURIComponent(id)+'/logs');$('#rm-log').textContent=r.stdout||'(empty)';$('#rm-log').scrollTop=1e9}
  catch(e){$('#rm-log').textContent='ssh failed: '+e.message}
}
$('#rm-logref').addEventListener('click',()=>{if(RM_LOGID)rmLogs(RM_LOGID)});
$('#rm-logclose').addEventListener('click',()=>{RM_LOGID=null;$('#rm-logcard').classList.add('hide')});
$('#rm-list').addEventListener('click',async e=>{
  const b=e.target.closest('[data-rm-act]');if(!b)return;
  const id=b.closest('[data-rmid]').dataset.rmid,h=rmHost(id);if(!h)return;
  const act=b.dataset.rmAct,u='/api/remote/'+encodeURIComponent(id);
  if(act==='edit')return rmOpenDlg(h);
  if(act==='logs')return rmLogs(id);
  if(act==='chat'){localStorage.setItem('ic.remotechat',id);rmChatSync();setTab('chat');return}
  if(act==='del'){
    if(!await confirmDlg('Delete remote host','Remove <b>'+esc(h.name)+'</b> ('+esc(h.base_url)+') from the console? The remote server is not touched.','Delete',true))return;
    try{await api(u,{method:'DELETE'});toast('Deleted '+h.name,'ok');loadRemote();loadRemoteRpc()}catch(err){toast('Delete failed: '+err.message,'err')}
    return;
  }
  const old=b.textContent;b.disabled=true;
  try{
    if(act==='refresh'){await post(u+'/refresh',{});await loadRemote()}
    else if(act==='bench'){
      b.textContent='Benching…';
      const r=await post(u+'/bench',{runs:1,warmup:true});
      toast(h.name+': '+r.tok_s+' tok/s gen · '+r.prompt_s+' tok/s prefill · TTFT '+r.ttft_ms+' ms','ok',8000);
      if(typeof loadBenchmarks==='function')loadBenchmarks();
    }else if(act==='ssh'){
      const a=b.dataset.a;
      if(a!=='start'&&!await confirmDlg(a==='stop'?'Stop remote engine':'Restart remote engine',
        esc(a)+' <code>'+esc(h.ssh.unit)+'</code> on <b>'+esc(h.ssh.user+'@'+h.ssh.host)+'</b>? Requests in flight there are interrupted.',a==='stop'?'Stop':'Restart',true)){b.disabled=false;return}
      b.textContent='…';
      await post(u+'/ssh',{action:a});
      toast(h.name+': systemctl --user '+a+' '+h.ssh.unit+' ok','ok');
      setTimeout(loadRemote,1500);
    }
  }catch(err){toast(h.name+': '+err.message,'err',12000)}
  b.disabled=false;b.textContent=old;
});
setInterval(()=>{
  if(document.hidden)return;
  const every=tab==='remote'?5000:30000;
  if(Date.now()-RM_AT>=every)poll('remote',loadRemote);
},1000);
/* ==== end feature:remote ==== */

/* ============================== boot ============================== */
setTab(localStorage.getItem('ic.tab')||'models');
loadModels().then(()=>{pollStatus(true);pollTelemetry();}).catch(e=>toast('Panel load failed: '+e.message,'err'));
loadChatList();
(async()=>{const s=localStorage.getItem('ic.cid');
  if(!s||!(await openChat(s,true))){localStorage.removeItem('ic.cid');emptyThread()}})();
refreshVitals();loadModelHost();loadAvalon();loadAvalonAccess();loadMaya();pollDownloads();loadBenchmarks();loadEval();drawChatTarget();loadStrata();loadStrataPresets();loadSetup();loadAgentStatus();
rtInit();
lgInit();
loadRemote();loadRemoteRpc();
$('#footnote').textContent='live telemetry active · polling pauses when tab is hidden';
rqInit();
</script>
</body></html>"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=CFG.get("bind_host", "0.0.0.0"), port=PORT, log_level="info")
