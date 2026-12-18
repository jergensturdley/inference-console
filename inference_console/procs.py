"""Process helpers: model host, pid identity and reaping, the engine lock, engine logs,
command-line redaction and the LAN address probe.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import os, re, signal, socket, subprocess, threading, time
from collections import deque
from functools import wraps
from pathlib import Path

from fastapi import HTTPException

from .config import APP_DIR, CFG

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

_SECRET_ARG_RE = re.compile(r"(--api-key[ =])(\S+)")

def _redact_cmd(text: str) -> str:
    """Mask launch secrets before a command string reaches the UI, the log buffer, or the
    state file. The real argv still carries the key: on Linux /proc/<pid>/cmdline is
    world-readable, so this only stops the panel from re-publishing it. Nothing parses
    these strings, so masking is safe at every exposure point."""
    return _SECRET_ARG_RE.sub(r"\1***", text)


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


# ---------------------------------------------------------------- systemd journal fallback
# An engine the panel did not launch (a systemd unit, typically) never writes to the
# panel's log files or buffers, so its log tab stayed empty. These helpers find the
# process listening on the engine's port, the systemd unit that owns it, and read that
# unit's journal. Linux-only; every step degrades to "nothing found".

_UNIT_RE = re.compile(r"/([A-Za-z0-9@:._\\-]+\.service)(?:/|$)")

def _listener_pid(port: int) -> int | None:
    """PID of the process listening on TCP `port` (any address), via /proc/net/tcp{,6}
    inodes matched against /proc/<pid>/fd. Only processes we may inspect are seen, which
    for user units is every one that matters."""
    try:
        port = int(port)
    except (TypeError, ValueError):
        return None
    inodes = set()
    for name in ("tcp", "tcp6"):
        try:
            rows = Path(_PROC_ROOT, "net", name).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            f = row.split()
            if len(f) > 9 and f[3] == "0A" and int(f[1].rsplit(":", 1)[1], 16) == port:
                inodes.add(f[9])
    if not inodes:
        return None
    targets = {f"socket:[{i}]" for i in inodes}
    try:
        pids = [d for d in os.listdir(_PROC_ROOT) if d.isdigit()]
    except OSError:
        return None
    for pid in pids:
        fd_dir = Path(_PROC_ROOT, pid, "fd")
        try:
            for fd in os.listdir(fd_dir):
                try:
                    if os.readlink(fd_dir / fd) in targets:
                        return int(pid)
                except OSError:
                    continue
        except OSError:
            continue
    return None

def _systemd_unit_of(pid) -> tuple[str, bool] | None:
    """(unit, is_user_unit) owning `pid`, from its cgroup path, or None. A user unit
    lives under .../user@<uid>.service/.../<name>.service."""
    try:
        cg = Path(_PROC_ROOT, str(int(pid)), "cgroup").read_text()
    except (OSError, ValueError, TypeError):
        return None
    for line in cg.splitlines():
        path = line.rsplit(":", 1)[-1]
        units = _UNIT_RE.findall(path)
        if not units:
            continue
        user = any(u.startswith("user@") for u in units[:-1])
        unit = units[-1]
        if unit.startswith("user@"):
            return None          # the user manager itself, not a service under it
        return unit, user
    return None

def _journal_lines(unit: str, user: bool, max_lines: int = 200) -> list[str]:
    """Last `max_lines` journal lines for `unit`. `--user-unit` reads the unit's lines
    wherever journald filed them; `--user -u` only reads the per-user journal file, which
    is empty on hosts that log user units to the system journal."""
    if not re.fullmatch(r"[A-Za-z0-9@:._\\-]+\.service", unit or ""):
        return []
    n = str(max(1, min(int(max_lines), 2000)))
    base = ["journalctl", "--no-pager", "-o", "short-iso", "-n", n]
    tries = ([base + ["--user-unit", unit], base + ["--user", "-u", unit]] if user
             else [base + ["-u", unit]])
    for argv in tries:
        try:
            r = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            continue
        lines = [ln for ln in r.stdout.splitlines()
                 if ln.strip() and not ln.startswith("-- ")]
        if lines:
            return lines[-int(n):]
    return []

def unit_log_for_port(port, max_lines: int = 200) -> dict:
    """{"unit", "user", "lines"} for whatever systemd unit serves `port`, else {}."""
    pid = _listener_pid(port) if port else None
    owner = _systemd_unit_of(pid) if pid else None
    if not owner:
        return {}
    unit, user = owner
    return {"unit": unit, "user": user, "pid": pid,
            "lines": [_redact_cmd(ln) for ln in _journal_lines(unit, user, max_lines)]}

