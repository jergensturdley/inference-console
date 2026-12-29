"""Keyhole engine (github.com/iTroy0/Keyhole): Qwen4 35B on one graphics card, through Vulkan.

Keyhole decides by itself which parts of the model sit on the card, so there is nothing to tune:
a model and a conversation length are the whole launch. Its own `inspect` reads a file's header in
under a second and says whether the engine runs it and which draft model fits; the panel asks that
instead of guessing. The panel runs the engine binary only, not Keyhole's app."""
import json, os, re, shlex, signal, socket, subprocess, sys, threading, time
from collections import deque
from pathlib import Path

import httpx
from fastapi import HTTPException

from ..config import _atomic_write, _save_config_secure, APP_DIR, CFG, HOME
from ..library import scan_models, SPLIT_RE
from ..procs import (_engine_locked, _exit_tail, _follow_engine_log, _identity_ok, _open_engine_log, _pid_alive,
                     _proc_identity, _reap, _REAPED, _signal_group, _stop_popen, _tail_file_lines)
from .avalon import AvalonManager, vram_held_message

_LATE = ("OPT_AGENT", "_gpu_busy")
OPT_AGENT = _gpu_busy = None

KEYHOLE_HOME = HOME / "keyhole"         # Keyhole-<version>/ folders, and drafts/ for the draft model
KEYHOLE_PORT = 8087
KEYHOLE_STATE_PATH = APP_DIR / "keyhole-state.json"
KEYHOLE_LOG_PATH = APP_DIR / "keyhole-server.log"
KEYHOLE_WARM = "engine/fixtures/qwen4-35b-warm-wiki-1200.bin"     # which experts to put on the card first
KEYHOLE_FAMILY = "Qwen4-35B-A3B"        # the only family measured with this panel
KEYHOLE_CTX = 131072                    # as fast as 32k on a 20 GB card
KEYHOLE_CTXS = (32768, 65536, 131072, 262144)
KEYHOLE_TEXT_ONLY = "Text only: the panel starts Keyhole without the model's image file"
_keyhole_checks: dict = {}


def keyhole_bin() -> str | None:
    """The newest engine under ~/keyhole."""
    found = [p for p in KEYHOLE_HOME.glob("Keyhole-*/bin/keyhole-engine") if p.is_file()]
    return str(max(found, key=lambda p: [int(n) for n in re.findall(r"\d+", p.parent.parent.name)])) if found else None


def _keyhole_drafts(model: str) -> list[str]:
    """Draft files to try, the model's own first. Keyhole says which one fits."""
    own = sorted(Path(model).parent.glob("mtp-*.gguf"))[:4]
    stock = sorted((KEYHOLE_HOME / "drafts").glob("mtp-*.gguf"), key=lambda p: ("Q4_0" not in p.name, p.name))
    return [str(p) for p in [*own, *stock]]


def _keyhole_inspect(binary: str, model: str, draft: str) -> dict | None:
    argv = [binary, "inspect", model, *(["--mtp", draft] if draft else ["--no-mtp"]), "--json"]
    try:
        r = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
        out = json.loads(r.stdout)
        return out if isinstance(out, dict) else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def keyhole_check(model: str) -> dict | None:
    """{"ok", "family", "reason", "draft"} for one file, or None when Keyhole gave no answer."""
    binary = keyhole_bin()
    if not binary:
        return None
    drafts = _keyhole_drafts(model)
    try:
        key = (binary, *((p, os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in [model, *drafts]))
    except OSError:
        return None
    if key in _keyhole_checks:
        return _keyhole_checks[key]
    out = None
    for d in [*drafts, ""]:
        got = _keyhole_inspect(binary, model, d)
        if got is None:
            continue
        fits = bool(d) and (got.get("mtp") or {}).get("file") == d
        why = str((got.get("errors") or [""])[0]).replace(model + ": ", "")
        out = {"ok": bool(got.get("ok")), "family": str(got.get("family") or ""), "reason": why[:300], "draft": d if fits else ""}
        if fits or not out["ok"]:
            break
    if out is None:
        return None
    if len(_keyhole_checks) > 200:
        _keyhole_checks.clear()
    _keyhole_checks[key] = out
    return out


def keyhole_models() -> list[dict]:
    """Complete library models Keyhole can serve."""
    out = []
    for m in scan_models()["models"] if keyhole_bin() else []:
        if m.get("arch") != "qwen4exp" or m.get("adapter"):
            continue
        part = SPLIT_RE.search(Path(m["path"]).stem)
        if part and len(m.get("shards") or []) < int(part.group(2)):
            continue                            # still downloading
        c = keyhole_check(m["path"])
        if c and c["ok"] and c["family"] == KEYHOLE_FAMILY:
            out.append({"path": m["path"], "name": m["name"], "size_h": m.get("size_h") or "", "draft": c["draft"],
                        "note": KEYHOLE_TEXT_ONLY if m.get("mmproj") else ""})
    return out


def _keyhole_ram_gb() -> int:
    """What it may lock for the parts that do not fit on the card: 16 GB holds them all, half the machine at most."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
    except (OSError, ValueError):
        return 16
    return max(4, min(16, int(total / 2)))


def keyhole_launch(binary: str, model: str, draft: str, ctx: int) -> tuple[list[str], dict]:
    """(argv, extra environment): what Keyhole's own app sets for a model file of the user's."""
    args = [binary, "serve", model, KEYHOLE_WARM, "--ctx", str(ctx), "--ram-gb", str(_keyhole_ram_gb()),
            *(["--mtp", draft] if draft else ["--no-mtp"]), "--port", str(KEYHOLE_PORT)]
    env = {"KEYHOLE_SPARE_GB": "0.6", "KEYHOLE_BAR": "0", "KEYHOLE_TABLE": "1", "KEYHOLE_HALVES": "0",
           "KEYHOLE_WARM": "card", "KEYHOLE_PARK": "2"}
    if draft:
        env.update(KEYHOLE_REJECT="1", KEYHOLE_HEAD_LIST="65536")
    if ctx > 131072:                            # the conversation would otherwise push the model off the card
        env.update(KEYHOLE_KV16="1", KEYHOLE_KVRAM="1")
    return args, env


class KeyholeManager:
    """Runs one Keyhole server on 127.0.0.1:8087. Other computers reach it through the proxy."""

    def __init__(self):
        self.proc = None
        self.info: dict = {}
        self.logbuf = deque(maxlen=400)
        self.last_exit = None
        self._gen = 0
        self._stop_pid = None
        try:
            st = json.loads(KEYHOLE_STATE_PATH.read_text())
        except (OSError, ValueError):
            return
        if _identity_ok(st, "keyhole-engine"):      # it outlives a panel restart
            self.info = {**st, "adopted": True}
            self._follow(max(0, KEYHOLE_LOG_PATH.stat().st_size - 65536) if KEYHOLE_LOG_PATH.exists() else 0)
        else:
            KEYHOLE_STATE_PATH.unlink(missing_ok=True)

    def log(self, line: str):
        self.logbuf.append(f"[{time.strftime('%H:%M:%S')}] {line}")

    def _alive(self) -> bool:
        pid = self.info.get("pid")
        if self.proc is not None and self.proc.pid == pid:
            return self.proc.poll() is None
        return bool(pid) and _pid_alive(pid)

    def _follow(self, offset: int):
        self._gen += 1
        gen = self._gen
        threading.Thread(target=_follow_engine_log, daemon=True,
                         args=(KEYHOLE_LOG_PATH, offset, lambda ln: self.logbuf.append(ln.rstrip()),
                               lambda: self._gen == gen and self._alive())).start()

    @staticmethod
    def _health() -> str:
        try:
            code = httpx.get(f"http://127.0.0.1:{KEYHOLE_PORT}/health", timeout=1.0).status_code
        except Exception:
            return "down"
        return "ready" if code == 200 else "loading" if code == 503 else "down"

    @staticmethod
    def _port_free() -> bool:
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", KEYHOLE_PORT)) != 0

    def status(self) -> dict:
        st = self.info
        if st and not self._alive():
            pid = st.get("pid")
            if pid != self._stop_pid:
                rc = self.proc.returncode if self.proc is not None else _REAPED.get(pid)
                self.last_exit = {"rc": rc, "ts": time.time(), "model": st.get("model") or "",
                                  "tail": _exit_tail(_tail_file_lines(KEYHOLE_LOG_PATH, 200))}
                self.log(f"keyhole pid {pid} exited")
            self.proc, self.info, st = None, {}, {}
            KEYHOLE_STATE_PATH.unlink(missing_ok=True)
        if not st:
            return {"running": False, "installed": bool(keyhole_bin()), **({"last_exit": self.last_exit} if self.last_exit else {})}
        state = self._health()
        if state == "ready":
            st["ready"] = True
        elif state == "down" and not st.get("ready"):
            state = "loading"                   # the port is not open yet
        return {"running": True, "installed": True, "state": state, "pid": st["pid"], "port": KEYHOLE_PORT,
                "model": SPLIT_RE.sub("", Path(st["model"]).stem), "model_path": st["model"], "ctx": st["ctx"],
                "draft": Path(st["draft"]).name if st.get("draft") else "", "uptime": int(time.time() - st["started_at"]),
                "cmd": st.get("cmd", ""), "adopted": st.get("adopted", False)}

    @_engine_locked
    def start(self, model: str, ctx: int | None = None) -> dict:
        opt = globals().get("OPT_AGENT")
        if opt is not None and getattr(opt, "thermal_lockout", False):
            raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
        binary = keyhole_bin()
        if not binary:
            raise HTTPException(503, "Keyhole is not installed. Install it in Settings, under Engine setup.")
        m = next((x for x in keyhole_models() if x["path"] == model), None)
        if not m:
            raise HTTPException(400, "Keyhole cannot run this model. It runs Qwen4 35B files from your model folders.")
        ctx = int(ctx or CFG.get("keyhole_ctx") or KEYHOLE_CTX)
        if ctx not in KEYHOLE_CTXS:
            raise HTTPException(400, f"conversation length must be one of {', '.join(map(str, KEYHOLE_CTXS))}")
        busy = _gpu_busy("keyhole")
        if busy:
            raise HTTPException(409, f"Stop {busy} first — Keyhole needs its GPU VRAM.")
        if self.status()["running"]:
            self.stop()
        elif AvalonManager._gpu_conflict() is True:
            raise HTTPException(409, vram_held_message())
        for _ in range(50):
            if self._port_free():
                break
            time.sleep(0.1)
        else:
            raise HTTPException(503, f"port {KEYHOLE_PORT} is used by another program")
        args, env = keyhole_launch(binary, model, m["draft"], ctx)
        log_fh = _open_engine_log(KEYHOLE_LOG_PATH)
        try:
            self.proc = subprocess.Popen(args, cwd=Path(binary).parent.parent, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                                         stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:
            raise HTTPException(500, f"Keyhole could not be started: {e}")
        finally:
            log_fh.close()
        if sys.platform == "linux":             # a crash dump of this much memory takes minutes to write
            import resource
            try:
                resource.prlimit(self.proc.pid, resource.RLIMIT_CORE, (0, 0))
            except OSError:
                pass
        self.last_exit = None
        self.info = {"pid": self.proc.pid, "model": model, "draft": m["draft"], "ctx": ctx, "cmd": shlex.join(args),
                     "started_at": time.time(), "adopted": False, **_proc_identity(self.proc.pid, "keyhole-engine")}
        _atomic_write(KEYHOLE_STATE_PATH, json.dumps(self.info))
        self._follow(0)
        if CFG.get("keyhole_ctx") != ctx:
            CFG["keyhole_ctx"] = ctx
            _save_config_secure()
        return self.status()

    @_engine_locked
    def stop(self) -> dict:
        pid = self.info.get("pid")
        self._stop_pid, self.last_exit = pid, None
        if self.proc is not None and self.proc.pid == pid:
            _stop_popen(self.proc, timeout=10.0, group=True)
        elif pid and _pid_alive(pid):
            _signal_group(pid, signal.SIGTERM)
            for _ in range(100):
                if not _pid_alive(pid):
                    break
                time.sleep(0.1)
            else:
                _signal_group(pid, signal.SIGKILL)
            _reap(pid)
        if pid:
            self.log(f"stopped keyhole (pid {pid})")
        self.proc, self.info = None, {}
        KEYHOLE_STATE_PATH.unlink(missing_ok=True)
        return {"stopped": self._port_free()}


KMGR = KeyholeManager()
