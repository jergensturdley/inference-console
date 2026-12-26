"""Strata engine: CLI wrapper, launch arguments, status and presets.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import json, os, re, shutil, socket, subprocess, sys, tempfile, time
from collections import deque
from pathlib import Path

import httpx
from pydantic import BaseModel

from ..config import _save_config_secure, CFG, HOME
from ..procs import _redact_cmd, model_server_host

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

def _strata_why(r: dict, fallback: str) -> str:
    """The reason a CLI call failed: Strata's own message when it sent one, not the JSON around it."""
    j = r["json"] if isinstance(r["json"], dict) else {}
    err = j.get("error")
    msg = err.get("message") if isinstance(err, dict) else None
    return _redact_cmd(str(msg or r["error"] or r["stderr"] or r["stdout"] or fallback))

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

STRATA_DEFAULT_PORT = 8080

def _port_taken(port: int) -> bool:
    """Something listens on `port`, on any address: Strata binds them all when it serves the LAN."""
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            return True
    with socket.socket() as s:
        if sys.platform.startswith("linux"):   # there it only skips finished connections, never a listener
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
        except OSError:
            return True
    return False

def strata_other_port(b: "StrataLaunchBody") -> int | None:
    """A free port for a launch whose default one belongs to another program, else None (Strata's
    own choice stands). Strata on that port is left to Strata: it replaces it or says why not."""
    if b.port or not _port_taken(STRATA_DEFAULT_PORT) or _strata_identity(STRATA_DEFAULT_PORT):
        return None
    if b.preset:                               # a preset has its own port; only its plan tells which
        r = _strata_run(strata_build_args(b, plan=True), timeout=40)
        plan = (r["json"] if isinstance(r["json"], dict) else {}).get("plan")
        settings = plan.get("settings") if isinstance(plan, dict) else None
        if not isinstance(settings, dict) or settings.get("port") != STRATA_DEFAULT_PORT:
            return None
    for p in range(STRATA_DEFAULT_PORT + 1, STRATA_DEFAULT_PORT + 6):     # stops short of Avalon's 8086
        if not _port_taken(p) or (b.restart and _strata_identity(p)):     # the Strata a restart replaces
            return p
    return None

# What the panel launched, so a library row can say it is the one running: Strata reports only a
# profile name. "form" is the launch's family/model/model_path.
_strata_launching: dict = {"form": None}

def _strata_form(b: "StrataLaunchBody") -> dict:
    return {k: v for k in ("family", "model", "model_path") if (v := getattr(b, k))}

def _strata_running_form(st: dict) -> dict | None:
    if _strata_launching["form"]:
        return _strata_launching["form"]
    last = CFG.get("strata_last") or {}
    return last.get("form") if last.get("profile") and last["profile"] == st.get("preset") else None

def _strata_remember(addr: dict):
    """Persist the address a launch reported, so liveness and agent sync can find the
    server after a panel restart. The key is never stored in the clear here."""
    st = dict(CFG.get("strata_last") or {})
    for k in ("address", "port", "model", "profile", "preset", "form"):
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

# Ports a Strata started outside the panel (systemd unit, shell) usually listens on.
# `strata launch --status` only lists servers the launcher itself started, so those are
# found by asking each candidate's /health who it is.
_STRATA_DISCOVER_PORTS = (8080, 8000, 8090)
_STRATA_DISCOVER_TTL = 30.0
_strata_discovered: dict = {"ts": 0.0, "port": None}

def _strata_identity(port: int, timeout: float = 1.0) -> dict | None:
    """/health JSON if the server on `port` says it is Strata (`"service": "strata"`), else
    None. A llama-server or anything else on the same port is never mistaken for Strata."""
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=timeout)
        j = r.json()
    except Exception:
        return None
    return j if isinstance(j, dict) and j.get("service") == "strata" else None

def _strata_discover_port() -> int | None:
    now = time.time()
    if now - _strata_discovered["ts"] < _STRATA_DISCOVER_TTL:
        return _strata_discovered["port"]
    found = next((p for p in _STRATA_DISCOVER_PORTS if _strata_identity(p, timeout=0.5)), None)
    _strata_discovered.update(ts=now, port=found)
    return found

def _strata_port() -> int | None:
    last = CFG.get("strata_last") or {}
    for cand in (last.get("port"), CFG.get("strata_port")):
        try:
            n = int(cand)
            if n > 0:
                return n
        except (TypeError, ValueError):
            pass
    return _strata_discover_port()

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
        # A loading Strata does not answer on its port yet; that is not a stop.
        out["running"] = out["running"] and (out["health"] in ("ready", "loading") or out.get("state") == "loading")
        out["form"] = _strata_running_form(out)
        return out
    st = _strata_status_now()
    _strata_cache["ts"] = now
    _strata_cache["data"] = st
    return {**st, "form": _strata_running_form(st)}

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
                out["running"], out["state"] = True, r0["state"]
        serving = j.get("serving")
        if isinstance(serving, bool):
            out["running"] = serving
        elif serving is None and out["health"] in ("ready", "loading"):
            out["running"] = True
    elif out["health"] in ("ready", "loading"):
        out["running"] = True
    port_now = out.get("port")
    if out.get("model") in (None, "") and isinstance(port_now, int):
        # Servers the launcher did not start report no model; Strata's /health names it.
        ident = _strata_identity(port_now)
        if ident and ident.get("model"):
            out["model"] = ident["model"]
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
