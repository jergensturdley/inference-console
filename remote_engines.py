"""Remote engines over the tailnet (F4).

Monitors and drives llama-server instances on other hosts (for example the Acer laptop at
http://100.110.19.28:8080) from the Inference Console, and hands the healthy ones to the
F2 /v1 proxy through `backend_provider()`.

Config lives in CFG["remote_engines"] (config.json is 0600):

    {"hosts": [{"id", "name", "base_url", "api_key": str|None,
                "ssh": {"host", "user", "unit": str|None} | None,
                "enabled": bool,
                "priority": int,                # optional, handed to the proxy as-is
                "rpc_endpoint": "host:port"}],  # optional, EXPERIMENTAL ggml rpc-server
     "down_after": 3,                           # optional: failures before a host is "down"
     "poll_s": 5}                               # optional: status poll period

Defaults are applied at read time; nothing is written until the user edits a host.

Endpoints polled (llama.cpp tools/server/README.md):
  GET /health     public, 200 {"status":"ok"} or 503 while the model loads
  GET /props      model_path, default_generation_settings.n_ctx, build_info, total_slots
  GET /slots      per-slot is_processing (can be disabled with --no-slots: 501)
  GET /metrics    Prometheus text, only with --metrics (else 501)
  GET /v1/models  OpenAI model list (id = alias or model path)

The panel wires this module up with `setup(...)` and mounts `router`.
"""
from __future__ import annotations

import concurrent.futures
import copy
import re
import statistics
import subprocess
import threading
import time
import uuid
from collections import deque
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

CFG_KEY = "remote_engines"
DEFAULT_DOWN_AFTER = 3
DEFAULT_POLL_S = 5.0
PROBE_TIMEOUT = 2.0
HIST_LEN = 60

ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
# ssh arguments end up in a remote shell command line: keep them to a strict charset and
# never let them start with "-" (option injection).
SSH_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$")
SSH_USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
SSH_UNIT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}$")
RPC_EP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,252}:(\d{1,5})$")
SSH_ACTIONS = ("start", "stop", "restart")
SSH_BASE = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
SSH_TIMEOUT = 25

# Test seams: an httpx transport for probes and the subprocess runner for ssh.
_transport: httpx.BaseTransport | None = None
_run = subprocess.run

_lock = threading.RLock()
_status: dict[str, dict] = {}
_hist: dict[str, deque] = {}
_poller: threading.Thread | None = None
_stop = threading.Event()


class _Deps:
    """Callables supplied by panel.py (looked up lazily there, so tests can monkeypatch)."""
    get_cfg = staticmethod(lambda: {})
    save_cfg = staticmethod(lambda: None)
    bench_request = None        # panel._bench_request(base, headers, prompt, max_toks, no_cache=)
    bench_prompts = None        # () -> panel.BENCH_PROMPTS
    bench_long_prompt = None    # panel._bench_long_prompt(n_tokens)
    record_bench = None         # (entry) -> None: prepend to benchmarks.json
    bin_caps = None             # () -> bin_caps(<configured llama-server>)


DEPS = _Deps()


def setup(*, get_cfg, save_cfg, bench_request=None, bench_prompts=None, bench_long_prompt=None,
          record_bench=None, bin_caps=None):
    DEPS.get_cfg = get_cfg
    DEPS.save_cfg = save_cfg
    DEPS.bench_request = bench_request
    DEPS.bench_prompts = bench_prompts
    DEPS.bench_long_prompt = bench_long_prompt
    DEPS.record_bench = record_bench
    DEPS.bin_caps = bin_caps


# ---------------------------------------------------------------- config
def _section() -> dict:
    sec = DEPS.get_cfg().get(CFG_KEY)
    return sec if isinstance(sec, dict) else {}


def settings() -> dict:
    sec = _section()
    try:
        down_after = max(1, min(20, int(sec.get("down_after") or DEFAULT_DOWN_AFTER)))
    except (TypeError, ValueError):
        down_after = DEFAULT_DOWN_AFTER
    try:
        poll_s = max(2.0, min(120.0, float(sec.get("poll_s") or DEFAULT_POLL_S)))
    except (TypeError, ValueError):
        poll_s = DEFAULT_POLL_S
    return {"down_after": down_after, "poll_s": poll_s}


def _norm_host(h: dict) -> dict:
    """Read-time defaults for one stored host entry."""
    ssh = h.get("ssh") if isinstance(h.get("ssh"), dict) else None
    try:
        prio = int(h.get("priority") or 0)
    except (TypeError, ValueError):
        prio = 0
    return {
        "id": str(h.get("id") or ""),
        "name": str(h.get("name") or h.get("id") or ""),
        "base_url": str(h.get("base_url") or ""),
        "api_key": h.get("api_key") or None,
        "ssh": ({"host": str(ssh.get("host") or ""), "user": str(ssh.get("user") or ""),
                 "unit": ssh.get("unit") or None} if ssh else None),
        "enabled": h.get("enabled", True) is not False,
        "priority": prio,
        "rpc_endpoint": h.get("rpc_endpoint") or None,
    }


def hosts() -> list[dict]:
    raw = _section().get("hosts")
    return [_norm_host(h) for h in raw if isinstance(h, dict) and h.get("id")] if isinstance(raw, list) else []


def get_host(host_id: str) -> dict | None:
    return next((h for h in hosts() if h["id"] == host_id), None)


def _save_hosts(new_hosts: list[dict]):
    cfg = DEPS.get_cfg()
    sec = dict(_section())
    sec["hosts"] = new_hosts
    cfg[CFG_KEY] = sec          # swap the whole dict: the config writer may be copying it
    DEPS.save_cfg()


# ---------------------------------------------------------------- validation
def normalize_base_url(url: str) -> str:
    u = (url or "").strip()
    try:
        p = urlsplit(u)
        port = p.port            # raises ValueError on a bad port
    except ValueError:
        raise HTTPException(400, "base_url is not a valid URL")
    if p.scheme not in ("http", "https"):
        raise HTTPException(400, "base_url must start with http:// or https://")
    if not p.hostname:
        raise HTTPException(400, "base_url needs a host")
    if p.username or p.password:
        raise HTTPException(400, "put credentials in api_key, not in base_url")
    if p.query or p.fragment:
        raise HTTPException(400, "base_url must not have a query or fragment")
    if port is not None and not (0 < port < 65536):
        raise HTTPException(400, "base_url port out of range")
    path = p.path.rstrip("/")
    if path.endswith("/v1"):     # people paste the OpenAI base URL; the server root is wanted
        path = path[:-3]
    return urlunsplit((p.scheme, p.netloc, path, "", ""))


def _check_ssh(ssh) -> dict | None:
    if not ssh:
        return None
    if not isinstance(ssh, dict):
        raise HTTPException(400, "ssh must be an object {host, user, unit}")
    host = str(ssh.get("host") or "").strip()
    user = str(ssh.get("user") or "").strip()
    unit = str(ssh.get("unit") or "").strip() or None
    if not host and not user and not unit:
        return None
    if not SSH_HOST_RE.match(host):
        raise HTTPException(400, "ssh.host: letters, digits, dots and dashes only")
    if not SSH_USER_RE.match(user):
        raise HTTPException(400, "ssh.user: a plain unix user name is required")
    if unit is not None and not SSH_UNIT_RE.match(unit):
        raise HTTPException(400, "ssh.unit: letters, digits and _ . @ - only")
    return {"host": host, "user": user, "unit": unit}


def _check_rpc(ep) -> str | None:
    ep = str(ep or "").strip()
    if not ep:
        return None
    m = RPC_EP_RE.match(ep)
    if not m or not (0 < int(m.group(1)) < 65536):
        raise HTTPException(400, "rpc_endpoint must be host:port")
    return ep


def mask_key(key) -> str | None:
    if not key:
        return None
    key = str(key)
    return "••••" + key[-4:] if len(key) > 8 else "••••"


def _new_id(name: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")[:32] or "host"
    if not base[0].isalnum():
        base = "h" + base
    cand, n = base, 2
    while cand in taken:
        cand, n = f"{base}-{n}", n + 1
    return cand


# ---------------------------------------------------------------- probing
_METRIC_RE = re.compile(r"^(llamacpp:[A-Za-z0-9_]+)(?:\{[^}]*\})?\s+(\S+)")


def parse_metrics(text: str) -> dict:
    out: dict[str, float] = {}
    for ln in (text or "").splitlines():
        if not ln or ln.startswith("#"):
            continue
        m = _METRIC_RE.match(ln.strip())
        if not m:
            continue
        try:
            v = float(m.group(2))
        except ValueError:
            continue
        if v != v:               # NaN
            continue
        out[m.group(1)] = out.get(m.group(1), 0.0) + v
    return out


def _client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=httpx.Timeout(timeout, connect=min(timeout, 2.0)),
                        transport=_transport, follow_redirects=False)


def _err(e: Exception) -> str:
    s = str(e) or type(e).__name__
    return s[:200]


def probe(base_url: str, api_key=None, timeout: float = PROBE_TIMEOUT) -> dict:
    """One status sample. Never raises; `reachable` False means /health did not answer."""
    snap = {"ts": time.time(), "reachable": False, "health": None, "error": None,
            "model": None, "models": [], "ctx": None, "build": None, "total_slots": None,
            "slots_busy": None, "is_sleeping": None, "metrics": None, "metrics_enabled": None,
            "slots_enabled": None, "auth_error": False, "latency_ms": None}
    hdr = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    t0 = time.perf_counter()
    try:
        with _client(timeout) as c:
            try:
                r = c.get(base_url + "/health")
            except httpx.HTTPError as e:
                snap["error"] = _err(e)
                return snap
            snap["latency_ms"] = round((time.perf_counter() - t0) * 1000)
            if r.status_code == 200:
                snap["reachable"], snap["health"] = True, "ok"
            elif r.status_code == 503:
                snap["reachable"], snap["health"] = True, "loading"
            else:
                snap["error"] = f"/health returned HTTP {r.status_code}"
                return snap

            def get_json(path):
                try:
                    rr = c.get(base_url + path, headers=hdr)
                except httpx.HTTPError as e:
                    return None, _err(e)
                if rr.status_code == 401:
                    snap["auth_error"] = True
                if rr.status_code != 200:
                    return None, rr.status_code
                try:
                    return rr.json(), None
                except ValueError:
                    return None, "bad json"

            props, _ = get_json("/props")
            if isinstance(props, dict):
                dgs = props.get("default_generation_settings") or {}
                snap["ctx"] = dgs.get("n_ctx") or props.get("n_ctx")
                snap["build"] = props.get("build_info")
                snap["total_slots"] = props.get("total_slots")
                snap["is_sleeping"] = props.get("is_sleeping")
                mp = props.get("model_alias") or props.get("model_path") or ""
                if mp:
                    snap["model"] = str(mp).replace("\\", "/").rsplit("/", 1)[-1]
            models, _ = get_json("/v1/models")
            if isinstance(models, dict):
                ids = [str(m.get("id")) for m in (models.get("data") or []) if isinstance(m, dict) and m.get("id")]
                snap["models"] = ids
                if ids:   # id is the --alias, or the model path when no alias was set
                    snap["model"] = ids[0].replace("\\", "/").rsplit("/", 1)[-1]
            slots, why = get_json("/slots")
            if isinstance(slots, list):
                snap["slots_enabled"] = True
                snap["slots_busy"] = sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing"))
                if snap["total_slots"] is None:
                    snap["total_slots"] = len(slots)
            elif why == 501:
                snap["slots_enabled"] = False
            try:
                rm = c.get(base_url + "/metrics", headers=hdr)
                if rm.status_code == 200:
                    snap["metrics_enabled"] = True
                    snap["metrics"] = parse_metrics(rm.text)
                elif rm.status_code == 501:
                    snap["metrics_enabled"] = False
                elif rm.status_code == 401:
                    snap["auth_error"] = True
            except httpx.HTTPError:
                pass
    except Exception as e:      # never let one host kill the poller
        snap["error"] = _err(e)
    return snap


def _apply(host: dict, snap: dict, down_after: int) -> dict:
    """Fold one probe into the cached status of a host."""
    hid = host["id"]
    with _lock:
        prev = _status.get(hid) or {}
        st = dict(prev)
        hist = _hist.setdefault(hid, deque(maxlen=HIST_LEN))
        st["checked_at"] = snap["ts"]
        if not snap["reachable"]:
            st["fails"] = int(prev.get("fails") or 0) + 1
            st["error"] = snap["error"]
            if st["fails"] >= down_after:
                st["state"] = "down"
            elif prev.get("state") in ("up", "loading", "degraded"):
                st["state"] = "degraded"
            else:
                st["state"] = prev.get("state") or "unknown"
            _status[hid] = st
            return st
        st.update(fails=0, error=None, last_ok=snap["ts"], latency_ms=snap["latency_ms"],
                  state="up" if snap["health"] == "ok" else "loading",
                  auth_error=snap["auth_error"])
        for k in ("model", "models", "ctx", "build", "total_slots", "slots_busy", "is_sleeping",
                  "metrics_enabled", "slots_enabled"):
            st[k] = snap[k]
        m = snap.get("metrics") or {}
        live = None
        if m:
            st["avg_tok_s"] = round(m.get("llamacpp:predicted_tokens_seconds", 0.0), 1)
            st["avg_prompt_tps"] = round(m.get("llamacpp:prompt_tokens_seconds", 0.0), 1)
            st["requests_processing"] = int(m.get("llamacpp:requests_processing", 0))
            st["requests_deferred"] = int(m.get("llamacpp:requests_deferred", 0))
            tot = m.get("llamacpp:tokens_predicted_total")
            pt, pts = prev.get("_tok_total"), prev.get("_tok_ts")
            if tot is not None and pt is not None and pts and snap["ts"] > pts and tot >= pt:
                live = round((tot - pt) / (snap["ts"] - pts), 1)
            st["_tok_total"], st["_tok_ts"] = tot, snap["ts"]
        else:
            for k in ("avg_tok_s", "avg_prompt_tps", "requests_processing", "requests_deferred"):
                st[k] = None
        st["live_tok_s"] = live
        if live is not None:
            hist.append(live)
        _status[hid] = st
        return st


def poll_once(only: str | None = None):
    hs = [h for h in hosts() if h["enabled"] and (only is None or h["id"] == only)]
    down_after = settings()["down_after"]
    if hs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(hs))) as ex:
            snaps = list(ex.map(lambda h: probe(h["base_url"], h["api_key"]), hs))
        for h, s in zip(hs, snaps):
            _apply(h, s, down_after)
    if only is None:
        live_ids = {h["id"] for h in hosts()}
        with _lock:
            for hid in list(_status):
                if hid not in live_ids:
                    _status.pop(hid, None)
                    _hist.pop(hid, None)


def _poll_loop():
    while not _stop.is_set():
        t0 = time.time()
        try:
            poll_once()
        except Exception:
            pass
        _stop.wait(max(0.5, settings()["poll_s"] - (time.time() - t0)))


def start_poller():
    global _poller
    if _poller and _poller.is_alive():
        return
    _stop.clear()
    _poller = threading.Thread(target=_poll_loop, name="remote-engines-poll", daemon=True)
    _poller.start()


def stop_poller():
    _stop.set()


def host_status(host_id: str) -> dict:
    with _lock:
        st = {k: v for k, v in (_status.get(host_id) or {}).items() if not k.startswith("_")}
        st["history"] = list(_hist.get(host_id) or [])
    st.setdefault("state", "unknown")
    st.setdefault("fails", 0)
    return st


def public_host(h: dict) -> dict:
    out = copy.deepcopy(h)
    out["has_api_key"] = bool(h.get("api_key"))
    out["api_key"] = mask_key(h.get("api_key"))
    st = host_status(h["id"])
    if not h["enabled"]:
        st["state"] = "disabled"
    out["status"] = st
    return out


# ---------------------------------------------------------------- integration points
def backend_provider() -> list[dict]:
    """F2 proxy contract: enabled, healthy hosts as routable backends."""
    out = []
    for h in hosts():
        if not h["enabled"]:
            continue
        st = host_status(h["id"])
        if st.get("state") != "up":
            continue
        models = list(st.get("models") or [])
        if st.get("model") and st["model"] not in models:
            models.append(st["model"])
        out.append({"name": f"remote:{h['id']}", "base_url": h["base_url"],
                    "api_key": h["api_key"] or None, "models": models, "ready": True,
                    "kind": "remote", "priority": h["priority"]})
    return out


def target_base(port_or_url) -> str:
    """Engine base URL: local engines are a port on 127.0.0.1, remote ones a full URL."""
    if isinstance(port_or_url, str) and port_or_url.startswith(("http://", "https://")):
        return port_or_url.rstrip("/")
    return f"http://127.0.0.1:{port_or_url}"


def chat_target(target: str):
    """(base_url, api_key) for 'remote:<id>' (or a bare id). Raises with a clear reason."""
    hid = target[len("remote:"):] if target.startswith("remote:") else target
    h = get_host(hid)
    if not h:
        raise HTTPException(404, f"unknown chat target {target!r}")
    if not h["enabled"]:
        raise HTTPException(409, f"remote host {h['name']} is disabled")
    st = host_status(hid)
    if st.get("state") == "down":
        raise HTTPException(409, f"remote host {h['name']} is down: {st.get('error') or 'no answer'}")
    return h["base_url"], h["api_key"] or ""


def rpc_endpoints() -> str:
    """Comma-separated ggml rpc-server endpoints of the enabled hosts (EXPERIMENTAL)."""
    eps = []
    for h in hosts():
        if h["enabled"] and h["rpc_endpoint"]:
            try:
                eps.append(_check_rpc(h["rpc_endpoint"]))
            except HTTPException:
                continue
    return ",".join(e for e in eps if e)


def rpc_args(endpoints: str, caps: dict) -> list[str]:
    """Arg-builder hook: `--rpc <endpoints>` only when asked for and the binary has --rpc."""
    if endpoints and (caps or {}).get("rpc"):
        return ["--rpc", endpoints]
    return []


# ---------------------------------------------------------------- bench
def bench(host_id: str, *, runs: int = 1, warmup: bool = False, max_tokens: int = 160,
          prompt_key: str = "standard", prefill_tokens: int = 0) -> dict:
    h = get_host(host_id)
    if not h:
        raise HTTPException(404, "unknown remote host")
    if not h["enabled"]:
        raise HTTPException(409, f"{h['name']} is disabled")
    if DEPS.bench_request is None:
        raise HTTPException(501, "benchmark is not wired up")
    st = host_status(host_id)
    prompts = DEPS.bench_prompts() if DEPS.bench_prompts else {}
    prompt_txt = prompts.get(prompt_key) or prompts.get("standard") or "Say hello."
    max_toks = max(32, min(512, int(max_tokens or 160)))
    n_runs = max(1, min(7, int(runs or 1)))
    headers = {"Authorization": f"Bearer {h['api_key']}"} if h["api_key"] else {}
    base = h["base_url"]
    t_all = time.perf_counter()
    try:
        if warmup:
            DEPS.bench_request(base, headers, prompt_txt, 16, no_cache=True)
        samples = [DEPS.bench_request(base, headers, prompt_txt, max_toks, no_cache=True)
                   for _ in range(n_runs)]
    except Exception as e:
        raise HTTPException(502, f"Benchmark request to {h['name']} failed: {e}")
    med = lambda k: statistics.median(s[k] for s in samples)   # noqa: E731
    tok_s = round(float(med("tok_s")), 1)
    prompt_s = round(float(med("prompt_s")), 1)
    prefill = {}
    if prefill_tokens and int(prefill_tokens) > 0 and DEPS.bench_long_prompt:
        n_pf = max(256, min(8192, int(prefill_tokens)))
        try:
            pf = DEPS.bench_request(base, headers, DEPS.bench_long_prompt(n_pf), 1, no_cache=True)
            prefill = {"prefill_long_tps": pf["prompt_s"], "prefill_long_tokens": pf["prompt_toks"],
                       "prefill_long_ttft_ms": pf["ttft_ms"]}
        except Exception as e:
            prefill = {"prefill_long_error": str(e)[:200]}
    alias = st.get("model") or h["name"]
    entry = {
        "id": uuid.uuid4().hex[:12], "ts": time.time(),
        "alias": alias, "model": alias, "model_path": "", "preset": "remote",
        "source": "remote", "engine": f"remote:{host_id}", "host": h["name"], "base_url": base,
        "prompt_key": prompt_key,
        "prompt_tokens": int(med("prompt_toks")), "completion_tokens": int(med("comp_toks")),
        "tok_s": tok_s, "gen_tps": tok_s, "prompt_s": prompt_s, "prompt_tps": prompt_s,
        "ttft_ms": round(float(med("ttft_ms"))),
        "total_s": round(time.perf_counter() - t_all, 2),
        "vram_mb": None, "runs": n_runs, "warmup": bool(warmup),
        "samples": [{"tok_s": s["tok_s"], "prompt_s": s["prompt_s"], "ttft_ms": s["ttft_ms"]} for s in samples],
        **prefill,
    }
    if DEPS.record_bench:
        DEPS.record_bench(entry)
    return entry


# ---------------------------------------------------------------- ssh
def _ssh_cmd(ssh: dict, remote: list[str]) -> list[str]:
    # Values are re-validated here: a hand-edited config.json must not bypass the API checks.
    if not (SSH_HOST_RE.match(ssh.get("host") or "") and SSH_USER_RE.match(ssh.get("user") or "")):
        raise HTTPException(400, "ssh host/user in the config are not valid")
    return SSH_BASE + ["--", f"{ssh['user']}@{ssh['host']}"] + remote


def _ssh_unit(h: dict) -> tuple[dict, str]:
    ssh = h.get("ssh")
    if not ssh:
        raise HTTPException(400, f"{h['name']} has no ssh control configured")
    unit = ssh.get("unit") or ""
    if not SSH_UNIT_RE.match(unit):
        raise HTTPException(400, f"{h['name']} has no valid systemd --user unit configured")
    return ssh, unit


def _ssh_run(cmd: list[str]) -> dict:
    try:
        r = _run(cmd, capture_output=True, text=True, timeout=SSH_TIMEOUT, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise HTTPException(500, "ssh client not found on the panel host")
    except subprocess.TimeoutExpired:
        raise HTTPException(504, f"ssh timed out after {SSH_TIMEOUT}s")
    out = {"ok": r.returncode == 0, "rc": r.returncode, "stdout": (r.stdout or "")[-60000:],
           "stderr": (r.stderr or "")[-4000:], "cmd": cmd}
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip().splitlines()
        raise HTTPException(502, f"ssh failed (rc {r.returncode}): " + (" ".join(msg[-3:])[:400] or "no output"))
    return out


def ssh_action(host_id: str, action: str) -> dict:
    if action not in SSH_ACTIONS:
        raise HTTPException(400, f"action must be one of {', '.join(SSH_ACTIONS)}")
    h = get_host(host_id)
    if not h:
        raise HTTPException(404, "unknown remote host")
    ssh, unit = _ssh_unit(h)
    res = _ssh_run(_ssh_cmd(ssh, ["systemctl", "--user", action, unit]))
    with _lock:   # force a fresh status sample on the next poll rather than trusting stale data
        if host_id in _status:
            _status[host_id]["fails"] = 0
    return res


def ssh_logs(host_id: str) -> dict:
    h = get_host(host_id)
    if not h:
        raise HTTPException(404, "unknown remote host")
    ssh, unit = _ssh_unit(h)
    return _ssh_run(_ssh_cmd(ssh, ["journalctl", "--user", "-u", unit, "-n", "200", "--no-pager"]))


# ---------------------------------------------------------------- API
router = APIRouter(prefix="/api/remote", tags=["remote"])


class SSHBody(BaseModel):
    host: str = ""
    user: str = ""
    unit: str | None = None


class HostBody(BaseModel):
    name: str | None = None
    base_url: str | None = None
    api_key: str | None = None        # PUT: None/absent = keep, "" = clear
    ssh: SSHBody | None = None
    clear_ssh: bool = False
    enabled: bool | None = None
    priority: int | None = None
    rpc_endpoint: str | None = None   # "" = clear


class TestBody(BaseModel):
    base_url: str
    api_key: str | None = None
    id: str | None = None             # reuse the stored key when api_key is omitted


class RemoteBenchBody(BaseModel):
    prompt_key: str = "standard"
    max_tokens: int = 160
    runs: int = 1
    warmup: bool = False
    prefill_tokens: int = 0


class SSHActionBody(BaseModel):
    action: str


def _listing() -> dict:
    st = settings()
    return {"hosts": [public_host(h) for h in hosts()], "down_after": st["down_after"],
            "poll_s": st["poll_s"], "rpc_endpoints": rpc_endpoints()}


@router.get("")
def api_list():
    return _listing()


@router.post("")
def api_add(b: HostBody):
    if not b.base_url:
        raise HTTPException(400, "base_url is required")
    base = normalize_base_url(b.base_url)
    name = (b.name or "").strip()[:64] or (urlsplit(base).hostname or "remote")
    cur = hosts()
    h = {"id": _new_id(name, {x["id"] for x in cur}), "name": name, "base_url": base,
         "api_key": (b.api_key or "").strip() or None,
         "ssh": _check_ssh(b.ssh.model_dump() if b.ssh else None),
         "enabled": True if b.enabled is None else bool(b.enabled),
         "priority": int(b.priority or 0),
         "rpc_endpoint": _check_rpc(b.rpc_endpoint)}
    with _lock:
        _save_hosts([*(_raw_hosts()), h])
    return public_host(_norm_host(h))


def _raw_hosts() -> list[dict]:
    raw = _section().get("hosts")
    return [dict(x) for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []


@router.put("/{host_id}")
def api_update(host_id: str, b: HostBody):
    with _lock:
        raw = _raw_hosts()
        idx = next((i for i, x in enumerate(raw) if x.get("id") == host_id), None)
        if idx is None:
            raise HTTPException(404, "unknown remote host")
        h = dict(raw[idx])
        if b.name is not None:
            h["name"] = b.name.strip()[:64] or h.get("name") or host_id
        if b.base_url is not None:
            h["base_url"] = normalize_base_url(b.base_url)
        if b.api_key is not None:
            k = b.api_key.strip()
            if k == "":
                h["api_key"] = None
            elif k != mask_key(h.get("api_key")):   # the masked echo means "unchanged"
                h["api_key"] = k
        if b.clear_ssh:
            h["ssh"] = None
        elif b.ssh is not None:
            h["ssh"] = _check_ssh(b.ssh.model_dump())
        if b.enabled is not None:
            h["enabled"] = bool(b.enabled)
        if b.priority is not None:
            h["priority"] = int(b.priority)
        if b.rpc_endpoint is not None:
            h["rpc_endpoint"] = _check_rpc(b.rpc_endpoint)
        raw[idx] = h
        _save_hosts(raw)
        if b.base_url is not None or b.api_key is not None:
            _status.pop(host_id, None)
            _hist.pop(host_id, None)
    return public_host(_norm_host(h))


@router.delete("/{host_id}")
def api_delete(host_id: str):
    with _lock:
        raw = _raw_hosts()
        keep = [x for x in raw if x.get("id") != host_id]
        if len(keep) == len(raw):
            raise HTTPException(404, "unknown remote host")
        _save_hosts(keep)
        _status.pop(host_id, None)
        _hist.pop(host_id, None)
    return {"ok": True, "deleted": host_id}


@router.post("/test")
def api_test(b: TestBody):
    base = normalize_base_url(b.base_url)
    key = b.api_key
    if key is None and b.id:
        h = get_host(b.id)
        key = h["api_key"] if h else None
    elif key is not None and b.id:
        h = get_host(b.id)
        if h and key == mask_key(h["api_key"]):
            key = h["api_key"]
    snap = probe(base, (key or "").strip() or None, timeout=4.0)
    snap.pop("metrics", None)
    snap["base_url"] = base
    snap["ok"] = bool(snap["reachable"]) and not snap["auth_error"]
    return snap


@router.post("/{host_id}/refresh")
def api_refresh(host_id: str):
    h = get_host(host_id)
    if not h:
        raise HTTPException(404, "unknown remote host")
    poll_once(only=host_id)
    return public_host(h)


@router.post("/{host_id}/bench")
def api_bench(host_id: str, b: RemoteBenchBody):
    return bench(host_id, runs=b.runs, warmup=b.warmup, max_tokens=b.max_tokens,
                 prompt_key=b.prompt_key, prefill_tokens=b.prefill_tokens)


@router.post("/{host_id}/ssh")
def api_ssh(host_id: str, b: SSHActionBody):
    return ssh_action(host_id, b.action)


@router.get("/{host_id}/logs")
def api_logs(host_id: str):
    return ssh_logs(host_id)


@router.get("/rpc/info")
def api_rpc_info():
    caps = DEPS.bin_caps() if DEPS.bin_caps else {}
    return {"supported": bool((caps or {}).get("rpc")), "endpoints": rpc_endpoints(),
            "experimental": True}
