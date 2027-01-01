"""Stable OpenAI/Anthropic-compatible proxy port for the Inference Console (feature F2).

A second uvicorn server runs in a thread inside the panel process and listens on
CFG["proxy"]["port"] (default 8800). Client configs point at http://<host>:8800/v1 once and
never change: each request is routed to whichever engine is live, the engine's API key is
added server side, and requests that arrive while an engine is still loading wait for it.

Routes on the proxy port: /v1/models, /v1/chat/completions, /v1/completions,
/v1/embeddings, /v1/responses, /v1/messages (Anthropic), plus GET passthrough for /health
and /props. Responses (SSE included) are streamed through unchanged, chunk by chunk.

Backend providers (the F4 remote-engine contract)
-------------------------------------------------
    proxy.register_backend_provider(fn)

`fn()` is called from a worker thread (it may block briefly) and returns a list of dicts:

    {"name": str,              # unique engine name, also usable as a model name to route
     "base_url": str,          # server root, e.g. "http://100.64.0.7:8080" (a trailing /v1 is stripped)
     "api_key": str | None,    # added server side as Authorization: Bearer / x-api-key
     "models": [str],          # model ids/aliases that route here when a request names them
     "ready": bool,            # can answer right now
     "kind": "local" | "remote",
     "priority": int}          # higher wins when several are ready and no model matches

Optional keys: "state" ("ready" | "loading" | "down"; derived from "ready" when absent;
"loading" makes requests queue), "hint" (how to start it, shown in 503 errors), "port".
The panel's local engines (llama.cpp, Avalon, Keyhole, Strata, Maya) are registered by default.
A provider that raises is skipped for that poll; it never takes the proxy down.

Request inspector: a ring buffer of the last RING_SIZE requests with usage and llama-server
`timings` (TTFT, prefill/decode tok/s, cached tokens, draft acceptance), persisted with the
panel's _atomic_write every PERSIST_EVERY entries and on shutdown. Request/response bodies
are captured only when CFG proxy.capture_bodies is on, capped at BODY_CAP bytes each, and
are kept in memory only (never written to disk).

Panel API (mounted on the panel app, so behind its login and CSRF gate): /api/proxy/*.
"""
from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import re
import secrets
import socket
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException, Request
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

DEFAULTS = {
    "enabled": True,
    "port": 8800,
    "bind": "",              # empty = loopback; set 0.0.0.0 (plus require_key) for LAN/tailnet clients
    "require_key": "",       # empty = clients need no key to use the proxy
    "queue_timeout_s": 120,  # how long a request waits for a loading engine
    "capture_bodies": False, # keep request/response bodies (64KB each, memory only)
}
RING_SIZE = 500
PERSIST_EVERY = 20
BODY_CAP = 64 * 1024
PARSE_CAP = 8 * 1024 * 1024   # non-SSE bodies larger than this are passed through unparsed
SNAPSHOT_TTL = 1.0
KEY_RETRY_S = 30.0       # how long "Strata reports no key" is believed before asking again
KEY_REFRESH_MIN_S = 5.0  # a refused key is asked for again at most this often
ENGINE_NAMES = {"llama": "llama.cpp", "avalon": "Avalon", "keyhole": "Keyhole", "strata": "Strata", "maya": "Maya"}
QUEUE_POLL_S = 0.5

V1_ROUTES = ("/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses", "/v1/messages")
PASSTHROUGH = ("/health", "/props")

_HOP = {"host", "content-length", "connection", "keep-alive", "proxy-authorization",
        "proxy-authenticate", "te", "trailer", "trailers", "transfer-encoding", "upgrade",
        "authorization", "x-api-key", "accept-encoding", "cookie"}
_RESP_DROP = {"content-length", "transfer-encoding", "connection", "keep-alive", "content-encoding"}

ENGINE_HINTS = {
    "llama": "load a model on the Models tab (or POST /api/server/start)",
    "avalon": "start it on the Avalon tab (or POST /api/avalon/start)",
    "keyhole": "start it on the Keyhole tab (or POST /api/keyhole/start)",
    "strata": "launch it on the Strata tab (or POST /api/strata/launch)",
    "maya": "start a config on the Maya tab (or POST /api/maya/start)",
}


def _first(*vals):
    for v in vals:
        if v is not None:
            return v
    return None


def _num(v):
    try:
        if v is None or isinstance(v, bool):
            return None
        f = float(v)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return None


def _norm_model(s) -> str:
    s = str(s or "").strip().casefold()
    return s[:-5] if s.endswith(".gguf") else s


def _is_loopback(host: str) -> bool:
    h = (host or "").strip().lower()
    if h in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _cut(b: bytes, cap: int = BODY_CAP) -> str:
    t = b[:cap].decode("utf-8", errors="replace")
    return t + ("\n…[truncated %d bytes]" % (len(b) - cap) if len(b) > cap else "")


# ---------------------------------------------------------------- local engines provider
def make_local_provider(P):
    """Provider for the engines the panel manages, read off the panel module `P`.

    Mirrors _chat_target()/_bench_engine_target(): llama.cpp child, Avalon (own manager or
    the systemd one adopted on AVALON_PORT), Keyhole, Strata, Maya. Stopped engines are listed with
    state "down" so a 503 can say what is down and how to start it."""
    def provider():
        out = []
        avp = getattr(P, "AVALON_PORT", 8086)
        cfg = getattr(P, "CFG", {}) or {}

        def add(name, port, key, state, models, prio, extra=None):
            d = {"name": name, "base_url": f"http://127.0.0.1:{port}" if port else "",
                 "api_key": key or None, "models": [m for m in models if m],
                 "ready": state == "ready", "state": state, "kind": "local", "priority": prio,
                 "port": port, "hint": ENGINE_HINTS.get(name, "")}
            d.update(extra or {})
            out.append(d)

        m = {}
        try:
            m = P.MGR.status() or {}
            if m.get("running") and m.get("port") and m["port"] != avp:
                mdl = str(m.get("model") or "")
                # F3 router mode: every model id the router knows routes here (the id is
                # forwarded untouched, so the router loads/serves the one the client named)
                rids = [x.get("id") for x in (m.get("models") or []) if isinstance(x, dict)]
                add("llama", m["port"], "", "ready" if m.get("ready") else "loading",
                    [m.get("alias"), Path(mdl).name if mdl else ""] + rids, 40,
                    {"query_model": m.get("alias")} if m.get("mode") == "router" else None)
            else:
                le = m.get("last_exit") or {}
                add("llama", None, "", "down", [], 40,
                    {"last_exit": {"rc": le.get("rc"), "ts": le.get("ts")} if le else None})
        except Exception:
            pass
        try:
            a = P.SMGR.status() or {}
            alias = ""
            if a.get("running") or (m.get("running") and m.get("port") == avp):
                try:
                    alias = (P._avalon_target().get("base") or "").lower()
                except Exception:
                    alias = ""
            if a.get("running"):
                st = a.get("state")
                add("avalon", avp, cfg.get("avalon_api_key", ""),
                    "ready" if st == "ready" else "loading", [alias], 30)
            elif m.get("running") and m.get("port") == avp:
                add("avalon", avp, cfg.get("avalon_api_key", ""),
                    "ready" if m.get("ready") else "loading", [alias, m.get("alias")], 30)
            else:
                add("avalon", None, "", "down", [], 30)
        except Exception:
            pass
        try:
            k = P.KMGR.status() or {}
            if k.get("running"):
                add("keyhole", k["port"], "", "ready" if k.get("state") == "ready" else "loading", [k.get("model")], 25)
            else:
                add("keyhole", None, "", "down", [], 25)
        except Exception:
            pass
        try:
            s = P.strata_status() or {}
            if s.get("running") and s.get("port"):
                try:
                    alias = P._strata_alias()
                except Exception:
                    alias = ""
                add("strata", s["port"], cfg.get("strata_api_key", ""),
                    "ready" if s.get("health") == "ready" else "loading", [alias, s.get("model")], 20)
            else:
                add("strata", None, "", "down", [], 20)
        except Exception:
            pass
        try:
            my = P.MAYA.status() or {}
            if my.get("running") and my.get("port"):
                add("maya", my["port"], P.MAYA.active_api_key(),
                    "ready" if my.get("state") == "ready" else "loading",
                    [my.get("alias"), my.get("model_name")], 10)
            else:
                add("maya", None, "", "down", [], 10)
        except Exception:
            pass
        return out
    return provider


# ---------------------------------------------------------------- response metering
class _Meter:
    """Watches a response stream for usage, timings and the first generated token without
    holding it back: SSE is parsed line by line as chunks pass through."""

    def __init__(self, sse: bool, t_sent: float, capture: bool):
        self.sse, self.t_sent, self.capture = sse, t_sent, capture
        self.buf = b""
        self.body = bytearray()
        self.cap = bytearray()
        self.nbytes = 0
        self.ttft_at = None
        self.usage: dict = {}
        self.timings: dict = {}
        self.error = None
        self.overflow = False

    def feed(self, chunk: bytes, now: float):
        self.nbytes += len(chunk)
        if self.capture and len(self.cap) < BODY_CAP + 1:
            self.cap += chunk[: BODY_CAP + 1 - len(self.cap)]
        if self.sse:
            self.buf += chunk
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                self._line(line.strip(), now)
            if len(self.buf) > PARSE_CAP:
                self.buf = b""
        elif not self.overflow:
            if len(self.body) + len(chunk) > PARSE_CAP:
                self.overflow, self.body = True, bytearray()
            else:
                self.body += chunk

    def _line(self, line: bytes, now: float):
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if not data or data == b"[DONE]":
            return
        if self.ttft_at is not None and b"usage" not in data and b"timings" not in data and b"error" not in data:
            return
        try:
            obj = json.loads(data)
        except ValueError:
            return
        if not isinstance(obj, dict):
            return
        if self.ttft_at is None and _has_content(obj):
            self.ttft_at = now
        self.absorb(obj)

    def finish(self):
        if self.sse:
            if self.buf.strip():
                self._line(self.buf.strip(), time.monotonic())
            return
        if self.body and not self.overflow:
            try:
                obj = json.loads(bytes(self.body))
            except ValueError:
                return
            if isinstance(obj, dict):
                self.absorb(obj)

    def absorb(self, obj: dict):
        t = obj.get("timings")
        if isinstance(t, dict):
            self.timings.update({k: v for k, v in t.items() if v is not None})
        for u in (obj.get("usage"), (obj.get("message") or {}).get("usage") if isinstance(obj.get("message"), dict) else None,
                  (obj.get("response") or {}).get("usage") if isinstance(obj.get("response"), dict) else None):
            if isinstance(u, dict):
                self.usage.update({k: v for k, v in u.items() if v is not None})
        err = obj.get("error")
        if err:
            self.error = str(err.get("message") or err) if isinstance(err, dict) else str(err)


def _has_content(obj: dict) -> bool:
    typ = str(obj.get("type") or "")
    if typ == "content_block_delta" or (typ.startswith("response.") and typ.endswith(".delta")):
        return True
    ch = obj.get("choices")
    if isinstance(ch, list) and ch and isinstance(ch[0], dict):
        c0 = ch[0]
        d = c0.get("delta")
        if isinstance(d, dict) and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
            return True
        if c0.get("text"):
            return True
    return bool(isinstance(obj.get("content"), str) and obj.get("content"))


def _stats(meter: _Meter) -> dict:
    u, t = meter.usage, meter.timings
    ptd = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    itd = u.get("input_tokens_details") if isinstance(u.get("input_tokens_details"), dict) else {}
    prompt_n, cache_n = _num(t.get("prompt_n")), _num(t.get("cache_n"))
    out = {
        "prompt_tokens": _num(_first(u.get("prompt_tokens"), u.get("input_tokens"),
                                     (prompt_n + (cache_n or 0)) if prompt_n is not None else None)),
        "completion_tokens": _num(_first(u.get("completion_tokens"), u.get("output_tokens"), t.get("predicted_n"))),
        "cached_tokens": _num(_first(ptd.get("cached_tokens"), itd.get("cached_tokens"),
                                     u.get("cache_read_input_tokens"), cache_n)),
        "prefill_tps": _num(t.get("prompt_per_second")),
        "decode_tps": _num(t.get("predicted_per_second")),
        "draft_n": _num(t.get("draft_n")),
        "draft_accepted": _num(t.get("draft_n_accepted")),
    }
    if meter.ttft_at is not None:
        out["ttft_ms"] = round((meter.ttft_at - meter.t_sent) * 1000, 1)
    elif t.get("prompt_ms") is not None:
        out["ttft_ms"] = _num(round(float(t["prompt_ms"]), 1))
    else:
        out["ttft_ms"] = None
    for k in ("prefill_tps", "decode_tps"):
        if isinstance(out[k], float):
            out[k] = round(out[k], 2)
    if out["draft_n"]:
        out["draft_acceptance"] = round((out["draft_accepted"] or 0) / out["draft_n"], 3)
    else:
        out["draft_acceptance"] = None
    return out


_METRIC_RE = re.compile(r"^llamacpp:(\w+)(?:\{[^}]*\})?\s+([-+0-9.eE]+|NaN|nan)\s*$", re.M)


def parse_metrics(text: str) -> dict:
    vals: dict = {}
    for name, v in _METRIC_RE.findall(text or ""):
        try:
            f = float(v)
        except ValueError:
            continue
        vals[name] = vals.get(name, 0.0) + f if name.endswith("_per_pos_total") else f
    out = {k: _num(vals.get(k)) for k in ("requests_processing", "requests_deferred",
                                          "spec_decode_num_draft_tokens_total",
                                          "spec_decode_num_accepted_tokens_total")}
    d, a = vals.get("spec_decode_num_draft_tokens_total"), vals.get("spec_decode_num_accepted_tokens_total")
    out["draft_acceptance"] = round(a / d, 3) if d else None
    return out


def _slot_summary(s: dict) -> dict:
    nt = s.get("next_token")
    if isinstance(nt, list):
        nt = nt[0] if nt and isinstance(nt[0], dict) else {}
    nt = nt if isinstance(nt, dict) else {}
    return {"id": s.get("id"), "n_ctx": s.get("n_ctx"), "is_processing": bool(s.get("is_processing")),
            "id_task": s.get("id_task"), "speculative": s.get("speculative"),
            "n_decoded": nt.get("n_decoded"), "n_remain": nt.get("n_remain")}


# ---------------------------------------------------------------- service
class ProxyService:
    def __init__(self):
        self._providers: list = []
        self._local_provider = None
        self._lock = threading.RLock()
        self._life = threading.RLock()
        self.records: deque = deque(maxlen=RING_SIZE)
        self.inflight: dict = {}
        self._unsaved = 0
        self._snap = None
        self._snap_ts = 0.0
        self._snap_lock = threading.Lock()
        self.get_cfg = lambda: {}
        self.save_cfg = None
        self.atomic_write = None
        self.store_path: Path | None = None
        self.default_target = None
        self.strata_key = None       # () -> {"key": ...}: the running Strata's own key
        self._strata_key: dict | None = None      # {"port", "key", "ts"}, memory only
        self.bind_default = lambda: "127.0.0.1"
        self.panel_port = None
        self._server = None
        self._thread = None
        self.error: str | None = None
        self.listening: tuple | None = None
        self.started_at: float | None = None
        self._attempted: tuple | None = None
        self.total = 0
        self._clients: dict = {}
        self.app = build_proxy_app(self)

    # ---------------------------------------------------------------- wiring
    def configure(self, *, get_cfg, save_cfg=None, atomic_write=None, data_dir=None, panel=None,
                  bind_host=None, panel_port=None):
        self.get_cfg, self.save_cfg, self.atomic_write = get_cfg, save_cfg, atomic_write
        if bind_host is not None:
            self.bind_default = bind_host
        self.panel_port = panel_port
        if data_dir is not None:
            self.store_path = Path(data_dir) / "proxy_requests.json"
            self._load()
        if panel is not None:
            if self._local_provider in self._providers:
                self._providers.remove(self._local_provider)
            self._local_provider = make_local_provider(panel)
            self._providers.insert(0, self._local_provider)
            self.default_target = getattr(panel, "_chat_target", None)
            self.strata_key = lambda: panel._strata_server_key()
        return self

    def register_backend_provider(self, fn):
        if fn not in self._providers:
            self._providers.append(fn)
        self.invalidate()
        return fn

    def unregister_backend_provider(self, fn):
        with contextlib.suppress(ValueError):
            self._providers.remove(fn)
        self.invalidate()

    def settings(self) -> dict:
        raw = (self.get_cfg() or {}).get("proxy")
        raw = raw if isinstance(raw, dict) else {}
        s = dict(DEFAULTS)
        s.update({k: v for k, v in raw.items() if k in DEFAULTS and v is not None})
        s["enabled"] = bool(s["enabled"])
        s["capture_bodies"] = bool(s["capture_bodies"])
        try:
            s["port"] = int(s["port"])
            if not 1 <= s["port"] <= 65535:
                raise ValueError
        except (TypeError, ValueError):
            s["port"] = DEFAULTS["port"]
        try:
            s["queue_timeout_s"] = max(0.0, min(3600.0, float(s["queue_timeout_s"])))
        except (TypeError, ValueError):
            s["queue_timeout_s"] = float(DEFAULTS["queue_timeout_s"])
        s["require_key"] = str(s["require_key"] or "")
        s["bind"] = str(s["bind"] or "").strip() or str(self.bind_default() or "127.0.0.1")
        return s

    def client_host(self, s=None) -> str:
        """Host a client on this machine should use for the proxy."""
        s = s or self.settings()
        b = s["bind"]
        return "127.0.0.1" if b in ("0.0.0.0", "::", "") else b

    def base_url(self, s=None) -> str:
        s = s or self.settings()
        h = self.client_host(s)
        return f"http://{'[' + h + ']' if ':' in h else h}:{s['port']}"

    # ---------------------------------------------------------------- backends
    def invalidate(self):
        self._snap_ts = float("-inf")   # not 0: monotonic() counts from boot

    def protected(self, s=None) -> bool:
        """Whether strangers are kept out: clients need a key, or only this machine can connect.
        The listener's own address counts too, since a changed bind applies after its restart."""
        s = s or self.settings()
        return bool(s["require_key"]) or (_is_loopback(s["bind"])
                                          and (not self.listening or _is_loopback(self.listening[0])))

    def _fill_strata_key(self, backends: list) -> None:
        """Strata makes its own API key on launch. Add it for a running local Strata, so clients need
        only the proxy's key. Never when anyone could use the proxy: that would open Strata to them.
        A key saved in Settings is already on the backend and wins."""
        b = next((b for b in backends if b["name"] == "strata" and b["kind"] == "local" and b["ready"]), None)
        if b is None or b["api_key"] or self.strata_key is None or not self.protected():
            return
        c, now = self._strata_key, time.monotonic()
        if not (c and c["port"] == b["port"] and (c["key"] or now - c["ts"] < KEY_RETRY_S)):
            try:
                key = (self.strata_key() or {}).get("key") or ""
            except Exception:
                key = ""
            c = self._strata_key = {"port": b["port"], "key": key, "ts": now}
        if c["key"]:
            b["api_key"], b["key_from"] = c["key"], "strata"

    async def _refreshed(self, backend: dict) -> dict | None:
        """The same Strata with a newer key, after it refused the one we had (it was relaunched)."""
        c = self._strata_key
        if backend["name"] != "strata" or not c or time.monotonic() - c["ts"] < KEY_REFRESH_MIN_S \
                or (backend.get("api_key") and backend.get("key_from") != "strata"):
            return None
        self._strata_key = None
        self.invalidate()
        b = next((b for b in (await self.snapshot())["backends"] if b["name"] == "strata" and b["ready"]), None)
        return b if b and b["api_key"] and b["api_key"] != backend.get("api_key") else None

    def _refused_message(self, backend: dict, said: str) -> str:
        """A 401 from behind the proxy, worded so nobody goes looking for a mistake in their own key."""
        name, s = backend["name"], self.settings()
        who = ENGINE_NAMES.get(name, name) if backend["kind"] == "local" else f"remote host {name!r}"
        msg = f"{who} refused this request, not the proxy" + (": your proxy key is correct. " if s["require_key"] else ". ")
        if backend.get("api_key"):
            msg += "It did not accept the API key the proxy has for it."
            if name == "strata" and backend.get("key_from") != "strata":
                msg += " Check the Strata API key in the panel's Settings, or clear it to use Strata's own."
        elif name == "strata" and not self.protected(s):
            msg += ("The proxy did not add Strata's key, because anyone on your network can use this proxy without a key. "
                    "Set a key on the panel's Proxy page.")
        else:
            where = "under Engines, Remote" if backend["kind"] == "remote" else "in the panel's Settings" if name == "strata" \
                else f"on the panel's {who} page"
            msg += f"It wants an API key and the proxy has none for it. Set one {where}."
        if said:
            msg += f" ({who} said: {said})"
        return msg

    def _collect(self) -> dict:
        with self._snap_lock:
            if self._snap is not None and time.monotonic() - self._snap_ts < SNAPSHOT_TTL:
                return self._snap
            backends, seen = [], set()
            for fn in list(self._providers):
                try:
                    items = fn() or []
                except Exception:
                    continue
                for raw in items:
                    b = self._normalize(raw)
                    if b and b["name"] not in seen:
                        seen.add(b["name"])
                        backends.append(b)
            self._fill_strata_key(backends)
            default_port = None
            if self.default_target is not None:
                try:
                    tgt = self.default_target()
                    default_port = tgt[0] if tgt else None
                except Exception:
                    default_port = None
            self._snap = {"backends": backends, "default_port": default_port, "ts": time.time()}
            self._snap_ts = time.monotonic()
            return self._snap

    @staticmethod
    def _normalize(raw) -> dict | None:
        if not isinstance(raw, dict) or not raw.get("name"):
            return None
        base = str(raw.get("base_url") or "").rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        ready = bool(raw.get("ready")) and bool(base)
        state = raw.get("state") or ("ready" if ready else "down")
        if state == "ready" and not ready:
            state = "down" if not base else "loading"
        try:
            prio = int(raw.get("priority") or 0)
        except (TypeError, ValueError):
            prio = 0
        return {"name": str(raw["name"]), "base_url": base, "api_key": raw.get("api_key") or None,
                "models": [str(m) for m in (raw.get("models") or []) if m],
                "ready": ready, "state": state, "kind": raw.get("kind") or "local",
                "priority": prio, "hint": raw.get("hint") or "", "port": raw.get("port"),
                "last_exit": raw.get("last_exit"), "query_model": raw.get("query_model") or None}

    async def snapshot(self) -> dict:
        snap = self._snap
        if snap is not None and time.monotonic() - self._snap_ts < SNAPSHOT_TTL:
            return snap
        return await run_in_threadpool(self._collect)

    @staticmethod
    def match(backends: list, model) -> list:
        m = _norm_model(model)
        if not m:
            return []
        hits = []
        for b in backends:
            names = {_norm_model(x) for x in b["models"]}
            name = _norm_model(b["name"])
            if m == name or m in names or (m.startswith(name + "/")):
                hits.append(b)
        return hits

    def default_backend(self, snap: dict):
        ready = [b for b in snap["backends"] if b["ready"]]
        if not ready:
            return None
        dp = snap.get("default_port")
        if dp:
            for b in ready:
                if b["kind"] == "local" and b.get("port") == dp:
                    return b
        return max(ready, key=lambda b: b["priority"])

    def pick(self, snap: dict, model):
        """-> (backend, waiting_on_name, error). Exactly one is set."""
        bs = snap["backends"]
        hits = self.match(bs, model)
        if hits:
            ready = [b for b in hits if b["ready"]]
            if ready:
                return max(ready, key=lambda b: b["priority"]), None, None
            loading = sorted([b for b in hits if b["state"] == "loading"], key=lambda b: -b["priority"])
            if loading:
                return None, loading[0]["name"], None
            return None, None, self._down_error(hits, model)
        b = self.default_backend(snap)
        if b:
            return b, None, None
        loading = sorted([b for b in bs if b["state"] == "loading"], key=lambda b: -b["priority"])
        if loading:
            return None, loading[0]["name"], None
        return None, None, self._down_error(bs, None)

    @staticmethod
    def _down_error(bs: list, model) -> dict:
        engines = [{"name": b["name"], "state": b["state"], "hint": b["hint"], "kind": b["kind"],
                    "last_exit": b.get("last_exit")} for b in bs]
        if model and bs:
            names = ", ".join(b["name"] for b in bs)
            msg = f"model {model!r} routes to {names}, which is down"
        else:
            msg = "no inference engine is running"
        how = "; ".join(f"{b['name']}: {b['hint']}" for b in bs if b.get("hint"))
        if how:
            msg += ". To start one: " + how
        return {"status": 503, "message": msg, "engines": engines, "code": "engine_down"}

    async def resolve(self, model, rec: dict, queue: bool = True):
        s = self.settings()
        deadline = time.monotonic() + (s["queue_timeout_s"] if queue else 0.0)
        t0 = time.monotonic()
        waited_for = None
        while True:
            snap = await self.snapshot()
            b, waiting_on, err = self.pick(snap, model)
            if b:
                if waited_for:
                    rec["queued_ms"] = round((time.monotonic() - t0) * 1000)
                return b, None
            if waiting_on and time.monotonic() < deadline:
                waited_for = waiting_on
                rec["queued_for"] = waiting_on
                self._phase(rec["id"], "queued", engine=waiting_on)
                await asyncio.sleep(QUEUE_POLL_S)
                continue
            if waiting_on:
                rec["queued_ms"] = round((time.monotonic() - t0) * 1000)
                return None, {"status": 503, "code": "engine_loading",
                              "message": f"engine {waiting_on!r} is still loading after "
                                         f"{s['queue_timeout_s']:g}s (proxy queue_timeout_s); retry shortly"}
            return None, err

    # ---------------------------------------------------------------- records
    def _phase(self, rid, phase, **kw):
        with self._lock:
            e = self.inflight.get(rid)
            if e is not None:
                e["phase"] = phase
                e.update(kw)

    def _begin(self, request: Request, model, body: bytes) -> dict:
        rid = uuid.uuid4().hex[:12]
        rec = {"id": rid, "ts": time.time(), "client": request.client.host if request.client else None,
               "method": request.method, "route": request.url.path, "model": model, "engine": None,
               "status": None, "stream": False, "error": None, "req_bytes": len(body)}
        with self._lock:
            self.inflight[rid] = {"id": rid, "ts": rec["ts"], "route": rec["route"], "model": model,
                                  "client": rec["client"], "engine": None, "phase": "routing"}
        return rec

    def _finish(self, rec: dict, t0: float):
        rec["duration_ms"] = round((time.monotonic() - t0) * 1000, 1)
        with self._lock:
            self.inflight.pop(rec["id"], None)
            if rec.pop("_passthrough", False):
                return   # /health and /props polls would drown the inspector
            self.records.append(rec)
            self.total += 1
            self._unsaved += 1
            due = self._unsaved >= PERSIST_EVERY
        if due:
            threading.Thread(target=self.persist, name="proxy-persist", daemon=True).start()

    def list_records(self, limit=100, engine=None, status=None, q=None) -> list:
        with self._lock:
            recs = list(self.records)
        out = []
        for r in reversed(recs):
            if engine and r.get("engine") != engine:
                continue
            st = r.get("status") or 0
            if status == "ok" and not (200 <= st < 400 and not r.get("error")):
                continue
            if status == "error" and (200 <= st < 400 and not r.get("error")):
                continue
            if q and q.casefold() not in " ".join(str(r.get(k) or "") for k in ("model", "route", "client", "error", "id")).casefold():
                continue
            row = {k: v for k, v in r.items() if k not in ("req_body", "resp_body")}
            row["has_body"] = bool(r.get("req_body") or r.get("resp_body"))
            out.append(row)
            if len(out) >= limit:
                break
        return out

    def get_record(self, rid: str):
        with self._lock:
            for r in self.records:
                if r["id"] == rid:
                    return dict(r)
        return None

    def clear(self):
        with self._lock:
            self.records.clear()
            self._unsaved = 0
        self.persist()

    def persist(self):
        if not self.store_path or not self.atomic_write:
            return
        with self._lock:
            recs = [{k: v for k, v in r.items() if k not in ("req_body", "resp_body")} for r in self.records]
            self._unsaved = 0
        try:
            self.atomic_write(self.store_path, json.dumps({"version": 1, "records": recs}), mode=0o600)
        except Exception as e:
            print(f"proxy: could not persist request log ({e!r})", flush=True)

    def _load(self):
        try:
            data = json.loads(self.store_path.read_text())
            recs = data.get("records") if isinstance(data, dict) else None
        except (OSError, ValueError):
            recs = None
        if isinstance(recs, list):
            with self._lock:
                self.records.clear()
                self.records.extend(r for r in recs[-RING_SIZE:] if isinstance(r, dict) and r.get("id"))

    # ---------------------------------------------------------------- forwarding
    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        c = self._clients.get(id(loop))
        if c is None or c.is_closed:
            c = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=1800.0, write=120.0, pool=None),
                                  limits=httpx.Limits(max_connections=200, max_keepalive_connections=20),
                                  follow_redirects=False)
            self._clients[id(loop)] = c
        return c

    async def close_client(self):
        loop = asyncio.get_running_loop()
        c = self._clients.pop(id(loop), None)
        if c is not None:
            await c.aclose()

    def check_key(self, request: Request) -> bool:
        key = self.settings()["require_key"]
        if not key:
            return True
        auth = request.headers.get("authorization") or ""
        got = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
        got = got or (request.headers.get("x-api-key") or "").strip()
        return bool(got) and secrets.compare_digest(got.encode(), key.encode())

    @staticmethod
    def _denied_message(request: Request) -> str:
        sent = request.headers.get("authorization") or request.headers.get("x-api-key")
        return ("The proxy refused this request: " + ("wrong proxy key" if sent else "missing proxy key")
                + ". Use the key from the panel's Proxy page.")

    @staticmethod
    def error_response(path: str, status: int, message: str, code: str = "proxy_error", extra=None):
        if path.startswith("/v1/messages"):
            body = {"type": "error", "error": {"type": "overloaded_error" if status == 503 else
                                               "authentication_error" if status == 401 else "api_error",
                                               "message": message}}
        else:
            body = {"error": {"message": message, "type": code, "code": status}}
        if extra:
            body["proxy"] = extra
        return JSONResponse(body, status_code=status)

    async def handle(self, request: Request):
        t0 = time.monotonic()
        path = request.url.path
        body = await request.body()
        model = None
        if body and request.method == "POST":
            try:
                j = json.loads(body)
                model = j.get("model") if isinstance(j, dict) else None
            except ValueError:
                model = None
        model = model or request.query_params.get("model")
        rec = self._begin(request, model, body)
        passthrough = path in PASSTHROUGH
        rec["_passthrough"] = passthrough
        s = self.settings()
        if s["capture_bodies"] and body:
            rec["req_body"] = _cut(body)
        if path not in ("/health",) and not self.check_key(request):
            rec.update(status=401, error="missing or wrong proxy key")
            self._finish(rec, t0)
            return self.error_response(path, 401, self._denied_message(request),
                                       "invalid_api_key")
        backend, err = await self.resolve(model, rec, queue=not passthrough)
        if backend is None:
            rec.update(status=err["status"], error=err["message"])
            self._finish(rec, t0)
            return self.error_response(path, err["status"], err["message"], err.get("code", "engine_down"),
                                       {"engines": err.get("engines")} if err.get("engines") else None)
        rec["engine"], rec["engine_kind"] = backend["name"], backend["kind"]
        self._phase(rec["id"], "forwarding", engine=backend["name"])
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP}
        headers["accept-encoding"] = "identity"
        client = self._client()

        async def send(b):
            h = dict(headers)
            if b.get("api_key"):
                h.update({"authorization": f"Bearer {b['api_key']}", "x-api-key": b["api_key"]})
            return await client.send(client.build_request(
                request.method, b["base_url"] + path, content=body if body else None, headers=h,
                params=list(request.query_params.multi_items())), stream=True)

        t_sent = time.monotonic()
        try:
            resp = await send(backend)
            if resp.status_code == 401:
                newer = await self._refreshed(backend)
                if newer:
                    await resp.aclose()
                    backend, t_sent = newer, time.monotonic()
                    resp = await send(backend)
        except httpx.HTTPError as e:
            self.invalidate()
            msg = f"engine {backend['name']!r} at {backend['base_url']} is unreachable: {type(e).__name__}: {e}"
            rec.update(status=502, error=msg)
            self._finish(rec, t0)
            return self.error_response(path, 502, msg, "engine_unreachable")
        if resp.status_code == 401:
            said = ""
            with contextlib.suppress(Exception):
                err = json.loads((await resp.aread())[:PARSE_CAP]).get("error")
                said = str(err.get("message") if isinstance(err, dict) else err or "")[:200]
            with contextlib.suppress(Exception):
                await resp.aclose()
            if backend.get("api_key"):
                said = said.replace(backend["api_key"], "***")
            msg = self._refused_message(backend, said)
            rec.update(status=401, error=msg[:500])
            self._finish(rec, t0)
            out = self.error_response(path, 401, msg, "engine_auth_error")
            out.headers["x-proxy-engine"] = backend["name"]
            return out
        ctype = resp.headers.get("content-type", "")
        sse = "text/event-stream" in ctype
        rec["stream"] = sse
        rec["status"] = resp.status_code
        meter = _Meter(sse, t_sent, s["capture_bodies"])
        out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in _RESP_DROP}
        out_headers["x-proxy-engine"] = backend["name"]
        out_headers["x-proxy-request-id"] = rec["id"]
        self._phase(rec["id"], "streaming" if sse else "waiting")

        async def gen():
            try:
                async for chunk in resp.aiter_bytes():
                    meter.feed(chunk, time.monotonic())
                    yield chunk
            except (asyncio.CancelledError, GeneratorExit):
                rec["error"] = rec.get("error") or "client disconnected"
                raise
            except httpx.HTTPError as e:
                rec["error"] = f"upstream stream error: {type(e).__name__}: {e}"
            finally:
                # record first: awaiting aclose() during a cancellation may raise again
                try:
                    meter.finish()
                    rec.update(_stats(meter))
                    rec["resp_bytes"] = meter.nbytes
                    if resp.status_code >= 400 and not rec.get("error"):
                        rec["error"] = (meter.error or f"HTTP {resp.status_code}")[:500]
                    elif meter.error and not rec.get("error"):
                        rec["error"] = meter.error[:500]
                    if s["capture_bodies"]:
                        rec["resp_body"] = _cut(bytes(meter.cap))
                finally:
                    self._finish(rec, t0)
                    with contextlib.suppress(Exception):
                        await resp.aclose()

        return StreamingResponse(gen(), status_code=resp.status_code, headers=out_headers)

    async def models(self, request: Request):
        if not self.check_key(request):
            return self.error_response("/v1/models", 401, self._denied_message(request), "invalid_api_key")
        snap = await self.snapshot()
        ready = sorted([b for b in snap["backends"] if b["ready"]], key=lambda b: -b["priority"])
        client = self._client()

        async def one(b):
            h = {"authorization": f"Bearer {b['api_key']}"} if b.get("api_key") else {}
            try:
                r = await client.get(b["base_url"] + "/v1/models", headers=h, timeout=3.0)
                if r.status_code == 200:
                    data = (r.json() or {}).get("data") or []
                    return b, [d for d in data if isinstance(d, dict) and d.get("id")]
            except Exception:
                pass
            return b, []

        seen, data = set(), []
        for b, items in await asyncio.gather(*(one(b) for b in ready)):
            if not items:
                items = [{"id": m, "object": "model", "created": int(time.time()), "owned_by": b["name"]}
                         for m in (b["models"] or [b["name"]])]
            for d in items:
                if d["id"] in seen:
                    continue
                seen.add(d["id"])
                d = dict(d)
                d.setdefault("object", "model")
                d.setdefault("owned_by", b["name"])
                d["engine"] = b["name"]
                data.append(d)
        return JSONResponse({"object": "list", "data": data})

    # ---------------------------------------------------------------- queue view
    async def queue(self) -> dict:
        snap = await self.snapshot()
        live = [b for b in snap["backends"] if b["state"] in ("ready", "loading") and b["base_url"]]
        async with httpx.AsyncClient(timeout=2.5) as client:
            async def one(b):
                h = {"authorization": f"Bearer {b['api_key']}"} if b.get("api_key") else {}
                # a llama-server router answers GET /slots and /metrics only with ?model=
                q = {"model": b["query_model"]} if b.get("query_model") else None
                row = {"name": b["name"], "kind": b["kind"], "state": b["state"], "base_url": b["base_url"],
                       "slots": None, "slots_error": None, "metrics": None, "metrics_error": None}
                try:
                    r = await client.get(b["base_url"] + "/slots", headers=h, params=q)
                    j = r.json() if r.status_code == 200 else None
                    if isinstance(j, list):
                        row["slots"] = [_slot_summary(x) for x in j if isinstance(x, dict)]
                    else:
                        row["slots_error"] = f"HTTP {r.status_code}" + (" (started with --no-slots?)" if r.status_code in (404, 501) else "")
                except Exception as e:
                    row["slots_error"] = type(e).__name__
                try:
                    r = await client.get(b["base_url"] + "/metrics", headers=h, params=q)
                    if r.status_code == 200:
                        row["metrics"] = parse_metrics(r.text)
                    else:
                        row["metrics_error"] = f"HTTP {r.status_code}" + (" (start the engine with --metrics)" if r.status_code in (404, 501) else "")
                except Exception as e:
                    row["metrics_error"] = type(e).__name__
                return row
            engines = list(await asyncio.gather(*(one(b) for b in live)))
        now = time.time()
        with self._lock:
            infl = [dict(e, age_s=round(now - e["ts"], 1)) for e in self.inflight.values()]
        return {"engines": engines,
                "proxy": {"in_flight": [e for e in infl if e["phase"] != "queued"],
                          "queued": [e for e in infl if e["phase"] == "queued"]}}

    async def apply_template(self, rid: str) -> dict:
        r = self.get_record(rid)
        if not r:
            raise HTTPException(404, "no such request")
        if not r.get("req_body"):
            return {"supported": False, "detail": "request body was not captured (turn on body capture)"}
        try:
            body = json.loads(r["req_body"])
        except ValueError:
            return {"supported": False, "detail": "captured request body is truncated or not JSON"}
        msgs = body.get("messages") if isinstance(body, dict) else None
        if not isinstance(msgs, list):
            return {"supported": False, "detail": "request has no chat messages"}
        snap = await self.snapshot()
        b = next((x for x in snap["backends"] if x["name"] == r.get("engine") and x["ready"]), None)
        if not b:
            return {"supported": False, "detail": f"engine {r.get('engine')!r} is not running now"}
        payload = {"messages": msgs}
        for k in ("tools", "chat_template_kwargs", "reasoning_format"):
            if isinstance(body, dict) and k in body:
                payload[k] = body[k]
        h = {"authorization": f"Bearer {b['api_key']}"} if b.get("api_key") else {}
        try:
            async with httpx.AsyncClient(timeout=10) as c:
                resp = await c.post(b["base_url"] + "/apply-template", json=payload, headers=h)
        except httpx.HTTPError as e:
            return {"supported": False, "detail": f"{type(e).__name__}: {e}"}
        if resp.status_code != 200:
            return {"supported": False, "detail": f"/apply-template returned HTTP {resp.status_code}"}
        try:
            return {"supported": True, "engine": b["name"], "prompt": (resp.json() or {}).get("prompt", "")}
        except ValueError:
            return {"supported": False, "detail": "/apply-template returned non-JSON"}

    # ---------------------------------------------------------------- lifecycle
    def _desired(self, s=None):
        s = s or self.settings()
        return (s["enabled"], s["bind"], s["port"])

    def start(self) -> bool:
        """Start the listener if enabled. Never raises: a taken port is logged and kept in
        self.error for /api/proxy/status."""
        import uvicorn
        with self._life:
            s = self.settings()
            self._attempted = self._desired(s)
            if self._thread and self._thread.is_alive():
                return True
            self.error, self.listening = None, None
            if not s["enabled"]:
                return False
            host, port = s["bind"], s["port"]
            if self.panel_port and int(self.panel_port) == port:
                self.error = f"proxy port {port} is the panel's own port; pick another"
                print("proxy: " + self.error, flush=True)
                return False
            try:
                fam = socket.AF_INET6 if ":" in host else socket.AF_INET
                with socket.socket(fam, socket.SOCK_STREAM) as probe:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    probe.bind((host, port))
            except OSError as e:
                self.error = f"cannot listen on {host}:{port}: {e.strerror or e}"
                print("proxy: " + self.error, flush=True)
                return False
            cfg = uvicorn.Config(self.app, host=host, port=port, log_level="warning", access_log=False,
                                 lifespan="on", timeout_graceful_shutdown=3)
            server = uvicorn.Server(cfg)
            box: dict = {}

            def run():
                try:
                    server.run()
                except BaseException as e:   # uvicorn sys.exit()s when bind fails
                    box["err"] = e
            th = threading.Thread(target=run, name="proxy-uvicorn", daemon=True)
            th.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and th.is_alive() and not server.started:
                time.sleep(0.02)
            if not server.started:
                server.should_exit = True
                th.join(2)
                self.error = f"proxy failed to start on {host}:{port}" + (f" ({box['err']!r})" if box.get("err") else "")
                print("proxy: " + self.error, flush=True)
                return False
            self._server, self._thread = server, th
            self.listening, self.started_at = (host, port), time.time()
            print(f"proxy: listening on http://{host}:{port}/v1", flush=True)
            return True

    def stop(self):
        with self._life:
            srv, th = self._server, self._thread
            self._server = self._thread = None
            self.listening = None
            if srv is not None:
                srv.should_exit = True
            if th is not None:
                th.join(6)

    def restart(self) -> bool:
        with self._life:
            self.stop()
            return self.start()

    def ensure(self):
        """Restart when the effective config (enabled/bind/port) changed since the last
        attempt, e.g. bind_host edited in Settings."""
        if self._desired() != self._attempted:
            threading.Thread(target=self.restart, name="proxy-restart", daemon=True).start()

    def startup(self):
        threading.Thread(target=self.start, name="proxy-start", daemon=True).start()

    def shutdown(self):
        self.stop()
        self.persist()

    def status(self) -> dict:
        s = self.settings()
        running = bool(self._thread and self._thread.is_alive() and self.listening)
        with self._lock:
            # a response whose body was never iterated (client gone before the first byte)
            # never runs its finally; drop such entries once they outlive the read timeout
            cutoff = time.time() - 1900
            for rid in [k for k, e in self.inflight.items() if e["ts"] < cutoff]:
                self.inflight.pop(rid, None)
            infl = list(self.inflight.values())
        key = s["require_key"]
        return {"enabled": s["enabled"], "running": running, "port": s["port"], "bind": s["bind"],
                "base_url": self.base_url(s) + "/v1", "anthropic_base_url": self.base_url(s),
                "error": self.error, "key_set": bool(key),
                "key_masked": (key[:4] + "…" + key[-4:]) if len(key) > 10 else ("set" if key else ""),
                "exposed_without_key": running and not key and not _is_loopback(s["bind"]),
                "queue_timeout_s": s["queue_timeout_s"], "capture_bodies": s["capture_bodies"],
                "started_at": self.started_at if running else None,
                "in_flight": sum(1 for e in infl if e["phase"] != "queued"),
                "queued": sum(1 for e in infl if e["phase"] == "queued"),
                "total": self.total, "logged": len(self.records)}

    def agent_target(self):
        """(base, key) a coding agent on this host should use, or None if not listening."""
        st = self.status()
        if not st["running"]:
            return None
        return self.base_url(), self.settings()["require_key"]

    def update_settings(self, patch: dict) -> dict:
        cfg = self.get_cfg()
        cur = cfg.get("proxy") if isinstance(cfg.get("proxy"), dict) else {}
        new = dict(cur)
        if "enabled" in patch and patch["enabled"] is not None:
            new["enabled"] = bool(patch["enabled"])
        if patch.get("port") is not None:
            try:
                p = int(patch["port"])
            except (TypeError, ValueError):
                raise HTTPException(400, "port must be a number")
            if not 1024 <= p <= 65535:
                raise HTTPException(400, "port must be 1024-65535")
            if self.panel_port and p == int(self.panel_port):
                raise HTTPException(400, "that is the panel's own port")
            new["port"] = p
        if patch.get("bind") is not None:
            b = str(patch["bind"]).strip()
            if b and b != "localhost":
                try:
                    ipaddress.ip_address(b)
                except ValueError:
                    raise HTTPException(400, "bind must be an IP address (or empty for 127.0.0.1, this machine only)")
            new["bind"] = b
        if patch.get("require_key") is not None:
            k = str(patch["require_key"]).strip()
            if len(k) > 256 or any(c.isspace() for c in k):
                raise HTTPException(400, "key must be at most 256 characters with no spaces")
            new["require_key"] = k
        if patch.get("regenerate_key"):
            new["require_key"] = secrets.token_urlsafe(24)
        if patch.get("queue_timeout_s") is not None:
            try:
                q = float(patch["queue_timeout_s"])
            except (TypeError, ValueError):
                raise HTTPException(400, "queue_timeout_s must be a number")
            if not 0 <= q <= 3600:
                raise HTTPException(400, "queue_timeout_s must be 0-3600")
            new["queue_timeout_s"] = q
        if patch.get("capture_bodies") is not None:
            new["capture_bodies"] = bool(patch["capture_bodies"])
        cfg["proxy"] = new
        self.invalidate()            # what the proxy may add to a request depends on these settings
        if self.save_cfg:
            self.save_cfg()
        return new


def build_proxy_app(svc: ProxyService) -> Starlette:
    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        await svc.close_client()

    async def handle(request):
        return await svc.handle(request)

    async def models(request):
        return await svc.models(request)

    routes = [Route("/v1/models", models, methods=["GET"])]
    routes += [Route(p, handle, methods=["POST"]) for p in V1_ROUTES]
    routes += [Route(p, handle, methods=["GET"]) for p in PASSTHROUGH]
    return Starlette(routes=routes, lifespan=lifespan)


PROXY = ProxyService()


def register_backend_provider(fn):
    """F4 hook: add a provider of backends (see the module docstring for the dict shape)."""
    return PROXY.register_backend_provider(fn)


def unregister_backend_provider(fn):
    PROXY.unregister_backend_provider(fn)


# ---------------------------------------------------------------- panel API
router = APIRouter(prefix="/api/proxy")


@router.get("/status")
async def api_proxy_status():
    PROXY.ensure()
    st = PROXY.status()
    snap = await PROXY.snapshot()
    d = PROXY.default_backend(snap)
    st["default_engine"] = d["name"] if d else None
    st["backends"] = [{k: v for k, v in b.items() if k != "api_key"} | {"key_set": bool(b.get("api_key"))}
                      for b in snap["backends"]]
    return st


@router.get("/config")
def api_proxy_config():
    s = PROXY.settings()
    raw = (PROXY.get_cfg() or {}).get("proxy") or {}
    return dict(s, bind_raw=str(raw.get("bind") or "") if isinstance(raw, dict) else "",
                bind_default=str(PROXY.bind_default() or ""))


@router.post("/config")
async def api_proxy_config_set(request: Request):
    try:
        patch = await request.json()
    except ValueError:
        raise HTTPException(400, "JSON body required")
    if not isinstance(patch, dict):
        raise HTTPException(400, "JSON object required")
    PROXY.update_settings(patch)
    await run_in_threadpool(PROXY.restart)
    return PROXY.status()


@router.get("/requests")
def api_proxy_requests(limit: int = 100, engine: str | None = None, status: str | None = None, q: str | None = None):
    limit = max(1, min(RING_SIZE, int(limit or 100)))
    return {"requests": PROXY.list_records(limit, engine or None, status or None, q or None),
            "total": len(PROXY.records)}


@router.get("/requests/{rid}")
def api_proxy_request(rid: str):
    r = PROXY.get_record(rid)
    if not r:
        raise HTTPException(404, "no such request (the log keeps the last %d)" % RING_SIZE)
    return r


@router.get("/requests/{rid}/template")
async def api_proxy_request_template(rid: str):
    return await PROXY.apply_template(rid)


@router.delete("/requests")
def api_proxy_requests_clear():
    PROXY.clear()
    return {"cleared": True}


@router.get("/queue")
async def api_proxy_queue():
    return await PROXY.queue()
