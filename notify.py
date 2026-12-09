"""Outbound notifications for the Inference Console: Telegram, ntfy and a generic webhook.

    notify.send(event, title, body)

is fire-and-forget: it returns at once, delivers on a daemon thread with a 5 s timeout per
backend, logs failures and never raises. Each event type is rate-limited to one message
per 30 s. Configuration lives in CFG["notify"] (defaults are applied at read time):

    {"telegram": {"bot_token", "chat_id", "enabled"},
     "ntfy":     {"url", "topic", "enabled"},
     "webhook":  {"url", "enabled"},
     "events":   [download_done, download_failed, tune_done, tune_failed, eval_done,
                  thermal_level, engine_crash, regression]}

The panel binds this module once with bind(get_cfg, save_cfg, log) and mounts `router`.
"""
from __future__ import annotations

import copy
import socket
import threading
import time
from typing import Any, Callable

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

EVENTS = ["download_done", "download_failed", "tune_done", "tune_failed", "eval_done",
          "thermal_level", "engine_crash", "regression"]
BACKENDS = ("telegram", "ntfy", "webhook")
DEFAULTS: dict[str, Any] = {
    "telegram": {"bot_token": "", "chat_id": "", "enabled": False},
    "ntfy": {"url": "https://ntfy.sh", "topic": "", "enabled": False},
    "webhook": {"url": "", "enabled": False},
    "events": list(EVENTS),
}
# Fields that carry a credential: a Telegram bot token, an ntfy topic (on a public server
# the topic name is the only access control) and a webhook URL (Slack/Discord embed a token).
SECRET_FIELDS = {("telegram", "bot_token"), ("ntfy", "topic"), ("webhook", "url")}
TIMEOUT_S = 5.0
RATE_LIMIT_S = 30.0
TELEGRAM_API = "https://api.telegram.org"


def _mask(val: str) -> str:
    val = str(val or "")
    if not val:
        return ""
    if len(val) < 10:
        return "•" * len(val)
    return val[:4] + "…" + val[-4:]


class Notifier:
    def __init__(self, get_cfg: Callable[[], dict] | None = None,
                 save_cfg: Callable[[], None] | None = None,
                 log: Callable[[str], None] | None = None):
        self._get_cfg = get_cfg or (lambda: {})
        self._save_cfg = save_cfg or (lambda: None)
        self._log = log or (lambda m: None)
        self._last_sent: dict[str, float] = {}
        self._rl_lock = threading.Lock()
        self.post: Callable[..., Any] = httpx.post   # tests swap this for a recorder
        self.sync = False                            # tests: deliver on the calling thread
        self.history: list[dict] = []                # last few deliveries, for the UI

    # ------------------------------------------------------------ config
    def bind(self, get_cfg, save_cfg=None, log=None):
        self._get_cfg = get_cfg
        if save_cfg is not None:
            self._save_cfg = save_cfg
        if log is not None:
            self._log = log

    def _root(self) -> dict:
        cfg = self._get_cfg()
        return cfg if isinstance(cfg, dict) else {}

    def config(self) -> dict:
        """CFG["notify"] merged over the defaults (never mutates CFG)."""
        raw = self._root().get("notify")
        raw = raw if isinstance(raw, dict) else {}
        out = copy.deepcopy(DEFAULTS)
        for b in BACKENDS:
            if isinstance(raw.get(b), dict):
                out[b].update({k: v for k, v in raw[b].items() if k in out[b]})
        if isinstance(raw.get("events"), list):
            out["events"] = [e for e in raw["events"] if e in EVENTS]
        return out

    def public_config(self) -> dict:
        c = self.config()
        for b, f in SECRET_FIELDS:
            v = c[b].get(f) or ""
            c[b][f + "_set"] = bool(v)
            c[b][f] = _mask(v)
        c["all_events"] = list(EVENTS)
        c["history"] = list(self.history[:10])
        return c

    def update(self, patch: dict) -> dict:
        """Apply a partial config. A secret sent back masked (or as "__keep__") keeps the
        stored value; "clear" empties it."""
        cur = self.config()
        for b in BACKENDS:
            p = patch.get(b)
            if not isinstance(p, dict):
                continue
            for k, v in p.items():
                if k not in cur[b]:
                    continue
                if k == "enabled":
                    cur[b][k] = bool(v)
                    continue
                v = str(v if v is not None else "").strip()
                if (b, k) in SECRET_FIELDS:
                    if v in ("__keep__",) or (v and v == _mask(cur[b][k])):
                        continue
                    if v == "clear":
                        v = ""
                cur[b][k] = v
        if isinstance(patch.get("events"), list):
            cur["events"] = [e for e in EVENTS if e in patch["events"]]
        u = cur["ntfy"]["url"]
        if u and not u.startswith(("http://", "https://")):
            raise ValueError("ntfy url must start with http:// or https://")
        w = cur["webhook"]["url"]
        if w and not w.startswith(("http://", "https://")):
            raise ValueError("webhook url must start with http:// or https://")
        self._root()["notify"] = cur
        self._save_cfg()
        return self.public_config()

    # ------------------------------------------------------------ delivery
    def _rate_ok(self, event: str) -> bool:
        now = time.monotonic()
        with self._rl_lock:
            last = self._last_sent.get(event)
            if last is not None and now - last < RATE_LIMIT_S:
                return False
            self._last_sent[event] = now
            return True

    def _deliver_one(self, backend: str, c: dict, event: str, title: str, body: str) -> dict:
        try:
            if backend == "telegram":
                tok, chat = c["telegram"]["bot_token"], c["telegram"]["chat_id"]
                if not tok or not chat:
                    return {"backend": backend, "ok": False, "error": "bot_token and chat_id are required"}
                r = self.post(f"{TELEGRAM_API}/bot{tok}/sendMessage",
                              json={"chat_id": chat, "text": f"{title}\n{body}".strip(),
                                    "disable_web_page_preview": True},
                              timeout=TIMEOUT_S)
            elif backend == "ntfy":
                url, topic = c["ntfy"]["url"].rstrip("/"), c["ntfy"]["topic"].strip("/")
                if not url or not topic:
                    return {"backend": backend, "ok": False, "error": "url and topic are required"}
                # Header values must be latin-1; titles are ours, so ASCII-fold just in case.
                hdr_title = title.encode("ascii", "replace").decode()[:200]
                r = self.post(f"{url}/{topic}", content=(body or title).encode(),
                              headers={"Title": hdr_title, "Tags": event},
                              timeout=TIMEOUT_S)
            else:
                url = c["webhook"]["url"]
                if not url:
                    return {"backend": backend, "ok": False, "error": "url is required"}
                r = self.post(url, json={"event": event, "title": title, "body": body,
                                         "ts": time.time(), "host": socket.gethostname(),
                                         "source": "inference-console"},
                              timeout=TIMEOUT_S)
            code = getattr(r, "status_code", 0)
            ok = 200 <= int(code or 0) < 300
            out = {"backend": backend, "ok": ok, "status": code}
            if not ok:
                out["error"] = f"HTTP {code}"
            return out
        except Exception as e:   # never raise into the caller
            return {"backend": backend, "ok": False, "error": f"{type(e).__name__}: {e}"[:200]}

    def deliver(self, event: str, title: str, body: str, backends: list[str] | None = None) -> list[dict]:
        """Synchronous delivery to every enabled backend (or the named ones). Never raises."""
        try:
            c = self.config()
            names = backends or [b for b in BACKENDS if c[b].get("enabled")]
            res = [self._deliver_one(b, c, event, title, body) for b in names if b in BACKENDS]
        except Exception as e:
            res = [{"backend": "?", "ok": False, "error": str(e)[:200]}]
        for r in res:
            if not r.get("ok"):
                # the error text never contains the token: URLs are not echoed
                self._log(f"notify: {r.get('backend')} failed for {event}: {r.get('error')}")
        self.history.insert(0, {"ts": time.time(), "event": event, "title": title,
                                "results": [{k: v for k, v in r.items()} for r in res]})
        del self.history[20:]
        return res

    def send(self, event: str, title: str, body: str = "") -> dict:
        """Fire-and-forget. Returns {queued: bool, reason?} and never raises."""
        try:
            c = self.config()
            if event not in c["events"]:
                return {"queued": False, "reason": "event disabled"}
            if not any(c[b].get("enabled") for b in BACKENDS):
                return {"queued": False, "reason": "no backend enabled"}
            if not self._rate_ok(event):
                return {"queued": False, "reason": "rate limited"}
            if self.sync:
                self.deliver(event, title, body)
            else:
                threading.Thread(target=self.deliver, args=(event, title, body),
                                 daemon=True, name=f"notify-{event}").start()
            return {"queued": True}
        except Exception as e:
            try:
                self._log(f"notify: send({event}) failed: {e}")
            except Exception:
                pass
            return {"queued": False, "reason": "error"}


NOTIFIER = Notifier()


def bind(get_cfg, save_cfg=None, log=None):
    NOTIFIER.bind(get_cfg, save_cfg, log)


def send(event: str, title: str, body: str = "") -> dict:
    return NOTIFIER.send(event, title, body)


# ---------------------------------------------------------------- api
router = APIRouter()


class NotifyConfigBody(BaseModel):
    telegram: dict | None = None
    ntfy: dict | None = None
    webhook: dict | None = None
    events: list[str] | None = None


class NotifyTestBody(BaseModel):
    backend: str = ""     # "" = every enabled backend


@router.get("/api/notify")
def api_notify_get():
    return NOTIFIER.public_config()


@router.post("/api/notify")
def api_notify_set(b: NotifyConfigBody):
    try:
        return NOTIFIER.update(b.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/api/notify/test")
def api_notify_test(b: NotifyTestBody):
    """Send a test message now (bypasses the event filter and rate limit) and report
    each backend's result. Testing a disabled backend by name is allowed."""
    if b.backend and b.backend not in BACKENDS:
        raise HTTPException(400, f"unknown backend: {b.backend}")
    c = NOTIFIER.config()
    names = [b.backend] if b.backend else [x for x in BACKENDS if c[x].get("enabled")]
    if not names:
        raise HTTPException(400, "no backend enabled: enable one or test it by name")
    res = NOTIFIER.deliver("test", "Inference Console test",
                           f"Test notification from {socket.gethostname()}", backends=names)
    return {"ok": all(r.get("ok") for r in res), "results": res}
