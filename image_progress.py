"""Live progress and latent previews from a ComfyUI server's websocket (Images tab).

ComfyUI only reports sampler steps and previews over `/ws`, to the `client_id` that queued
the prompt. One Watcher per server keeps a socket open while the panel has jobs there,
submits under its client id and records, per prompt id: sampler step/max, the executing node,
how many nodes have finished, and the newest preview image.

Needs the `websockets` package (sync client). Without it, `available()` is False and the
Images tab falls back to elapsed time; nothing else changes.

Wire format (server.py / protocol.py):
  text   {"type": "execution_start"|"executing"|"progress"|"progress_state"|"execution_cached"|
          "executed"|"execution_success"|"execution_error"|"execution_interrupted", "data": {...}}
  binary 4-byte big-endian event type, then
         1 PREVIEW_IMAGE                  4-byte image type (1 jpeg, 2 png) + image bytes
         4 PREVIEW_IMAGE_WITH_METADATA    4-byte metadata length + JSON {prompt_id, image_type, ...}
                                          + image bytes (sent once the client announces
                                          feature flag supports_preview_metadata)
"""
from __future__ import annotations

import json
import struct
import threading
import time
import uuid
from urllib.parse import urlsplit, urlunsplit

try:
    from websockets.sync.client import connect as _ws_connect
except ImportError:   # optional dependency
    _ws_connect = None

IDLE_STOP_S = 120.0          # close the socket this long after the last tracked job finished
KEEP_DONE_S = 600.0          # forget finished jobs after this
MAX_PREVIEW = 4 * 1024 * 1024
MAX_JOBS = 200
BIN_PREVIEW, BIN_PREVIEW_META = 1, 4
DONE_EVENTS = ("execution_success", "execution_error", "execution_interrupted")
FEATURE_FLAGS = json.dumps({"type": "feature_flags", "data": {"supports_preview_metadata": True}})


def available() -> bool:
    return _ws_connect is not None


def ws_url(base_url: str, client_id: str) -> str:
    p = urlsplit(base_url)
    scheme = "wss" if p.scheme == "https" else "ws"
    return urlunsplit((scheme, p.netloc, p.path.rstrip("/") + "/ws", f"clientId={client_id}", ""))


class Watcher:
    def __init__(self, base_url: str, client_id: str | None = None, connect=None):
        self.base_url = base_url
        self.client_id = client_id or "inference-console-" + uuid.uuid4().hex[:12]
        self._connect = connect or _ws_connect
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._current: str | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.connected = threading.Event()
        self.error: str | None = None
        self._idle_since = time.monotonic()

    # ------------------------------------------------------------ lifecycle
    def ensure(self, wait: float = 3.0) -> bool:
        """Start the socket thread if needed and wait until it is connected."""
        if self._connect is None:
            return False
        with self._lock:
            self._idle_since = time.monotonic()
            if self._thread is None or not self._thread.is_alive():
                self._stop.clear()
                self._thread = threading.Thread(target=self._run, daemon=True, name="comfy-ws")
                self._thread.start()
        return self.connected.wait(wait)

    def stop(self):
        self._stop.set()

    def _busy(self) -> bool:
        with self._lock:
            return any(not j["finished"] for j in self._jobs.values())

    def _should_idle_out(self) -> bool:
        if self._busy():
            self._idle_since = time.monotonic()
            return False
        return time.monotonic() - self._idle_since > IDLE_STOP_S

    def _run(self):
        connect = self._connect
        if connect is None:
            return
        backoff = 1.0
        while not self._stop.is_set() and not self._should_idle_out():
            try:
                with connect(ws_url(self.base_url, self.client_id), open_timeout=5,
                                   max_size=None, ping_interval=20, ping_timeout=20) as ws:
                    ws.send(FEATURE_FLAGS)
                    self.connected.set()
                    self.error = None
                    backoff = 1.0
                    while not self._stop.is_set():
                        try:
                            msg = ws.recv(timeout=2)
                        except TimeoutError:
                            if self._should_idle_out():
                                return
                            continue
                        self.handle(msg)
            except Exception as e:   # connection refused, closed, protocol error: retry while busy
                self.error = f"{type(e).__name__}: {e}"[:200]
            finally:
                self.connected.clear()
            self._stop.wait(backoff)
            backoff = min(30.0, backoff * 2)

    # ------------------------------------------------------------ state
    def track(self, prompt_id: str, prompt: dict):
        with self._lock:
            self._idle_since = time.monotonic()
            self._prune()
            self._jobs[prompt_id] = {
                "classes": {str(k): v.get("class_type") for k, v in prompt.items() if isinstance(v, dict)},
                "total": len(prompt), "done": set(), "step": 0, "steps": 0, "node": None,
                "preview": None, "mime": None, "seq": 0, "started": None, "finished": None,
                "seen": None}

    def _prune(self):
        now = time.monotonic()
        for pid in [p for p, j in self._jobs.items() if j["finished"] and now - j["finished"] > KEEP_DONE_S]:
            del self._jobs[pid]
        while len(self._jobs) > MAX_JOBS:
            del self._jobs[next(iter(self._jobs))]

    def snapshot(self, prompt_id: str) -> dict | None:
        with self._lock:
            j = self._jobs.get(prompt_id)
            if j is None:
                return None
            node = j["node"]
            return {"step": j["step"], "steps": j["steps"], "node": node,
                    "node_class": j["classes"].get(str(node)) if node is not None else None,
                    "nodes_done": len(j["done"]), "nodes_total": j["total"],
                    "preview_seq": j["seq"], "live": self.connected.is_set(),
                    "started": j["started"] is not None, "finished": j["finished"] is not None,
                    "seen_s": None if j["seen"] is None else round(time.monotonic() - j["seen"], 1)}

    def preview(self, prompt_id: str) -> tuple[bytes, str] | None:
        with self._lock:
            j = self._jobs.get(prompt_id)
            if not j or j["preview"] is None:
                return None
            return j["preview"], j["mime"] or "image/jpeg"

    # ------------------------------------------------------------ messages
    def handle(self, msg):
        if isinstance(msg, (bytes, bytearray)):
            self._handle_binary(bytes(msg))
            return
        try:
            d = json.loads(msg)
        except (ValueError, TypeError):
            return
        if not isinstance(d, dict):
            return
        t, data = d.get("type"), d.get("data") or {}
        if not isinstance(data, dict):
            return
        pid = data.get("prompt_id")
        with self._lock:
            j = self._jobs.get(pid) if pid else None
            if j is not None:
                j["seen"] = time.monotonic()
            if t == "execution_start" and j is not None:
                self._current = pid
                j["started"] = time.monotonic()
            elif t == "execution_cached" and j is not None:
                j["done"].update(str(n) for n in data.get("nodes") or [])
            elif t == "executing" and j is not None:
                node = data.get("display_node") or data.get("node")
                if node is None:          # legacy end-of-prompt marker
                    j["finished"] = j["finished"] or time.monotonic()
                else:
                    if j["node"] is not None and str(j["node"]) != str(node):
                        j["done"].add(str(j["node"]))
                    j["node"], j["step"], j["steps"] = node, 0, 0
                    self._current = pid
            elif t == "progress" and j is not None:
                j["step"], j["steps"] = int(data.get("value") or 0), int(data.get("max") or 0)
                if data.get("node") is not None:
                    j["node"] = data["node"]
            elif t == "progress_state" and j is not None:
                for nid, st in (data.get("nodes") or {}).items():
                    if isinstance(st, dict) and st.get("state") == "finished":
                        j["done"].add(str(st.get("display_node_id") or nid))
            elif t == "executed" and j is not None:
                node = data.get("display_node") or data.get("node")
                if node is not None:
                    j["done"].add(str(node))
            elif t in DONE_EVENTS and j is not None:
                j["finished"] = time.monotonic()
                if self._current == pid:
                    self._current = None

    def _handle_binary(self, buf: bytes):
        if len(buf) < 8:
            return
        event = struct.unpack(">I", buf[:4])[0]
        if event == BIN_PREVIEW_META:
            mlen = struct.unpack(">I", buf[4:8])[0]
            if mlen > 65536 or len(buf) < 8 + mlen:
                return
            try:
                meta = json.loads(buf[8:8 + mlen])
            except ValueError:
                return
            pid, mime, img = meta.get("prompt_id"), meta.get("image_type") or "image/jpeg", buf[8 + mlen:]
        elif event == BIN_PREVIEW:
            kind = struct.unpack(">I", buf[4:8])[0]
            pid, mime, img = self._current, "image/png" if kind == 2 else "image/jpeg", buf[8:]
        else:
            return
        if not img or len(img) > MAX_PREVIEW or mime not in ("image/jpeg", "image/png", "image/webp"):
            return
        with self._lock:
            j = self._jobs.get(pid) if pid else None
            if j is not None and not j["finished"]:
                j["preview"], j["mime"] = img, mime
                j["seq"] += 1
