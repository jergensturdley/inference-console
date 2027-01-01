#!/usr/bin/env python3
"""F2: stable /v1 proxy, request inspector and queue view (proxy.py).

No real engines: a tiny threaded HTTP server plays llama-server (SSE with `timings`,
/slots, /metrics, /apply-template) and backends are supplied through the same
register_backend_provider() contract F4 uses.

    python3 -m pytest tests/test_feat_proxy.py
"""
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-proxy-")
if "panel" not in sys.modules:
    os.environ["HOME"] = HOME_TMP      # must be set before panel is imported
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
import proxy  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


# ---------------------------------------------------------------- stub engine
TIMINGS = {"cache_n": 236, "prompt_n": 12, "prompt_ms": 30.9, "prompt_per_second": 388.4,
           "predicted_n": 3, "predicted_ms": 60.0, "predicted_per_second": 50.0,
           "draft_n": 8, "draft_n_accepted": 6}


class Engine:
    def __init__(self, name="stub"):
        self.name = name
        self.seen = []
        self.need = None          # the API key it insists on
        eng = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                eng.seen.append(("GET", self.path, {k.lower(): v for k, v in self.headers.items()}))
                if self.path == "/v1/models":
                    return self._json({"object": "list", "data": [{"id": eng.name + "-model"}]})
                if self.path == "/health":
                    return self._json({"status": "ok"})
                if self.path.startswith("/props"):
                    return self._json({"default_generation_settings": {"n_ctx": 4096}, "q": self.path})
                if self.path == "/slots":
                    return self._json([{"id": 0, "n_ctx": 4096, "is_processing": True, "id_task": 7,
                                        "next_token": [{"n_decoded": 5, "n_remain": -1}]},
                                       {"id": 1, "n_ctx": 4096, "is_processing": False}])
                if self.path == "/metrics":
                    b = ("# HELP x\nllamacpp:requests_processing 1\nllamacpp:requests_deferred 2\n"
                         "llamacpp:spec_decode_num_draft_tokens_total 100\n"
                         "llamacpp:spec_decode_num_accepted_tokens_total 75\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    return self.wfile.write(b)
                self._json({"error": "nope"}, 404)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                eng.seen.append(("POST", self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                if eng.need and self.headers.get("Authorization") != "Bearer " + eng.need:
                    return self._json({"error": {"message": "missing or wrong API key"}}, 401)
                if self.path == "/apply-template":
                    return self._json({"prompt": "<|user|>" + body["messages"][0]["content"]})
                if self.path == "/v1/embeddings":
                    return self._json({"data": [{"embedding": [0.1]}], "usage": {"prompt_tokens": 4, "total_tokens": 4}})
                if body.get("slow"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"text":"first"}]}\n\n')
                    self.wfile.flush()
                    time.sleep(1.0)
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                if self.path == "/v1/chat/completions" and body.get("fail"):
                    return self._json({"error": {"message": "context too long", "code": 400}}, 400)
                if self.path in ("/v1/chat/completions", "/v1/messages") and body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for ch in eng.sse_chunks(self.path):
                        self.wfile.write(ch)
                        self.wfile.flush()
                        time.sleep(0.01)
                    return
                return self._json({"id": "x", "choices": [{"message": {"content": "hi"}}],
                                   "usage": {"prompt_tokens": 248, "completion_tokens": 3,
                                             "prompt_tokens_details": {"cached_tokens": 236}},
                                   "timings": TIMINGS, "pad": body.get("pad", "")})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @staticmethod
    def sse_chunks(path):
        if path == "/v1/messages":
            evs = [{"type": "message_start", "message": {"usage": {"input_tokens": 20, "cache_read_input_tokens": 5}}},
                   {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}},
                   {"type": "message_delta", "usage": {"output_tokens": 2}}]
            return [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in evs]
        out = [b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n']
        for t in ("Hel", "lo", "!"):
            out.append(("data: " + json.dumps({"choices": [{"delta": {"content": t}}]}) + "\n\n").encode())
        out.append(("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}],
                                           "usage": {"prompt_tokens": 248, "completion_tokens": 3},
                                           "timings": TIMINGS}) + "\n\n").encode())
        out.append(b"data: [DONE]\n\n")
        return out

    def close(self):
        self.httpd.shutdown()


@pytest.fixture(scope="module")
def engines():
    a, b = Engine("alpha"), Engine("beta")
    yield a, b
    a.close()
    b.close()


def _writer(path, data, mode=None, backup=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(data if isinstance(data, str) else data.decode())
    return path


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setattr(proxy, "SNAPSHOT_TTL", 0.05)
    monkeypatch.setattr(proxy, "QUEUE_POLL_S", 0.05)
    cfg = {"bind_host": "127.0.0.1", "proxy": {}}
    s = proxy.ProxyService().configure(get_cfg=lambda: cfg, save_cfg=lambda: None, atomic_write=_writer,
                                        data_dir=tmp_path, bind_host=lambda: cfg["bind_host"])
    s.cfg = cfg
    s.backends = []
    s.register_backend_provider(lambda: [dict(b) for b in s.backends])
    yield s
    s.stop()


def backend(eng, name=None, prio=10, ready=True, state=None, key="engkey", models=None, kind="local"):
    d = {"name": name or eng.name, "base_url": eng.url + "/v1", "api_key": key,
         "models": models if models is not None else [eng.name + "-model"], "ready": ready,
         "kind": kind, "priority": prio}
    if state:
        d["state"] = state
    return d


def client(s):
    return TestClient(s.app)


CHAT = {"model": "whatever", "messages": [{"role": "user", "content": "hello"}]}


# ---------------------------------------------------------------- Strata's own key
@pytest.fixture
def strata(svc):
    """A running Strata that insists on its own key; .asked counts how often it was asked for."""
    e = Engine("strata")
    e.need, e.asked = "sk-own-1", 0

    def ask():
        e.asked += 1
        return {"key": e.need}
    svc.backends = [backend(e, key="")]
    svc.strata_key = ask
    yield e
    e.close()


def _ask(svc, key=None, path="/v1/chat/completions"):
    with client(svc) as c:
        return c.post(path, json=CHAT, headers={"Authorization": f"Bearer {key}"} if key else {})


@pytest.mark.parametrize("cfg,key", [({"bind": "0.0.0.0", "require_key": "mine"}, "mine"), ({}, None)])
def test_a_protected_proxy_adds_stratas_own_key(svc, strata, cfg, key):
    svc.cfg["proxy"] = cfg
    for _ in range(3):
        time.sleep(0.06)                       # past the snapshot TTL
        assert _ask(svc, key).status_code == 200
    assert strata.asked == 1                   # asked once, then remembered
    assert strata.seen[-1][2]["authorization"] == "Bearer sk-own-1"
    assert "sk-own-1" not in json.dumps([svc.cfg, svc.status(), svc.list_records()], default=str)


def test_an_open_proxy_never_uses_stratas_key(svc, strata):
    svc.cfg["proxy"] = {"bind": "0.0.0.0"}
    r = _ask(svc)
    assert r.status_code == 401 and strata.asked == 0
    m = r.json()["error"]["message"]
    assert "Strata refused" in m and "anyone on your network" in m and "Proxy page" in m
    svc.cfg["proxy"] = {}                      # set to this machine only, but the old listener is still up
    svc.listening = ("0.0.0.0", 8800)
    svc.invalidate()
    assert _ask(svc).status_code == 401 and strata.asked == 0
    svc.listening = None


def test_dropping_the_proxy_key_withdraws_stratas_key_at_once(svc, strata, monkeypatch):
    monkeypatch.setattr(proxy, "SNAPSHOT_TTL", time.monotonic() + 60)   # as on a machine that just booted
    svc.cfg["proxy"] = {"bind": "0.0.0.0", "require_key": "mine"}
    assert _ask(svc, "mine").status_code == 200
    svc.update_settings({"require_key": ""})
    assert _ask(svc).status_code == 401


def test_a_relaunched_stratas_new_key_is_picked_up(svc, strata, monkeypatch):
    monkeypatch.setattr(proxy, "KEY_REFRESH_MIN_S", 0)
    assert _ask(svc).status_code == 200
    strata.need = "sk-own-2"
    assert _ask(svc).status_code == 200 and strata.asked == 2
    assert [x["status"] for x in svc.list_records()] == [200, 200]


def test_a_refused_key_is_not_asked_for_on_every_request(svc, strata):
    svc.strata_key = lambda: (setattr(strata, "asked", strata.asked + 1), {"key": "stale"})[1]
    for _ in range(3):
        r = _ask(svc)
    assert strata.asked == 1 and "did not accept the API key" in r.json()["error"]["message"]


def test_a_strata_key_from_settings_wins(svc, strata):
    svc.backends = [backend(strata, key="from-settings")]
    r = _ask(svc)
    assert r.status_code == 401 and strata.asked == 0 and "Settings" in r.json()["error"]["message"]


def test_a_401_says_who_refused(svc, strata, engines):
    svc.cfg["proxy"] = {"require_key": "mine"}
    own = _ask(svc, "nope").json()["error"]
    assert own["type"] == "invalid_api_key" and "The proxy refused" in own["message"] and "wrong proxy key" in own["message"]
    assert "missing proxy key" in _ask(svc).json()["error"]["message"]
    svc.strata_key = lambda: {"key": ""}
    svc._strata_key = None
    r = _ask(svc, "mine")
    e = r.json()["error"]
    assert e["type"] == "engine_auth_error" and "your proxy key is correct" in e["message"] and "Strata said: missing or wrong" in e["message"]
    assert r.headers["x-proxy-engine"] == "strata" and "Strata refused" in svc.list_records()[0]["error"]
    assert _ask(svc, "mine", "/v1/messages").json()["error"]["type"] == "authentication_error"      # Anthropic shape kept
    svc.backends = [backend(strata, name="box", key="", kind="remote")]
    time.sleep(0.06)
    m = _ask(svc, "mine").json()["error"]["message"]
    assert "remote host 'box'" in m and "Remote" in m


# ---------------------------------------------------------------- forwarding & stats
def test_sse_streams_through_unchanged_and_records_timings(svc, engines):
    a, _ = engines
    svc.backends = [backend(a)]
    with client(svc) as c:
        with c.stream("POST", "/v1/chat/completions", json=dict(CHAT, stream=True),
                      headers={"Authorization": "Bearer client-secret"}) as r:
            raw = b"".join(r.iter_raw())
            assert r.status_code == 200 and r.headers["x-proxy-engine"] == "alpha"
            assert r.headers["content-type"].startswith("text/event-stream")
    assert raw == b"".join(Engine.sse_chunks("/v1/chat/completions"))
    sent = a.seen[-1]
    assert sent[2]["authorization"] == "Bearer engkey"           # engine key added server side
    assert "client-secret" not in json.dumps(sent[2])             # client credential never forwarded
    rec = svc.list_records()[0]
    assert rec["route"] == "/v1/chat/completions" and rec["engine"] == "alpha" and rec["stream"]
    assert rec["status"] == 200 and rec["error"] is None
    assert rec["prompt_tokens"] == 248 and rec["completion_tokens"] == 3 and rec["cached_tokens"] == 236
    assert rec["prefill_tps"] == 388.4 and rec["decode_tps"] == 50.0
    assert rec["draft_n"] == 8 and rec["draft_accepted"] == 6 and rec["draft_acceptance"] == 0.75
    assert rec["ttft_ms"] is not None and rec["ttft_ms"] >= 0 and rec["duration_ms"] >= rec["ttft_ms"]
    assert rec["client"] and rec["model"] == "whatever"
    assert svc.inflight == {} and svc.status()["in_flight"] == 0


def test_non_stream_and_upstream_error_are_recorded(svc, engines):
    a, _ = engines
    svc.backends = [backend(a)]
    with client(svc) as c:
        r = c.post("/v1/chat/completions", json=CHAT)
        assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "hi"
        r = c.post("/v1/chat/completions", json=dict(CHAT, fail=True))
        assert r.status_code == 400 and r.json()["error"]["message"] == "context too long"
        r = c.post("/v1/embeddings", json={"input": "x"})
        assert r.status_code == 200
    emb, err, ok = svc.list_records()
    assert ok["cached_tokens"] == 236 and ok["ttft_ms"] == 30.9   # non-stream falls back to prompt_ms
    assert err["status"] == 400 and err["error"] == "context too long"
    assert emb["route"] == "/v1/embeddings" and emb["prompt_tokens"] == 4
    assert [x["id"] for x in svc.list_records(status="error")] == [err["id"]]
    assert [x["id"] for x in svc.list_records(q="embeddings")] == [emb["id"]]


def test_anthropic_messages_stream_usage(svc, engines):
    a, _ = engines
    svc.backends = [backend(a)]
    with client(svc) as c:
        with c.stream("POST", "/v1/messages", json={"model": "m", "max_tokens": 5, "stream": True,
                                                    "messages": [{"role": "user", "content": "hi"}]}) as r:
            b"".join(r.iter_raw())
    rec = svc.list_records()[0]
    assert rec["prompt_tokens"] == 20 and rec["completion_tokens"] == 2 and rec["cached_tokens"] == 5
    assert rec["ttft_ms"] is not None


def test_passthrough_health_and_props(svc, engines):
    a, _ = engines
    svc.backends = [backend(a)]
    with client(svc) as c:
        assert c.get("/health").json() == {"status": "ok"}
        assert c.get("/props", params={"model": "x"}).json()["q"] == "/props?model=x"
    assert svc.list_records() == []                 # polls do not flood the inspector


def test_models_aggregates_ready_backends(svc, engines):
    a, b = engines
    svc.backends = [backend(a, prio=10), backend(b, prio=5), backend(a, name="down", ready=False)]
    with client(svc) as c:
        data = c.get("/v1/models").json()["data"]
    assert [(d["id"], d["engine"]) for d in data] == [("alpha-model", "alpha"), ("beta-model", "beta")]


# ---------------------------------------------------------------- key
def test_proxy_key_required_when_set(svc, engines):
    a, _ = engines
    svc.backends = [backend(a)]
    svc.cfg["proxy"]["require_key"] = "sekrit"
    with client(svc) as c:
        r = c.post("/v1/chat/completions", json=CHAT)
        assert r.status_code == 401 and r.json()["error"]["type"] == "invalid_api_key"
        r = c.post("/v1/messages", json=CHAT)
        assert r.status_code == 401 and r.json()["type"] == "error"           # Anthropic error shape
        assert r.json()["error"]["type"] == "authentication_error"
        assert c.post("/v1/chat/completions", json=CHAT, headers={"Authorization": "Bearer sekrit"}).status_code == 200
        assert c.post("/v1/chat/completions", json=CHAT, headers={"x-api-key": "sekrit"}).status_code == 200
        assert c.get("/v1/models").status_code == 401
        assert c.get("/health").status_code == 200                            # health stays open
    assert svc.list_records()[-1]["status"] == 401


# ---------------------------------------------------------------- routing
def test_model_name_routing_and_default(svc, engines):
    a, b = engines
    svc.backends = [backend(a, prio=10), backend(b, prio=5, models=["beta-model", "Qwen3-Coder.gguf"])]
    with client(svc) as c:
        eng = lambda m: c.post("/v1/chat/completions", json=dict(CHAT, model=m)).headers["x-proxy-engine"]
        assert eng("beta-model") == "beta"
        assert eng("qwen3-coder") == "beta"          # case-insensitive, .gguf optional
        assert eng("beta") == "beta"                 # engine name works as a model name
        assert eng("beta/anything") == "beta"
        assert eng("gpt-4o") == "alpha"              # unknown model -> default (highest priority)
        assert eng(None) == "alpha"


def test_default_follows_panel_chat_target(svc, engines):
    a, b = engines
    svc.backends = [dict(backend(a, prio=10), port=a.port), dict(backend(b, prio=5), port=b.port)]
    svc.default_target = lambda: (b.port, "")
    with client(svc) as c:
        assert c.post("/v1/chat/completions", json=CHAT).headers["x-proxy-engine"] == "beta"


def test_queues_while_loading_then_forwards(svc, engines):
    a, _ = engines
    svc.backends = [backend(a, ready=False, state="loading")]
    svc.cfg["proxy"]["queue_timeout_s"] = 10

    def flip():
        svc.backends = [backend(a)]
    threading.Timer(0.4, flip).start()
    seen_queued = []

    def watch():
        for _ in range(30):
            st = svc.status()
            if st["queued"]:
                seen_queued.append(st["queued"])
                return
            time.sleep(0.02)
    threading.Thread(target=watch).start()
    with client(svc) as c:
        r = c.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 200 and r.headers["x-proxy-engine"] == "alpha"
    rec = svc.list_records()[0]
    assert rec["queued_ms"] >= 300 and rec["queued_for"] == "alpha"
    assert seen_queued == [1]


def test_queue_timeout_returns_503(svc, engines):
    a, _ = engines
    svc.backends = [backend(a, ready=False, state="loading")]
    svc.cfg["proxy"]["queue_timeout_s"] = 0.2
    with client(svc) as c:
        r = c.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 503 and "still loading" in r.json()["error"]["message"]


def test_all_down_503_names_engine_and_how_to_start(svc, engines):
    a, _ = engines
    svc.backends = [{"name": "llama", "base_url": "", "ready": False, "state": "down", "kind": "local",
                     "priority": 40, "hint": proxy.ENGINE_HINTS["llama"]}]
    with client(svc) as c:
        r = c.post("/v1/chat/completions", json=CHAT)
        r2 = c.post("/v1/chat/completions", json=dict(CHAT, model="llama"))
        r3 = c.post("/v1/messages", json=CHAT)
    msg = r.json()["error"]["message"]
    assert r.status_code == 503 and "no inference engine is running" in msg and "Models tab" in msg
    assert r.json()["proxy"]["engines"][0]["name"] == "llama"
    assert r2.status_code == 503 and "'llama'" in r2.json()["error"]["message"]
    assert r3.status_code == 503 and r3.json()["error"]["type"] == "overloaded_error"
    assert svc.list_records()[0]["status"] == 503


def test_unreachable_engine_is_502(svc):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = s.getsockname()[1]
    svc.backends = [{"name": "ghost", "base_url": f"http://127.0.0.1:{dead}", "ready": True, "priority": 1}]
    with client(svc) as c:
        r = c.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 502 and "ghost" in r.json()["error"]["message"]


def test_broken_provider_is_skipped(svc, engines):
    a, _ = engines
    svc.backends = [backend(a)]

    def boom():
        raise RuntimeError("tailnet down")
    svc.register_backend_provider(boom)
    with client(svc) as c:
        assert c.post("/v1/chat/completions", json=CHAT).status_code == 200


# ---------------------------------------------------------------- inspector storage
def test_body_capture_off_by_default_and_capped(svc, engines):
    a, _ = engines
    svc.backends = [backend(a)]
    with client(svc) as c:
        c.post("/v1/chat/completions", json=CHAT)
        assert "req_body" not in svc.get_record(svc.list_records()[0]["id"])
        svc.cfg["proxy"]["capture_bodies"] = True
        c.post("/v1/chat/completions", json=dict(CHAT, pad="x" * 100_000))
    rec = svc.get_record(svc.list_records()[0]["id"])
    assert rec["req_body"].startswith('{"model"') and "truncated" in rec["req_body"]
    assert len(rec["req_body"]) < proxy.BODY_CAP + 100 and len(rec["resp_body"]) < proxy.BODY_CAP + 100
    assert svc.list_records()[0]["has_body"] is True


def test_ring_buffer_persists_without_bodies(svc, engines, tmp_path, monkeypatch):
    a, _ = engines
    monkeypatch.setattr(proxy, "PERSIST_EVERY", 2)
    svc.backends = [backend(a)]
    svc.cfg["proxy"]["capture_bodies"] = True
    with client(svc) as c:
        c.post("/v1/chat/completions", json=CHAT)
        c.post("/v1/chat/completions", json=CHAT)
    path = tmp_path / "proxy_requests.json"
    for _ in range(50):
        if path.exists():
            break
        time.sleep(0.02)
    data = json.loads(path.read_text())
    assert len(data["records"]) == 2 and all("req_body" not in r for r in data["records"])
    again = proxy.ProxyService().configure(get_cfg=lambda: {}, atomic_write=_writer, data_dir=tmp_path)
    assert [r["id"] for r in again.list_records()] == [r["id"] for r in svc.list_records()]
    svc.clear()
    assert json.loads(path.read_text())["records"] == []


def test_ring_is_bounded():
    s = proxy.ProxyService()
    for i in range(proxy.RING_SIZE + 25):
        s.records.append({"id": str(i), "ts": i})
    assert len(s.records) == proxy.RING_SIZE and s.list_records(limit=1)[0]["id"] == str(proxy.RING_SIZE + 24)


# ---------------------------------------------------------------- queue view & template
def test_queue_view_and_apply_template(svc, engines):
    import asyncio
    a, _ = engines
    svc.backends = [backend(a)]
    q = asyncio.run(svc.queue())
    e = q["engines"][0]
    assert e["name"] == "alpha" and [s["is_processing"] for s in e["slots"]] == [True, False]
    assert e["slots"][0]["n_decoded"] == 5
    assert e["metrics"]["requests_processing"] == 1 and e["metrics"]["requests_deferred"] == 2
    assert e["metrics"]["draft_acceptance"] == 0.75
    assert q["proxy"] == {"in_flight": [], "queued": []}
    svc.cfg["proxy"]["capture_bodies"] = True
    with client(svc) as c:
        c.post("/v1/chat/completions", json=CHAT)
    rid = svc.list_records()[0]["id"]
    t = asyncio.run(svc.apply_template(rid))
    assert t == {"supported": True, "engine": "alpha", "prompt": "<|user|>hello"}


def test_parse_metrics():
    m = proxy.parse_metrics('llamacpp:requests_processing{model="x"} 3\nllamacpp:requests_deferred 0\n')
    assert m["requests_processing"] == 3 and m["requests_deferred"] == 0 and m["draft_acceptance"] is None


# ---------------------------------------------------------------- lifecycle
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_thread_start_stop_and_port_taken(svc, engines):
    a, _ = engines
    svc.backends = [backend(a)]
    port = _free_port()
    svc.cfg["proxy"].update(port=port)
    assert svc.start() is True
    st = svc.status()
    assert st["running"] and st["base_url"] == f"http://127.0.0.1:{port}/v1" and st["error"] is None
    r = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=CHAT, timeout=5)
    assert r.status_code == 200 and r.headers["x-proxy-engine"] == "alpha"
    other = proxy.ProxyService().configure(get_cfg=lambda: {"proxy": {"port": port, "bind": "127.0.0.1"}})
    t0 = time.monotonic()
    assert other.start() is False                      # taken port: logged, surfaced, never raises
    assert time.monotonic() - t0 < 3 and "cannot listen" in other.status()["error"]
    assert other.status()["running"] is False
    svc.stop()
    assert svc.status()["running"] is False
    with pytest.raises(httpx.HTTPError):
        httpx.get(f"http://127.0.0.1:{port}/health", timeout=1)


def test_sse_is_not_buffered_over_real_socket(svc, engines):
    a, _ = engines
    svc.backends = [backend(a)]
    port = _free_port()
    svc.cfg["proxy"].update(port=port)
    assert svc.start()
    t0 = time.monotonic()
    with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/completions",
                      json={"prompt": "x", "stream": True, "slow": True}, timeout=5) as r:
        it = r.iter_raw()
        first = next(it)
        t_first = time.monotonic() - t0
        rest = b"".join(it)
    assert b"first" in first and t_first < 0.8          # arrived before the engine's 1s pause ended
    assert rest.endswith(b"[DONE]\n\n") and time.monotonic() - t0 >= 1.0
    rec = svc.list_records()[0]
    assert rec["ttft_ms"] < 800 and rec["duration_ms"] >= 1000


def test_disabled_and_panel_port_conflict(svc):
    svc.cfg["proxy"]["enabled"] = False
    assert svc.start() is False and svc.status()["error"] is None
    svc.cfg["proxy"].update(enabled=True, port=8817)
    svc.panel_port = 8817
    assert svc.start() is False and "panel's own port" in svc.status()["error"]


def test_ensure_restarts_on_config_change(svc, monkeypatch):
    calls = []
    monkeypatch.setattr(svc, "restart", lambda: calls.append(1))
    svc._attempted = svc._desired()
    svc.ensure()
    svc.cfg["bind_host"] = "127.0.0.2"
    svc.ensure()
    time.sleep(0.1)
    assert calls == [1]


def test_settings_defaults_and_validation(svc):
    s = svc.settings()
    assert (s["enabled"], s["port"], s["bind"], s["require_key"], s["queue_timeout_s"], s["capture_bodies"]) == \
        (True, 8800, "127.0.0.1", "", 120.0, False)
    svc.cfg["proxy"] = {"port": "junk", "queue_timeout_s": -5}
    assert svc.settings()["port"] == 8800 and svc.settings()["queue_timeout_s"] == 0
    from fastapi import HTTPException
    for bad in ({"port": 80}, {"bind": "not an ip"}, {"queue_timeout_s": 99999}, {"require_key": "a b"}):
        with pytest.raises(HTTPException):
            svc.update_settings(bad)
    new = svc.update_settings({"regenerate_key": True, "port": 8899})
    assert len(new["require_key"]) >= 24 and new["port"] == 8899


# ---------------------------------------------------------------- local engines provider
def test_local_provider_maps_panel_engines():
    st = lambda **k: (lambda *a, **kw: k)
    P = SimpleNamespace(
        AVALON_PORT=8086, CFG={"avalon_api_key": "avk", "strata_api_key": ""},
        MGR=SimpleNamespace(status=st(running=True, ready=False, port=8830, alias="qwen", model="/m/qwen-Q4.gguf")),
        SMGR=SimpleNamespace(status=st(running=True, state="ready")),
        _avalon_target=lambda: {"base": "Qwen3.8-Flash-Next"},
        strata_status=lambda: {"running": False},
        MAYA=SimpleNamespace(status=st(running=False), active_api_key=lambda: ""),
    )
    got = {b["name"]: b for b in proxy.make_local_provider(P)()}
    assert got["llama"]["state"] == "loading" and got["llama"]["base_url"] == "http://127.0.0.1:8830"
    assert "qwen-Q4.gguf" in got["llama"]["models"]
    assert got["avalon"]["ready"] and got["avalon"]["api_key"] == "avk" and got["avalon"]["models"] == ["qwen3.8-flash-next"]
    assert got["strata"]["state"] == "down" and "Strata tab" in got["strata"]["hint"]
    assert got["maya"]["state"] == "down"


# ---------------------------------------------------------------- panel integration
TOKEN = "proxy-test-session"


@pytest.fixture
def pc(monkeypatch, tmp_path):
    panel._sessions[TOKEN] = time.time() + 3600
    monkeypatch.setattr(proxy, "SNAPSHOT_TTL", 0.0)
    # other test files re-import panel; bind the shared proxy singleton to this module's CFG
    monkeypatch.setattr(panel.PROXY, "get_cfg", lambda: panel.CFG)
    monkeypatch.setattr(panel.PROXY, "bind_default", lambda: panel.CFG.get("bind_host", "0.0.0.0"))
    monkeypatch.setattr(panel.PROXY, "_providers", [lambda: []])
    monkeypatch.setattr(panel.PROXY, "save_cfg", lambda: None)
    monkeypatch.setattr(panel.PROXY, "store_path", tmp_path / "proxy_requests.json")
    monkeypatch.setattr(panel.PROXY, "default_target", None)
    monkeypatch.setitem(panel.CFG, "proxy", {"enabled": False})
    yield TestClient(panel.app, cookies={panel.SESSION_COOKIE: TOKEN})
    panel.PROXY.stop()


def test_panel_routes_are_mounted_and_gated(pc):
    st = pc.get("/api/proxy/status").json()
    assert st["enabled"] is False and st["running"] is False and st["port"] == 8800
    assert pc.get("/api/proxy/requests").json() == {"requests": [], "total": len(panel.PROXY.records)}
    assert pc.get("/api/proxy/requests/nope").status_code == 404
    assert pc.get("/api/proxy/queue").json()["engines"] == []
    anon = TestClient(panel.app)
    assert anon.get("/api/proxy/status").status_code == 401
    pc.headers.pop("x-ic")
    assert pc.delete("/api/proxy/requests").status_code == 403    # CSRF gate applies


def test_panel_config_change_restarts_proxy(pc):
    port = _free_port()
    st = pc.post("/api/proxy/config", json={"enabled": True, "port": port, "bind": "127.0.0.1"}).json()
    assert st["running"] is True and st["port"] == port
    assert panel.CFG["proxy"]["port"] == port
    assert httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=3).json() == {"object": "list", "data": []}
    st = pc.post("/api/proxy/config", json={"enabled": False}).json()
    assert st["running"] is False
    assert pc.post("/api/proxy/config", json={"port": 1}).status_code == 400


def test_agents_sync_can_point_at_proxy(pc, monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "HOME", tmp_path)
    monkeypatch.setattr(panel, "_current_llm", lambda prefer=None: ("qwen", 8830, 32768, "", "panel"))
    r = pc.post("/api/agents/sync", json={"agents": ["aider"], "proxy": True})
    assert r.status_code == 409 and "proxy" in r.json()["detail"]
    port = _free_port()
    monkeypatch.setitem(panel.CFG, "proxy", {"enabled": True, "port": port, "bind": "0.0.0.0", "require_key": "pk"})
    assert panel.PROXY.restart() is True
    assert pc.get("/api/agents").json()["proxy"]["running"] is True
    r = pc.post("/api/agents/sync", json={"agents": ["aider"], "proxy": True}).json()
    assert r["results"]["aider"]["ok"] and r["port"] == port
    conf = (tmp_path / ".aider.conf.yml").read_text()
    assert f"http://127.0.0.1:{port}/v1" in conf and "pk" in conf
    r = pc.post("/api/agents/sync", json={"agents": ["aider"]}).json()       # default: engine port
    assert "http://127.0.0.1:8830/v1" in (tmp_path / ".aider.conf.yml").read_text()


# ---------------------------------------------------------------- UI
def _main_script():
    return max(re.findall(r"<script>(.*?)</script>", panel.HTML, re.S), key=len)


def test_requests_tab_in_rail_and_tabs():
    nav = re.search(r'<nav class="nav" id="nav".*?</nav>', panel.HTML, re.S).group(0)
    rail = re.findall(r'<button data-t="(\w+)"', nav)
    tabs = re.findall(r"'(\w+)'", re.search(r"const TABS=\[(.*?)\];", _main_script()).group(1))
    assert tabs[:len(rail)] == rail and "requests" in rail and rail[-1] == "settings"
    assert '<section id="t-requests" class="hide">' in panel.HTML
    js = _main_script()
    assert js.count("/* ==== feature:proxy ==== */") == 1 and js.count("/* ==== end feature:proxy ==== */") == 1
    assert js.index("/* ==== end feature:proxy ==== */") < js.index("/* ============================== boot")
    assert "\nrqInit();\n" in js and "+proxyCopyBtn()" in js and "agProxyRow(d.proxy)" in js
    assert "5 Proxy" in panel.HTML


def test_digit_mapping_with_eleven_tabs():
    if not __import__("shutil").which("node"):
        pytest.skip("node not on PATH")
    import subprocess
    js = _main_script()
    tabs = re.search(r"const TABS=\[.*?\];", js).group(0)
    key = re.search(r"const tabKey=.*?;\n", js).group(0)
    rail_n = re.search(r"const RAIL_N=.*?;\n", js).group(0)
    prog = tabs + rail_n + key + "console.log(JSON.stringify(TABS.map((t,i)=>[t,tabKey(i)])))"
    out = json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True).stdout)
    keys = dict(out)
    assert keys["chat"] == "1" and keys["models"] == "4" and keys["requests"] == "5"
    assert keys["settings"] == "0" and keys["remote"] == "" and keys["hf"] == ""     # sub-pages: no digit
    assert len({v for v in keys.values() if v}) == 8
