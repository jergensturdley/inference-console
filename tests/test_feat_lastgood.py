#!/usr/bin/env python3
"""F5: last-good configs, A/B compare, regression check, HF fit ranking, notifications.

Everything runs against stubs: no engines, no GPU, no network.

    python3 -m pytest tests/test_feat_lastgood.py
"""
import json
import os
import re
import struct
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-f5-")
if "panel" not in sys.modules:
    os.environ["HOME"] = HOME_TMP      # must be set before panel is imported
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
import lastgood  # noqa: E402
import notify  # noqa: E402
import hf_rank  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


# ---------------------------------------------------------------- fixtures & fakes
@pytest.fixture(autouse=True)
def _bind_this_panel(monkeypatch):
    """Other test files evict and re-import panel, and every import rebinds these modules
    to the newest copy. Point them at the panel object this file patches."""
    monkeypatch.setattr(lastgood, "P", panel)
    monkeypatch.setattr(hf_rank, "P", panel)


class Resp:
    def __init__(self, code=200):
        self.status_code = code


class Recorder:
    def __init__(self, code=200, exc=None):
        self.calls, self.code, self.exc = [], code, exc

    def __call__(self, url, **kw):
        self.calls.append((url, kw))
        if self.exc:
            raise self.exc
        return Resp(self.code)


@pytest.fixture
def ntf(monkeypatch):
    cfg = {}
    n = notify.Notifier(get_cfg=lambda: cfg, save_cfg=lambda: None, log=lambda m: logs.append(m))
    logs = []
    n.post = Recorder()
    n.sync = True
    n._cfg, n._logs = cfg, logs
    return n


class FakeMgr:
    """Stands in for panel.MGR: start() makes a ready server, status() reports it."""

    def __init__(self):
        self.info, self.last_exit, self.logbuf = {}, None, deque(maxlen=50)
        self.starts, self.stops, self.pid = [], 0, 100
        self.crash_on = set()     # model paths that crash on load

    def log(self, m):
        self.logbuf.append(m)

    def touch(self):
        pass

    last_tok_s = last_prompt_s = 0.0

    def status(self):
        if not self.info:
            out = {"running": False}
            if self.last_exit:
                out["last_exit"] = self.last_exit
            return out
        return {"running": True, "ready": True, "pid": self.info["pid"], "port": 8830,
                "model": self.info["model"], "preset": self.info.get("launch_opts", {}).get("preset", "auto"),
                "cmd": "llama-server -m " + self.info["model"]}

    def start(self, model, save_profile=True, **kw):
        self.starts.append((model, kw))
        if model in self.crash_on:
            self.info = {}
            self.last_exit = {"rc": 134, "ts": time.time(), "model": model, "tail": ["GGML_ASSERT"]}
            return {"running": False}
        self.pid += 1
        self.info = {"pid": self.pid, "model": model, "launch_opts": dict(kw)}
        self.last_exit = None
        return self.status()

    def stop(self):
        self.stops += 1
        self.info = {}
        return {"stopped": True}


class FakeOpt:
    def __init__(self):
        self.thermal_lockout = False
        self.cps, self.restored = [], []
        self.tune = {"running": False, "session": None}

    def tune_status(self):
        return self.tune

    def capture_checkpoint(self, engine, label="", reason=""):
        cp = {"id": f"cp-{len(self.cps)}", "label": label}
        self.cps.append(cp)
        return cp

    def restore_checkpoint(self, cp_id, relaunch=False):
        self.restored.append((cp_id, relaunch))
        return {"ok": True}


class FakeEval:
    def __init__(self):
        self.p = {"running": False}
        self.rows = []

    def progress(self):
        return dict(self.p)

    def results(self):
        return list(self.rows)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Panel wired to fakes; lastgood.json under tmp_path."""
    mgr, opt, ev = FakeMgr(), FakeOpt(), FakeEval()
    monkeypatch.setattr(panel, "APP_DIR", tmp_path)
    monkeypatch.setattr(panel, "MGR", mgr)
    monkeypatch.setattr(panel, "OPT_AGENT", opt)
    monkeypatch.setattr(panel, "EVAL", ev)
    monkeypatch.setattr(panel, "LAUNCH_PROFILES_PATH", tmp_path / "launch-profiles.json")
    monkeypatch.setattr(panel, "MODEL_META_PATH", tmp_path / "model-meta.json")
    monkeypatch.setattr(panel, "vitals", lambda refresh=False: {"gpu": {"used_mb": 9000, "total_mb": 20480}})
    monkeypatch.setattr(lastgood, "POLL_S", 0.0)
    monkeypatch.setattr(lastgood, "server_build_id", lambda port, key="": "")
    monkeypatch.setattr(lastgood, "binary_build_id", lambda engine="llama": "b5000-aaaaaaa")
    monkeypatch.setattr(lastgood, "spec_counters", lambda port: None)
    monkeypatch.setattr(panel, "_save_config_secure", lambda: None)
    monkeypatch.setitem(panel.CFG, "lastgood", {"auto_regress_check": True})
    sent = []
    monkeypatch.setattr(notify, "send", lambda ev_, t, b="": sent.append((ev_, t, b)) or {"queued": True})
    lastgood.JOB.clear()
    lastgood.JOB.update(state="idle")
    models = []
    for n in ("alpha-Q4_K_M", "beta-Q8_0", "gamma-Q6_K"):
        f = tmp_path / f"{n}.gguf"
        f.write_bytes(b"GGUF")
        models.append(str(f))
    return {"mgr": mgr, "opt": opt, "eval": ev, "sent": sent, "models": models, "tmp": tmp_path}


def _bench_stub(values):
    """api_benchmark_run stand-in that returns successive tok/s values."""
    it = iter(values)
    calls = []

    def run(body):
        calls.append(body)
        v = next(it)
        return {"tok_s": v, "prompt_s": v * 10, "prefill_long_tps": v * 20, "ttft_ms": 100 + v,
                "vram_mb": 8000, "id": "x"}
    run.calls = calls
    return run


def _wait_job(timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if lastgood.JOB.get("state") != "running":
            return lastgood.job_status()
        time.sleep(0.02)
    raise AssertionError("job did not finish")


# ---------------------------------------------------------------- notify
def test_notify_masks_secrets_and_keeps_them_on_resave(ntf):
    ntf.update({"telegram": {"bot_token": "123456:ABCDEFGHIJKL", "chat_id": "42", "enabled": True},
                "webhook": {"url": "https://hooks.example.com/T0/SECRET", "enabled": True}})
    pub = ntf.public_config()
    assert "ABCDEFGH" not in json.dumps(pub)
    assert pub["telegram"]["bot_token_set"] and pub["telegram"]["chat_id"] == "42"
    assert "SECRET" not in pub["webhook"]["url"]
    # echoing the mask back (or __keep__) keeps the stored secret
    ntf.update({"telegram": {"bot_token": pub["telegram"]["bot_token"]}, "webhook": {"url": "__keep__"}})
    assert ntf.config()["telegram"]["bot_token"] == "123456:ABCDEFGHIJKL"
    assert ntf.config()["webhook"]["url"].endswith("/SECRET")
    ntf.update({"telegram": {"bot_token": "clear"}})
    assert ntf.config()["telegram"]["bot_token"] == ""


def test_notify_defaults_applied_at_read_time(ntf):
    c = ntf.config()
    assert c["events"] == notify.EVENTS and c["ntfy"]["url"] == "https://ntfy.sh"
    assert "notify" not in ntf._cfg      # reading never writes CFG


def test_notify_backends_payloads(ntf):
    ntf.update({"telegram": {"bot_token": "TOK", "chat_id": "7", "enabled": True},
                "ntfy": {"url": "https://ntfy.example/", "topic": "lab", "enabled": True},
                "webhook": {"url": "https://h.example/x", "enabled": True}})
    assert ntf.send("download_done", "Download finished", "repo: f.gguf") == {"queued": True}
    urls = [c[0] for c in ntf.post.calls]
    assert urls == ["https://api.telegram.org/botTOK/sendMessage", "https://ntfy.example/lab", "https://h.example/x"]
    tg, nt, wh = (c[1] for c in ntf.post.calls)
    assert tg["json"]["chat_id"] == "7" and "Download finished" in tg["json"]["text"]
    assert nt["headers"]["Title"] == "Download finished" and nt["content"] == b"repo: f.gguf"
    assert wh["json"]["event"] == "download_done" and wh["json"]["body"] == "repo: f.gguf"
    assert all(c[1]["timeout"] == 5.0 for c in ntf.post.calls)


def test_notify_rate_limit_and_event_filter(ntf):
    ntf.update({"webhook": {"url": "https://h.example/x", "enabled": True},
                "events": ["tune_done", "regression"]})
    assert ntf.send("tune_done", "a")["queued"]
    assert ntf.send("tune_done", "b") == {"queued": False, "reason": "rate limited"}
    assert ntf.send("regression", "c")["queued"]                # other event types are independent
    assert ntf.send("download_done", "d")["reason"] == "event disabled"
    assert len(ntf.post.calls) == 2


def test_notify_errors_are_logged_never_raised(ntf):
    ntf.post = Recorder(exc=RuntimeError("boom"))
    ntf.update({"webhook": {"url": "https://h.example/x", "enabled": True}})
    assert ntf.send("engine_crash", "x")["queued"]
    assert any("webhook failed" in m for m in ntf._logs)
    ntf.post = Recorder(code=500)
    res = ntf.deliver("engine_crash", "x", "y")
    assert res[0]["ok"] is False and res[0]["error"] == "HTTP 500"


def test_notify_send_is_async_by_default(ntf):
    gate = threading.Event()

    def slow(url, **kw):
        gate.wait(2)
        return Resp(200)
    ntf.sync = False
    ntf.post = slow
    ntf.update({"webhook": {"url": "https://h.example/x", "enabled": True}})
    t0 = time.monotonic()
    assert ntf.send("eval_done", "x")["queued"]
    assert time.monotonic() - t0 < 0.5
    gate.set()


def test_notify_api_masks_and_tests(monkeypatch):
    cfg = {}
    monkeypatch.setattr(notify.NOTIFIER, "_get_cfg", lambda: cfg)
    monkeypatch.setattr(notify.NOTIFIER, "_save_cfg", lambda: None)
    rec = Recorder()
    monkeypatch.setattr(notify.NOTIFIER, "post", rec)
    c = _client()
    r = c.post("/api/notify", json={"ntfy": {"url": "https://ntfy.sh", "topic": "very-secret-topic", "enabled": True}})
    assert r.status_code == 200 and "very-secret-topic" not in r.text
    assert "very-secret-topic" not in c.get("/api/notify").text
    t = c.post("/api/notify/test", json={})
    assert t.status_code == 200 and t.json()["ok"] and rec.calls[0][0] == "https://ntfy.sh/very-secret-topic"
    assert c.post("/api/notify", json={"webhook": {"url": "ftp://x"}}).status_code == 400


def _client():
    """TestClient with a live panel session (conftest adds the X-IC CSRF header)."""
    c = TestClient(panel.app)
    sid = "f5-" + os.urandom(8).hex()
    panel._sessions[sid] = time.time() + 3600
    c.cookies.set(panel.SESSION_COOKIE, sid)
    return c


# ---------------------------------------------------------------- build ids & last-good
def test_build_ids_normalise_props_and_version():
    assert lastgood.norm_build("b4567-abc1234") == "b4567-abc1234"
    assert lastgood.norm_build("version: 4567 (abc1234def)") == "b4567-abc1234"
    assert lastgood.norm_build("") == ""


def test_binary_build_id_uses_bin_caps(monkeypatch):
    monkeypatch.setattr(panel, "bin_caps", lambda b: {"version": "6001 (deadbeef)"})
    assert lastgood.binary_build_id() == "b6001-deadbee"


def test_on_bench_records_last_good(env):
    m = env["models"][0]
    env["mgr"].start(m, preset="dense-gpu", ctx=16384, ctk="q8_0")
    e = lastgood.on_bench({"engine": "llama", "model_path": m, "tok_s": 50, "prompt_s": 900,
                           "prefill_long_tps": 1500, "ttft_ms": 120, "vram_mb": 9000})
    assert e and e["build_id"] == "b5000-aaaaaaa"
    st = json.loads((env["tmp"] / "lastgood.json").read_text())
    rec = st["entries"][f"llama|{m}|b5000-aaaaaaa"]
    assert rec["profile"]["ctk"] == "q8_0" and rec["bench"]["tok_s"] == 50 and rec["args"]


def test_on_bench_skips_crash_oom_adopted_and_suppressed(env):
    m = env["models"][0]
    env["mgr"].start(m, preset="auto")
    env["mgr"].logbuf.append("ggml_vulkan: Device memory allocation failed: ErrorOutOfDeviceMemory")
    assert lastgood.on_bench({"engine": "llama", "model_path": m, "tok_s": 1}) is None
    env["mgr"].logbuf.clear()
    env["mgr"].info["launch_opts"] = {}           # adopted: launch options unknown
    assert lastgood.on_bench({"engine": "llama", "model_path": m, "tok_s": 1}) is None
    env["mgr"].info["launch_opts"] = {"preset": "auto"}
    lastgood._TL.suppress = True
    try:
        assert lastgood.on_bench({"engine": "llama", "model_path": m, "tok_s": 1}) is None
    finally:
        lastgood._TL.suppress = False
    env["mgr"].info = {}
    assert lastgood.on_bench({"engine": "llama", "model_path": m, "tok_s": 1}) is None
    assert not (env["tmp"] / "lastgood.json").exists()


def test_benchmark_endpoint_calls_the_hook(env, monkeypatch):
    seen = []
    monkeypatch.setattr(lastgood, "on_bench", lambda e: seen.append(e))
    monkeypatch.setattr(panel, "BENCHMARKS_PATH", env["tmp"] / "b.json")
    monkeypatch.setattr(panel, "_bench_engine_target", lambda eng: (8830, ""))
    monkeypatch.setattr(panel, "_current_llm", lambda *a: ("m", "", "", "", "panel"))
    monkeypatch.setattr(panel, "_bench_request", lambda *a, **k: {
        "tok_s": 10.0, "prompt_s": 100.0, "ttft_ms": 50, "total_s": 1, "prompt_toks": 10, "comp_toks": 10})
    panel.api_benchmark_run(panel.BenchRunBody(engine="llama"))
    assert seen and seen[0]["tok_s"] == 10.0


def test_lastgood_api_launch_and_delete(env, monkeypatch):
    m = env["models"][1]
    lastgood.record("llama", m, "b5000-aaaaaaa", "cmd", {"preset": "dense-gpu", "ctx": 32768, "ngl": 99,
                                                          "draft": "", "bogus": 1}, {"tok_s": 40})
    started = []
    monkeypatch.setattr(panel, "api_start", lambda b: started.append(b) or {"running": True})
    c = _client()
    g = c.get("/api/lastgood")
    assert g.status_code == 200, g.text
    body = g.json()
    assert body["by_model"][m]["current_build"] is True
    from urllib.parse import quote
    r = c.post("/api/lastgood/" + quote(m, safe="") + "/launch")
    assert r.status_code == 200, r.text
    assert started[0].model == m and started[0].ctx == 32768 and started[0].preset == "dense-gpu"
    env["opt"].thermal_lockout = True
    assert c.post("/api/lastgood/" + quote(m, safe="") + "/launch").status_code == 409
    env["opt"].thermal_lockout = False
    assert c.delete("/api/lastgood/" + quote(m, safe="") + "?build=b5000-aaaaaaa").json() == {"deleted": 1}
    assert c.post("/api/lastgood/" + quote(m, safe="") + "/launch").status_code == 404


def test_latest_for_prefers_same_build(env):
    m = env["models"][0]
    lastgood.record("llama", m, "b1-aaaaaaa", "", {}, {"tok_s": 1})
    time.sleep(0.01)
    lastgood.record("llama", m, "b2-bbbbbbb", "", {}, {"tok_s": 2})
    assert lastgood.latest_for(m, "llama", "b1-aaaaaaa")["build_id"] == "b1-aaaaaaa"
    assert lastgood.latest_for(m, "llama", "b9-ccccccc")["build_id"] == "b2-bbbbbbb"


def test_store_written_with_atomic_write(env, monkeypatch):
    calls = []
    orig = panel._atomic_write
    monkeypatch.setattr(panel, "_atomic_write", lambda p, d, **k: calls.append(p) or orig(p, d, **k))
    lastgood.record("llama", env["models"][0], "b1-aaaaaaa", "", {}, {})
    assert calls and Path(calls[0]).name == "lastgood.json"


# ---------------------------------------------------------------- A/B compare
def test_summarize_and_noise_marker():
    a = {"summary": {"decode_tps": lastgood.summarize([50, 52, 51]), "ttft_ms": lastgood.summarize([100, 110, 105])}}
    b = {"summary": {"decode_tps": lastgood.summarize([60, 61, 62]), "ttft_ms": lastgood.summarize([104, 108, 120])}}
    rows = {r["metric"]: r for r in lastgood.compare(a, b)}
    assert rows["decode_tps"]["within_noise"] is False and rows["decode_tps"]["better"] == "B"
    assert rows["decode_tps"]["a"]["median"] == 51 and rows["decode_tps"]["a"]["spread"] == 2
    assert rows["ttft_ms"]["within_noise"] is True and rows["ttft_ms"]["better"] is None
    assert rows["draft_accept"]["within_noise"] is None


def test_ab_job_runs_both_and_restores(env, monkeypatch):
    m0, m1 = env["models"][0], env["models"][1]
    env["mgr"].start(m0, preset="dense-gpu", ctx=8192, draft="", ncmoe=3)   # the "original" config
    panel._write_json(panel.LAUNCH_PROFILES_PATH, {m1: {"preset": "moe-split", "ctx": 4096, "updated_at": 1}})
    bench = _bench_stub([50, 51, 52, 70, 71, 72])
    monkeypatch.setattr(panel, "api_benchmark_run", bench)
    j = lastgood.start_job("ab", lastgood.run_ab, {"source": "current"}, {"source": "profile", "model": m1}, 3, 2048)
    assert j["running"]
    j = _wait_job()
    assert j["state"] == "done", j
    res = j["result"]
    assert res["a"]["summary"]["decode_tps"]["median"] == 51
    assert res["b"]["summary"]["decode_tps"]["median"] == 71
    dec = next(r for r in res["rows"] if r["metric"] == "decode_tps")
    assert dec["better"] == "B" and dec["within_noise"] is False
    # runs=1 per call, warmup only on the first run, 2048-token prefill probe
    assert [b.warmup for b in bench.calls] == [True, False, False, True, False, False]
    assert all(b.prefill_tokens == 2048 and b.engine == "llama" for b in bench.calls)
    # both configs launched without saving profiles, then the original relaunched
    starts = env["mgr"].starts
    assert starts[-3][0] == m0 and starts[-2][0] == m1 and starts[-2][1]["preset"] == "moe-split"
    assert starts[-1][0] == m0 and starts[-1][1]["ncmoe"] == 3
    assert env["opt"].restored == [("cp-0", False)]
    # job benches never record last-good
    assert not (env["tmp"] / "lastgood.json").exists() or not json.loads(
        (env["tmp"] / "lastgood.json").read_text())["entries"]


def test_ab_crash_is_reported_and_original_restored(env, monkeypatch):
    m0, m1 = env["models"][0], env["models"][1]
    env["mgr"].crash_on.add(m1)
    monkeypatch.setattr(panel, "api_benchmark_run", _bench_stub([10, 10, 10]))
    lastgood.start_job("ab", lastgood.run_ab, {"source": "custom", "model": m0, "opts": {"ctx": 1024}},
                       {"source": "custom", "model": m1, "opts": {}}, 3, 0)
    j = _wait_job()
    assert j["state"] == "done"
    assert "exited during load" in j["result"]["b"]["error"]
    assert env["mgr"].stops >= 1 and not env["mgr"].info      # nothing was running before: stays stopped


def test_ab_refuses_during_lockout_tune_or_second_job(env, monkeypatch):
    env["opt"].thermal_lockout = True
    with pytest.raises(HTTPException) as e:
        lastgood.start_job("ab", lambda: None)
    assert e.value.status_code == 409
    env["opt"].thermal_lockout = False
    env["opt"].tune = {"running": True}
    with pytest.raises(HTTPException):
        lastgood.start_job("ab", lambda: None)
    env["opt"].tune = {"running": False}
    gate = threading.Event()
    lastgood.start_job("ab", lambda: gate.wait(3))
    with pytest.raises(HTTPException):
        lastgood.start_job("ab", lambda: None)
    gate.set()
    _wait_job()


def test_ab_cancel(env, monkeypatch):
    m0 = env["models"][0]
    started = threading.Event()

    def bench(body):
        started.set()
        time.sleep(0.2)
        return {"tok_s": 1, "prompt_s": 1, "ttft_ms": 1}
    monkeypatch.setattr(panel, "api_benchmark_run", bench)
    lastgood.start_job("ab", lastgood.run_ab, {"source": "custom", "model": m0, "opts": {}},
                       {"source": "custom", "model": m0, "opts": {}}, 5, 0)
    assert started.wait(3)
    assert lastgood.cancel_job()["cancel_requested"]
    j = _wait_job()
    assert j["state"] == "cancelled" and env["opt"].restored


def test_ab_api_validates_and_reports_status(env):
    c = _client()
    r = c.post("/api/abtest/start", json={"a": {"source": "profile", "model": "/nope.gguf"}, "b": {"source": "current"}})
    assert r.status_code == 404
    assert c.get("/api/abtest/status").json()["running"] is False
    assert c.post("/api/abtest/cancel").json()["ok"] is False
    src = c.get("/api/abtest/sources").json()
    assert set(src) == {"current", "profiles", "lastgood", "checkpoints"}


# ---------------------------------------------------------------- regression check
def test_build_change_offers_rebench_once(env, monkeypatch):
    for i, m in enumerate(env["models"]):
        lastgood.record("llama", m, "b4000-0000000", "", {"preset": "auto"}, {"tok_s": 50, "prefill_long_tps": 1000})
    panel._write_json(panel.MODEL_META_PATH, {"recents": {m: 100 + i for i, m in enumerate(env["models"])}})
    st = lastgood._load()
    st["builds"]["llama"] = "b4000-0000000"
    lastgood._save(st)
    offer = lastgood.check_build_change("startup")
    assert offer["old"] == "b4000-0000000" and offer["new"] == "b5000-aaaaaaa"
    assert offer["models"] == list(reversed(env["models"]))        # most recent first, max 3
    assert env["sent"][-1][0] == "regression"
    assert lastgood.check_build_change("startup") is None           # same build: no new offer
    assert lastgood._load()["offer"]["new"] == "b5000-aaaaaaa"       # offer kept until acted on


def test_build_change_respects_auto_regress_off(env, monkeypatch):
    monkeypatch.setitem(panel.CFG, "lastgood", {"auto_regress_check": False})
    lastgood.record("llama", env["models"][0], "b4000-0000000", "", {}, {"tok_s": 50})
    panel._write_json(panel.MODEL_META_PATH, {"recents": {env["models"][0]: 1}})
    st = lastgood._load()
    st["builds"]["llama"] = "b4000-0000000"
    lastgood._save(st)
    assert lastgood.check_build_change() is None and not env["sent"]


def test_regress_flags_drop_over_10pct_and_notifies(env, monkeypatch):
    a, b = env["models"][0], env["models"][1]
    ea = lastgood.record("llama", a, "b4000-0000000", "", {"preset": "auto"}, {"tok_s": 50, "prefill_long_tps": 1000})
    eb = lastgood.record("llama", b, "b4000-0000000", "", {"preset": "auto"}, {"tok_s": 50, "prefill_long_tps": 1000})
    # a: decode 50 -> 40 (-20%); b: 50 -> 48 (-4%), prefill 1000 -> 960
    monkeypatch.setattr(panel, "api_benchmark_run", _bench_stub([40, 40, 40, 48, 48, 48]))
    lastgood.start_job("regress", lastgood.run_regress, [ea["key"], eb["key"]], 3, 2048)
    j = _wait_job()
    assert j["state"] == "done", j
    rows = {r["model"]: r for r in j["result"]["rows"]}
    assert rows[a]["flagged"] and next(m for m in rows[a]["metrics"] if m["metric"] == "decode")["drop_pct"] == 20.0
    assert not rows[b]["flagged"]
    reg = [s for s in env["sent"] if s[0] == "regression"]
    assert reg and "decode -20.0%" in reg[-1][2]
    st = lastgood._load()
    assert st["last_regress"]["rows"] and st["offer"] is None
    assert f"llama|{b}|b5000-aaaaaaa" in st["entries"]        # passing configs become last-good on the new build
    assert f"llama|{a}|b5000-aaaaaaa" not in st["entries"]


def test_regress_is_never_automatic(env):
    """A build change only records an offer; no launch or bench happens."""
    lastgood.record("llama", env["models"][0], "b4000-0000000", "", {}, {"tok_s": 50})
    panel._write_json(panel.MODEL_META_PATH, {"recents": {env["models"][0]: 1}})
    st = lastgood._load()
    st["builds"]["llama"] = "b4000-0000000"
    lastgood._save(st)
    lastgood.check_build_change("startup")
    assert env["mgr"].starts == [] and lastgood.JOB.get("state") == "idle"


# ---------------------------------------------------------------- watcher events
def test_watcher_tune_eval_crash_setup(env, monkeypatch):
    monkeypatch.setattr(panel, "SMGR", FakeMgr())
    setup = {"state": "idle", "name": None}
    monkeypatch.setattr(panel, "SETUP_JOB", setup)
    checked = []
    monkeypatch.setattr(lastgood, "check_build_change", lambda reason="": checked.append(reason))
    w = lastgood.Watcher()
    env["opt"].tune = {"running": False, "session": {"id": "old", "state": "done"}}
    w.tick(seed=True)
    assert env["sent"] == []                                   # old state is not news
    env["opt"].tune = {"running": True, "session": {"id": "s1", "state": "running", "engine": "llama"}}
    env["eval"].p = {"running": True, "run_id": "r1", "task": "t"}
    setup.update(state="running", name="llama.cpp (auto)")
    w.tick()
    env["opt"].tune = {"running": False, "session": {"id": "s1", "state": "done", "engine": "llama",
                                                     "best": {"label": "ctk q8", "score": 1.2}}}
    env["eval"].p = {"running": False, "run_id": "r1", "task": "t"}
    env["eval"].rows = [{"id": "r1", "task": "t", "passed": True, "model": "m", "turns": 2, "seconds": 30}]
    env["mgr"].last_exit = {"rc": 139, "ts": time.time(), "model": "/m/x.gguf", "tail": ["segfault"]}
    setup.update(state="done")
    w.tick()
    kinds = [s[0] for s in env["sent"]]
    assert kinds == ["tune_done", "eval_done", "engine_crash"], env["sent"]
    assert "passed" in env["sent"][1][1] and "rc 139" in env["sent"][2][1]
    assert checked == ["engine update"]
    # a panel stop (SIGTERM) is not a crash
    env["mgr"].last_exit = {"rc": -15, "ts": time.time() + 1, "model": "/m/x.gguf", "tail": []}
    w.tick()
    assert [s[0] for s in env["sent"]].count("engine_crash") == 1


def test_watcher_tune_failed(env):
    w = lastgood.Watcher()
    env["opt"].tune = {"running": True, "session": {"id": "s2", "state": "running"}}
    w.tick(seed=True)
    env["opt"].tune = {"running": False, "session": {"id": "s2", "state": "failed", "winner_error": "OOM"}}
    w.tick()
    assert env["sent"][-1][0] == "tune_failed" and "OOM" in env["sent"][-1][2]


def test_thermal_hook_notifies_on_level_2_plus(env):
    class G:
        def __init__(self):
            self.events = []

        def _log_event(self, level, action, detail, ok=True):
            self.events.append((level, action, detail))
    g = G()
    lastgood.install_thermal_hook(g)
    lastgood.install_thermal_hook(g)          # idempotent
    g._log_event(1, "level", "Level 0 -> 1: edge 80C")
    g._log_event(2, "level", "Level 1 -> 2: edge 90C")
    g._log_event(1, "level", "Level 2 -> 1 (cooled below thresholds minus hysteresis)")
    g._log_event(3, "killswitch", "stopped")
    assert len(g.events) == 4
    assert [s[0] for s in env["sent"]] == ["thermal_level"] and "level 2" in env["sent"][0][1]


def test_panel_thermal_guard_is_hooked():
    assert getattr(panel.THERMAL_GUARD, "_f5_hooked", False)


def test_download_worker_notifies(env, monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "_download_once", lambda d, tmp: (tmp.write_bytes(b"x" * 4), "complete")[1])
    monkeypatch.setattr(panel, "_avalon_target_invalidate", lambda: None)
    d = {"id": "r:f.gguf", "repo": "r", "dest": str(tmp_path / "out/f.gguf"), "cancel": False, "total": 4,
         "done": 0, "status": "queued", "error": "", "delete_part": False}
    panel.DOWNLOADS["r:f.gguf"] = d
    panel._download_worker("r:f.gguf")
    assert d["status"] == "done" and env["sent"][-1][0] == "download_done"

    def boom(d, tmp):
        raise RuntimeError("HTTP 500")
    monkeypatch.setattr(panel, "_download_once", boom)
    d2 = dict(d, id="r:g.gguf", dest=str(tmp_path / "out/g.gguf"), status="queued")
    panel.DOWNLOADS["r:g.gguf"] = d2
    panel._download_worker("r:g.gguf")
    assert d2["status"] == "error" and env["sent"][-1][0] == "download_failed" and "HTTP 500" in env["sent"][-1][2]
    panel.DOWNLOADS.pop("r:f.gguf", None)
    panel.DOWNLOADS.pop("r:g.gguf", None)


def test_config_keys_not_in_default_config():
    assert "lastgood" not in panel.DEFAULT_CONFIG and "notify" not in panel.DEFAULT_CONFIG


# ---------------------------------------------------------------- HF fit ranking
def _gguf_header(arch="qwen3moe", blocks=48, n_kv=4, head=128, experts=128):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kvs = [
        (s("general.architecture") + struct.pack("<I", 8) + s(arch)),
        (s(f"{arch}.block_count") + struct.pack("<I", 4) + struct.pack("<I", blocks)),
        (s(f"{arch}.attention.head_count_kv") + struct.pack("<I", 4) + struct.pack("<I", n_kv)),
        (s(f"{arch}.attention.key_length") + struct.pack("<I", 4) + struct.pack("<I", head)),
        (s(f"{arch}.expert_count") + struct.pack("<I", 4) + struct.pack("<I", experts)),
        (s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", 1000)),
    ]
    return b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 999, len(kvs) + 5) + b"".join(kvs)


def test_parse_gguf_prefix_tolerates_truncation():
    buf = _gguf_header()
    md = hf_rank.parse_gguf_prefix(buf + b"\x00" * 3)
    meta = hf_rank.meta_from_header(md)
    assert meta == {"arch": "qwen3moe", "blocks": 48, "n_kv": 4, "k_len": 128, "v_len": 128, "experts": 128}
    assert hf_rank.parse_gguf_prefix(buf[:40]) == {} or "general.architecture" not in hf_rank.parse_gguf_prefix(buf[:40])
    assert hf_rank.parse_gguf_prefix(b"nope") == {}


def test_group_files_groups_shards_and_sidecars():
    files = [{"path": "Q8_0/M-Q8_0-00002-of-00002.gguf", "size": 10},
             {"path": "Q8_0/M-Q8_0-00001-of-00002.gguf", "size": 12},
             {"path": "M-Q4_K_M.gguf", "size": 5},
             {"path": "mmproj-F16.gguf", "size": 1},
             {"path": "BF16/M-BF16-00001-of-00003.gguf", "size": 30}]
    g = {x["key"]: x for x in hf_rank.group_files(files)}
    q8 = g["Q8_0/M-Q8_0"]
    assert q8["size"] == 22 and q8["shards"] == 2 and q8["complete"] and q8["quant"] == "Q8_0"
    assert q8["files"][0].endswith("00001-of-00002.gguf")
    assert g["M-Q4_K_M"]["quant"] == "Q4_K_M" and g["mmproj-F16"]["accessory"]
    assert g["BF16/M-BF16"]["complete"] is False


GiB = 1 << 30


def _vit(total_mb=20480):
    return {"gpu": {"total_mb": total_mb, "used_mb": 0, "name": "7900 XT"}, "mem": {"total_gb": 64}}


def test_rank_labels_and_recommendations_dense(monkeypatch):
    monkeypatch.setitem(panel.CFG, "vram_reserve_mb", 512)
    meta = {"blocks": 40, "n_kv": 8, "k_len": 128, "v_len": 128}
    files = [{"path": f"M-{q}.gguf", "size": int(gb * GiB)} for q, gb in
             (("Q4_K_M", 9), ("Q6_K", 12.5), ("Q8_0", 16.5), ("F16", 31))]
    r = hf_rank.rank(files, ctx=8192, meta=meta, vit=_vit())
    g = {x["quant"]: x for x in r["groups"]}
    assert g["Q4_K_M"]["fit"] == "vram" and g["Q8_0"]["fit"] == "vram"
    assert g["F16"]["fit"] == "too_big" and g["F16"]["label"] == "too big"
    assert r["recommended"]["quality"] == "M-Q8_0"           # largest that fits fully
    assert r["recommended"]["speed"] in ("M-Q6_K", "M-Q4_K_M") and g["Q8_0"]["headroom_ok"] is False
    assert r["recommended"]["speed"] == "M-Q6_K"
    assert g["Q8_0"]["recommended"] == ["quality"]


def test_rank_moe_hybrid_and_long_context(monkeypatch):
    meta = {"blocks": 48, "n_kv": 4, "k_len": 128, "v_len": 128, "experts": 128}
    files = [{"path": "Q4/X-A3B-Q4_K_M-00001-of-00002.gguf", "size": 10 * GiB},
             {"path": "Q4/X-A3B-Q4_K_M-00002-of-00002.gguf", "size": 8 * GiB},
             {"path": "X-A3B-Q2_K.gguf", "size": 9 * GiB},
             {"path": "X-A3B-Q8_0.gguf", "size": 34 * GiB}]
    r = hf_rank.rank(files, ctx=8192, meta=meta, vit=_vit())
    g = {x["quant"]: x for x in r["groups"]}
    assert r["moe"] is True
    assert g["Q4_K_M"]["shards"] == 2 and g["Q4_K_M"]["fit"] == "vram"
    assert g["Q8_0"]["fit"] == "hybrid" and g["Q8_0"]["label"] == "hybrid (experts in RAM)"
    assert g["Q2_K"]["fits_128k"] is True
    assert r["recommended"]["long_context"] in ("X-A3B-Q2_K", "Q4/X-A3B-Q4_K_M")


def test_hf_rank_endpoint(monkeypatch):
    files = [{"path": "M-Q4_K_M.gguf", "size": 5 * GiB, "size_h": "5 GB"},
             {"path": "M-Q8_0.gguf", "size": 9 * GiB, "size_h": "9 GB"}]
    monkeypatch.setattr(panel, "api_hf_files", lambda repo: files)
    monkeypatch.setattr(panel, "vitals", lambda refresh=False: _vit())
    hf_rank._META_CACHE.clear()
    fetched = []
    monkeypatch.setattr(hf_rank, "FETCH", lambda url, h: fetched.append(url) or _gguf_header(arch="llama", experts=0))
    c = _client()
    r = c.get("/api/hf/rank", params={"repo": "org/M-GGUF", "ctx": 16384, "goal": "speed"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert fetched == ["https://huggingface.co/org/M-GGUF/resolve/main/M-Q4_K_M.gguf"]   # smallest pack
    assert j["meta_source"] == "gguf header" and j["ctx"] == 16384
    assert j["files"]["M-Q8_0.gguf"]["fit"] == "vram" and j["star"] == "M-Q8_0"
    c.get("/api/hf/rank", params={"repo": "org/M-GGUF"})
    assert len(fetched) == 1                                  # header probe cached per repo
    assert c.get("/api/hf/rank", params={"repo": "x/y", "goal": "nope"}).status_code == 400


# ---------------------------------------------------------------- UI glue
def _main_js():
    blocks = re.findall(r"<script>(.*?)</script>", panel.HTML, re.S)
    return max(blocks, key=len)


def test_ui_feature_block_and_hooks():
    js = _main_js()
    i, j = js.index("/* ==== feature:lastgood ==== */"), js.index("/* ==== end feature:lastgood ==== */")
    assert i < j < js.index("/* ============================== boot ============================== */")
    assert "lgCrashActions(le.model)" in js                    # crash toast offers relaunch
    assert "lgJobPill()" in js and "lgPollJob()" in js        # jobs chip
    assert "\nlgInit();\n" in js
    html = panel.HTML
    assert html.count("<!-- ==== feature:lastgood ==== -->") == 1
    for el in ("ab-a", "ab-b", "ab-start", "ab-cancel", "lg-list", "nt-card", "nt-test", "nt-events"):
        assert f'id="{el}"' in html


def test_ui_js_parses_with_node():
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node not on PATH")
    f = Path(tempfile.mkdtemp()) / "main.js"
    f.write_text(_main_js())
    r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
