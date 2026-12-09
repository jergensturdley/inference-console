#!/usr/bin/env python3
"""Regression tests for the W3 audit fixes: draft flags, benchmark, auto-tune lifecycle,
thermal lockout and killswitch. Host probes, subprocess and httpx are stubbed."""
from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-w3-test-")
os.environ["HOME"] = HOME_TMP          # must be set before panel is imported
sys.path.insert(0, str(REPO))

import pytest  # noqa: E402

import panel  # noqa: E402

# llama.cpp --help excerpt (current master): old flags still listed but marked removed.
HELP_NEW = """
-md,   --spec-draft-model, --model-draft FNAME   draft model for speculative decoding (default: unused)
--spec-type none,draft-simple,draft-mtp          comma-separated list of types of speculative decoding
--spec-draft-n-max N                             number of tokens to draft for speculative decoding (default: 3)
                                                 (env: LLAMA_ARG_SPEC_DRAFT_N_MAX)
--spec-draft-n-min N                             minimum number of draft tokens to use for speculative decoding
--draft, --draft-n, --draft-max N                the argument has been removed. use --spec-draft-n-max or
                                                 --spec-ngram-mod-n-max
--draft-min, --draft-n-min N                     the argument has been removed. use --spec-draft-n-min or
                                                 --spec-ngram-mod-n-min
--metrics                                        enable prometheus compatible metrics endpoint
"""

HELP_OLD = """
-md,   --model-draft FNAME                       draft model for speculative decoding (default: unused)
--draft-max, --draft, --draft-n N                number of tokens to draft for speculative decoding (default: 16)
--draft-min, --draft-n-min N                     minimum number of draft tokens to use for speculative decoding
"""

# Removed entry listed BEFORE the live one: the "use --spec-draft-n-max" text must not count.
HELP_REMOVED_FIRST = """
--draft, --draft-n, --draft-max N                the argument has been removed. use --spec-draft-n-max
--spec-draft-n-max N                             number of tokens to draft (default: 3)
"""


def _caps_for(help_txt, tmp_path, monkeypatch, name="llama-server"):
    binary = tmp_path / name
    binary.write_text("#!/bin/sh\n")

    def fake_run(cmd, **kw):
        out = help_txt if "--help" in cmd else "version: 1234 (abc)"
        return types.SimpleNamespace(stdout=out, stderr="", returncode=0)

    monkeypatch.setattr(panel.subprocess, "run", fake_run)
    panel._caps_cache.clear()
    return panel.bin_caps(str(binary))


def test_bin_caps_treats_removed_draft_max_as_unsupported(tmp_path, monkeypatch):
    caps = _caps_for(HELP_NEW, tmp_path, monkeypatch)
    assert caps["draft"] is True
    assert caps["draft_max"] is False
    assert caps["spec_draft_n_max"] is True and caps["spec_draft_n_min"] is True


def test_bin_caps_old_build_keeps_draft_max(tmp_path, monkeypatch):
    caps = _caps_for(HELP_OLD, tmp_path, monkeypatch, name="old-server")
    assert caps["draft_max"] is True
    assert caps["spec_draft_n_max"] is False


def test_bin_caps_ignores_flag_mentions_inside_descriptions(tmp_path, monkeypatch):
    caps = _caps_for(HELP_REMOVED_FIRST, tmp_path, monkeypatch, name="mixed-server")
    assert caps["spec_draft_n_max"] is True
    assert caps["draft_max"] is False


def _build_with_caps(tmp_path, monkeypatch, caps):
    mp = tmp_path / "target.gguf"
    mp.write_bytes(b"GGUF")
    draft = tmp_path / "target-draft.gguf"
    draft.write_bytes(b"GGUF")
    meta = {"path": str(mp), "name": mp.stem, "moe": False, "vl": False, "blocks": 32}
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": [meta], "mmproj": []})
    monkeypatch.setattr(panel, "bin_caps", lambda b: dict(caps))
    monkeypatch.setattr(panel, "igpu_device", lambda refresh=False: (None, 0))
    args, _, _ = panel.MGR.build_args(str(mp), preset="dense-gpu", ctx=4096, threads=4,
                                      draft=str(draft), draft_max=12, draft_min=2)
    return " ".join(args)


def test_build_args_prefers_spec_draft_flags(tmp_path, monkeypatch):
    line = _build_with_caps(tmp_path, monkeypatch, {
        "exists": True, "draft": True, "draft_max": False,
        "spec_draft_n_max": True, "spec_draft_n_min": True})
    assert "--model-draft" in line
    assert "--spec-draft-n-max 12" in line and "--spec-draft-n-min 2" in line
    assert "--draft-max" not in line and "--draft-min" not in line


def test_build_args_never_emits_removed_draft_max(tmp_path, monkeypatch):
    # draft supported, but --draft-max is marked removed and no replacement advertised
    line = _build_with_caps(tmp_path, monkeypatch, {
        "exists": True, "draft": True, "draft_max": False, "spec_draft_n_max": False})
    assert "--model-draft" in line
    assert "--draft-max" not in line and "--spec-draft-n-max" not in line


def test_build_args_old_build_still_uses_draft_max(tmp_path, monkeypatch):
    line = _build_with_caps(tmp_path, monkeypatch, {"exists": True, "draft": True, "draft_max": True})
    assert "--draft-max 12" in line and "--draft-min 2" in line
    assert "--spec-draft-n-max" not in line


# ---------------------------------------------------------------- benchmark (item 11)
import json  # noqa: E402


class _RecStream:
    """httpx.stream stand-in: records each request and replays scripted timings."""

    def __init__(self, timings_seq):
        self.seq = list(timings_seq)
        self.calls = []

    def __call__(self, method, url, **kw):
        self.calls.append({"url": url, "json": kw.get("json")})
        self._cur = self.seq.pop(0) if self.seq else {"predicted_per_second": 1.0}
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        return None

    def iter_lines(self):
        yield "data: " + json.dumps({"choices": [{"delta": {"content": "hi "}}]})
        yield "data: " + json.dumps({"choices": [{"delta": {}}], "timings": self._cur})
        yield "data: [DONE]"


@pytest.fixture
def bench_env(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "_chat_target", lambda: (8830, ""))
    monkeypatch.setattr(panel, "_current_llm", lambda: ("bench-model", None, None, None, "panel"))
    monkeypatch.setattr(panel, "vitals", lambda refresh=False: {"gpu": {"used_mb": 9000, "total_mb": 20480}})
    monkeypatch.setattr(panel, "BENCHMARKS_PATH", tmp_path / "bench.json")
    return monkeypatch


def _t(gen, pp, n=96):
    return {"predicted_per_second": gen, "prompt_per_second": pp, "prompt_n": n, "predicted_n": 64}


def test_benchmark_warmup_discarded_and_median_of_runs(bench_env):
    # warmup is absurdly fast and must not leak into the median
    rs = _RecStream([_t(999.0, 9999.0), _t(50.0, 400.0), _t(70.0, 600.0), _t(60.0, 500.0)])
    bench_env.setattr(panel.httpx, "stream", rs)
    e = panel.api_benchmark_run(panel.BenchRunBody(prompt_key="short", max_tokens=64, runs=3, warmup=True))
    assert len(rs.calls) == 4
    assert e["tok_s"] == 60.0 and e["prompt_s"] == 500.0
    assert e["runs"] == 3 and len(e["samples"]) == 3


def test_benchmark_defeats_prompt_cache(bench_env):
    rs = _RecStream([_t(50.0, 400.0), _t(52.0, 410.0)])
    bench_env.setattr(panel.httpx, "stream", rs)
    panel.api_benchmark_run(panel.BenchRunBody(runs=2))
    contents = [c["json"]["messages"][0]["content"] for c in rs.calls]
    assert contents[0] != contents[1], "each run needs a unique nonce prefix"
    assert all(c["json"].get("cache_prompt") is False for c in rs.calls)


def test_benchmark_ui_default_is_single_fast_run(bench_env):
    rs = _RecStream([_t(50.0, 400.0)])
    bench_env.setattr(panel.httpx, "stream", rs)
    e = panel.api_benchmark_run(panel.BenchRunBody())
    assert len(rs.calls) == 1 and e["runs"] == 1
    assert "prefill_long_tps" not in e


def test_benchmark_long_prompt_prefill_probe(bench_env):
    rs = _RecStream([_t(50.0, 400.0), _t(1.0, 1800.0, n=3000)])
    bench_env.setattr(panel.httpx, "stream", rs)
    e = panel.api_benchmark_run(panel.BenchRunBody(prefill_tokens=3000))
    probe = rs.calls[-1]["json"]
    assert probe["max_tokens"] == 1
    assert len(probe["messages"][0]["content"]) >= 3000 * 4
    assert e["prefill_long_tps"] == 1800.0 and e["prefill_long_tokens"] == 3000


def test_benchmark_targets_pinned_engine_not_chat_target(bench_env):
    # llama is ready on 8830 (the chat target), but the tune is measuring Avalon
    bench_env.setattr(panel.SMGR, "status", lambda *a, **k: {"running": True, "state": "ready"})
    rs = _RecStream([_t(40.0, 300.0)])
    bench_env.setattr(panel.httpx, "stream", rs)
    e = panel.api_benchmark_run(panel.BenchRunBody(engine="avalon"))
    assert f":{panel.AVALON_PORT}/" in rs.calls[0]["url"]
    assert e["engine"] == "avalon" and e["source"] == "avalon"


def test_benchmark_pinned_engine_not_ready_is_409(bench_env):
    bench_env.setattr(panel, "strata_status", lambda *a, **k: {"running": False})
    with pytest.raises(panel.HTTPException) as ei:
        panel.api_benchmark_run(panel.BenchRunBody(engine="strata"))
    assert ei.value.status_code == 409


# ---------------------------------------------------------------- auto-tune lifecycle (items 1-5)
import threading  # noqa: E402
import time  # noqa: E402

import optimizer_agent as oa  # noqa: E402
from test_optimizer_agent import _make_stub_agent  # noqa: E402


class _Eng:
    """Minimal engine manager fake with a running flag and call log."""

    def __init__(self, running=False, model="", fail_stop=False, port=8830):
        self.running, self.model, self.fail_stop, self.port = running, model, fail_stop, port
        self.calls = []
        self.logbuf = []
        self.start_ok = lambda model: True

    def status(self, *a, **k):
        return {"running": self.running, "ready": self.running, "model": self.model, "port": self.port,
                "preset": "auto", "ctx": 8192, "profile": "flagship", "state": "ready" if self.running else "stopped"}

    def start(self, model, *a, **kw):
        self.calls.append(("start", model, kw))
        if not self.start_ok(model):
            self.running = False
            return {"ok": False, "error": "trial OOM"}
        self.running, self.model = True, model
        return {"ok": True, "running": True, "ready": True, "port": self.port}

    def stop(self):
        self.calls.append(("stop",))
        if self.fail_stop:
            raise RuntimeError("stop exploded")
        self.running = False
        return {"ok": True}


def _model_path(tmp_path):
    return str(tmp_path / "llama3-8b.gguf")


def test_tune_failure_rolls_back_and_stops_engine_not_running_at_snapshot(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path, launch_fn=lambda *a: {"ok": False, "error": "boom"})
    stops = []
    host.mgr.stop = lambda: stops.append(1) or {"ok": True}
    res = agent.start_tune(engine="llama", goal="balanced", model="Llama-3-8B-Q4_K_M", max_trials=2, sync_run=True)
    s = res["session"]
    assert s["state"] == "failed"
    assert s["restore"]["ok"] is True and s["restore"]["relaunched"] is True
    assert stops, "engine that was not running at snapshot time must be stopped on rollback"


def test_tune_winner_that_fails_to_start_falls_back_to_checkpoint(tmp_path):
    n = {"launch": 0}

    def launch(kind, model, kw):
        n["launch"] += 1
        return {"ok": False, "error": "winner OOM"} if n["launch"] == 3 else {"ok": True}

    agent, _, _, _ = _make_stub_agent(tmp_path, launch_fn=launch)
    res = agent.start_tune(engine="llama", goal="balanced", model="Llama-3-8B-Q4_K_M", max_trials=2, sync_run=True)
    s = res["session"]
    assert n["launch"] == 3
    assert s["state"] == "failed" and "winner OOM" in s["winner_error"]
    assert s["restore"]["ok"] is True


def test_tune_worker_crash_still_rolls_back(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)

    real = host.vitals

    def boom(refresh=False):
        if refresh:   # advise() reads cached vitals; the worker's fresh read crashes
            raise RuntimeError("sensor read failed")
        return real(refresh=False)

    host.vitals = boom
    res = agent.start_tune(engine="llama", goal="balanced", model="Llama-3-8B-Q4_K_M", max_trials=1, sync_run=True)
    assert res["session"]["state"] == "failed"
    assert "restore" in res["session"]


def test_tune_rollback_relaunches_engine_running_at_snapshot_and_waits(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path, launch_fn=lambda *a: {"ok": False, "error": "nope"})
    orig = _model_path(tmp_path)
    eng = _Eng(running=True, model=orig)
    # trial launches (which pass draft=) fail; only the checkpoint relaunch succeeds
    eng.start_ok = lambda m: "draft" not in eng.calls[-1][2]
    host.mgr = eng
    res = agent.start_tune(engine="llama", goal="balanced", model="Llama-3-8B-Q4_K_M", max_trials=1, sync_run=True)
    s = res["session"]
    # last manager call is the rollback relaunch of the original model, and it was awaited
    assert eng.calls[-1][0] == "start" and eng.calls[-1][1] == orig
    assert s["restore"]["ok"] is True and s["restore"].get("ready") is True


def test_tune_bench_targets_trial_engine_with_robust_settings(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)
    seen = []

    def bench(pk, mt, **kw):
        seen.append(kw)
        return {"tok_s": 40.0, "prompt_s": 300.0, "ttft_ms": 200, "vram_mb": 6000, "prefill_long_tps": 900.0}

    host.benchmark_run = bench
    agent.start_tune(engine="avalon", goal="fastest", max_trials=1, sync_run=True)
    assert seen and seen[0]["engine"] == "avalon"
    assert seen[0]["runs"] >= 3 and seen[0]["warmup"] is True
    assert seen[0]["prefill_tokens"] >= 512


def test_tune_vram_is_delta_and_calibration_skipped_with_other_engine(tmp_path):
    agent, store, _, host = _make_stub_agent(tmp_path)   # vitals used_mb=500, bench vram 14200
    samples = []
    store.record_vram_sample = lambda **kw: samples.append(kw)
    res = agent.start_tune(engine="llama", goal="balanced", model="Llama-3-8B-Q4_K_M", max_trials=1, sync_run=True)
    m = res["session"]["trials"][0]["metrics"]
    assert m["vram_is_delta"] is True and m["vram_mb"] == 14200 - 500
    assert samples and samples[0]["actual_mb"] == 13700

    samples.clear()
    host.smgr = _Eng(running=True, port=8086)   # Avalon also holds VRAM
    agent.start_tune(engine="llama", goal="balanced", model="Llama-3-8B-Q4_K_M", max_trials=1, sync_run=True)
    assert samples == []


def _blocking_bench(gate, entered):
    def bench(pk, mt):
        entered.set()
        gate.wait(5)
        return {"tok_s": 40.0, "prompt_s": 300.0, "ttft_ms": 200, "vram_mb": 6000}
    return bench


def test_stop_tune_joins_worker_before_rollback(tmp_path):
    gate, entered = threading.Event(), threading.Event()
    agent, _, mgr_calls, host = _make_stub_agent(tmp_path)
    host.benchmark_run = _blocking_bench(gate, entered)
    agent.start_tune(engine="llama", goal="balanced", model="Llama-3-8B-Q4_K_M", max_trials=3)
    assert entered.wait(5)
    threading.Timer(0.2, gate.set).start()
    res = agent.stop_tune(rollback=True, join_timeout=5)
    assert not agent._tune_thread.is_alive()
    n_after = len(mgr_calls)
    time.sleep(0.1)
    assert len(mgr_calls) == n_after, "no trial may be launched after the rollback"
    st = agent.tune_status()["session"]
    assert st["state"] == "cancelled"
    assert res["rollback"]["ok"] is True


def test_stop_tune_pending_when_worker_slow_worker_rolls_back_itself(tmp_path):
    gate, entered = threading.Event(), threading.Event()
    agent, _, _, host = _make_stub_agent(tmp_path)
    host.benchmark_run = _blocking_bench(gate, entered)
    agent.start_tune(engine="llama", goal="balanced", model="Llama-3-8B-Q4_K_M", max_trials=3)
    assert entered.wait(5)
    res = agent.stop_tune(join_timeout=0.01)
    assert res.get("pending") is True
    gate.set()
    agent._tune_thread.join(5)
    s = agent.tune_status()["session"]
    assert s["state"] == "cancelled" and s["restore"]["ok"] is True


def test_tune_speculation_respects_running_session(tmp_path):
    agent, _, _, _ = _make_stub_agent(tmp_path)
    agent._tune_session = {"id": "tune-x", "state": "running"}
    with pytest.raises(RuntimeError):
        agent.tune_speculation(model="Llama-3-8B-Q4_K_M", draft_candidates=[str(tmp_path / "d.gguf")])


def test_tune_speculation_failure_rolls_back_with_relaunch(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path, launch_fn=lambda *a: {"ok": False, "error": "bad"})
    stops = []
    host.mgr.stop = lambda: stops.append(1) or {"ok": True}
    with pytest.raises(RuntimeError):
        agent.tune_speculation(model="Llama-3-8B-Q4_K_M", draft_candidates=[str(tmp_path / "d.gguf")])
    s = agent.tune_status()["session"]
    assert s["kind"] == "speculation" and s["state"] == "failed"
    assert s["restore"]["relaunched"] is True and stops


def test_tune_speculation_without_apply_restores_checkpoint(tmp_path):
    agent, _, _, _ = _make_stub_agent(tmp_path)
    r = agent.tune_speculation(model="Llama-3-8B-Q4_K_M", draft_candidates=[str(tmp_path / "d.gguf")], apply_best=False)
    assert r["restore"] is not None and r["restore"]["ok"] is True
    assert agent.tune_status()["session"]["state"] == "done"


def test_start_speculation_background_job_reports_result(tmp_path):
    agent, _, _, _ = _make_stub_agent(tmp_path)
    st = agent.start_speculation(model="Llama-3-8B-Q4_K_M", draft_candidates=[str(tmp_path / "d.gguf")])
    assert st["session"]["kind"] == "speculation"
    agent._tune_thread.join(5)
    s = agent.tune_status()["session"]
    assert s["state"] == "done" and s["result"]["ok"] is True
    assert "verdict" in s["result"]


def test_killswitch_stops_every_engine_despite_failures_then_checkpoints(tmp_path):
    agent, store, _, host = _make_stub_agent(tmp_path)
    llama = _Eng(running=True, model=_model_path(tmp_path))
    avalon = _Eng(running=True, fail_stop=True, port=8086)
    host.mgr, host.smgr = llama, avalon
    strata_stopped = []
    host.strata_status = lambda refresh=False: {"running": True}
    host.strata_stop = lambda: strata_stopped.append(1) or {"ok": True}
    r = agent.emergency_killswitch()
    assert r["ok"] is False and "avalon" in r["errors"]
    assert "llama" in r["stopped"] and "strata" in r["stopped"] and strata_stopped
    cp = store.get_checkpoint(r["checkpoint_id"])
    # checkpoint taken after the stop still records what was running before it
    assert cp["snapshot"]["llama_status"]["running"] is True
    assert r["thermal_lockout"] is True and agent.thermal_lockout


def test_thermal_lockout_refuses_launches_until_cleared(tmp_path):
    agent, _, _, _ = _make_stub_agent(tmp_path)
    agent.emergency_killswitch()
    with pytest.raises(oa.ThermalLockoutError):
        agent.apply_config(engine="llama", config={"model": _model_path(tmp_path)}, launch=True)
    with pytest.raises(oa.ThermalLockoutError):
        agent.start_tune(engine="llama", goal="balanced", sync_run=True)
    with pytest.raises(oa.ThermalLockoutError):
        agent.tune_speculation(model="Llama-3-8B-Q4_K_M")
    ok, err = agent._launch_for_trial("llama", {"model": _model_path(tmp_path)})
    assert ok is False and "lockout" in err
    agent.clear_thermal_lockout()
    assert agent.apply_config(engine="llama", config={"model": _model_path(tmp_path)}, launch=True)["ok"]


def test_killswitch_cancels_running_tune_without_relaunch(tmp_path):
    gate, entered = threading.Event(), threading.Event()
    agent, _, mgr_calls, host = _make_stub_agent(tmp_path)
    host.benchmark_run = _blocking_bench(gate, entered)
    agent.start_tune(engine="llama", goal="balanced", model="Llama-3-8B-Q4_K_M", max_trials=3)
    assert entered.wait(5)
    n_before = len(mgr_calls)
    agent.emergency_killswitch()
    gate.set()
    agent._tune_thread.join(5)
    s = agent.tune_status()["session"]
    assert s["state"] == "cancelled"
    assert s["restore"]["relaunched"] is False
    assert len(mgr_calls) == n_before, "nothing may be launched after the killswitch"


def test_downshift_cancels_active_tune(tmp_path):
    gate, entered = threading.Event(), threading.Event()
    agent, _, _, host = _make_stub_agent(tmp_path)
    host.benchmark_run = _blocking_bench(gate, entered)
    agent.start_tune(engine="llama", goal="balanced", model="Llama-3-8B-Q4_K_M", max_trials=3)
    assert entered.wait(5)
    threading.Timer(0.2, gate.set).start()
    r = agent.downshift_active_engine()
    assert r["tune_cancelled"]["cancel_requested"] is True
    s = agent.tune_status()["session"]
    assert s["state"] == "cancelled" and s["restore"]["relaunched"] is False


def test_panel_eval_run_refused_during_thermal_lockout(monkeypatch):
    monkeypatch.setattr(panel.EVAL, "progress", lambda: {"running": False})
    panel.OPT_AGENT.set_thermal_lockout(True, "test")
    try:
        with pytest.raises(panel.HTTPException) as ei:
            panel.api_eval_run(panel.EvalRunBody(task_id="whatever"))
        assert ei.value.status_code == 409 and "thermal" in ei.value.detail
    finally:
        panel.OPT_AGENT.clear_thermal_lockout()
