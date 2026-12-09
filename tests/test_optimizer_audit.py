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
