#!/usr/bin/env python3
"""Quick setup: device detection, model choice per machine, and the one-click job (all stubbed)."""
import os
import struct
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if "panel" not in sys.modules:
    os.environ["HOME"] = tempfile.mkdtemp(prefix="inference-console-qs-")
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
import quickstart as Q  # noqa: E402
from fastapi import HTTPException  # noqa: E402

GEMMA_12B = {"general.architecture": "gemma4", "gemma4.block_count": 48, "gemma4.embedding_length": 3840,
             "gemma4.attention.head_count": 16, "gemma4.attention.head_count_kv": [8, 8, 8, 8, 8, 1] * 8,
             "gemma4.attention.key_length": 512, "gemma4.attention.value_length": 512,
             "gemma4.attention.key_length_swa": 256, "gemma4.attention.value_length_swa": 256,
             "gemma4.attention.sliding_window": 1024,
             "gemma4.attention.sliding_window_pattern": [True] * 5 + [False] + ([True] * 5 + [False]) * 7}


# ---------------------------------------------------------------- memory estimate
def test_sliding_window_layers_do_not_count_as_full_cache():
    lay = panel.kv_layout(GEMMA_12B)
    assert lay == {"window": 1024, "k": 8 * 512, "v": 8 * 512, "k_swa": 40 * 8 * 256, "v_swa": 40 * 8 * 256}
    meta = {"size": 7 << 30, "blocks": 48, "n_kv": 8, "k_len": 512, "v_len": 512, "ctx_len": 262144, "kv_layout": lay}
    vit = {"gpu": {"total_mb": 12288}, "mem": {"total_gb": 32}}
    est = lambda **k: panel.estimate_vram(meta, ctx=32768, vit=vit, srv_running=True, **k)["kv_total_mb"]
    assert 900 < est() < 1100                       # was ~24,500 when all 48 layers counted in full
    assert est(swa_full=True) > 10 * est()          # --swa-full really does cache everything
    assert panel.kv_layout({"general.architecture": "llama", "llama.block_count": 32}) is None


def test_layers_that_share_a_cache_are_counted_once():
    md = dict(GEMMA_12B, **{"gemma4.attention.shared_kv_layers": 24})
    assert panel.kv_layout(md)["k"] == 4 * 512
    oss = {"general.architecture": "gpt-oss", "gpt-oss.block_count": 24, "gpt-oss.attention.head_count": 64,
           "gpt-oss.attention.head_count_kv": 8, "gpt-oss.attention.key_length": 64, "gpt-oss.attention.sliding_window": 128}
    assert panel.kv_layout(oss)["k"] == panel.kv_layout(oss)["k_swa"] == 12 * 8 * 64      # built-in pattern: every other layer


# ---------------------------------------------------------------- detection and install
def test_devices_from_llama_server(tmp_path, monkeypatch):
    out = ("Available devices:\n  Vulkan0: Intel(R) UHD Graphics 770 (31987 MiB, 30000 MiB free)\n"
           "  Vulkan1: Intel(R) Arc(TM) A770 Graphics (16256 MiB, 15000 MiB free)\n")
    assert [d["integrated"] for d in panel.parse_devices(out)] == [True, False]
    srv = tmp_path / "llama-server"
    srv.write_text("#!/bin/sh\ncat <<'X'\n" + out + "X\n")
    srv.chmod(0o755)
    monkeypatch.setitem(panel.CFG, "server_binary", str(srv))
    try:
        g = panel.probe_engine_gpu(ttl=0)
        assert g["name"].startswith("Intel(R) Arc") and g["total_mb"] == 16256 and g["used_mb"] == 1256 and not g["unified"]
        srv.write_text("#!/bin/sh\necho 'Available devices:'\n")
        os.utime(srv, (1, 1))
        assert panel.probe_engine_gpu() is None and panel._engine_gpu["key"]     # certain: no device
    finally:
        panel._engine_gpu.update(key=None, ts=0.0, gpu=None)


def test_cuda_pick_matches_the_os_and_brings_its_runtime():
    names = ["cudart-llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz",
             "llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama-b1-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"]
    assets = [{"name": n, "browser_download_url": n} for n in names]
    lin = panel._pick_llama_asset(assets, "linux", "x86_64", "cuda")["name"]
    win = panel._pick_llama_asset(assets, "win32", "AMD64", "cuda")["name"]
    assert lin == names[2] and win == names[3]
    assert panel._cudart_for(lin, assets)["name"] == names[0] and panel._cudart_for(win, assets)["name"] == names[4]
    assert panel._cudart_for("llama-b1-bin-macos-arm64.tar.gz", assets) is None


@pytest.mark.parametrize("sees_gpu,want", [(True, ["cuda"]), (False, ["cuda", "vulkan"])])
def test_nvidia_install_falls_back_when_the_cuda_build_sees_nothing(monkeypatch, sees_gpu, want):
    tried = []
    monkeypatch.setattr(panel.sys, "platform", "linux")
    monkeypatch.setattr(panel.shutil, "which", lambda n: "/usr/bin/" + n)
    monkeypatch.setattr(panel, "_install_llama_build", tried.append)
    monkeypatch.setattr(panel, "probe_engine_gpu", lambda ttl=60: {"name": "x"} if sees_gpu else None)
    panel._install_llama("auto")
    assert tried == want


# ---------------------------------------------------------------- choosing
@pytest.fixture()
def box(monkeypatch, tmp_path):
    """box(gpu_mb, ram_gb, models=[]) sets up a Linux machine and returns quickstart.plan."""
    monkeypatch.setattr(Q, "sys", type("S", (), {"platform": "linux"}))
    monkeypatch.setitem(panel.CFG, "model_dirs", [str(tmp_path)])
    monkeypatch.setitem(panel.CFG, "server_binary", str(tmp_path / "none"))
    monkeypatch.setattr(panel, "AVALON_BIN", str(tmp_path / "no-avalon"))
    monkeypatch.setattr(Q, "_disk_free_gb", lambda: 500.0)

    def setup(gpu_mb, ram, models=(), used=0):
        v = {"mem": {"total_gb": ram, "used_gb": 4}, "cpu": {"cores": 16}}
        if gpu_mb:
            v["gpu"] = {"name": "Card", "total_mb": gpu_mb, "used_mb": used}
        monkeypatch.setattr(panel, "vitals", lambda refresh=False: v)
        monkeypatch.setattr(panel, "scan_models", lambda: {"models": list(models), "mmproj": []})
        return Q.plan
    return setup


@pytest.mark.parametrize("gpu,ram", [(4096, 16), (6144, 16), (8188, 16), (12288, 32), (16368, 64), (24564, 64), (49140, 128), (0, 8), (0, 16), (0, 64)])
@pytest.mark.parametrize("use", list(Q.USES))
def test_every_ordinary_computer_gets_a_pick_that_fits(box, gpu, ram, use):
    p = box(gpu, ram)(use)
    pick = p["pick"]
    assert pick and pick["size_gb"] < ram, (gpu, ram, use)
    assert pick["fit"] == ("cpu" if not gpu else pick["fit"]) and pick["why"] and pick["fit_text"] and pick["speed"]
    if gpu >= 8000 and use != "coding":
        assert pick["fit"] == "full"


def test_what_is_open_right_now_does_not_shrink_the_plan(box):
    assert box(24564, 64)("chat")["pick"]["id"] == box(24564, 64, used=20000)("chat")["pick"]["id"]


def test_a_model_already_here_wins_unless_a_download_is_clearly_better(box):
    mine = lambda name, gb: {"path": f"/m/{name}.gguf", "name": name, "size": int(gb * Q.GB), "arch": "qwen35", "blocks": 32, "n_kv": 4,
                             "k_len": 256, "v_len": 256, "attn_layers": 8, "ctx_len": 262144, "moe": False, "vl": False, "mmproj": None}
    p = box(12288, 32, [mine("Qwen3.5-9B-Q6_K", 6.95)])("chat")
    assert p["pick"]["local"] and p["pick"]["path"].endswith("Q6_K.gguf")
    assert "qwen35-9b" not in [a["id"] for a in p["alternatives"]]            # not offered as a download too
    tiny = box(24564, 64, [mine("Tiny-1B-Q4_K_M", 0.7)])("chat")
    assert not tiny["pick"]["local"]


def test_no_disk_space_is_said_plainly(box, monkeypatch):
    plan = box(8188, 16)
    monkeypatch.setattr(Q, "_disk_free_gb", lambda: 3.0)
    p = plan("chat")
    assert p["pick"] is None and "disk space" in p["note"]


# ---------------------------------------------------------------- the job
@pytest.fixture()
def job(box, monkeypatch, tmp_path):
    """Everything the job calls, stubbed; returns a log of what ran."""
    box(12288, 32)
    ran, srv = [], {"running": False, "ready": False}
    state = {"installed": False, "crashes": 0}
    monkeypatch.setattr(Q, "POLL_S", 0.01)
    monkeypatch.setattr(panel, "bin_caps", lambda b: {"exists": state["installed"]})
    monkeypatch.setattr(panel, "probe_engine_gpu", lambda ttl=60: {"name": "Card"})

    def setup_start(name, fn):
        ran.append("install")
        state["installed"] = True
        panel.SETUP_JOB.update(state="done", log=deque(["done."]))
    monkeypatch.setattr(panel, "_setup_start", setup_start)
    files = {"gemma-4-12b-it-Q4_K_M.gguf": 100, "mmproj-F16.gguf": 10}
    monkeypatch.setattr(panel, "api_hf_files", lambda repo, recursive=False: [{"path": p, "size": s} for p, s in files.items()])

    def pull(b):
        ran.append("download " + ",".join(b.files))
        for f in b.files:
            panel.DOWNLOADS[f] = {"id": f, "status": state.get("dl", "done"), "done": 1, "dest": str(tmp_path / f), "error": state.get("dl_error", "")}
        return {"started": list(b.files)}
    monkeypatch.setattr(panel, "api_hf_pull", pull)
    monkeypatch.setattr(panel, "api_cancel", lambda b: ran.append("pause " + b.id))
    cfg = {"model": "m.gguf", "preset": "dense-gpu", "ngl": 99, "ctx": 16384}
    ag = panel.OPT_AGENT
    monkeypatch.setattr(ag, "advise", lambda **k: {"config": dict(cfg), "plain": {"tone": "ok", "verdict": "Fits"}})

    def apply(**k):
        ran.append(f"launch ctx={k['config']['ctx']}")
        ok = state["crashes"] <= 0
        state["crashes"] -= 1
        srv.update(running=ok, ready=ok)
    monkeypatch.setattr(ag, "apply_config", apply)
    monkeypatch.setattr(ag, "diagnose_failure", lambda **k: {
        "fix_config": state.get("fix", {**cfg, "ctx": 8192}), "plain": {"what": "Ran out of graphics memory", "todo": "Use a smaller model"}})
    monkeypatch.setattr(ag, "_blocks_of", lambda c: 48)
    monkeypatch.setattr(panel, "_gpu_busy", lambda e="": None)
    monkeypatch.setattr(panel.MGR, "status", lambda: dict(srv))
    monkeypatch.setattr(panel, "api_benchmark_run", lambda b: ran.append("bench") or {"tok_s": 42.0})

    def go(**kw):
        Q.api_start(Q.StartBody(confirm=True, **kw))
        Q.JOB["thread"].join(5)
        return Q.job()
    yield type("J", (), {"go": staticmethod(go), "ran": ran, "state": state})
    Q.JOB.clear()
    Q.JOB["state"] = "idle"
    panel.DOWNLOADS.clear()
    panel.SETUP_JOB.update(name=None, state="idle", log=deque(maxlen=500))


def test_one_click_installs_downloads_tunes_starts_and_checks(job):
    j = job.go(use="chat")
    assert j["state"] == "done", j["error"]
    assert job.ran == ["install", "download gemma-4-12b-it-Q4_K_M.gguf,mmproj-F16.gguf", "launch ctx=16384", "bench"]
    assert [s["state"] for s in j["steps"]] == ["done"] * 5
    assert j["result"]["tok_s"] == 42.0 and j["result"]["settings"][0]["label"] == "Conversation length"
    assert "thread" not in j


def test_a_crash_on_start_is_retried_with_the_agents_fix(job):
    job.state["crashes"] = 1
    assert job.go()["state"] == "done"
    assert job.ran[-3:] == ["launch ctx=16384", "launch ctx=8192", "bench"]


def test_failures_say_what_to_do(job):
    job.state.update(crashes=9, fix=None)
    j = job.go()
    assert j["state"] == "failed" and "Ran out of graphics memory" in j["error"]
    assert next(s for s in j["steps"] if s["id"] == "start")["state"] == "failed"
    job.state.update(crashes=0, dl="error", dl_error="connection reset")
    j = job.go()
    assert j["state"] == "failed" and "connection reset" in j["error"] and "Try again" in j["error"]


def test_memory_held_by_another_app_is_named_instead_of_running_slowly(job, monkeypatch):
    v = {"mem": {"total_gb": 32}, "gpu": {"name": "Card", "total_mb": 12288, "used_mb": 9000}}
    monkeypatch.setattr(panel, "vitals", lambda refresh=False: v)
    monkeypatch.setattr(panel.OPT_AGENT, "advise", lambda **k: {
        "config": {"model": "m.gguf", "ngl": 10, "ctx": 16384}, "plain": {"tone": "warn", "verdict": "Slow"}})
    j = job.go()
    assert j["state"] == "failed" and "8.8 GB of graphics memory" in j["error"] and "Try again" in j["error"]
    assert not [x for x in job.ran if x.startswith("launch")]


def test_nothing_happens_without_confirm_and_only_offered_models_run(job):
    for body, code in ((Q.StartBody(), 400), (Q.StartBody(confirm=True, pick="/etc/passwd"), 404)):
        with pytest.raises(HTTPException) as e:
            Q.api_start(body)
        assert e.value.status_code == code
    assert job.ran == []


def test_cancel_pauses_the_download(job):
    job.state["dl"] = "downloading"
    Q.api_start(Q.StartBody(confirm=True))
    t0 = time.time()
    while not job.ran[-1].startswith("download") and time.time() - t0 < 3:
        time.sleep(0.01)
    with pytest.raises(HTTPException):
        Q.api_start(Q.StartBody(confirm=True))            # one at a time
    Q.api_cancel()
    Q.JOB["thread"].join(5)
    assert Q.job()["state"] == "cancelled" and "pause mmproj-F16.gguf" in job.ran and "bench" not in job.ran


# ---------------------------------------------------------------- Avalon
def _binary(path, *archs):
    path.write_bytes(b"\x7fELF " + b"".join(a.encode() + b"\0" for a in ("qwen2moe", "gemma2", *archs)))
    return str(path)


@pytest.fixture()
def avalon(monkeypatch, tmp_path):
    """An Avalon build that knows Flash-Next, Gemma 4 and Qwen3.5, beside a llama.cpp without Flash-Next."""
    def built():                                    # after `box`, which starts without one
        monkeypatch.setattr(panel, "AVALON_BIN", _binary(tmp_path / "avalon", "qwen4exp", "gemma4", "qwen35"))
        monkeypatch.setitem(panel.CFG, "server_binary", _binary(tmp_path / "llama", "gemma4", "qwen35"))
    return built


def _file(tmp_path, name, arch, gb=5.0, **kw):
    f = tmp_path / f"{name}.gguf"
    with open(f, "wb") as fh:
        fh.truncate(2_000_000)
    return {"path": str(f), "name": name, "size": int(gb * Q.GB), "arch": arch, "blocks": 32, "n_kv": 4, "k_len": 256, "v_len": 256,
            "attn_layers": 8, "ctx_len": 262144, "moe": False, "vl": False, "mmproj": None, "weight_split": None, **kw}


def _all(p):
    return [x for x in [p["pick"], *p["alternatives"]] if x]


def test_avalon_leads_for_flash_next_and_is_offered_for_other_models(box, avalon, tmp_path):
    flash = _file(tmp_path, "Qwen3.8-Flash-Next-UD-IQ4_XS", "qwen4exp", 87, moe=True, experts=512)
    dense = _file(tmp_path, "Qwen3.5-9B-Q6_K", "qwen35", 6.95)
    odd = _file(tmp_path, "Other-8B-Q4_K_M", "nemochonk", 5)
    plan = box(20464, 62, [flash, dense, odd])
    assert "avalon" not in str([c["engines"] for c in _all(plan("chat"))])          # not built: as before
    avalon()
    got = {c["name"]: c for c in _all(plan("chat"))}
    assert got["Qwen3.8-Flash-Next-UD-IQ4_XS"]["engines"] == ["avalon"]              # this llama.cpp cannot read it
    assert got["Qwen3.5-9B-Q6_K"]["engines"] == ["llama", "avalon"]
    assert "Other-8B-Q4_K_M" not in got                                              # neither build knows it
    small = box(8188, 16, [flash])("chat")
    assert not any(c["engines"][0] == "avalon" for c in _all(small))                 # too small for Flash-Next


def test_the_avalon_download_shows_only_where_avalon_can_run_it(box, avalon):
    plan, there = box(20464, 62), lambda p: [c for c in _all(p) if c["id"] == "flash-next-avalon"]
    assert not there(plan("chat"))
    avalon()
    for use in ("chat", "coding", "docs", "speed"):
        assert there(plan(use))[0]["engines"] == ["avalon"], use
    assert plan("chat")["pick"]["id"] != "flash-next-avalon"                         # 90 GB is a choice, not the default


def test_a_half_downloaded_pack_is_not_offered_as_a_model(box, avalon, tmp_path):
    part = _file(tmp_path, "Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033", "qwen4exp", 36, moe=True)
    part["shards"] = [{"path": part["path"], "size": 1, "name": "x"}]
    plan = box(20464, 62, [part])
    avalon()
    assert not any(c["local"] for c in _all(plan("chat")))


@pytest.fixture()
def avjob(job, avalon, monkeypatch, tmp_path):
    avalon()
    ran, av = job.ran, {"running": False}
    flash = _file(tmp_path, "Qwen3.8-Flash-Next-UD-IQ4_XS", "qwen4exp", 87, moe=True)
    dense = _file(tmp_path, "Qwen3.5-9B-Q6_K", "qwen35", 6.95)
    monkeypatch.setattr(panel, "vitals", lambda refresh=False: {"mem": {"total_gb": 62}, "gpu": {"name": "Card", "total_mb": 20464, "used_mb": 0}})
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": [flash, dense], "mmproj": []})
    monkeypatch.setattr(panel, "bin_caps", lambda b: {"exists": True})
    monkeypatch.setattr(panel, "_save_config_secure", lambda *a, **k: None)
    for k, v in {"avalon_model": "", "avalon_draft": "", "avalon_tune": {"compact": {"ctx": 131072, "draft_n": 0}}}.items():
        monkeypatch.setitem(panel.CFG, k, v)
    panel._avalon_target_invalidate()
    monkeypatch.setattr(panel.SMGR, "status", lambda: dict(av))
    monkeypatch.setattr(panel.SMGR, "stop", lambda: ran.append("stop avalon") or av.update(running=False, state="") or {})
    llama = {"running": True, "ready": True}
    monkeypatch.setattr(panel.MGR, "status", lambda: dict(llama))
    monkeypatch.setattr(panel.MGR, "stop", lambda: ran.append("stop llama") or llama.update(running=False, ready=False) or {})

    def apply(**k):
        c = k["config"]
        ran.append((k["engine"], c.get("profile"), c["ctx"], Path(str(panel._avalon_target()["model"])).stem if k["engine"] == "avalon" else ""))
        ok = job.state["crashes"] <= 0
        job.state["crashes"] -= 1
        (av if k["engine"] == "avalon" else llama).update(running=ok, ready=ok, state="ready" if ok else "")
    monkeypatch.setattr(panel.OPT_AGENT, "apply_config", apply)
    yield type("A", (), dict(go=job.go, ran=ran, state=job.state, flash=flash["path"], dense=dense["path"], av=av, llama=llama))
    panel._avalon_target_invalidate()


def test_flash_next_starts_in_avalon_with_the_saved_settings(avjob):
    j = avjob.go(pick=avjob.flash)
    assert j["state"] == "done", j["error"]
    assert avjob.ran == ["stop llama", ("avalon", "compact", 131072, "Qwen3.8-Flash-Next-UD-IQ4_XS"), "bench"]
    assert panel.CFG["avalon_model"] == avjob.flash and j["pick"]["engine"] == "avalon"


def test_another_model_can_be_sent_to_avalon_and_back(avjob):
    j = avjob.go(pick=avjob.dense, engine="avalon")
    assert j["state"] == "done", j["error"]
    assert avjob.ran[1] == ("avalon", "everyday", 16384, "Qwen3.5-9B-Q6_K")            # its own profile and size
    assert panel.CFG["avalon_tune"] == {"compact": {"ctx": 131072, "draft_n": 0}}
    assert next(s for s in j["result"]["settings"] if s["key"] == "draft")["value"] == "Off"      # it has no draft file
    env = panel.OPT_AGENT.environment()["active"]
    assert (env["engine"], env["ready"]) == ("avalon", True) and next(s for s in env["settings"] if s["key"] == "draft")["value"] == "Off"
    avjob.ran.clear()
    assert avjob.go(pick=avjob.dense)["state"] == "done"                              # default engine: llama.cpp
    assert avjob.ran[0] == "stop avalon" and avjob.ran[1][0] == "llama"


def test_avalon_goes_back_to_its_previous_model_after_a_failed_start(avjob):
    panel.CFG["avalon_model"] = avjob.dense
    panel._avalon_target_invalidate()
    avjob.state.update(crashes=9, fix=None)
    j = avjob.go(pick=avjob.flash)
    assert j["state"] == "failed" and panel.CFG["avalon_model"] == avjob.dense


def test_only_an_engine_that_can_run_the_model_is_accepted(avjob):
    with pytest.raises(HTTPException) as e:
        Q.api_start(Q.StartBody(confirm=True, pick=avjob.flash, engine="llama"))
    assert e.value.status_code == 400 and "llama.cpp cannot run" in e.value.detail and avjob.ran == []


def test_a_split_download_gets_every_part_a_few_at_a_time_and_keeps_finished_ones(box, monkeypatch, tmp_path):
    box(20464, 62)
    monkeypatch.setattr(Q, "POLL_S", 0.001)
    e = next(x for x in Q.CATALOG if x["id"] == "flash-next-avalon")
    parts = [e["files"][0][0].replace("00001-of", f"{i:05d}-of") for i in range(1, 34)]
    monkeypatch.setattr(panel, "api_hf_files", lambda repo, recursive=False: [{"path": p, "size": 10} for p in parts + [e["extra"][0][0]] * recursive])
    folder = panel.pull_dir(e["repo"])
    folder.mkdir(parents=True)
    (folder / parts[1]).write_bytes(b"x" * 10)
    batches = []

    def pull(b):
        batches.append(list(b.files))
        for f in b.files:
            panel.DOWNLOADS[f] = {"id": f, "status": "done", "done": 10}
        return {"started": list(b.files)}
    monkeypatch.setattr(panel, "api_hf_pull", pull)
    Q.JOB.clear()
    Q.JOB.update(state="running", steps=[{"id": "model", "state": "pending"}])
    try:
        path = Q._do_model({"id": e["id"], "file": parts[0]})
    finally:
        Q.JOB.clear()
        Q.JOB["state"] = "idle"
        panel.DOWNLOADS.clear()
    asked = [f for b in batches for f in b]
    assert path == str(folder / parts[0]) and max(map(len, batches)) <= 4
    assert sorted(asked) == sorted([p for p in parts if p != parts[1]] + [e["extra"][0][0]])
