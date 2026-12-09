"""Regression tests for the agent-value fixes: measured VRAM budget (F-A), MoE sizing from the
GGUF tensor table plus the --no-kv-offload rung (F-B), and the small-model commentary gate (F-C)."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import test_optimizer_agent as toa  # noqa: E402  (sets HOME to a temp dir before panel import)
import gguf_tensors  # noqa: E402
import panel  # noqa: E402
import vram_budget  # noqa: E402

MB = 1048576

# What the Acer reported while production llama-server held 3.8 GB of a 6 GB RTX 3060 Laptop.
SMI_GPU = "3855, 6144, 3, 52, NVIDIA GeForce RTX 3060 Laptop GPU\n"
SMI_APPS = "1063916, 3844\n"


# ---------------------------------------------------------------- F-A budget
def test_parse_nvidia_smi_rows():
    assert vram_budget.parse_gpu_query("6144, 3855\n") == {"total_mb": 6144, "used_mb": 3855}
    apps = vram_budget.parse_compute_apps("1063916, 3844\n2001, [N/A]\ngarbage\n")
    assert apps == [{"pid": 1063916, "used_mb": 3844}, {"pid": 2001, "used_mb": None}]


def test_probe_compute_apps_uses_the_query_and_labels():
    seen = []

    def runner(args):
        seen.append(args)
        return SMI_APPS

    apps = vram_budget.probe_compute_apps(runner=runner)
    assert seen == [["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]]
    assert apps[0]["pid"] == 1063916 and apps[0]["used_mb"] == 3844
    assert vram_budget.probe_compute_apps(runner=lambda a: (_ for _ in ()).throw(OSError("no smi"))) is None


def _gpu(procs=None):
    return {"total_mb": 6144, "used_mb": 3855, "source": "nvidia-smi",
            "procs": procs if procs is not None else [{"pid": 1063916, "used_mb": 3844, "name": "llama-server", "model": "/m/q.gguf"}]}


def test_other_process_vram_is_never_reclaimable():
    b = vram_budget.compute_budget(_gpu(), own_pids=set(), reserve_mb=512)
    # 6144 total - 3844 (pid) - 11 unattributed driver memory - 512 headroom
    assert b["usable_mb"] == 6144 - 3855 - 512
    assert b["other_mb"] == 3855
    assert "held by other processes (pid 1063916 llama-server)" in b["text"]
    assert b["text"].startswith("usable ~1.7 GB: 6.0 GB total, 3.8 GB held by other processes")


def test_own_engine_vram_is_reclaimable():
    b = vram_budget.compute_budget(_gpu(), own_pids={1063916}, reserve_mb=512)
    assert b["usable_mb"] == 6144 - 11 - 512
    assert b["own_mb"] == 3844 and "reclaimable" in b["text"]
    # Not reclaimable when the caller is not planning a relaunch of it.
    b2 = vram_budget.compute_budget(_gpu(), own_pids={1063916}, reserve_mb=512, reclaim_own=False)
    assert b2["usable_mb"] == 6144 - 3855 - 512


def test_named_replacement_is_reclaimable_and_said():
    b = vram_budget.compute_budget(_gpu(), own_pids=set(), reclaim_pids={1063916}, reserve_mb=512)
    assert b["usable_mb"] == 6144 - 11 - 512 and b["reclaimed_pids"] == [1063916]
    assert "counted as reclaimable because this plan replaces it" in b["text"]


def test_driver_reserve_from_memory_free_is_held():
    """The Acer reports used 3855 but free 2003 of 6144: 286 MiB is driver-reserved."""
    b = vram_budget.compute_budget(dict(_gpu(), free_mb=2003), own_pids=set(), reserve_mb=512)
    assert b["usable_mb"] == 2003 - 512 and b["other_mb"] == 6144 - 2003
    b2 = vram_budget.compute_budget(dict(_gpu(), free_mb=2003), reclaim_pids={1063916}, reserve_mb=512)
    assert b2["usable_mb"] == 2003 + 3844 - 512


def test_na_rows_count_as_held():
    b = vram_budget.compute_budget(_gpu([{"pid": 5, "used_mb": None}]), own_pids=set(), reserve_mb=512)
    assert b["other_mb"] == 3855 and b["usable_mb"] == 6144 - 3855 - 512


def test_amd_subtracts_own_usage_only_when_known():
    g = {"total_mb": 20480, "used_mb": 9000, "source": "amdgpu-sysfs", "own_vram_mb": 8000}
    assert vram_budget.compute_budget(g, own_pids={7}, reserve_mb=512)["usable_mb"] == 20480 - 1000 - 512
    unknown = dict(g, own_vram_mb=None)
    assert vram_budget.compute_budget(unknown, own_pids={7}, reserve_mb=512) is None   # old heuristic
    nothing = {"total_mb": 20480, "used_mb": 9000}
    assert vram_budget.compute_budget(nothing, own_pids=set()) is None


def test_estimate_vram_and_models_tab_share_the_measured_budget(monkeypatch):
    vit = {"gpu": {**_gpu(), "name": "RTX 3060 Laptop"}, "mem": {"total_gb": 62.0, "used_gb": 20.0}}
    meta = {"size": 300 * MB, "blocks": 32, "n_kv": 5, "k_len": 64, "v_len": 64, "moe": False}
    monkeypatch.setitem(panel.CFG, "vram_reserve_mb", 512)
    fit = panel.estimate_vram(meta, ctx=8192, vit=vit, srv_running=False)
    assert fit["usable_mb"] == 6144 - 3855 - 512, "old code reported 5,632 here"
    assert "pid 1063916" in fit["budget_breakdown"]
    # /api/models uses the same estimator and the same snapshot
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": [dict(meta, path="/m/x.gguf", name="x")], "mmproj": []})
    monkeypatch.setattr(panel, "vitals", lambda refresh=False: vit)
    monkeypatch.setattr(panel, "bin_caps", lambda b: {"exists": True})

    class St:
        def status(self):
            return {"running": False}

    monkeypatch.setattr(panel, "MGR", St())
    monkeypatch.setattr(panel, "SMGR", St())
    data = panel.api_models()
    assert data["models"][0]["fit"]["usable_mb"] == fit["usable_mb"]


def test_unmeasured_gpu_keeps_old_heuristic():
    vit = {"gpu": {"total_mb": 6144, "used_mb": 3855}, "mem": {"total_gb": 62.0, "used_gb": 20.0}}
    fit = panel.estimate_vram({"size": 300 * MB, "blocks": 32}, vit=vit, srv_running=False)
    assert fit["budget_breakdown"] is None and fit["budget_mb"] == 6144 - 1024


# ---------------------------------------------------------------- F-B tensor table
def _gguf_bytes(tensors, extra_kv=()):
    """Minimal GGUF v3: two KVs and a tensor table; data is zero-filled."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kvs = [s("general.architecture") + struct.pack("<I", 8) + s("testmoe"),
           s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)]
    kvs += list(extra_kv)
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
    off = 0
    infos = b""
    sizes = []
    for name, shape, gtype, nbytes in tensors:
        infos += s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        infos += struct.pack("<IQ", gtype, off)
        sizes.append(nbytes)
        off += nbytes + ((-nbytes) % 32)
    out += infos
    out += b"\0" * ((-len(out)) % 32)
    return out + b"\0" * off


def test_tensor_table_sizes_and_expert_split(tmp_path):
    q5k = 176 / 256     # bytes per element
    tensors = [
        ("token_embd.weight", [256, 1000], 12, 1000 * 144),               # Q4_K, host only
        ("output.weight", [256, 1000], 14, 1000 * 210),                   # Q6_K
        ("blk.0.attn_q.weight", [256, 512], 13, int(256 * 512 * q5k)),
        ("blk.0.ffn_gate_inp.weight", [256, 8], 0, 256 * 8 * 4),         # router, F32
        ("blk.0.ffn_up_shexp.weight", [256, 512], 13, int(256 * 512 * q5k)),
        ("blk.0.ffn_gate_exps.weight", [256, 512, 8], 13, int(256 * 512 * 8 * q5k)),
        ("blk.0.ffn_down_exps.weight", [512, 256, 8], 14, 512 * 8 * 210),
        ("blk.1.ffn_up_exps.weight", [256, 512, 8], 99, 4096),            # unknown type: offset gap
    ]
    p = tmp_path / "m.gguf"
    p.write_bytes(_gguf_bytes(tensors))
    tt = gguf_tensors.read_tensor_table(p)
    by = {t["name"]: t for t in tt}
    for name, _shape, gtype, nbytes in tensors:
        if gtype != 99:
            assert by[name]["nbytes"] == nbytes, name
    assert by["blk.1.ffn_up_exps.weight"]["nbytes"] == 4096
    sp = gguf_tensors.split_weights(tt)
    exp = by["blk.0.ffn_gate_exps.weight"]["nbytes"] + by["blk.0.ffn_down_exps.weight"]["nbytes"] + 4096
    assert sp["expert_bytes"] == exp
    assert sp["host_only_bytes"] == 1000 * 144
    assert sp["shared_expert_bytes"] == by["blk.0.ffn_up_shexp.weight"]["nbytes"]
    assert sp["hot_bytes"] == sum(t["nbytes"] for t in tt) - exp - 1000 * 144
    assert sp["per_layer_expert_bytes"] == [exp - 4096, 4096]
    assert sp["n_vocab"] == 1000
    assert gguf_tensors.weight_split(str(p)) == sp


def test_recurrent_layers_array_gives_attention_layer_count(tmp_path):
    kv = (struct.pack("<Q", len(b"testmoe.attention.recurrent_layers")) + b"testmoe.attention.recurrent_layers"
          + struct.pack("<IIQ", 9, 7, 8) + bytes([1, 1, 1, 0, 1, 1, 1, 0]))
    p = tmp_path / "h.gguf"
    p.write_bytes(_gguf_bytes([("output.weight", [4, 4], 0, 64)], extra_kv=[kv]))
    md = panel.gguf_metadata(p)
    assert md["testmoe.attention_layer_count"] == 2


# Synthetic Qwen4-35B-A3B Q5_K_M: numbers from the production file's tensor table.
def _qwen4_meta(path):
    per_layer = 545 * MB
    return {
        "name": "Qwen4-35B-A3B-Heretic-Q5_K_M", "path": str(path), "arch": "qwen4exp", "quant": "Q5_K_M",
        "size": 37725 * MB, "blocks": 40, "attn_layers": 10, "n_kv": 2, "k_len": 256, "v_len": 256,
        "ctx_len": 1048576, "moe": True, "experts": 256, "experts_used": 8, "vl": False, "pinned": True,
        "weight_split": {"hot_bytes": 2153 * MB, "expert_bytes": 40 * per_layer, "host_only_bytes": 13761 * MB,
                         "shared_expert_bytes": 85 * MB, "per_layer_expert_bytes": [per_layer] * 40,
                         "n_vocab": 248320},
    }


def _acer_vit(model_path):
    return {"gpu": {"name": "RTX 3060 Laptop", "total_mb": 6144, "used_mb": 3855, "source": "nvidia-smi",
                    "procs": [{"pid": 1063916, "used_mb": 3844, "name": "llama-server", "model": str(model_path)}]},
            "mem": {"total_gb": 62.0, "used_gb": 20.0}, "cpu": {"cores": 16}}


def test_moe_128k_plan_keeps_kv_in_ram_and_matches_real_footprint(tmp_path):
    mp = tmp_path / "Qwen4-35B-A3B-Heretic-Q5_K_M.gguf"
    agent, _, _, _ = toa._make_stub_agent(tmp_path, models=[_qwen4_meta(mp)], vit=_acer_vit(mp))
    r = agent.advise(engine="llama", model="Qwen4-35B", constraints={"ctx": 131072}, use_llm=False)
    moe, cfg = r["moe"], r["config"]
    assert moe["feasible"] is True, moe["notes"]
    assert cfg["ctx"] == 131072 and cfg["ngl"] == 99
    assert cfg["ncmoe"] >= 30, "experts of most layers must stay in RAM"
    assert cfg.get("knobs", {}).get("no_kv_offload") is True and moe["kv_placement"] == "system_ram"
    # Production runs -ngl 99 --cpu-moe --no-kv-offload -c 131072 in 3844 MiB.
    assert abs(moe["gpu_hot_path_mb"] - 3844) / 3844 < 0.25, moe["gpu_hot_path_mb"]
    text = " ".join(r["notes"])
    assert "--no-kv-offload" in text and "slower" in text
    assert "already serves this file" in text and "replacement" in text


def test_moe_32k_plan_keeps_kv_on_gpu(tmp_path):
    mp = tmp_path / "Qwen4-35B-A3B-Heretic-Q5_K_M.gguf"
    agent, _, _, _ = toa._make_stub_agent(tmp_path, models=[_qwen4_meta(mp)], vit=_acer_vit(mp))
    r = agent.advise(engine="llama", model="Qwen4-35B", constraints={"ctx": 32768}, use_llm=False)
    assert r["moe"]["feasible"] is True and r["moe"]["kv_placement"] == "gpu"
    assert not r["config"].get("knobs", {}).get("no_kv_offload")


def test_other_users_vram_is_not_reclaimed_for_a_different_model(tmp_path):
    mp = tmp_path / "Qwen4-35B-A3B-Heretic-Q5_K_M.gguf"
    vit = _acer_vit("/elsewhere/other-model.gguf")
    agent, _, _, _ = toa._make_stub_agent(tmp_path, models=[_qwen4_meta(mp)], vit=vit)
    r = agent.advise(engine="llama", model="Qwen4-35B", constraints={"ctx": 131072}, use_llm=False)
    assert r["fit"]["usable_mb"] == 6144 - 3855 - 512
    assert "pid 1063916" in r["notes"][0]
    assert r["moe"]["feasible"] is False


def test_dense_small_model_gets_specific_full_gpu_reasoning(tmp_path):
    meta = {"name": "SmolLM2-360M-Instruct-Q4_K_M", "path": str(tmp_path / "smol.gguf"), "arch": "llama",
            "size": 258 * MB, "blocks": 32, "n_kv": 5, "k_len": 64, "v_len": 64, "ctx_len": 8192,
            "moe": False, "vl": False, "params": "360M"}
    agent, _, _, _ = toa._make_stub_agent(tmp_path, models=[meta], vit=_acer_vit("/x"))
    r = agent.advise(engine="llama", model="SmolLM2", use_llm=False)
    assert r["config"]["ngl"] == 99 and r["moe"]["strategy"] == "dense_full_gpu"
    text = "\n".join(r["notes"])
    assert "all 32 layers go on the GPU" in text and "GPU footprint" in text and "Context 8,192" in text
    assert len(r["notes"]) >= 3


# ---------------------------------------------------------------- F-C commentary gate
def _gate_agent(tmp_path, params, size_mb, **cfg):
    meta = {"name": "Served", "path": str(tmp_path / "served.gguf"), "size": size_mb * MB, "params": params,
            "blocks": 24, "moe": False}
    agent, _, _, host = toa._make_stub_agent(tmp_path, models=[meta])
    host.cfg.update({"agent_llm_fallback_local": True, **cfg})
    host.chat_target = lambda: (8091, "")
    host.mgr.status = lambda: {"running": True, "model": meta["path"], "port": 8091}
    return agent, host


def test_small_served_model_skips_fallback_commentary(tmp_path):
    agent, _ = _gate_agent(tmp_path, "360M", 258)
    st = agent.llm_status()
    assert st["available"] is False and st["local_skipped"]["params_b"] == 0.36
    footer = agent._commentary_skipped_footer()
    assert "No LLM commentary" in footer and "Agent → LLM Provider" in footer and "0.36B" in footer
    assert agent._commentary_skipped_footer() == "", "the footer is said once per served model"


def test_size_gate_uses_file_size_without_label_and_config_threshold(tmp_path):
    agent, host = _gate_agent(tmp_path, "", 3000)
    assert agent.llm_status()["local_skipped"]["reason"].startswith("a 2.93 GB file")
    host.cfg["agent_llm_local_min_file_gb"] = 2
    assert agent.llm_status()["mode"] == "local_fallback"
    agent8, _ = _gate_agent(tmp_path, "8B", 5000)
    assert agent8.llm_status()["mode"] == "local_fallback"


def test_explicit_provider_choice_is_always_used(tmp_path):
    agent, host = _gate_agent(tmp_path, "360M", 258, agent_llm_provider="local_fallback")
    assert agent.llm_status()["mode"] == "local_fallback"
    host.cfg.update(agent_llm_provider="custom", agent_llm_url="http://127.0.0.1:8080/v1", agent_llm_model="q")
    assert agent.llm_status()["mode"] == "external"


def test_advise_chat_reply_carries_the_footer(tmp_path):
    agent, _ = _gate_agent(tmp_path, "360M", 258)
    res = agent.chat(message="optimize llama for fastest", engine="llama")
    assert "_No LLM commentary" in res["reply"] and "Commentary from" not in res["reply"]


def test_params_label_parsing():
    f = toa.OptimizerAgent._params_billions
    assert f("360M") == 0.36 and f("35B-a3B") == 35 and f("8x7B") == 56 and f("Qwen2.5-0.5B") == 0.5
    assert f("") is None


def test_mtp_draft_gets_draft_mtp_spec_type():
    """An MTP head launched as --spec-type draft-simple segfaulted llama-server on load."""
    import launch_knobs as lk
    caps = {"lk_flags": {"spec_type": "--spec-type"}, "spec_types": ["none", "draft-simple", "draft-mtp"]}
    a = lk.extra_args({"draft": "/m/mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf", "knobs": {}}, caps)
    assert a[:2] == ["--spec-type", "draft-mtp"]
    b = lk.extra_args({"draft": "/m/Qwen3-0.6B-draft.gguf", "knobs": {}}, caps)
    assert b[:2] == ["--spec-type", "draft-simple"]
    c = lk.extra_args({"draft": "/m/mtp-x.gguf", "knobs": {}}, dict(caps, spec_types=["none", "draft-simple"]))
    assert "--spec-type" not in c, "never pass a draft type this build cannot load the file with"


def test_mtp_draft_is_planned_with_short_drafts(tmp_path):
    mp = tmp_path / "Qwen4-35B-A3B-Heretic-Q5_K_M.gguf"
    agent, _, _, host = toa._make_stub_agent(tmp_path, models=[_qwen4_meta(mp)], vit=_acer_vit("/x"))
    host.find_draft = lambda p: "/m/mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf"
    r = agent.advise(engine="llama", model="Qwen4-35B", constraints={"ctx": 32768}, use_llm=False)
    assert r["config"]["draft_max"] == 3
    assert any("draft-mtp" in n for n in r["notes"])
