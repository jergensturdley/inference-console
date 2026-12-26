#!/usr/bin/env python3
"""The agent's plain-language layer: the auto-tune report, the checkup and beginner questions."""
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import agent_plain as plain  # noqa: E402
from optimizer_agent import AGENT_ACTION_TEMPLATES, GOALS  # noqa: E402
from test_optimizer_agent import _make_stub_agent  # noqa: E402

M = "Llama-3-8B-Q4_K_M"


def _tuned(tmp_path, bench, saved=None, **kw):
    agent, store, calls, host = _make_stub_agent(tmp_path, bench_fn=bench)
    path = next(m["path"] for m in host.scan_models()["models"] if m["name"] == M)
    if saved:
        host.write_json(host.launch_profiles_path, {path: saved})
    s = agent.start_tune(engine="llama", goal="fastest", model=M, sync_run=True, **kw)["session"]
    return agent, s


SAVED = {"preset": "dense-gpu", "ctx": 8192, "ngl": 20, "ctk": "f16", "ctv": "f16", "batch": 2048, "ubatch": 512, "parallel": 1}


def test_report_compares_with_the_users_own_settings(tmp_path):
    def bench(pk, mt, last):
        fast = last and last[2].get("ngl") == 99
        return {"tok_s": 60.0 if fast else 20.0, "prompt_s": 500.0, "ttft_ms": 100 if fast else 900, "vram_mb": 6000}
    agent, s = _tuned(tmp_path, bench, SAVED)
    r = s["report"]
    assert s["trials"][0]["label"] == plain.CURRENT_LABEL and r["verdict"] == "improved"
    assert r["before"]["tok_s"] == 20.0 and r["after"]["tok_s"] == 60.0
    assert any("200% faster" in g for g in r["gains"]) and any("sooner" in g for g in r["gains"])
    assert {"Where it runs", "Conversation length"} <= {c["label"] for c in r["changes"]}
    assert r["undo_checkpoint"] == s["checkpoint_id"] and sum(t["winner"] for t in r["tried"]) == 1
    text = agent.chat("what did you change in the auto-tune?")["reply"]
    assert "What you get" in text and "What changed" in text
    jargon = ("ctk", "ngl", "ubatch", "TTFT", "score", "q8_0", "tok/s")
    assert not [j for j in jargon if j in text], text


def test_good_settings_are_never_replaced_over_noise(tmp_path):
    _, s = _tuned(tmp_path, lambda pk, mt, last: {"tok_s": 50.5 if last and last[2].get("ngl") == 99 else 50.0,
                                                 "prompt_s": 500.0, "ttft_ms": 100, "vram_mb": 6000}, SAVED)
    assert s["best"]["label"] == plain.CURRENT_LABEL
    assert s["report"]["verdict"] == "already_best" and s["report"]["undo_checkpoint"] is None


@pytest.mark.parametrize("state,extra,verdict", [
    ("cancelled", {}, "cancelled"), ("failed", {}, "failed"),
    ("failed", {"trials": [{"index": 1, "label": "advisor-baseline", "ok": False, "error": "x", "diagnosis": {"pattern_id": "vram_oom"}}]}, "failed"),
    ("failed", {"winner_error": "boom", "trials": [{"index": 1, "label": "advisor-baseline", "ok": True, "metrics": {"tok_s": 5}, "config": {}}]}, "failed"),
    ("done", {"kind": "speculation", "trials": [{"label": "no-draft (baseline)", "tok_s": 10.0, "ok": True, "config": {"draft": ""}},
                                                {"label": "mtp-x.gguf (max=8)", "tok_s": 20.0, "ok": True, "config": {"draft": "mtp-x.gguf"}}],
              "best": {"label": "mtp-x.gguf (max=8)", "tok_s": 20.0, "ok": True, "config": {"draft": "mtp-x.gguf"}}}, "improved"),
])
def test_every_outcome_gets_a_complete_report(state, extra, verdict):
    r = plain.tune_report({"state": state, "engine": "llama", "goal": "balanced", "checkpoint_id": "cp-1", **extra})
    assert r["verdict"] == verdict and r["headline"] and r["sentence"] and r["next"] and all(r["next"])
    assert plain.report_text(r)
    if extra.get("trials") and state == "failed" and not extra["trials"][0]["ok"]:
        assert "Ran out of graphics memory" in r["sentence"]


def test_progress_is_readable_while_running():
    s = {"state": "running", "max_trials": 4, "completed_trials": 1, "current_label": "batch-4096"}
    assert plain.tune_progress(s) == "Testing option 2 of 4: bigger reading chunks…"


def test_every_goal_and_trial_label_has_plain_words():
    import re
    src = (Path(__file__).resolve().parent.parent / "optimizer_agent.py").read_text()
    labels = set(re.findall(r'\{"label": "([a-z0-9.-]+)", "config"', src)) | {"ctx-1.5x", "ctx-2x", "ctx-q4-kv"}
    assert len(labels) > 12 and labels <= set(plain.TRIALS_PLAIN), labels - set(plain.TRIALS_PLAIN)
    assert set(GOALS) == set(plain.GOALS_PLAIN)
    from optimizer_agent import ERROR_PATTERNS
    assert {p["id"] for p in ERROR_PATTERNS} == set(plain.ERRORS_PLAIN)


# ---------------------------------------------------------------- checkup
def _env(**kw):
    return {"machine": {"gpu_name": "RTX 3060", "gpu_total_mb": 12288, "gpu_used_mb": 500, "gpu_kind": "card", "ram_total_gb": 32, "disk_free_gb": 200},
            "engine": {"installed": True}, "running": [], "active": None, "models_count": 3, **kw}


@pytest.mark.parametrize("env,first,level", [
    (_env(engine={}, models_count=0), "engine", "problem"),
    (_env(), "idle", "tip"),
    (_env(last_exit={"name": "X", "pattern_id": "vram_oom"}), "crash", "problem"),
    (_env(machine={"gpu_total_mb": 12288, "gpu_used_mb": 9000, "disk_free_gb": 200}), "vram", "warn"),
    (_env(running=[1], active={"engine": "llama", "name": "M", "ready": True, "tok_s": 5, "placement": "On the processor", "tuned": True}), "no_gpu", "warn"),
    (_env(running=[1], active={"engine": "llama", "name": "M", "ready": True, "tok_s": 50, "placement": "Fully on the graphics card", "tuned": True}), "fine", "ok"),
])
def test_checkup_puts_the_most_urgent_thing_first(env, first, level):
    f = plain.checkup(env)
    assert (f[0]["id"], f[0]["level"]) == (first, level)
    assert all(x["title"] and x["detail"] for x in f) and "None" not in plain.checkup_text(env, f)


def test_environment_describes_the_running_model(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)
    path = next(m["path"] for m in host.scan_models()["models"] if m["name"] == M)
    host.mgr.status = lambda: {"running": True, "ready": True, "model": path, "preset": "dense-gpu", "ctx": 8192, "port": 8830}
    host.write_json(host.launch_profiles_path, {path: {**SAVED, "ngl": 12}})
    host.benchmarks_fn = lambda: [{"model_path": path, "tok_s": 6.0}]
    a = agent.environment()["active"]
    assert a["name"] == M and a["tok_s"] == 6.0 and a["placement"].startswith("Split: 12 of 32")
    r = agent.chat("why is it so slow?")
    assert "Replies are slow" in r["reply"] and any(x["type"] == "start_tune" for x in r["actions"])


# ---------------------------------------------------------------- chat
@pytest.mark.parametrize("q", ["What should I run on this computer?", "set me up", "best model for my laptop", "what can my gpu run", "which model should I use?"])
def test_beginner_questions_get_the_setup_plan(tmp_path, q):
    agent, _, _, host = _make_stub_agent(tmp_path)
    host.setup_plan_fn = lambda use: {"machine": {"sentence": "A box"}, "use_label": "Everyday chat", "note": "", "alternatives": [{"name": "B"}],
                                      "pick": {"name": "Model A", "why": "Good.", "fit_text": "Fits", "local": False, "size_gb": 5.0}}
    r = agent.chat(q)
    assert "Model A" in r["reply"] and "Download: 5.0 GB" in r["reply"] and r["actions"][0]["tab"] == "home"


def test_beginner_questions_do_not_become_follow_ups_for_a_dead_llm(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)
    host.cfg.update(agent_llm_url="http://127.0.0.1:9", agent_llm_model="gone")
    agent.chat("check my setup")
    assert "graphics card" in agent.chat("what is VRAM?")["reply"]
    assert "Your computer" in agent.chat("why is it so slow?")["reply"]


def test_terms_are_explained_without_an_llm(tmp_path):
    agent, *_ = _make_stub_agent(tmp_path)
    assert "graphics card" in agent.chat("What is VRAM?")["reply"]
    assert "compressed version" in agent.chat("what does quantization mean?")["reply"]
    assert plain.define("contextual advertising") is None


@pytest.mark.parametrize("task", ["fast_chat", "chat", "coding", "long_context"])
def test_picking_among_my_models_names_the_real_winner(tmp_path, task):
    agent, *_ = _make_stub_agent(tmp_path)
    r = agent.execute_action("route_workload", {"task": task})
    want = agent.route_workload(task=task)["selected"]["model_key"]
    assert want in r["reply"] and r["actions"][0]["type"] == "apply" and r["actions"][0]["config"]["model"]


def test_autotune_reply_names_the_checkpoint(tmp_path):
    agent, *_ = _make_stub_agent(tmp_path, bench_fn=lambda *a: {"tok_s": 1.0})
    r = agent.execute_action("start_autotune", {"goal": "fastest", "max_trials": 1})
    agent._tune_thread.join(10)
    assert "checkpoint `cp-" in r["reply"] and r["actions"][-1]["rollback"] is True


def test_no_gpu_means_system_memory_not_a_made_up_card(tmp_path):
    vit = {"mem": {"total_gb": 64.0, "used_gb": 4.0}, "cpu": {"cores": 8}, "cpu_only": True}
    agent, *_ = _make_stub_agent(tmp_path, vit=vit)
    assert agent._device_mb(vit)[0] == 64 * 1024 * 0.75
    rec = agent.advise(engine="llama", goal="balanced", model=M, use_llm=False)
    assert rec["config"]["preset"] == "cpu-only" and rec["config"]["ngl"] == 0
    assert "processor" in rec["plain"]["verdict"]


def test_action_menu_starts_with_the_beginner_actions():
    assert [a["id"] for a in AGENT_ACTION_TEMPLATES[:3]] == ["checkup", "recommend_setup", "last_tune_report"]
    assert len({a["id"] for a in AGENT_ACTION_TEMPLATES}) == len(AGENT_ACTION_TEMPLATES) >= 24
