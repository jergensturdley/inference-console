#!/usr/bin/env python3
"""Agent chat acts on the model the user means, changes only what was asked, and asks before
it stops or relaunches anything. Engines, the model scan and the LLM are stubbed."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_optimizer_agent import _make_stub_agent, panel  # noqa: E402


class RunningMgr:
    """llama manager with one model loaded; records start/stop calls."""

    def __init__(self, model: str, ctx: int = 4096, logbuf=None):
        self.model, self.ctx = model, ctx
        self.logbuf = list(logbuf or [])
        self.calls: list[tuple] = []
        self.running = True

    def status(self):
        if not self.running:
            return {"running": False}
        return {"running": True, "model": self.model, "port": 8091, "preset": "dense-gpu", "ctx": self.ctx}

    def start(self, model_path, **kw):
        self.calls.append(("start", model_path, kw))
        self.model, self.running = model_path, True
        return {"ok": True, "port": 8091}

    def stop(self):
        self.calls.append(("stop",))
        self.running = False
        return {"ok": True}


def _apply_cfg(res):
    return next(a for a in res["actions"] if a.get("type") == "apply")["config"]


def test_named_model_in_message_wins_over_first_in_list(tmp_path):
    agent, _, _, _ = _make_stub_agent(tmp_path)
    r = agent.chat("Optimize llama.cpp for Llama-3-8B-Q4_K_M, fastest")
    assert _apply_cfg(r)["model"].endswith("llama3-8b.gguf")
    assert "Llama-3-8B-Q4_K_M" in r["reply"]


def test_drawer_selection_is_used_when_message_names_no_model(tmp_path):
    agent, _, _, _ = _make_stub_agent(tmp_path)
    sel = str(tmp_path / "llama3-8b.gguf")
    r = agent.chat("Optimize llama.cpp for fastest speed", model=sel, tab="agent")
    assert _apply_cfg(r)["model"] == sel


def test_partial_name_matching_several_models_asks_which(tmp_path):
    models = [
        {"name": "Qwen3-8B-Q4_K_M", "path": str(tmp_path / "q8.gguf"), "size": 5 << 30, "blocks": 36, "ctx_len": 32768},
        {"name": "Qwen3-14B-Q4_K_M", "path": str(tmp_path / "q14.gguf"), "size": 9 << 30, "blocks": 40, "ctx_len": 32768},
    ]
    agent, _, calls, _ = _make_stub_agent(tmp_path, models=models)
    r = agent.chat("optimize qwen3 for fastest")
    assert "Which one" in r["reply"] and not any(a["type"] == "apply" for a in r["actions"])
    assert {a["type"] for a in r["actions"]} == {"send_chat"}
    pick = agent.chat(r["actions"][1]["message"])
    assert _apply_cfg(pick)["model"].endswith("q14.gguf")
    assert calls == []


def test_context_in_prompt_is_exact_unless_phrased_as_a_floor(tmp_path):
    agent, _, _, _ = _make_stub_agent(tmp_path)
    _, c = agent._parse_prompt_constraints("restart it with 8k context", "balanced", {})
    assert c == {"ctx": 8192}
    _, c = agent._parse_prompt_constraints("longest context with at least 64k tokens", "balanced", {})
    assert c.get("min_ctx") == 65536 and "ctx" not in c
    rec = agent.advise(engine="llama", model="Llama-3-8B-Q4_K_M", user_prompt="balanced with 8k context", use_llm=False)
    assert rec["config"]["ctx"] == 8192     # balanced alone would pick 32k


def test_restart_with_ctx_changes_only_ctx_and_waits_for_yes(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)
    path = str(tmp_path / "llama3-8b.gguf")
    prof = {"preset": "dense-gpu", "ctx": 4096, "ngl": 20, "threads": 6, "fa": "on", "ctk": "q8_0", "ctv": "q8_0",
            "parallel": 1, "batch": 1024, "ubatch": 256, "ncmoe": 0, "keep": 64, "mlock": True,
            "knobs": {"cache_reuse": 256}, "updated_at": 1.0}
    host.launch_profiles_path.write_text(json.dumps({path: prof}))
    host.mgr = RunningMgr(path, ctx=4096)
    r = agent.chat("restart it with 8k context")
    assert host.mgr.calls == []                                  # nothing runs before a yes
    assert "Restart `Llama-3-8B-Q4_K_M`" in r["reply"] and "yes" in r["reply"]
    cfg = _apply_cfg(r)
    assert cfg["model"] == path and cfg["ctx"] == 8192
    assert {k: v for k, v in cfg.items() if k not in ("ctx", "model")} == \
        {k: v for k, v in prof.items() if k not in ("ctx", "updated_at")}
    done = agent.chat("yes")
    assert "Applied & launched" in done["reply"]
    (_, model_path, kw), = host.mgr.calls
    assert model_path == path and kw["ctx"] == 8192
    for k in ("ngl", "threads", "ctk", "ctv", "batch", "ubatch", "keep", "mlock", "knobs"):
        assert kw[k] == prof[k], k


def test_free_text_stop_is_confirmed_first(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)
    host.mgr = RunningMgr(str(tmp_path / "llama3-8b.gguf"))
    r = agent.chat("stop llama")
    assert host.mgr.calls == [] and "llama3-8b" in r["reply"]
    assert r["actions"] == [{"label": "Stop llama", "type": "stop_engine", "engine": "llama"}]
    assert "left everything" in agent.chat("no, keep it")["reply"]
    agent.chat("yes")                                           # the declined proposal is gone
    assert host.mgr.calls == []
    agent.chat("stop llama")
    agent.chat("yes")
    assert host.mgr.calls == [("stop",)]


def test_stop_it_with_two_engines_running_asks_which(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)
    host.mgr = RunningMgr(str(tmp_path / "llama3-8b.gguf"))
    host.smgr.status = lambda: {"running": True, "profile": "flagship", "port": 8086}
    stopped = []
    host.smgr.stop = lambda: stopped.append("avalon") or {"ok": True}
    r = agent.chat("stop it")
    assert "Which one" in r["reply"] and host.mgr.calls == [] and stopped == []
    assert {a["type"] for a in r["actions"]} == {"stop_engine", "stop_all"}
    agent.chat("yes")                                           # no single pending choice: nothing stops
    assert host.mgr.calls == [] and stopped == []


def test_fix_it_after_diagnose_applies_that_fix_and_keeps_other_settings(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)
    path = str(tmp_path / "llama3-8b.gguf")
    host.launch_profiles_path.write_text(json.dumps(
        {path: {"preset": "auto", "ctx": 4096, "ngl": 0, "threads": 4, "keep": 64, "extra_args": "--bogus-flag"}}))
    host.mgr = RunningMgr(path, logbuf=["error: invalid argument: --bogus-flag"])
    host.mgr.running = False
    r = agent.chat("diagnose the crash")
    assert "llama3-8b" in r["reply"] and host.mgr.calls == []
    agent.chat("fix it")
    (_, model_path, kw), = host.mgr.calls
    assert model_path == path and kw["extra_args"] == "" and kw["keep"] == 64 and kw["ctx"] == 4096


def _with_llm(agent, host, answer):
    host.cfg.update({"agent_llm_url": "http://127.0.0.1:9/v1", "agent_llm_model": "stub"})
    seen = []

    def fake(system_prompt, user_message, max_tokens=500, history=None):
        seen.append(system_prompt)
        return answer
    agent._llm_complete = fake
    return seen


def test_question_goes_to_llm_instead_of_keyword_list(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)
    seen = _with_llm(agent, host, "Llama-3-8B-Q4_K_M is the better pick for coding here.")
    r = agent.chat("Which of my local models would be better for a quick coding helper, and why?", tab="models")
    assert r["reply"].startswith("Llama-3-8B") and "Local Models (" not in r["reply"]
    assert '"tab": "models"' in seen[-1]                        # the LLM knows where the user is


def test_it_follows_the_model_the_conversation_is_about(tmp_path):
    agent, _, calls, host = _make_stub_agent(tmp_path)
    _with_llm(agent, host, "For coding use **Llama-3-8B-Q4_K_M**; the MoE is overkill.")
    agent.chat("Which model should I use for coding?")
    r = agent.chat("yes, start it with 16k context")
    cfg = _apply_cfg(r)
    assert cfg["model"].endswith("llama3-8b.gguf") and cfg["ctx"] == 16384
    assert calls == []


def test_llm_commentary_is_labelled_with_its_source(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)
    _with_llm(agent, host, "- keep KV at q8_0")
    r = agent.chat("Optimize llama.cpp for Llama-3-8B-Q4_K_M fastest")
    assert "_Commentary from Custom OpenAI-Compatible · stub:_" in r["reply"]
    assert "Proposed launch: context" in r["reply"]


def _server_sources() -> str:
    """panel.py plus the inference_console package it loads: the whole server's source."""
    root = Path(panel.__file__).resolve().parent
    files = [root / "panel.py", *sorted((root / "inference_console").rglob("*.py"))]
    return "\n".join(f.read_text() for f in files)


def test_drawer_chat_sends_selection_and_tab():
    src = _server_sources()
    m = re.search(r"async function sendAgentChat\(text\)\{.*?\n\}", panel.HTML, re.S)
    assert m and "model:agentSelectedModel(eng),tab" in m.group(0)
    assert "tab: str = \"\"" in src


def test_failed_llm_answer_is_said_plainly_not_swapped_for_a_list(tmp_path):
    agent, _, _, host = _make_stub_agent(tmp_path)
    host.cfg.update({"agent_llm_url": "http://127.0.0.1:9/v1", "agent_llm_model": "stub"})

    def timeout(*a, **k):
        agent._last_llm_error = "ReadTimeout: timed out"
        return None
    agent._llm_complete = timeout
    r = agent.chat("Which of my local models is best for coding?")
    assert r["reply"].startswith("_Custom OpenAI-Compatible · stub did not answer (ReadTimeout")


def test_free_gpu_chip_asks_first_and_bot_bubbles_render_markdown():
    src = panel.HTML
    m = re.search(r"function openAgentTemplate\(actionId\)\{.*?\n\}", src, re.S)
    assert m and "tpl.id==='stop_all_engines'" in m.group(0) and "confirmDlg(" in m.group(0)
    m = re.search(r"function appendAgentBubble\(role,text,actions\)\{.*?\n  box.appendChild", src, re.S)
    assert m and "div.innerHTML=md(text)" in m.group(0) and "div.textContent=text" in m.group(0)
