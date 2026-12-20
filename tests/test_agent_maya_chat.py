"""Agent chat: plain-language Maya requests (context, refusal ablation) become concrete proposals."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import test_optimizer_agent as toa  # noqa: E402


def _setup(tmp_path, running=True, ablate_default=False, has_dir=True):
    d = tmp_path / "dir.gguf"
    if has_dir:
        d.write_bytes(b"x")
    cfg_file = tmp_path / "maya-nemo.json"
    raw = {"exe": "/bin/true", "model_name": "nemochonk", "port": 8097, "ctx": 32768,
           "args": ["--serve", "--max-context", "32768", "--drafting", "auto", "--ablate", str(d), "--ablate-default", "off"],
           "ablate": {"file": str(d), **({"default": True} if ablate_default else {})}}
    cfg_file.write_text(json.dumps(raw))
    calls = []

    class Mgr:
        def discover_configs(self):
            r = json.loads(cfg_file.read_text())
            from inference_console.engines.maya import _maya_ablate_info
            return [{"id": "maya-nemo", "path": str(cfg_file), "model_name": r["model_name"], "engine": "glm",
                     "ctx": r["ctx"], "port": 8097, "available": True, "ablate": _maya_ablate_info(r, r["args"])}]

        def _find_config(self, ref):
            return cfg_file, json.loads(cfg_file.read_text()), self.discover_configs()[0]

        def status(self, refresh=False):
            return {"running": running, "state": "ready", "config_id": "maya-nemo", "config_path": str(cfg_file),
                    "ablate": {"available": has_dir, "default": ablate_default}} if running else {"running": False}

        def set_think_budget(self, ref, budget):
            calls.append(("think", budget))
            return {"ok": True, "live": True, "note": "applies to the next request"}

        def set_ablate(self, ref, on):
            calls.append(("ablate", on))
            return {"ok": True, "live": True, "note": "applies now"}

        def switch(self, cid):
            calls.append(("switch", cid))
            return {"ok": True}

        def start(self, cid):
            calls.append(("start", cid))
            return {"ok": True}

    agent, _, _, host = toa._make_stub_agent(tmp_path)
    host.maya_mgr = Mgr()
    return agent, cfg_file, calls


def test_more_context_and_ablation(tmp_path):
    agent, cfg_file, calls = _setup(tmp_path)
    r = agent.chat("Give maya more context and turn on ablation", engine="llama")
    assert "32,768 → **65,536**" in r["reply"] and "off → **on**" in r["reply"]
    assert "n-cpu-moe" not in r["reply"] and "drafting" not in r["reply"].lower().split("ablation")[0][-40:]
    types = [a["type"] for a in r["actions"]]
    assert types == ["apply", "maya_live"]
    assert r["actions"][0]["config"] == {"config_id": "maya-nemo", "ctx": 65536, "ablate": True}
    assert calls == []                                              # nothing ran yet
    # "yes" applies the first proposal: config rewritten (args included) and Maya restarted
    agent.chat("yes", engine="llama")
    raw = json.loads(cfg_file.read_text())
    assert raw["ctx"] == 65536 and raw["args"][raw["args"].index("--max-context") + 1] == "65536"
    assert raw["ablate"]["default"] is True and ("switch", "maya-nemo") in calls


def test_ablation_alone_is_live(tmp_path):
    agent, cfg_file, calls = _setup(tmp_path)
    r = agent.chat("turn on ablation", engine="llama")
    assert [a["type"] for a in r["actions"]] == ["maya_live"] and "no restart" in r["reply"]
    agent.chat("do it", engine="llama")
    assert calls == [("ablate", True)]


def test_ablation_already_on_and_unavailable(tmp_path):
    agent, _, _ = _setup(tmp_path, ablate_default=True)
    r = agent.chat("enable ablation on maya", engine="maya")
    assert "already **on**" in r["reply"] and r["actions"] == []
    (tmp_path / "b").mkdir()
    agent2, _, _ = _setup(tmp_path / "b", has_dir=False)
    r2 = agent2.chat("turn on ablation for maya", engine="maya")
    assert "no refusal-direction file" in r2["reply"] and r2["actions"] == []


def test_ablation_off_and_explicit_ctx(tmp_path):
    agent, _, _ = _setup(tmp_path, ablate_default=True)
    r = agent.chat("set maya context to 16k and turn ablation off", engine="maya")
    assert "**16,384**" in r["reply"] and "on → **off**" in r["reply"]
    assert r["actions"][0]["config"]["ablate"] is False


def test_maya_docs_know_ablation():
    import optimizer_agent as OA
    assert "NOT drafting" in OA.ENGINE_GUIDES["maya"]["ablation"]


def test_k_sizes_mean_powers_of_two():
    import optimizer_agent as OA
    assert OA._k_tokens(65) == 65536 and OA._k_tokens(64) == 65536 and OA._k_tokens(128) == 131072
    assert OA._k_tokens(131) == 131072 and OA._k_tokens(8) == 8192 and OA._k_tokens(100) == 102400
    A = OA.OptimizerAgent
    assert A._explicit_ctx("yes max context 65k, thinking budget 8k then answer") == 65536
    assert A._explicit_ctx("restart it with 8k context") == 8192
    assert A._explicit_ctx("set context to 65,536") == 65536
    assert A._explicit_ctx("thinking budget 8k") is None
    assert OA._thinking_budget_in("yes max context 65k, thinking budget 8k then answer") == 8192
    assert OA._thinking_budget_in("no thinking budget") == 0
    assert OA._thinking_budget_in("max context 64k") is None


def test_users_conversation_replayed(tmp_path):
    """yes max context 65k, thinking budget 8k -> "just the thinking budget" -> yes: only the budget changes,
    live, with no restart and no context edit."""
    agent, cfg_file, calls = _setup(tmp_path)
    raw = json.loads(cfg_file.read_text())
    raw["ctx"] = 65536
    a = raw["args"]
    a[a.index("--max-context") + 1] = "65536"
    cfg_file.write_text(json.dumps(raw))
    agent._last_context = {"kind": "maya_change", "engine": "maya", "model": "maya-nemo",
                           "last_actions": [{"type": "apply", "engine": "maya", "config": {"config_id": "maya-nemo", "ctx": 66560}}],
                           "maya_intent": {"ctx": 66560}, "pending_summary": "old"}
    r = agent.chat("yes max context 65k, thinking budget 8k then answer", engine="llama")
    assert calls == []                                            # not taken as a yes to the old proposal
    assert "Context is already 65,536" in r["reply"] and "**8,192 tokens**" in r["reply"]
    assert [x["type"] for x in r["actions"]] == ["maya_live"]
    r = agent.chat("It's actually already at 65,536 per maya so just change the thinking budget", engine="llama")
    assert "Context" not in r["reply"] and "8,192" in r["reply"]
    agent.chat("yes", engine="llama")
    assert calls == [("think", 8192)]
    assert json.loads(cfg_file.read_text())["ctx"] == 65536      # untouched, no restart


def test_followup_drops_context_from_a_pending_restart(tmp_path):
    agent, cfg_file, calls = _setup(tmp_path)
    r = agent.chat("maya context 64k and thinking budget 4k", engine="maya")
    assert [x["type"] for x in r["actions"]] == ["apply", "maya_live"]
    assert r["actions"][0]["config"] == {"config_id": "maya-nemo", "ctx": 65536, "thinking_budget": 4096}
    r = agent.chat("leave the context, only the thinking budget", engine="llama")
    assert [x["type"] for x in r["actions"]] == ["maya_live"]
    agent.chat("go ahead", engine="llama")
    assert calls == [("think", 4096)] and json.loads(cfg_file.read_text())["ctx"] == 32768


def test_restart_proposal_writes_thinking_budget(tmp_path):
    agent, cfg_file, calls = _setup(tmp_path, running=False)
    agent.chat("maya context 64k and thinking budget 4k", engine="maya")
    agent.chat("yes", engine="maya")
    raw = json.loads(cfg_file.read_text())
    assert raw["ctx"] == 65536 and raw["thinking_budget"] == 4096 and raw["installer"]["thinking_budget_set"] is True
    assert ("start", "maya-nemo") in calls
