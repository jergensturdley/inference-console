"""Maya drafting flags, load/exit notes, provider error wording (QA round)."""
import httpx
import pytest

import optimizer_agent as OA
from inference_console.engines import maya as MY


def test_drafting_detection():
    assert MY._maya_drafting_on(["--serve", "--drafting", "auto"]) is True
    assert MY._maya_drafting_on(["--drafting", "off"]) is False
    assert MY._maya_drafting_on(["--drafting=off"]) is False
    assert MY._maya_drafting_on(["--serve"]) is True              # built-in MTP head by default
    assert MY._maya_flag_value(["--mtp", "/m/d.gguf"], "--mtp") == "/m/d.gguf"
    assert MY._maya_flag_value(["--mtp", "--serve"], "--mtp") is None


class _Host:
    def __init__(self, tmp_path, args):
        import json
        self.p = tmp_path / "maya-x.json"
        self.p.write_text(json.dumps({"exe": "/bin/true", "args": args, "ctx": 32768}))

        class M:
            def _find_config(_s, ref):
                raw = json.loads(self.p.read_text())
                return self.p, raw, {"id": "maya-x"}

            def discover_configs(_s):
                return [{"id": "maya-x"}]
        self.maya_mgr = M()


@pytest.mark.parametrize("args,want,expect", [
    (["--serve", "--drafting", "auto"], True, ["--serve", "--drafting", "auto"]),        # never a bare --mtp
    (["--serve", "--drafting", "auto"], False, ["--serve", "--drafting", "off"]),
    (["--serve", "--drafting", "off"], True, ["--serve", "--drafting", "auto"]),
    (["--serve"], False, ["--serve", "--drafting", "off"]),
    (["--serve", "--mtp"], True, ["--serve"]),                                          # old broken bare flag dropped
    (["--mtp", "/m/d.gguf", "--drafting", "mtp"], False, ["--mtp", "/m/d.gguf", "--drafting", "off"]),
])
def test_patch_maya_config_drafting(tmp_path, args, want, expect):
    import json
    h = _Host(tmp_path, args)
    agent = OA.OptimizerAgent.__new__(OA.OptimizerAgent)
    agent.host = h
    agent._patch_maya_json_config({"config_id": "maya-x", "mtp": want})
    assert json.loads(h.p.read_text())["args"] == expect


def test_ready_timeouts_fit_big_engines():
    assert OA.ENGINE_READY_TIMEOUT_S["maya"] >= 600 and OA.ENGINE_READY_TIMEOUT_S["avalon"] >= 600


def test_net_error_is_actionable():
    u = "http://192.168.8.215:8800/v1/chat/completions"
    assert "firewall" in OA._net_error(httpx.ConnectTimeout("timed out"), u)
    assert "192.168.8.215:8800" in OA._net_error(httpx.ConnectTimeout("timed out"), u)
    assert "refused" in OA._net_error(httpx.ConnectError("[Errno 111] Connection refused"), u)
    assert "did not answer in time" in OA._net_error(httpx.ReadTimeout("timed out"), u)


def test_load_and_exit_notes():
    lines = ["[maya] starting the engine: reading the model's weights ...",
             "03:01:52 [maya] still starting (20 s) - please wait ..."]
    assert MY._maya_load_note(lines) == "still starting (20 s) - please wait ..."
    assert "needs a file" in MY._maya_exit_reason(["x", "maya-nemochonk: error: --mtp needs a file (a separate MTP drafter GGUF)"])
    assert MY._maya_exit_reason(["[maya] still starting (160 s)", "[maya] stopping (SIGTERM): the engine ends"]).startswith("stopped")


def test_maya_rows_have_their_own_actions():
    from pathlib import Path
    js = (Path(__file__).resolve().parents[1] / "web" / "static" / "app.js").read_text()
    assert "data-mact=\"'+(s.running?'switch':'start')+'\"" in js and "Engine not built" in js
    assert "#mayaconfigs').addEventListener('click'" in js
