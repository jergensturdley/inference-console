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


def test_ablate_info_and_toggle(tmp_path, monkeypatch):
    import json
    d = tmp_path / "dir.gguf"
    d.write_bytes(b"x")
    raw = {"args": ["--serve", "--ablate", str(d), "--ablate-default", "off"], "ablate": {"file": str(d)},
           "sampling": {"temperature": 1.0}}
    assert MY._maya_ablate_info(raw, raw["args"]) == {"available": True, "default": False, "file": str(d)}
    on = MY._maya_set_ablate_default(raw, True)
    assert on["ablate"]["default"] is True and on["args"] == raw["args"] and "default" not in raw["ablate"]
    off = MY._maya_set_ablate_default(dict(on, sampling={"ablate": True}), False)
    assert "default" not in off["ablate"] and "ablate" not in off["sampling"]
    assert MY._maya_ablate_info({"args": ["--serve"]}, ["--serve"])["available"] is False

    # stopped config: the file is edited; a config without a direction refuses "on"
    cfg = tmp_path / "maya-x.json"
    cfg.write_text(json.dumps(raw))
    mgr = MY.MayaMgr.__new__(MY.MayaMgr)
    pub = {"id": "maya-x", "ablate": MY._maya_ablate_info(raw, raw["args"])}
    monkeypatch.setattr(mgr, "_find_config", lambda ref: (cfg, json.loads(cfg.read_text()), pub), raising=False)
    monkeypatch.setattr(mgr, "status", lambda refresh=False: {"running": False}, raising=False)
    monkeypatch.setattr(mgr, "_invalidate", lambda: None, raising=False)
    out = mgr.set_ablate("maya-x", True)
    assert out["live"] is False and json.loads(cfg.read_text())["ablate"]["default"] is True
    mgr.set_ablate("maya-x", False)
    assert "default" not in json.loads(cfg.read_text())["ablate"]
    pub["ablate"] = {"available": False, "default": False, "file": ""}
    from fastapi import HTTPException
    with pytest.raises(HTTPException):
        mgr.set_ablate("maya-x", True)


def test_ablate_live_goes_through_maya(tmp_path, monkeypatch):
    import json
    d = tmp_path / "dir.gguf"
    d.write_bytes(b"x")
    raw = {"args": ["--serve"], "ablate": {"file": str(d)}, "api_key": "k1"}
    cfg = tmp_path / "maya-x.json"
    cfg.write_text(json.dumps(raw))
    mgr = MY.MayaMgr.__new__(MY.MayaMgr)
    pub = {"id": "maya-x", "ablate": MY._maya_ablate_info(raw, raw["args"])}
    monkeypatch.setattr(mgr, "_find_config", lambda ref: (cfg, raw, pub), raising=False)
    monkeypatch.setattr(mgr, "status", lambda refresh=False: {"running": True, "state": "ready", "port": 8097,
                                                             "config_path": str(cfg)}, raising=False)
    monkeypatch.setattr(mgr, "_invalidate", lambda: None, raising=False)
    sent = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        if json.get("dry_run"):
            return httpx.Response(200, json={"command": {"args": list(raw["args"])}})
        sent.update(url=url, body=json, headers=headers)
        return httpx.Response(202, json={"changed": False})
    monkeypatch.setattr(MY.httpx, "post", fake_post)
    out = mgr.set_ablate("maya-x", True)
    assert out["live"] is True and sent["url"].endswith(":8097/api/models/settings")
    assert sent["body"] == {"file": "maya-x.json", "settings": {"ablate": True}}
    assert sent["headers"] == {"Authorization": "Bearer k1"}
    # written before Maya is told, so Maya finds nothing to save and does not restart
    assert json.loads(cfg.read_text())["ablate"]["default"] is True


def test_ablate_switch_wired():
    from pathlib import Path
    js = (Path(__file__).resolve().parents[1] / "web" / "static" / "app.js").read_text()
    assert "post('/api/maya/ablate'" in js and "data-mablate" in js


def test_ablate_not_live_when_maya_would_restart(tmp_path, monkeypatch):
    import json
    d = tmp_path / "dir.gguf"
    d.write_bytes(b"x")
    raw = {"args": ["--serve", "--reserve-gb", "3.0"], "ablate": {"file": str(d)}}
    cfg = tmp_path / "maya-x.json"
    cfg.write_text(json.dumps(raw))
    mgr = MY.MayaMgr.__new__(MY.MayaMgr)
    pub = {"id": "maya-x", "ablate": MY._maya_ablate_info(raw, raw["args"])}
    monkeypatch.setattr(mgr, "_find_config", lambda ref: (cfg, raw, pub), raising=False)
    monkeypatch.setattr(mgr, "status", lambda refresh=False: {"running": True, "state": "ready", "port": 8097,
                                                             "config_path": str(cfg)}, raising=False)
    monkeypatch.setattr(mgr, "_invalidate", lambda: None, raising=False)
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(json)
        return httpx.Response(200, json={"command": {"args": ["--serve", "--reserve-gb", "3"]}})
    monkeypatch.setattr(MY.httpx, "post", fake_post)
    out = mgr.set_ablate("maya-x", True)
    assert out["live"] is False and "restart" in out["note"]
    assert all(c.get("dry_run") for c in calls)                         # never the real save
    assert json.loads(cfg.read_text())["ablate"]["default"] is True
