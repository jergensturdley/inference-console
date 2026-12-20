"""Work modes: unit discovery, planning, the transition runner and its safety rails."""
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import modes as M

REPO = Path(__file__).resolve().parents[1]

UNITS = {
    "comfyui.service": "[Unit]\nDescription=ComfyUI (ROCm)\n[Service]\nExecStart=%h/venv/bin/python %h/ComfyUI/main.py \\\n  --listen 0.0.0.0 --port 8188\n",
    "llama-rpbizkit.service": "[Unit]\nDescription=RPBizkit\n[Service]\nExecStart=/opt/llama-server \\\n  -m /m/rp.gguf -ngl 99 --n-cpu-moe 4 --port 8090\n",
    "llama-qwen38-cpu.service": "[Service]\nExecStart=/usr/bin/llama-server -m /m/q.gguf --port 8081\n",
    "vision-llm.service": "[Service]\nExecStart=/home/u/llama-cpu/b1/llama-server -m /m/v.gguf --port 8891\n",
    "strata-server.service": "[Service]\nExecStart=/s/.venv/bin/python /s/terminal/serve/server.py --engine strata --port 8080\n",
    "inference-console.service": "[Service]\nExecStart=%h/venv/bin/python %h/panel.py\n",
    "hermes-gateway.service": "[Service]\nExecStart=/h/bin/hermes gateway run\n",
}


class FakeSystemd:
    def __init__(self, active=()):
        self.active = set(active)
        self.calls = []
        self.fail_start = set()
        self.restarts = {}

    def __call__(self, *args, timeout=30):
        self.calls.append(args)
        out, rc = "", 0
        if args[0] == "is-active":
            out = "\n".join("active" if u in self.active else "inactive" for u in args[1:])
        elif args[0] == "show":
            unit, prop = args[1], args[3]
            if prop == "ActiveState":
                out = "failed" if unit in self.fail_start else ("active" if unit in self.active else "inactive")
            elif prop == "NRestarts":
                out = str(self.restarts.get(unit, 0))
        elif args[0] == "stop":
            self.active.discard(args[1])
        elif args[0] in ("start", "restart"):
            if args[1] not in self.fail_start:
                self.active.add(args[1])
        return SimpleNamespace(returncode=rc, stdout=out, stderr="")


@pytest.fixture
def env(tmp_path, monkeypatch):
    d = tmp_path / "units"
    d.mkdir()
    for n, t in UNITS.items():
        (d / n).write_text(t)
    sd = FakeSystemd(active={"comfyui.service"})
    cfg = {}
    panel = SimpleNamespace(CFG=cfg, _save_config_secure=lambda: None,
                            MGR=SimpleNamespace(status=lambda: {"running": False}, info={}),
                            SMGR=SimpleNamespace(status=lambda: {"running": False}),
                            MAYA=SimpleNamespace(status=lambda: {"running": False}))
    monkeypatch.setattr(M, "UNIT_DIR", d)
    monkeypatch.setattr(M, "_systemctl", sd)
    monkeypatch.setattr(M, "_comfy_gpu", lambda unit: sd.gpu if hasattr(sd, "gpu") else 0)
    monkeypatch.setattr(M, "gpu_choices", lambda: [{"index": 0, "name": "Radeon RX 7900 XT", "integrated": False},
                                                   {"index": 1, "name": "Radeon 780M (integrated)", "integrated": True}])
    monkeypatch.setattr(M, "_healthy", lambda kind, port: True)
    monkeypatch.setattr(M, "_thermal", lambda: None)
    monkeypatch.setattr(M, "_comfy_host", lambda unit: None)
    monkeypatch.setattr(M, "POLL_S", 0.01)
    monkeypatch.setattr(M, "_last_log", lambda unit: "CUDA error: out of memory")
    M.bind(panel)
    M.JOB.clear()
    M.SNAPSHOT.clear()
    app = FastAPI()
    app.include_router(M.router)
    return SimpleNamespace(c=TestClient(app), sd=sd, cfg=cfg, panel=panel, dir=d)


def _wait(c):
    for _ in range(400):
        j = c.get("/api/modes").json()["job"]
        if j and not j["running"]:
            return j
        time.sleep(0.01)
    raise AssertionError("transition did not finish")


def test_discovery_classifies_units(env):
    s = {x["id"]: x for x in M.services()}
    assert "unit:inference-console.service" not in s and "unit:hermes-gateway.service" not in s
    assert s["unit:comfyui.service"]["kind"] == "comfy" and s["unit:comfyui.service"]["active"]
    assert s["unit:comfyui.service"]["port"] == 8188 and s["unit:comfyui.service"]["gpu"] == 0
    rp = s["unit:llama-rpbizkit.service"]
    assert rp["kind"] == "llama" and rp["port"] == 8090 and not rp["cpu"]          # --n-cpu-moe is not CPU-only
    assert s["unit:llama-qwen38-cpu.service"]["cpu"] and s["unit:vision-llm.service"]["cpu"]
    assert s["unit:strata-server.service"]["kind"] == "strata"
    assert {"panel:llama", "panel:avalon", "panel:maya"} <= set(s)


def test_validation(env):
    c = env.c
    ok = {"name": "Image gen", "services": {"unit:comfyui.service": {"state": "on", "gpu": 0},
                                             "unit:llama-rpbizkit.service": {"state": "off"},
                                             "panel:llama": {"state": "on"}}}          # panel engines: off only
    r = c.put("/api/modes", json={"modes": [ok]}).json()["modes"][0]
    assert r["services"] == {"unit:comfyui.service": {"state": "on", "gpu": 0},
                             "unit:llama-rpbizkit.service": {"state": "off"}}
    assert env.cfg["work_modes"][0]["name"] == "Image gen"
    bad = {"name": "x", "services": {"unit:../../etc/passwd": {"state": "on"}}}
    assert c.put("/api/modes", json={"modes": [bad]}).status_code == 400
    assert c.put("/api/modes", json={"modes": [ok, ok]}).status_code == 400            # duplicate names
    assert c.put("/api/modes", json={"modes": [dict(ok, name="<b>")]}).status_code == 400


def _save(env, *modes):
    return env.c.put("/api/modes", json={"modes": list(modes)}).json()["modes"]


def test_plan_order_and_current(env):
    chat = {"name": "RP chat", "services": {"unit:comfyui.service": {"state": "on", "gpu": 1},
                                             "unit:llama-rpbizkit.service": {"state": "on"}}}
    img = {"name": "Image gen", "services": {"unit:comfyui.service": {"state": "on", "gpu": 0},
                                              "unit:llama-rpbizkit.service": {"state": "off"}}}
    m_chat, m_img = _save(env, chat, img)
    st = env.c.get("/api/modes").json()
    assert st["current"] == m_img["id"]
    steps = env.c.get(f"/api/modes/{m_chat['id']}/plan").json()["steps"]
    assert [(s["op"], s["label"]) for s in steps] == [("move", "comfyui"), ("start", "llama-rpbizkit")]
    assert steps[0]["text"] == "Move comfyui to Radeon 780M (integrated) (after its queue empties)"
    assert env.c.get(f"/api/modes/{m_img['id']}/plan").json()["steps"] == []


def test_apply_runs_steps_and_matches(env, monkeypatch):
    import comfy_gpu
    moved = []
    monkeypatch.setattr(comfy_gpu, "move", lambda unit, idx, devices=None: moved.append((unit, idx)) or setattr(env.sd, "gpu", idx))
    chat = {"name": "RP chat", "services": {"unit:comfyui.service": {"state": "on", "gpu": 1},
                                             "unit:llama-rpbizkit.service": {"state": "on"}}}
    (m,) = _save(env, chat)
    assert env.c.post(f"/api/modes/{m['id']}/apply").status_code == 200
    j = _wait(env.c)
    assert j["ok"], j
    assert moved == [("comfyui.service", 1)]
    assert "llama-rpbizkit.service" in env.sd.active
    assert env.c.get("/api/modes").json()["current"] == m["id"]
    assert [s["status"] for s in j["steps"]] == ["done", "done"]


def test_failed_start_offers_restore(env):
    env.sd.fail_start.add("llama-rpbizkit.service")
    m = _save(env, {"name": "Chat", "services": {"unit:comfyui.service": {"state": "off"},
                                                 "unit:llama-rpbizkit.service": {"state": "on"}}})[0]
    env.c.post(f"/api/modes/{m['id']}/apply")
    j = _wait(env.c)
    assert not j["ok"] and "out of memory" in j["error"] and j["can_restore"]
    assert [s["status"] for s in j["steps"]] == ["done", "failed"]
    assert "comfyui.service" not in env.sd.active
    env.sd.fail_start.clear()
    assert env.c.post("/api/modes/restore").status_code == 200
    j = _wait(env.c)
    assert j["ok"] and "comfyui.service" in env.sd.active
    assert "llama-rpbizkit.service" not in env.sd.active                  # was off before


def test_crash_loop_is_a_failure(env, monkeypatch):
    monkeypatch.setattr(M, "_healthy", lambda kind, port: False)
    orig = env.sd.__call__

    def bump(*a, **k):
        if a[:1] == ("show",) and a[3] == "NRestarts":
            env.sd.restarts["llama-rpbizkit.service"] = env.sd.restarts.get("llama-rpbizkit.service", 0) + 1
        return orig(*a, **k)
    monkeypatch.setattr(M, "_systemctl", bump)
    m = _save(env, {"name": "Chat", "services": {"unit:llama-rpbizkit.service": {"state": "on"}}})[0]
    env.c.post(f"/api/modes/{m['id']}/apply")
    j = _wait(env.c)
    assert not j["ok"] and "keeps restarting" in j["error"]


def test_thermal_lockout_blocks_starts_not_stops(env, monkeypatch):
    monkeypatch.setattr(M, "_thermal", lambda: "junction 105 C")
    m1, m2 = _save(env, {"name": "Chat", "services": {"unit:llama-rpbizkit.service": {"state": "on"}}},
                   {"name": "Idle", "services": {"unit:comfyui.service": {"state": "off"}}})
    r = env.c.post(f"/api/modes/{m1['id']}/apply")
    assert r.status_code == 409 and "thermal" in r.json()["detail"]
    assert env.c.post(f"/api/modes/{m2['id']}/apply").status_code == 200   # stopping is always allowed
    assert _wait(env.c)["ok"]


def test_comfy_stop_waits_for_queue(env, monkeypatch):
    import image_gen
    q = [2]
    monkeypatch.setattr(M, "_comfy_host", lambda unit: {"id": "h", "name": "Omarchy"})
    monkeypatch.setattr(image_gen, "_busy", lambda h: q[0])
    monkeypatch.setattr(M, "_sleep", lambda job, s: q.__setitem__(0, max(0, q[0] - 1)))
    m = _save(env, {"name": "Idle", "services": {"unit:comfyui.service": {"state": "off"}}})[0]
    env.c.post(f"/api/modes/{m['id']}/apply")
    j = _wait(env.c)
    assert j["ok"] and q[0] == 0 and "comfyui.service" not in env.sd.active
    stops = [c for c in env.sd.calls if c[0] == "stop"]
    assert stops == [("stop", "comfyui.service")]


def test_cancel_and_single_transition(env, monkeypatch):
    import threading
    gate = threading.Event()
    monkeypatch.setattr(M, "_healthy", lambda kind, port: gate.is_set())
    m = _save(env, {"name": "Chat", "services": {"unit:llama-rpbizkit.service": {"state": "on"}}})[0]
    env.c.post(f"/api/modes/{m['id']}/apply")
    assert env.c.post(f"/api/modes/{m['id']}/apply").status_code == 409
    assert env.c.post("/api/modes/cancel").status_code == 200
    j = _wait(env.c)
    assert j["error"] == "cancelled" and j["steps"][0]["status"] == "cancelled"


def test_adopted_unit_is_not_stopped_twice(env):
    env.sd.active.add("llama-rpbizkit.service")
    env.panel.MGR = SimpleNamespace(status=lambda: {"running": True, "alias": "rp"}, info={"unit": "llama-rpbizkit.service"})
    keep = {"unit:llama-rpbizkit.service": {"state": "on"}, "panel:llama": {"state": "off"}}
    svcs = {s["id"]: s for s in M.services()}
    assert M.plan(keep, svcs) == []
    assert M.matches({"services": keep}, svcs)
    off = {"unit:llama-rpbizkit.service": {"state": "off"}, "panel:llama": {"state": "off"}}
    assert [s["sid"] for s in M.plan(off, svcs)] == ["unit:llama-rpbizkit.service"]


def test_ui_wiring():
    html = (REPO / "web" / "index.html").read_text()
    js = (REPO / "web" / "static" / "app.js").read_text()
    assert 'id="hdrmode"' in html and 'id="modedlg"' in html and 'id="modepop" popover' in html
    for frag in ("'/api/modes/restore'", "'/api/modes/cancel'", "/plan')", "data-wmapply", "wmToggle", "none are dropped"):
        assert frag in js, frag


def test_unit_start_stop(env, monkeypatch):
    c = env.c
    assert c.post("/api/modes/unit", json={"unit": "hermes-gateway.service", "action": "stop"}).status_code == 404
    assert c.post("/api/modes/unit", json={"unit": "llama-rpbizkit.service", "action": "restart"}).status_code == 400
    assert c.post("/api/modes/unit", json={"unit": "llama-rpbizkit.service", "action": "start"}).json()["ok"]
    assert "llama-rpbizkit.service" in env.sd.active
    monkeypatch.setattr(M, "_thermal", lambda: "hot")
    assert c.post("/api/modes/unit", json={"unit": "llama-qwen38-cpu.service", "action": "start"}).status_code == 409
    import image_gen
    monkeypatch.setattr(M, "_comfy_host", lambda unit: {"id": "h", "name": "Omarchy"})
    monkeypatch.setattr(image_gen, "_busy", lambda h: 2)
    r = c.post("/api/modes/unit", json={"unit": "comfyui.service", "action": "stop"})
    assert r.status_code == 409 and "2 renders queued" in r.json()["detail"]
    assert "comfyui.service" in env.sd.active
    monkeypatch.setattr(image_gen, "_busy", lambda h: 0)
    assert c.post("/api/modes/unit", json={"unit": "comfyui.service", "action": "stop"}).json()["ok"]
    assert "comfyui.service" not in env.sd.active
