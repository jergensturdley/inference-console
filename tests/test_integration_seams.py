#!/usr/bin/env python3
"""Cross-feature seams after merging F1-F5: launch options survive restart/last-good/A-B,
thermal lockout gates every llama.cpp launch, router mode reaches telemetry and the proxy.

    python -m pytest tests/test_integration_seams.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-seams-")
if "panel" not in sys.modules:
    os.environ["HOME"] = HOME_TMP      # must be set before panel is imported
sys.path.insert(0, str(REPO))

import panel  # noqa: E402
import lastgood  # noqa: E402
import proxy  # noqa: E402
import router_mode as rm  # noqa: E402
import remote_engines as RE  # noqa: E402
from fastapi import HTTPException  # noqa: E402


@pytest.fixture
def mgr(monkeypatch, tmp_path):
    """A fresh ServerManager whose launches spawn `sleep` instead of llama-server."""
    monkeypatch.setattr(panel, "LAUNCH_PROFILES_PATH", tmp_path / "launch-profiles.json")
    monkeypatch.setattr(panel, "MODEL_META_PATH", tmp_path / "model-meta.json")
    monkeypatch.setattr(panel, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(panel, "LLAMA_LOG_PATH", tmp_path / "llama.log")
    monkeypatch.setattr(panel, "_gpu_busy", lambda *a: None)
    monkeypatch.setattr(panel, "OPT_AGENT", SimpleNamespace(thermal_lockout=False))
    m = panel.ServerManager()
    monkeypatch.setattr(m, "_start_follower", lambda *a: None)
    monkeypatch.setattr(m, "_port_busy", lambda p: False)
    monkeypatch.setattr(m, "_health", lambda *a, **k: False)
    seen = []

    def fake_build(model, **kw):
        seen.append(kw)
        return ["/bin/sleep", "30"], "dense-gpu", int(kw.get("ctx") or 8192)
    monkeypatch.setattr(m, "build_args", fake_build)
    m.built = seen
    model = tmp_path / "tiny-Q4_K_M.gguf"
    model.write_bytes(b"GGUF")
    m.model = str(model)
    yield m
    try:
        m.stop()
    except Exception:
        pass


def test_rpc_and_knobs_survive_restart(mgr):
    mgr.start(mgr.model, preset="dense-gpu", ctx=4096, knobs={"spec_type": "ngram"}, rpc="10.0.0.2:50052")
    assert mgr.built[-1]["rpc"] == "10.0.0.2:50052"
    lo = mgr.info["launch_opts"]
    assert lo["rpc"] is True and lo["knobs"] == {"spec_type": "ngram"}
    prof = panel._read_json(panel.LAUNCH_PROFILES_PATH, {})[mgr.model]
    assert prof["rpc"] is True
    mgr.restart()
    assert mgr.built[-1]["rpc"] is True and mgr.built[-1]["knobs"] == {"spec_type": "ngram"}


def test_restart_from_profile_keeps_rpc(mgr):
    mgr.start(mgr.model, preset="dense-gpu", rpc="10.0.0.2:50052")
    mgr.info.pop("launch_opts")            # e.g. state restored from an older panel
    mgr.restart()
    assert mgr.built[-1]["rpc"] is True


def test_mgr_start_refuses_during_thermal_lockout(mgr, monkeypatch):
    monkeypatch.setattr(panel, "OPT_AGENT", SimpleNamespace(thermal_lockout=True))
    for kw in ({}, {"router": True}):
        with pytest.raises(HTTPException) as e:
            mgr.start(mgr.model, **kw)
        assert e.value.status_code == 409 and "thermal" in e.value.detail
    assert mgr.proc is None and not mgr.built


def test_build_args_resolves_rpc_checkbox(monkeypatch, tmp_path):
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": []})
    monkeypatch.setattr(panel, "find_mmproj", lambda m: None)
    monkeypatch.setattr(panel, "bin_caps", lambda b: {"rpc": True})
    monkeypatch.setattr(RE, "rpc_endpoints", lambda: "10.0.0.2:50052")
    args, _, _ = panel.MGR.build_args(str(model), preset="dense-gpu", rpc=True)
    assert args[args.index("--rpc") + 1] == "10.0.0.2:50052"
    args, _, _ = panel.MGR.build_args(str(model), preset="dense-gpu", rpc=False)
    assert "--rpc" not in args
    # F1 export of a launch-dialog form (rpc is the checkbox bool there) must not crash
    args = panel._lk_build_args(str(model), {"preset": "dense-gpu", "rpc": True}, 8830)
    assert "--rpc" in args and all(isinstance(a, str) for a in args)


def test_lastgood_start_kwargs_keep_knobs_and_rpc():
    opts = {"preset": "dense-gpu", "knobs": {"spec_type": "ngram"}, "rpc": True, "junk": 1}
    kw = lastgood.start_kwargs(opts)
    assert kw == {"preset": "dense-gpu", "knobs": {"spec_type": "ngram"}, "rpc": True}
    body = panel.StartBody(model="/m.gguf", **kw)   # last-good relaunch goes through api_start
    assert body.rpc is True and body.knobs == {"spec_type": "ngram"}


def test_ab_restore_relaunches_router(monkeypatch):
    calls = []
    fake = SimpleNamespace(info={"mode": "router", "port": 8830, "model": ""},
                           status=lambda: {"running": True, "ready": True, "model": "", "port": 8830},
                           start=lambda model, **kw: calls.append(("start", model, kw)),
                           stop=lambda: calls.append(("stop",)))
    monkeypatch.setattr(lastgood, "P", panel)
    monkeypatch.setattr(panel, "MGR", fake)
    monkeypatch.setattr(panel, "OPT_AGENT", SimpleNamespace(
        thermal_lockout=False, capture_checkpoint=lambda **k: {"id": "cp1"},
        restore_checkpoint=lambda *a, **k: None))
    lastgood.JOB["kind"] = "ab"
    orig = lastgood._capture_original()
    assert orig["router"] is True
    out = lastgood._restore(orig)
    assert out["relaunched"] is True and calls[-1] == ("start", "", {"router": True})


def test_telemetry_passes_router_model(monkeypatch):
    seen = []

    def fake_get(url, **kw):
        seen.append((url, kw.get("params")))
        return httpx.Response(200, json=[], request=httpx.Request("GET", url))
    monkeypatch.setattr(panel.httpx, "get", fake_get)
    monkeypatch.setattr(rm, "model_for", lambda port, requested=None: "qwen" if port == 8830 else None)
    panel.MGR.telemetry(8830)
    assert seen and all(p == {"model": "qwen"} for _, p in seen)
    seen.clear()
    panel.MGR.telemetry(8086)
    assert all(p is None for _, p in seen)


def test_proxy_routes_router_model_ids():
    st = {"running": True, "ready": True, "port": 8830, "alias": "a", "model": "", "mode": "router",
          "models": [{"id": "a", "state": "loaded"}, {"id": "b", "state": "unloaded"}]}
    P = SimpleNamespace(
        AVALON_PORT=8086, CFG={}, MGR=SimpleNamespace(status=lambda: st),
        SMGR=SimpleNamespace(status=lambda: {"running": False}),
        strata_status=lambda: {"running": False},
        MAYA=SimpleNamespace(status=lambda: {"running": False}, active_api_key=lambda: ""))
    backends = [proxy.ProxyService._normalize(b) for b in proxy.make_local_provider(P)()]
    llama = next(b for b in backends if b["name"] == "llama")
    assert {"a", "b"} <= set(llama["models"]) and llama["query_model"] == "a"
    assert [b["name"] for b in proxy.ProxyService.match(backends, "b")] == ["llama"]
