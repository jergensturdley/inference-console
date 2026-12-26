"""Strata started outside the panel (systemd unit) must still be detected, with its model."""
import types

from inference_console.engines import strata


class _Resp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def _fake_get(servers):
    def get(url, timeout=None):
        port = int(url.split(":")[2].split("/")[0])
        if port not in servers:
            raise ConnectionError("refused")
        return _Resp(200, servers[port])
    return get


def _setup(monkeypatch, servers, cfg=None):
    monkeypatch.setattr(strata, "httpx", types.SimpleNamespace(get=_fake_get(servers)))
    monkeypatch.setattr(strata, "CFG", cfg if cfg is not None else {})
    monkeypatch.setattr(strata, "_strata_discovered", {"ts": 0.0, "port": None})
    monkeypatch.setattr(strata, "strata_bin", lambda: "/bin/strata")
    monkeypatch.setattr(strata, "_strata_run", lambda *a, **k: {
        "json": {"schema_version": 1, "ok": True, "running": []},
        "ok": True, "error": "", "stdout": "", "stderr": ""})


def test_systemd_strata_found_with_model(monkeypatch):
    _setup(monkeypatch, {8080: {"status": "ok", "service": "strata", "model": "qwen4-35b-heretic"}})
    st = strata._strata_status_now()
    assert st["running"] is True
    assert st["port"] == 8080
    assert st["health"] == "ready"
    assert st["model"] == "qwen4-35b-heretic"


def test_llama_server_on_8080_is_not_strata(monkeypatch):
    _setup(monkeypatch, {8080: {"status": "ok"}})
    st = strata._strata_status_now()
    assert st["running"] is False
    assert st["port"] is None


def test_configured_port_wins_over_discovery(monkeypatch):
    _setup(monkeypatch, {
        8080: {"status": "ok", "service": "strata", "model": "a"},
        9001: {"status": "ok", "service": "strata", "model": "b"},
    }, cfg={"strata_port": 9001})
    st = strata._strata_status_now()
    assert st["port"] == 9001
    assert st["model"] == "b"


def test_non_json_health_is_not_strata(monkeypatch):
    _setup(monkeypatch, {8080: ValueError("not json")})
    assert strata._strata_port() is None


def test_cached_status_keeps_a_loading_server_running(monkeypatch):
    """The port answers only once the model is loaded; the launcher's "loading" must hold until then."""
    _setup(monkeypatch, {})
    run = {"name": "m", "state": "loading", "port": 9001}
    monkeypatch.setattr(strata, "_strata_run", lambda *a, **k: {
        "json": {"ok": True, "running": [run]}, "ok": True, "error": "", "stdout": "", "stderr": ""})
    monkeypatch.setattr(strata, "_strata_cache", {"ts": 0.0, "data": None})
    assert strata.strata_status(refresh=True)["running"] is True
    assert strata.strata_status()["running"] is True
    # a server that was ready and no longer answers did stop
    run["state"] = "ready"
    strata.strata_status(refresh=True)
    assert strata.strata_status()["running"] is False
