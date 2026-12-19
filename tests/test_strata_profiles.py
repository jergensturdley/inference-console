"""Strata server profiles: switch the strata-server unit's run config via a drop-in."""
import json
import types

import pytest

from inference_console import strata_profiles as sp

UNIT_TEXT = """[Service]
ExecStart=/py /srv/server.py --engine strata --config {cfg} --host 0.0.0.0 --port 8080
"""


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfgdir = tmp_path / "strata"
    cfgdir.mkdir()
    for name, model in (("strata-qwen4-prod.json", "qwen4-35b-heretic"),
                        ("strata-qwen4-rp-compact.json", "qwen4-rp-compact")):
        (cfgdir / name).write_text(json.dumps({"model_name": model, "exe": "/x/strata-q4-lite",
                                                "args": ["--max-ctx", "65536"]}))
    (cfgdir / "strata-broken.json").write_text("{nope")
    (cfgdir / "run-defaults.json").write_text("{}")
    unit = tmp_path / "strata-server.service"
    unit.write_text(UNIT_TEXT.format(cfg=cfgdir / "strata-qwen4-prod.json"))
    dropdir = tmp_path / "strata-server.service.d"
    monkeypatch.setattr(sp, "CONFIG_DIR", cfgdir)
    monkeypatch.setattr(sp, "DROPIN_DIR", dropdir)
    monkeypatch.setattr(sp, "DROPIN", dropdir / "panel-profile.conf")
    calls = []

    def fake(*args, timeout=30):
        calls.append(args)
        out = ""
        if args[:1] == ("show",):
            out = str(unit) + "\n"
        elif args[:1] == ("is-active",):
            out = "active\n"
        return types.SimpleNamespace(stdout=out, stderr="", returncode=0)

    monkeypatch.setattr(sp, "_systemctl", fake)
    return types.SimpleNamespace(cfgdir=cfgdir, dropin=dropdir / "panel-profile.conf", calls=calls)


def test_lists_configs_and_marks_default_active(env):
    d = sp.profiles()
    names = [p["name"] for p in d["profiles"]]
    assert "run-defaults.json" not in names
    prod = next(p for p in d["profiles"] if p["name"] == "strata-qwen4-prod.json")
    assert prod["default"] and prod["active"]
    rp = next(p for p in d["profiles"] if p["name"] == "strata-qwen4-rp-compact.json")
    assert rp["model"] == "qwen4-rp-compact" and rp["context"] == "65536" and not rp["active"]
    assert not next(p for p in d["profiles"] if p["name"] == "strata-broken.json")["valid"]


def test_switch_writes_dropin_and_back_removes_it(env):
    d = sp.switch("strata-qwen4-rp-compact.json")
    text = env.dropin.read_text()
    assert "ExecStart=\nExecStart=" in text
    assert str(env.cfgdir / "strata-qwen4-rp-compact.json") in text and "--port 8080" in text
    assert d["active"].endswith("strata-qwen4-rp-compact.json")
    assert ("restart", "strata-server.service") in env.calls
    sp.switch("strata-qwen4-prod.json")
    assert not env.dropin.exists()


@pytest.mark.parametrize("bad", ["../x.json", "strata-broken.json", "strata-missing.json", "evil;rm.json"])
def test_switch_rejects_bad_names(env, bad):
    with pytest.raises(ValueError):
        sp.switch(bad)
    assert not env.dropin.exists()

def test_unit_key_none_from_prod_config(env):
    assert sp.unit_api_key() == {"found": True, "key": ""}


def test_unit_key_from_active_config_and_argv(env):
    cfg = env.cfgdir / "strata-qwen4-rp-compact.json"
    d = json.loads(cfg.read_text()); d["api_key"] = "sk-local-123456"; cfg.write_text(json.dumps(d))
    sp.switch("strata-qwen4-rp-compact.json")
    assert sp.unit_api_key()["key"] == "sk-local-123456"
    env.dropin.write_text("[Service]\nExecStart=\nExecStart=/py s.py --config " + str(cfg) + " --api-key argvkey99\n")
    assert sp.unit_api_key()["key"] == "argvkey99"


def test_key_route_reports_open_unit(monkeypatch):
    from inference_console.routes import strata as routes
    monkeypatch.setattr(routes, "strata_bin", lambda: "")
    monkeypatch.setattr(sp, "unit_api_key", lambda: {"found": True, "key": ""})
    d = routes.api_strata_key()
    assert d["key_set"] is False and d["open"] is True


def test_key_route_masks_unit_key_unless_revealed(monkeypatch):
    from inference_console.routes import strata as routes
    monkeypatch.setattr(routes, "strata_bin", lambda: "")
    monkeypatch.setattr(sp, "unit_api_key", lambda: {"found": True, "key": "abcdefghijkl"})
    d = routes.api_strata_key()
    assert d["key_set"] and d["key"] == "" and d["masked"] == "abcd…ijkl"
    assert routes.api_strata_key(reveal=True)["key"] == "abcdefghijkl"
