#!/usr/bin/env python3
"""Regression tests for the W3 thermal-guard audit fixes (fake amdgpu sysfs, stubbed vitals)."""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-thermal-test-")
os.environ["HOME"] = HOME_TMP          # must be set before panel is imported
sys.path.insert(0, str(REPO))

import thermal_guard as tg  # noqa: E402
from thermal_guard import GPUHardwareController, ThermalGuard, proc_vram_mb  # noqa: E402


def _hwmon(tmp_path, *, cap=300_000_000, default=300_000_000, pwm_dir=False, od=False):
    root = tmp_path / "hwmon"
    hp = root / "hwmon0"
    hp.mkdir(parents=True)
    (hp / "name").write_text("amdgpu\n")
    (hp / "fan1_input").write_text("1200\n")
    (hp / "pwm1_enable").write_text("2\n")
    if pwm_dir:
        (hp / "pwm1").mkdir()          # exists + writable dir, but write_text() fails
    else:
        (hp / "pwm1").write_text("100\n")
    (hp / "power1_cap").write_text(f"{cap}\n")
    (hp / "power1_cap_min").write_text("150000000\n")
    if default is not None:
        (hp / "power1_cap_default").write_text(f"{default}\n")
    if od:
        (hp / "device" / "gpu_od" / "fan_ctrl").mkdir(parents=True)
    return root, hp


def _guard(hw, cfg=None, **kw):
    cfg = cfg if cfg is not None else {"enabled": True, "auto_act": True}
    calls = kw.pop("calls", [])
    g = ThermalGuard(
        get_config=lambda: cfg,
        save_config=lambda c: cfg.update(c),
        vitals_fn=lambda refresh=False: {"gpu": {"temp": 50, "used_mb": 2000, "total_mb": 20480}},
        downshift_fn=kw.pop("downshift_fn", lambda: (calls.append("downshift") or {"ok": True})),
        killswitch_fn=kw.pop("killswitch_fn", lambda: (calls.append("killswitch") or {"ok": True})),
        hw=hw,
        **kw,
    )
    return g, cfg, calls


def amd(junction=60, edge=55, mem=60, used=4000, total=20480, **extra):
    return {"gpu": {"temp": junction, "temp_edge": edge, "temp_mem": mem,
                    "used_mb": used, "total_mb": total, **extra}}


def _rd(p):
    return p.read_text().strip()


# ---------------------------------------------------------------- fan control (item 7)
def test_pwm1_write_failure_rolls_back_pwm1_enable(tmp_path):
    root, hp = _hwmon(tmp_path, pwm_dir=True)
    hw = GPUHardwareController(hwmon_root=root, state_path=tmp_path / "ov.json")
    r = hw.set_max_fans()
    assert r["ok"] is False and r["hw_changed"] is False
    assert _rd(hp / "pwm1_enable") == "2", "fan must not be left in manual mode"
    assert hw.pending_overrides() == []


def test_rejected_manual_pwm_reports_fan_control_unsupported(tmp_path, monkeypatch):
    root, hp = _hwmon(tmp_path, od=True)
    real = Path.write_text

    def picky(self, data, *a, **k):
        if self.name == "pwm1_enable" and str(data).strip() == "1":
            raise OSError(22, "Invalid argument")
        return real(self, data, *a, **k)

    monkeypatch.setattr(Path, "write_text", picky)
    hw = GPUHardwareController(hwmon_root=root)
    probe = hw.probe_fan_control()
    assert probe["ok"] is False and probe["od_fan_ctrl"].endswith("fan_ctrl")
    caps = hw.probe_capabilities()
    assert caps["fan_writable"] is False
    assert "unsupported" in caps["setup_hint"] and "gpu_od" in caps["setup_hint"]
    r = hw.set_max_fans()
    assert r["ok"] is False and _rd(hp / "pwm1_enable") == "2"


def test_probe_leaves_original_mode(tmp_path):
    root, hp = _hwmon(tmp_path)
    hw = GPUHardwareController(hwmon_root=root)
    assert hw.probe_fan_control()["ok"] is True
    assert _rd(hp / "pwm1_enable") == "2"


def test_partial_hw_success_marks_override_active(tmp_path):
    root, hp = _hwmon(tmp_path, pwm_dir=True)       # fans fail, power works
    hw = GPUHardwareController(hwmon_root=root)
    g, _, _ = _guard(hw)
    r = g.evaluate_once(amd(edge=82))
    assert r["level"] == 1 and r["hw_override_active"] is True
    assert int(_rd(hp / "power1_cap")) == 255_000_000


# ---------------------------------------------------------------- restore (item 6)
def test_throttle_bases_on_default_cap_and_restore_goes_to_default(tmp_path):
    # a previous run left the card capped at 255 W: a new throttle must not compound
    root, hp = _hwmon(tmp_path, cap=255_000_000, default=300_000_000)
    hw = GPUHardwareController(hwmon_root=root, state_path=tmp_path / "ov.json")
    assert hw.throttle_power(15)["ok"]
    assert int(_rd(hp / "power1_cap")) == 255_000_000      # 300 W * 0.85, not 255 * 0.85
    (hp / "pwm1_enable").write_text("1\n")
    assert hw.set_max_fans()["ok"]
    r = hw.restore_defaults()
    assert r["ok"] is True
    assert int(_rd(hp / "power1_cap")) == 300_000_000
    assert _rd(hp / "pwm1_enable") == "2"


def test_override_marker_survives_restart_and_is_restored(tmp_path):
    root, hp = _hwmon(tmp_path)
    marker = tmp_path / "agent" / "ov.json"
    hw1 = GPUHardwareController(hwmon_root=root, state_path=marker)
    hw1.set_max_fans()
    hw1.throttle_power(20)
    assert marker.exists() and not marker.with_suffix(".json.tmp").exists()
    # "restart": fresh controller + guard
    hw2 = GPUHardwareController(hwmon_root=root, state_path=marker)
    g, _, _ = _guard(hw2)
    assert int(_rd(hp / "power1_cap")) == 300_000_000 and _rd(hp / "pwm1_enable") == "2"
    assert not marker.exists()
    assert any(e["action"] == "restore_hw:startup" and e["ok"] for e in g.status()["events"])


def test_failed_restore_keeps_override_and_retries(tmp_path):
    root, hp = _hwmon(tmp_path)
    hw = GPUHardwareController(hwmon_root=root, state_path=tmp_path / "ov.json")
    g, _, _ = _guard(hw)
    g.evaluate_once(amd(edge=82))
    assert g.status()["hw_override_active"] is True
    os.chmod(hp / "power1_cap", 0o444)
    try:
        for _ in range(3):
            r = g.evaluate_once(amd(edge=60))
        assert r["level"] == 0
        assert r["hw_override_active"] is True, "partial restore must not clear the override flag"
        assert "power" in hw.pending_overrides()
    finally:
        os.chmod(hp / "power1_cap", 0o644)
    r = g.evaluate_once(amd(edge=60))
    assert r["hw_override_active"] is False
    assert int(_rd(hp / "power1_cap")) == 300_000_000
    assert hw.pending_overrides() == []


def test_disabling_guard_restores_hardware(tmp_path):
    root, hp = _hwmon(tmp_path)
    hw = GPUHardwareController(hwmon_root=root)
    g, cfg, _ = _guard(hw)
    g.evaluate_once(amd(edge=82))
    assert _rd(hp / "pwm1_enable") == "1"
    g.update_config({"enabled": False})
    assert _rd(hp / "pwm1_enable") == "2" and int(_rd(hp / "power1_cap")) == 300_000_000


def test_shutdown_restores_hardware(tmp_path):
    root, hp = _hwmon(tmp_path)
    hw = GPUHardwareController(hwmon_root=root)
    g, _, _ = _guard(hw)
    g.evaluate_once(amd(edge=82))
    g.shutdown()
    assert _rd(hp / "pwm1_enable") == "2"


# ---------------------------------------------------------------- thresholds (item 8)
def test_normal_rdna3_junction_under_load_does_not_trigger(tmp_path):
    g, _, calls = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"))
    r = g.evaluate_once(amd(junction=92, edge=70, mem=86))
    assert r["level"] == 0 and calls == []


def test_each_sensor_has_its_own_ladder_and_events_name_it(tmp_path):
    g, _, calls = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"))
    r = g.evaluate_once(amd(junction=101, edge=70, mem=80))
    assert r["level"] == 2 and "downshift" in calls
    assert any("junction 101" in e["detail"] for e in g.status()["events"])
    r = g.evaluate_once(amd(junction=95, edge=70, mem=106))
    assert r["level"] == 3 and "killswitch" in calls
    assert any("memory 106" in e["detail"] for e in g.status()["events"])


def test_legacy_threshold_keys_migrate_to_edge(tmp_path):
    g, cfg, _ = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"),
                       cfg={"enabled": False, "warn_temp_c": 82, "throttle_temp_c": 90, "kill_temp_c": 97})
    c = g.config()
    assert (c["edge_warn_c"], c["edge_throttle_c"], c["edge_kill_c"]) == (82, 90, 97)
    assert (c["junction_warn_c"], c["junction_kill_c"]) == (95, 105)
    out = g.update_config({"warn_temp_c": 84, "junction_kill_c": 200, "mem_warn_c": 99})
    assert out["edge_warn_c"] == 84 and out["warn_temp_c"] == 84
    assert out["junction_kill_c"] == 115
    assert out["mem_warn_c"] == 99


# ---------------------------------------------------------------- hysteresis & stale data (item 10)
def test_inter_level_hysteresis_and_polls(tmp_path):
    g, _, _ = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"),
                     cfg={"enabled": True, "auto_act": False})
    assert g.evaluate_once(amd(edge=89))["level"] == 2
    for _ in range(6):   # 86 is below throttle (88) but inside the 5 C hysteresis band
        assert g.evaluate_once(amd(edge=86))["level"] == 2
    assert g.evaluate_once(amd(edge=82))["level"] == 2
    assert g.evaluate_once(amd(edge=82))["level"] == 2
    assert g.evaluate_once(amd(edge=82))["level"] == 1      # 3rd consecutive cool poll


def test_stale_or_missing_sensor_never_deescalates(tmp_path):
    g, _, _ = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"),
                     cfg={"enabled": True, "auto_act": False})
    assert g.evaluate_once(amd(edge=89))["level"] == 2
    for _ in range(5):
        r = g.evaluate_once(amd(edge=40, junction=45, mem=45, stale=True))
        assert r["level"] == 2 and r["sensor_stale"] is True
    for _ in range(5):
        assert g.evaluate_once({"gpu": {"used_mb": 100, "total_mb": 20480}})["level"] == 2


def test_action_exceptions_are_logged_and_retried(tmp_path):
    n = {"k": 0}

    def flaky_kill():
        n["k"] += 1
        if n["k"] == 1:
            raise RuntimeError("stop failed")
        return {"ok": True, "stopped": ["llama"]}

    g, _, _ = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"), killswitch_fn=flaky_kill)
    g.evaluate_once(amd(edge=96))
    ev = g.status()["events"]
    assert any(e["action"] == "killswitch" and not e["ok"] and "stop failed" in e["detail"] for e in ev)
    g.evaluate_once(amd(edge=96))
    assert n["k"] == 2
    g.evaluate_once(amd(edge=96))
    assert n["k"] == 2, "a successful killswitch is not repeated every poll"


def test_downshift_is_single_flight_and_outside_lock(tmp_path):
    gate, entered = threading.Event(), threading.Event()
    n = {"d": 0}

    def slow_downshift():
        n["d"] += 1
        entered.set()
        gate.wait(5)
        return {"ok": True}

    g, _, _ = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"), downshift_fn=slow_downshift)
    t = threading.Thread(target=g.evaluate_once, args=(amd(edge=89),))
    t.start()
    assert entered.wait(5)
    st = g.status()                    # lock is free while the downshift runs
    assert st["level"] == 2
    r = g.evaluate_once(amd(edge=89))
    assert any("still running" in x for x in r["recommended"])
    gate.set()
    t.join(5)
    assert n["d"] == 1


def test_downshift_cooldown(tmp_path):
    g, cfg, calls = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"),
                           cfg={"enabled": True, "auto_act": True, "deescalate_polls": 1})
    g.evaluate_once(amd(edge=89))
    g.evaluate_once(amd(edge=60))
    assert g.evaluate_once(amd(edge=89))["level"] == 2
    assert calls.count("downshift") == 1
    g._last_action_ts["downshift"] = time.time() - 10_000
    g.evaluate_once(amd(edge=60))
    g.evaluate_once(amd(edge=89))
    assert calls.count("downshift") == 2


def test_level_zero_clears_thermal_lockout(tmp_path):
    cleared = []
    g, _, _ = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"),
                     cfg={"enabled": True, "auto_act": True, "deescalate_polls": 1},
                     on_normal_fn=lambda: cleared.append(1))
    g.evaluate_once(amd(edge=96))
    assert cleared == []
    g.evaluate_once(amd(edge=96, stale=True))
    assert cleared == []
    g.evaluate_once(amd(edge=50))
    assert cleared


# ---------------------------------------------------------------- VRAM pressure (item 9)
def test_vram_from_panel_engines_is_not_pressure(tmp_path):
    g, _, calls = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"),
                         own_vram_fn=lambda: {"engines_running": True, "own_mb": 18500})
    for _ in range(5):
        r = g.evaluate_once(amd(used=19800))
    assert r["level"] == 0 and calls == []
    assert r["vram_external_pct"] < 10


def test_external_vram_pressure_needs_n_polls_and_skips_fan_power(tmp_path):
    root, hp = _hwmon(tmp_path)
    g, _, calls = _guard(GPUHardwareController(hwmon_root=root),
                         own_vram_fn=lambda: {"engines_running": True, "own_mb": 500})
    assert g.evaluate_once(amd(used=20000))["level"] == 0
    assert g.evaluate_once(amd(used=20000))["level"] == 0
    r = g.evaluate_once(amd(used=20000))
    assert r["level"] == 2 and calls == ["downshift"]
    assert _rd(hp / "pwm1_enable") == "2" and int(_rd(hp / "power1_cap")) == 300_000_000
    assert r["hw_override_active"] is False


def test_vram_unknown_attribution_does_not_trigger(tmp_path):
    g, _, calls = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"),
                         own_vram_fn=lambda: {"engines_running": True, "own_mb": None})
    for _ in range(5):
        r = g.evaluate_once(amd(used=20200))
    assert r["level"] == 0 and calls == []


def test_vram_falls_back_to_idle_baseline(tmp_path):
    state = {"running": False}
    g, _, calls = _guard(GPUHardwareController(hwmon_root=tmp_path / "none"),
                         own_vram_fn=lambda: {"engines_running": state["running"], "own_mb": None})
    g.evaluate_once(amd(used=1000))          # idle: 1000 MB belongs to other apps
    state["running"] = True
    for _ in range(4):
        r = g.evaluate_once(amd(used=20000))
    assert r["level"] == 0 and r["vram_own_mb"] == 19000


def test_proc_vram_mb_parses_and_dedupes_fdinfo(tmp_path):
    proc = tmp_path / "proc"
    fd = proc / "4242" / "fdinfo"
    fd.mkdir(parents=True)
    body = "pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t7\ndrm-memory-vram:\t2097152 KiB\n"
    (fd / "5").write_text(body)
    (fd / "6").write_text(body)              # same client via a second fd
    (fd / "7").write_text("pos:\t0\nflags:\t02\n")
    assert proc_vram_mb([4242], proc_root=proc) == 2048.0
    assert proc_vram_mb([999], proc_root=proc) is None


# ---------------------------------------------------------------- panel wiring
def test_panel_registers_shutdown_restore_and_reads_edge_temp(tmp_path):
    import panel
    assert panel.THERMAL_GUARD.shutdown in panel.app.router.on_shutdown
    assert panel.THERMAL_GUARD._on_normal == panel.OPT_AGENT.clear_thermal_lockout
    hp = tmp_path / "hwmon3"
    dev = hp / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_vram_total").write_text(str(20 * 1024**3))
    (dev / "mem_info_vram_used").write_text(str(2 * 1024**3))
    for name, val in (("temp1_input", 61000), ("temp2_input", 78000), ("temp3_input", 70000),
                      ("power1_average", 150_000_000), ("fan1_input", 1500),
                      ("freq1_input", 2_000_000_000), ("freq2_input", 1_250_000_000)):
        (hp / name).write_text(str(val))
    g = panel._read_amdgpu(hp)
    assert g["temp_edge"] == 61 and g["temp"] == 78 and g["temp_mem"] == 70
    assert tg.read_sensors(g) == {"edge": 61.0, "junction": 78.0, "mem": 70.0}


def test_panel_thermal_config_accepts_per_sensor_keys():
    import panel
    upd = panel.api_agent_thermal_config(panel.AgentThermalConfigBody(junction_warn_c=97, auto_act=False))
    assert upd["config"]["junction_warn_c"] == 97
