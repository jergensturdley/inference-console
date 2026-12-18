"""Engines started outside the panel (systemd units) must still show their logs.

The Strata log tab was empty forever for the strata-server user unit: the panel only
showed its own events. The fix finds the unit owning the engine's port and reads its
journal (`journalctl --user-unit`, which works where `--user -u` returns nothing)."""
import os
import subprocess
import types

from inference_console import procs
from inference_console.routes import avalon as avalon_routes
from inference_console.routes import strata as strata_routes

USER_CG = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/strata-server.service\n"
SYS_CG = "0::/system.slice/avalon.service\n"
INIT_CG = "0::/user.slice/user-1000.slice/user@1000.service/init.scope\n"


def _fake_proc(tmp_path, port=8080, pid=4242, cgroup=USER_CG, inode="999"):
    root = tmp_path / "proc"
    (root / "net").mkdir(parents=True)
    hdr = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
    row = (f"   0: 00000000:{port:04X} 00000000:0000 0A 00000000:00000000 00:00000000 "
           f"00000000  1000        0 {inode} 1 0000000000000000 100 0 0 10 0\n")
    (root / "net" / "tcp").write_text(hdr + row)
    (root / "net" / "tcp6").write_text(hdr)
    fd = root / str(pid) / "fd"
    fd.mkdir(parents=True)
    os.symlink(f"socket:[{inode}]", fd / "15")
    os.symlink("/dev/null", fd / "0")
    (root / str(pid) / "cgroup").write_text(cgroup)
    (root / "77" / "fd").mkdir(parents=True)          # an unrelated process
    return root


def test_listener_and_user_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(procs, "_PROC_ROOT", str(_fake_proc(tmp_path)))
    assert procs._listener_pid(8080) == 4242
    assert procs._listener_pid(9999) is None
    assert procs._systemd_unit_of(4242) == ("strata-server.service", True)


def test_system_unit_and_non_service(tmp_path, monkeypatch):
    monkeypatch.setattr(procs, "_PROC_ROOT", str(_fake_proc(tmp_path, cgroup=SYS_CG)))
    assert procs._systemd_unit_of(4242) == ("avalon.service", False)
    monkeypatch.setattr(procs, "_PROC_ROOT", str(_fake_proc(tmp_path / "b", cgroup=INIT_CG)))
    assert procs._systemd_unit_of(4242) is None   # a shell-started server: no unit


def _fake_journal(calls, by_flag):
    def run(argv, **kw):
        calls.append(argv)
        out = ""
        for flag, text in by_flag.items():
            if flag in argv:
                out = text
        return types.SimpleNamespace(stdout=out, returncode=0)
    return run


def test_user_unit_journal_prefers_user_unit_flag(monkeypatch):
    calls = []
    monkeypatch.setattr(procs.subprocess, "run", _fake_journal(calls, {
        "--user-unit": "-- Journal begins --\nDec 18 x python[1]: [strata] done: 169 tokens\n"}))
    lines = procs._journal_lines("strata-server.service", True, 50)
    assert lines == ["Dec 18 x python[1]: [strata] done: 169 tokens"]
    assert "--user-unit" in calls[0] and "-n" in calls[0]


def test_user_unit_falls_back_to_user_journal(monkeypatch):
    calls = []
    monkeypatch.setattr(procs.subprocess, "run", _fake_journal(calls, {"--user": "line from user journal\n"}))
    assert procs._journal_lines("x.service", True) == ["line from user journal"]
    assert len(calls) == 2


def test_journal_rejects_odd_unit_names_and_survives_missing_journalctl(monkeypatch):
    assert procs._journal_lines("../etc;rm", True) == []
    def boom(*a, **k):
        raise FileNotFoundError("journalctl")
    monkeypatch.setattr(procs.subprocess, "run", boom)
    assert procs._journal_lines("a.service", False) == []


def test_unit_log_redacts_api_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(procs, "_PROC_ROOT", str(_fake_proc(tmp_path)))
    monkeypatch.setattr(procs.subprocess, "run", _fake_journal([], {
        "--user-unit": "started: server.py --api-key SECRETKEY123 --port 8080\n"}))
    src = procs.unit_log_for_port(8080)
    assert src["unit"] == "strata-server.service" and src["user"] is True
    assert "SECRETKEY123" not in "\n".join(src["lines"])


def test_strata_log_route_reads_the_unit_journal(monkeypatch):
    monkeypatch.setattr(strata_routes, "_strata_port", lambda: 8080)
    monkeypatch.setattr(strata_routes, "CFG", {"strata_api_key": "opJDYaQo5Fz"})
    monkeypatch.setattr(strata_routes, "unit_log_for_port", lambda port, max_lines=300: {
        "unit": "strata-server.service", "user": True,
        "lines": ["[strata] done: 169 tokens (key opJDYaQo5Fz)"]})
    strata_routes.STRATA_LOG.clear()
    d = strata_routes.api_strata_log()
    assert "[strata] done: 169 tokens" in d["log"]
    assert "opJDYaQo5Fz" not in d["log"]
    assert d["source"] == "journal: strata-server.service"


def test_strata_log_route_keeps_panel_events(monkeypatch):
    monkeypatch.setattr(strata_routes, "_strata_port", lambda: None)
    monkeypatch.setattr(strata_routes, "unit_log_for_port", lambda port, max_lines=300: {})
    strata_routes.STRATA_LOG.clear()
    strata_routes.strata_log("stop requested")
    d = strata_routes.api_strata_log()
    assert "stop requested" in d["log"] and d["source"] == "panel"


def test_avalon_log_uses_journal_only_when_not_panel_launched(monkeypatch):
    smgr = types.SimpleNamespace(logbuf=["panel line"], info={})
    monkeypatch.setattr(avalon_routes, "SMGR", smgr)
    monkeypatch.setattr(avalon_routes, "unit_log_for_port", lambda port, max_lines=200: {
        "unit": "avalon.service", "user": True, "lines": ["llama-server: slot 0 done"]})
    d = avalon_routes.api_avalon_log()
    assert d["source"] == "journal: avalon.service" and "slot 0 done" in d["log"]
    smgr.info = {"pid": 123}
    d = avalon_routes.api_avalon_log()
    assert d == {"log": "panel line", "source": "panel"}


def test_real_journalctl_smoke():
    """On a host with journald, the helper must not raise for a unit that does not exist."""
    try:
        subprocess.run(["journalctl", "--version"], capture_output=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return
    assert procs._journal_lines("no-such-unit-for-tests.service", True, 5) == []
