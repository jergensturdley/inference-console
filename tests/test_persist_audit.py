"""Regression tests for the persistence/security audit fixes (W2).

Everything runs against a temp HOME with sudo, httpx and the clock stubbed; nothing
touches a real engine or the real account.
"""
import json
import os
import stat
import sys
import tempfile
import threading
import time
from pathlib import Path

HOME_TMP = tempfile.mkdtemp(prefix="inference-console-persist-")
os.environ["HOME"] = HOME_TMP          # must be set before panel is imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.modules.pop("panel", None)

import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402

import panel  # noqa: E402

HOME = Path(HOME_TMP)


def _mode(p):
    return stat.S_IMODE(os.stat(p).st_mode)


# ------------------------------------------------------------------ 1. _atomic_write
def test_atomic_write_creates_with_mode_and_no_tmp_left(tmp_path):
    p = tmp_path / "a" / "secret.json"
    panel._atomic_write(p, "hello", mode=0o600)
    assert p.read_text() == "hello"
    assert _mode(p) == 0o600
    assert [x.name for x in p.parent.iterdir()] == ["secret.json"]


def test_atomic_write_keeps_existing_mode_and_accepts_bytes(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("old")
    os.chmod(p, 0o640)
    panel._atomic_write(p, b"new")
    assert p.read_bytes() == b"new"
    assert _mode(p) == 0o640


def test_atomic_write_follows_symlink_and_backs_up(tmp_path):
    real = tmp_path / "dotfiles" / "settings.json"
    real.parent.mkdir()
    real.write_text("original")
    link = tmp_path / "settings.json"
    link.symlink_to(real)
    panel._atomic_write(link, "updated", backup=True)
    assert link.is_symlink(), "the user's symlink must survive"
    assert real.read_text() == "updated"
    assert (real.parent / "settings.json.bak").read_text() == "original"


def test_atomic_write_no_backup_for_new_file(tmp_path):
    p = tmp_path / "new.yml"
    panel._atomic_write(p, "x: 1\n", backup=True)
    assert not (tmp_path / "new.yml.bak").exists()


def test_atomic_write_failure_leaves_original(tmp_path, monkeypatch):
    p = tmp_path / "keep.json"
    p.write_text("intact")

    def boom(fd):
        raise OSError("disk full")
    monkeypatch.setattr(panel.os, "fsync", boom)
    with pytest.raises(OSError):
        panel._atomic_write(p, "half")
    assert p.read_text() == "intact"
    assert [x.name for x in tmp_path.iterdir()] == ["keep.json"]


def test_write_json_is_atomic(tmp_path):
    p = tmp_path / "s.json"
    panel._write_json(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    assert not list(tmp_path.glob("*.tmp"))


# ------------------------------------------------------------------ 2. config.json
def test_save_config_secure_is_0600_and_valid(monkeypatch, tmp_path):
    cfg = tmp_path / "config.json"
    monkeypatch.setattr(panel, "CONFIG_PATH", cfg)
    panel._save_config_secure()
    assert _mode(cfg) == 0o600
    assert json.loads(cfg.read_text())["ctx"] == panel.CFG["ctx"]


def test_save_config_secure_concurrent_writers(monkeypatch, tmp_path):
    cfg = tmp_path / "config.json"
    monkeypatch.setattr(panel, "CONFIG_PATH", cfg)
    monkeypatch.setattr(panel, "CFG", dict(panel.CFG))
    errors = []

    def worker(i):
        try:
            for j in range(20):
                panel.CFG[f"k{i}"] = j
                panel._save_config_secure()
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    data = json.loads(cfg.read_text())
    assert all(data[f"k{i}"] == 19 for i in range(4))


def test_load_config_survives_corrupt_file(monkeypatch, tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text('{"ctx": 4096,')        # torn write
    monkeypatch.setattr(panel, "CONFIG_PATH", cfg)
    out = panel.load_config()
    assert out["ctx"] == panel.DEFAULT_CONFIG["ctx"]
    parked = list(tmp_path.glob("config.json.corrupt-*"))
    assert len(parked) == 1 and parked[0].read_text() == '{"ctx": 4096,'
    assert json.loads(cfg.read_text())["ctx"] == panel.DEFAULT_CONFIG["ctx"]
    assert _mode(cfg) == 0o600


def test_load_config_creates_defaults_0600(monkeypatch, tmp_path):
    cfg = tmp_path / "sub" / "config.json"
    monkeypatch.setattr(panel, "CONFIG_PATH", cfg)
    panel.load_config()
    assert _mode(cfg) == 0o600
