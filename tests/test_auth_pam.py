#!/usr/bin/env python3
"""Login password check: on macOS _sudo_ok goes through PAM chkpasswd, never sudo."""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
if "panel" not in sys.modules:
    os.environ["HOME"] = tempfile.mkdtemp(prefix="inference-console-pam-")
sys.path.insert(0, str(REPO))

import panel  # noqa: E402


def test_sudo_ok_on_darwin_delegates_to_pam(monkeypatch):
    seen = []
    fake = SimpleNamespace(pam_authenticate=lambda pw: seen.append(pw) or pw == "right")
    monkeypatch.setitem(sys.modules, "pam_check", fake)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(panel.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("sudo ran")))
    assert panel._sudo_ok("right") is True
    assert panel._sudo_ok("wrong") is False
    assert panel._sudo_ok("") is False          # empty never reaches PAM
    assert seen == ["right", "wrong"]


def test_sudo_ok_on_darwin_pam_error_is_a_failure(monkeypatch):
    def boom(pw):
        raise OSError("libpam missing")
    monkeypatch.setitem(sys.modules, "pam_check", SimpleNamespace(pam_authenticate=boom))
    monkeypatch.setattr(sys, "platform", "darwin")
    assert panel._sudo_ok("x") is False
