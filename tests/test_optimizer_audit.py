#!/usr/bin/env python3
"""Regression tests for the W3 audit fixes: draft flags, benchmark, auto-tune lifecycle,
thermal lockout and killswitch. Host probes, subprocess and httpx are stubbed."""
from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-w3-test-")
os.environ["HOME"] = HOME_TMP          # must be set before panel is imported
sys.path.insert(0, str(REPO))

import pytest  # noqa: E402

import panel  # noqa: E402

# llama.cpp --help excerpt (current master): old flags still listed but marked removed.
HELP_NEW = """
-md,   --spec-draft-model, --model-draft FNAME   draft model for speculative decoding (default: unused)
--spec-type none,draft-simple,draft-mtp          comma-separated list of types of speculative decoding
--spec-draft-n-max N                             number of tokens to draft for speculative decoding (default: 3)
                                                 (env: LLAMA_ARG_SPEC_DRAFT_N_MAX)
--spec-draft-n-min N                             minimum number of draft tokens to use for speculative decoding
--draft, --draft-n, --draft-max N                the argument has been removed. use --spec-draft-n-max or
                                                 --spec-ngram-mod-n-max
--draft-min, --draft-n-min N                     the argument has been removed. use --spec-draft-n-min or
                                                 --spec-ngram-mod-n-min
--metrics                                        enable prometheus compatible metrics endpoint
"""

HELP_OLD = """
-md,   --model-draft FNAME                       draft model for speculative decoding (default: unused)
--draft-max, --draft, --draft-n N                number of tokens to draft for speculative decoding (default: 16)
--draft-min, --draft-n-min N                     minimum number of draft tokens to use for speculative decoding
"""

# Removed entry listed BEFORE the live one: the "use --spec-draft-n-max" text must not count.
HELP_REMOVED_FIRST = """
--draft, --draft-n, --draft-max N                the argument has been removed. use --spec-draft-n-max
--spec-draft-n-max N                             number of tokens to draft (default: 3)
"""


def _caps_for(help_txt, tmp_path, monkeypatch, name="llama-server"):
    binary = tmp_path / name
    binary.write_text("#!/bin/sh\n")

    def fake_run(cmd, **kw):
        out = help_txt if "--help" in cmd else "version: 1234 (abc)"
        return types.SimpleNamespace(stdout=out, stderr="", returncode=0)

    monkeypatch.setattr(panel.subprocess, "run", fake_run)
    panel._caps_cache.clear()
    return panel.bin_caps(str(binary))


def test_bin_caps_treats_removed_draft_max_as_unsupported(tmp_path, monkeypatch):
    caps = _caps_for(HELP_NEW, tmp_path, monkeypatch)
    assert caps["draft"] is True
    assert caps["draft_max"] is False
    assert caps["spec_draft_n_max"] is True and caps["spec_draft_n_min"] is True


def test_bin_caps_old_build_keeps_draft_max(tmp_path, monkeypatch):
    caps = _caps_for(HELP_OLD, tmp_path, monkeypatch, name="old-server")
    assert caps["draft_max"] is True
    assert caps["spec_draft_n_max"] is False


def test_bin_caps_ignores_flag_mentions_inside_descriptions(tmp_path, monkeypatch):
    caps = _caps_for(HELP_REMOVED_FIRST, tmp_path, monkeypatch, name="mixed-server")
    assert caps["spec_draft_n_max"] is True
    assert caps["draft_max"] is False


def _build_with_caps(tmp_path, monkeypatch, caps):
    mp = tmp_path / "target.gguf"
    mp.write_bytes(b"GGUF")
    draft = tmp_path / "target-draft.gguf"
    draft.write_bytes(b"GGUF")
    meta = {"path": str(mp), "name": mp.stem, "moe": False, "vl": False, "blocks": 32}
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": [meta], "mmproj": []})
    monkeypatch.setattr(panel, "bin_caps", lambda b: dict(caps))
    monkeypatch.setattr(panel, "igpu_device", lambda refresh=False: (None, 0))
    args, _, _ = panel.MGR.build_args(str(mp), preset="dense-gpu", ctx=4096, threads=4,
                                      draft=str(draft), draft_max=12, draft_min=2)
    return " ".join(args)


def test_build_args_prefers_spec_draft_flags(tmp_path, monkeypatch):
    line = _build_with_caps(tmp_path, monkeypatch, {
        "exists": True, "draft": True, "draft_max": False,
        "spec_draft_n_max": True, "spec_draft_n_min": True})
    assert "--model-draft" in line
    assert "--spec-draft-n-max 12" in line and "--spec-draft-n-min 2" in line
    assert "--draft-max" not in line and "--draft-min" not in line


def test_build_args_never_emits_removed_draft_max(tmp_path, monkeypatch):
    # draft supported, but --draft-max is marked removed and no replacement advertised
    line = _build_with_caps(tmp_path, monkeypatch, {
        "exists": True, "draft": True, "draft_max": False, "spec_draft_n_max": False})
    assert "--model-draft" in line
    assert "--draft-max" not in line and "--spec-draft-n-max" not in line


def test_build_args_old_build_still_uses_draft_max(tmp_path, monkeypatch):
    line = _build_with_caps(tmp_path, monkeypatch, {"exists": True, "draft": True, "draft_max": True})
    assert "--draft-max 12" in line and "--draft-min 2" in line
    assert "--spec-draft-n-max" not in line
