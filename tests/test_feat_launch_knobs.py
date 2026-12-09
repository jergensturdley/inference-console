#!/usr/bin/env python3
"""F1 launch knobs: capability parsing, arg builder hook, exports, slots and template preview.
llama-server --help, its HTTP endpoints and the process table are all stubbed."""
from __future__ import annotations

import json
import os
import shlex
import sys
import tempfile
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HOME_TMP = tempfile.mkdtemp(prefix="inference-console-f1-test-")
os.environ["HOME"] = HOME_TMP          # must be set before panel is imported
sys.path.insert(0, str(REPO))

import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

import launch_knobs as lk  # noqa: E402
import panel  # noqa: E402

# Excerpt in llama-server --help layout (flag column, 2+ spaces, description).
HELP = """
-md,   --spec-draft-model, --model-draft FNAME   draft model for speculative decoding (default: unused)
--spec-type none,draft-simple,draft-eagle3,draft-mtp,ngram-simple,ngram-mod   comma-separated list of types
--spec-draft-n-max N                             number of tokens to draft (default: 3)
--spec-draft-n-min N                             minimum number of draft tokens
--spec-draft-device, -devd, --device-draft <dev1,dev2,..>   comma-separated list of devices
--spec-draft-ngl, -ngld, --gpu-layers-draft, --n-gpu-layers-draft N   max. number of draft layers
--spec-draft-n-cpu-moe, --spec-draft-ncmoe, -ncmoed, --n-cpu-moe-draft N   keep MoE weights in CPU
--spec-draft-type-k, -ctkd, --cache-type-k-draft TYPE   KV cache data type for K for the draft model
--spec-draft-type-v, -ctvd, --cache-type-v-draft TYPE   KV cache data type for V for the draft model
-rea,  --reasoning [on|off|auto]                 Use reasoning/thinking in the chat
--reasoning-format FORMAT                        controls whether thought tags are allowed
--reasoning-budget N                             token budget for thinking
--reasoning-budget-message MESSAGE               message injected before the end-of-thinking tag
--reasoning-effort LEVEL                         reasoning effort level
--chat-template JINJA_TEMPLATE                   set custom jinja chat template
                                                 list of built-in templates:
                                                 chatml, deepseek3, llama3, qwen-test
                                                 (env: LLAMA_ARG_CHAT_TEMPLATE)
--chat-template-file JINJA_TEMPLATE_FILE         set custom jinja chat template file
--tools TOOL1,TOOL2,...                          experimental: built-in tools
                                                 available tools: read_file, grep_search, get_info
                                                 note: for security reasons
--cache-reuse N                                  min chunk size to attempt reusing from the cache
-cram, --cache-ram N                             set the maximum cache size in MiB
-ctxcp, --ctx-checkpoints, --swa-checkpoints N   max number of context checkpoints
--swa-full                                       use full-size SWA cache
-kvu,  --kv-unified, -no-kvu, --no-kv-unified    use single unified KV buffer
--slot-save-path PATH                            path to save slot kv cache (default: disabled)
--sleep-idle-seconds SECONDS                     number of seconds of idleness
-fitt, --fit-target MiB0,MiB1,MiB2,...           target margin per device for --fit
-fitc, --fit-ctx N                               minimum ctx size that can be set by --fit
-kvo,  --kv-offload, -nkvo, --no-kv-offload      whether to enable KV cache offloading
--ui, --webui, --no-ui, --no-webui               whether to enable Llama Chat
--metrics                                        enable prometheus compatible metrics endpoint
"""

# An older build: no --spec-type, old draft spellings, no reasoning/sleep/fit.
HELP_OLD = """
-md,   --model-draft FNAME                       draft model for speculative decoding
-devd, --device-draft <dev1,dev2,..>             comma-separated list of devices
-ngld, --gpu-layers-draft N                      number of layers to store in VRAM for the draft model
--cache-reuse N                                  min chunk size to attempt reusing
--sleep-idle-seconds SECONDS                     the argument has been removed
--no-webui                                       Disable the Web UI
"""


@pytest.fixture
def caps():
    return {"exists": True, "draft": True, **lk.parse_help(HELP)}


@pytest.fixture
def old_caps():
    return {"exists": True, "draft": True, **lk.parse_help(HELP_OLD)}


# ---------------------------------------------------------------- capabilities
def test_parse_help_flags_and_lists(caps):
    f = caps["lk_flags"]
    assert f["spec_type"] == "--spec-type"
    assert f["device_draft"] == "--spec-draft-device"
    assert f["kv_unified"] == ("--kv-unified", "--no-kv-unified")
    assert f["no_webui"] == "--no-webui"
    assert caps["spec_types"] == ["none", "draft-simple", "draft-eagle3", "draft-mtp", "ngram-simple", "ngram-mod"]
    assert caps["chat_templates"] == ["chatml", "deepseek3", "llama3", "qwen-test"]
    assert caps["tools"] == ["read_file", "grep_search", "get_info"]
    assert caps["slot_save_default"] is True


def test_default_slot_save_path_creates_the_directory(caps, tmp_path, monkeypatch):
    """llama-server exits on a missing --slot-save-path dir: a fresh install must create it."""
    monkeypatch.setitem(lk.DEPS, "app_dir", str(tmp_path / "app"))
    assert not lk.slot_dir().exists()
    args = lk.extra_args({}, caps)
    i = args.index("--slot-save-path")
    assert args[i + 1] == str(lk.slot_dir()) and lk.slot_dir().is_dir()


def test_parse_help_old_build_uses_old_spellings_and_skips_removed(old_caps):
    f = old_caps["lk_flags"]
    assert f["device_draft"] == "--device-draft"
    assert f["gpu_layers_draft"] == "--gpu-layers-draft"
    assert f["spec_type"] is None and old_caps["spec_types"] == []
    assert f["sleep_idle_seconds"] is None          # listed but marked removed
    assert f["reasoning"] is None
    assert old_caps["slot_save_default"] is False


def test_parse_help_missing_binary_emits_nothing():
    c = {"exists": False, **lk.parse_help(None)}
    assert lk.extra_args({"knobs": {"cache_reuse": 256}}, c) == []


def test_unknown_build_assumes_modern_but_no_default_slot_path():
    c = {"exists": True, "draft": True, **lk.parse_help("")}
    a = lk.extra_args({"knobs": {"cache_reuse": 256, "kv_unified": "off"}}, c)
    assert a == ["--cache-reuse", "256", "--no-kv-unified"]


# ---------------------------------------------------------------- arg builder
def test_draft_model_without_type_gets_draft_simple(caps):
    a = lk.extra_args({"draft": "/m/draft.gguf", "knobs": {}}, caps)
    assert a[:2] == ["--spec-type", "draft-simple"]


def test_explicit_spec_type_wins_and_ngram_needs_no_draft(caps):
    a = lk.extra_args({"draft": "", "knobs": {"spec_type": "ngram-mod"}}, caps)
    assert a[:2] == ["--spec-type", "ngram-mod"]
    assert lk.warnings({"draft": "", "knobs": {"spec_type": "ngram-mod"}}, caps) == []
    w = lk.warnings({"draft": "", "knobs": {"spec_type": "draft-simple"}}, caps)
    assert any("needs a draft model" in x for x in w)


def test_no_spec_type_on_builds_without_it(old_caps):
    a = lk.extra_args({"draft": "/m/d.gguf", "knobs": {"device_draft": "ROCm0", "gpu_layers_draft": "all"}},
                      old_caps)
    assert "--spec-type" not in a
    assert a == ["--device-draft", "ROCm0", "--gpu-layers-draft", "all"]


def test_unsupported_knobs_are_dropped_not_emitted(old_caps):
    a = lk.extra_args({"knobs": {"reasoning": "off", "sleep_idle_seconds": 300, "no_webui": True}}, old_caps)
    assert a == ["--no-webui"]
    w = lk.warnings({"knobs": {"reasoning": "off", "sleep_idle_seconds": 300}}, old_caps)
    assert len([x for x in w if "not supported" in x]) == 2


def test_full_knob_set(caps, tmp_path):
    tpl = tmp_path / "t.jinja"
    tpl.write_text("{{ messages }}")
    kn = {"spec_type": "draft-mtp,ngram-mod", "n_cpu_moe_draft": 4, "ctk_draft": "q8_0", "ctv_draft": "q8_0",
          "reasoning": "on", "reasoning_format": "deepseek", "reasoning_budget": -1,
          "reasoning_budget_message": "Wrap up now.", "reasoning_effort": "high",
          "chat_template_file": str(tpl), "tools": "read_file, get_info",
          "cache_reuse": 256, "cache_ram": -1, "ctx_checkpoints": 8, "swa_full": True, "kv_unified": "on",
          "slot_save_path": str(tmp_path / "slots"), "sleep_idle_seconds": 600,
          "fit_target": "1024,512", "fit_ctx": 8192, "no_kv_offload": True, "no_webui": True}
    a = lk.extra_args({"draft": "/m/mtp.gguf", "knobs": kn}, caps)
    line = shlex.join(a)
    for frag in ["--spec-type draft-mtp,ngram-mod", "--spec-draft-n-cpu-moe 4", "--spec-draft-type-k q8_0",
                 "--reasoning on", "--reasoning-format deepseek", "--reasoning-budget -1",
                 "--reasoning-budget-message 'Wrap up now.'", "--reasoning-effort high",
                 f"--chat-template-file {tpl}", "--tools read_file,get_info", "--cache-reuse 256",
                 "--cache-ram -1", "--ctx-checkpoints 8", "--swa-full", "--kv-unified",
                 f"--slot-save-path {tmp_path / 'slots'}", "--sleep-idle-seconds 600",
                 "--fit-target 1024,512", "--fit-ctx 8192", "--no-kv-offload", "--no-webui"]:
        assert frag in line, frag
    assert a.count("--spec-type") == 1


def test_default_slot_save_path_and_off(caps, monkeypatch, tmp_path):
    monkeypatch.setitem(lk.DEPS, "app_dir", tmp_path)
    assert lk.extra_args({"knobs": {}}, caps) == ["--slot-save-path", str(tmp_path / "slots")]
    assert lk.extra_args({"knobs": {"slot_save_path": "off"}}, caps) == []


@pytest.mark.parametrize("kn, msg", [
    ({"spec_type": "draft-bogus"}, "unsupported"),
    ({"reasoning": "maybe"}, "not one of"),
    ({"chat_template": "nope"}, "not one of"),
    ({"tools": "rm_rf"}, "unsupported"),
    ({"cache_ram": -5}, ">= -1"),
    ({"fit_target": "lots"}, "invalid"),
    ({"gpu_layers_draft": "99; rm"}, "invalid"),
    ({"chat_template_file": "/no/such/file.jinja"}, "not found"),
    ({"kv_unified": "sometimes"}, "on, off"),
])
def test_validation_rejects_bad_values(caps, kn, msg):
    with pytest.raises(HTTPException) as e:
        lk.extra_args({"knobs": kn}, caps)
    assert e.value.status_code == 400 and msg in e.value.detail


def test_template_and_file_are_exclusive(caps, tmp_path):
    f = tmp_path / "t.jinja"
    f.write_text("x")
    with pytest.raises(HTTPException):
        lk.extra_args({"knobs": {"chat_template": "chatml", "chat_template_file": str(f)}}, caps)


def test_propose_family_defaults():
    assert lk.propose("/m/Qwen3-30B-A3B-Q4_K_M.gguf")["knobs"] == {"reasoning_format": "deepseek"}
    assert lk.propose("/m/DeepSeek-R1-Distill-Qwen-7B.gguf")["knobs"]["reasoning_format"] == "deepseek"
    assert lk.propose("/m/GLM-4.5-Air.gguf")["knobs"]["reasoning_format"] == "deepseek"
    assert lk.propose("/m/QwQ-32B.gguf")["knobs"]["reasoning_format"] == "deepseek"
    assert lk.propose("/m/Llama-3.1-8B.gguf")["knobs"] == {}
    assert lk.propose("/m/x.gguf", "/m/mtp-x.gguf")["knobs"]["spec_type"] == "draft-mtp"


# ---------------------------------------------------------------- panel arg builder hook
def _build(tmp_path, monkeypatch, knobs, draft=True, help_txt=HELP):
    mp = tmp_path / "Qwen3-8B.gguf"
    mp.write_bytes(b"GGUF")
    dp = tmp_path / "Qwen3-0.6B-draft.gguf"
    dp.write_bytes(b"GGUF")
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    meta = {"path": str(mp), "name": mp.stem, "moe": False, "vl": False, "blocks": 32}
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": [meta], "mmproj": []})
    monkeypatch.setattr(panel, "bin_caps", lambda b: {"exists": True, "draft": True, "spec_draft_n_max": True,
                                                      "spec_draft_n_min": True, "jinja": True, "metrics": True})
    monkeypatch.setattr(panel, "igpu_device", lambda refresh=False: (None, 0))
    monkeypatch.setattr(lk, "_help_text", lambda b: help_txt)
    monkeypatch.setitem(panel.CFG, "server_binary", str(binary))
    monkeypatch.setitem(lk.DEPS, "app_dir", tmp_path / "app")
    args, _, _ = panel.MGR.build_args(str(mp), preset="dense-gpu", ctx=4096, threads=4,
                                      draft=str(dp) if draft else "", draft_max=8, knobs=knobs,
                                      extra_args="--temp 0.6", port=8830)
    return args


def test_build_args_hook_places_knobs_before_extra_args(tmp_path, monkeypatch):
    args = _build(tmp_path, monkeypatch, {"cache_reuse": 256, "reasoning_format": "deepseek"})
    line = shlex.join(args)
    assert "--model-draft" in line and "--spec-type draft-simple" in line
    assert "--cache-reuse 256" in line and "--reasoning-format deepseek" in line
    assert f"--slot-save-path {tmp_path / 'app' / 'slots'}" in line
    assert args.index("--cache-reuse") < args.index("--temp") < args.index("--port")


def test_build_args_without_knobs_is_unchanged_on_missing_binary(tmp_path, monkeypatch):
    args = _build(tmp_path, monkeypatch, None, draft=False, help_txt=None)
    assert not any(a.startswith(("--spec-type", "--slot-save-path", "--cache-reuse")) for a in args)


def test_build_args_rejects_invalid_knob(tmp_path, monkeypatch):
    with pytest.raises(HTTPException) as e:
        _build(tmp_path, monkeypatch, {"spec_type": "warp-drive"})
    assert e.value.status_code == 400


def test_restart_reuses_saved_knobs(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(panel.MGR, "status", lambda: {"running": True, "model": str(tmp_path / "m.gguf")})
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr(panel.MGR, "stop", lambda: {"stopped": True})
    monkeypatch.setattr(panel.MGR, "start", lambda model, **kw: seen.update(kw) or {"running": True})
    monkeypatch.setattr(panel.MGR, "info", {})
    panel._write_json(panel.LAUNCH_PROFILES_PATH, {str(tmp_path / "m.gguf"): {"preset": "dense-gpu",
                                                                              "knobs": {"cache_reuse": 64}}})
    panel.MGR.restart()
    assert seen["knobs"] == {"cache_reuse": 64}


# ---------------------------------------------------------------- export
ARGS = ["/opt/llama/bin/llama-server", "-m", "/models/Qwen3 8B/Qwen3-8B-Q4_K_M.gguf", "--host", "127.0.0.1",
        "-c", "32768", "--alias", "Qwen3-8B-Q4_K_M", "-ngl", "99", "-t", "8", "--jinja",
        "-ot", ".ffn_.*_exps.=CPU", "blk.1.=CPU", "--tensor-split", "1", "1", "--mlock",
        "--model-draft", "/models/draft/d.gguf", "--spec-draft-n-max", "8", "--spec-type", "draft-simple",
        "--reasoning-budget", "-1", "--sleep-idle-seconds", "600", "--device-draft", "ROCm0",
        "--no-kv-offload", "--no-webui", "--slot-save-path", "/home/u/.local/share/ic/slots",
        "--api-key", "sekrit-123", "--temp", "0.6", "--port", "8830"]


def test_export_sh_masks_key_and_quotes():
    sh = lk.export_sh(ARGS)
    assert "sekrit" not in sh
    assert '--api-key "${LLAMA_API_KEY}"' in sh
    assert ': "${LLAMA_API_KEY:?' in sh
    assert "'/models/Qwen3 8B/Qwen3-8B-Q4_K_M.gguf'" in sh
    assert "--reasoning-budget -1" in sh
    # the script must parse as bash and round-trip the argv (minus the key)
    body = sh.split("exec ", 1)[1].replace("\\\n", " ")
    toks = shlex.split(body.replace('"${LLAMA_API_KEY}"', "KEY"))
    assert toks[toks.index("-m") + 1] == "/models/Qwen3 8B/Qwen3-8B-Q4_K_M.gguf"
    assert toks[toks.index("-ot") + 1:toks.index("-ot") + 3] == [".ffn_.*_exps.=CPU", "blk.1.=CPU"]


def test_export_sh_without_key_has_no_key_guard():
    sh = lk.export_sh(["/bin/llama-server", "-m", "/m.gguf", "--port", "8830"])
    assert "LLAMA_API_KEY" not in sh


def test_export_systemd_env_vars_and_fallbacks():
    unit = lk.export_systemd(ARGS)
    assert "sekrit" not in unit
    for line in ['Environment="LLAMA_ARG_MODEL=/models/Qwen3 8B/Qwen3-8B-Q4_K_M.gguf"',
                 'Environment="LLAMA_ARG_CTX_SIZE=32768"', 'Environment="LLAMA_ARG_N_GPU_LAYERS=99"',
                 'Environment="LLAMA_ARG_JINJA=true"', 'Environment="LLAMA_ARG_KV_OFFLOAD=false"',
                 'Environment="LLAMA_ARG_UI=false"', 'Environment="LLAMA_ARG_SPEC_TYPE=draft-simple"',
                 'Environment="LLAMA_ARG_OVERRIDE_TENSOR=.ffn_.*_exps.=CPU,blk.1.=CPU"',
                 'Environment="LLAMA_ARG_TENSOR_SPLIT=1,1"', 'Environment="LLAMA_ARG_THINK_BUDGET=-1"',
                 'Environment="LLAMA_ARG_PORT=8830"', "EnvironmentFile=%h/.config/llama-server/env"]:
        assert line in unit, line
    exec_line = next(x for x in unit.splitlines() if x.startswith("ExecStart="))
    # flags without an upstream env var stay as arguments
    for frag in ["--sleep-idle-seconds 600", "--device-draft ROCm0", "--mlock", "--temp 0.6"]:
        assert frag in exec_line, frag
    assert "LLAMA_ARG_MODEL" not in exec_line and "-m " not in exec_line
    assert "WantedBy=default.target" in unit


def test_export_systemd_escapes_percent_and_dollar():
    unit = lk.export_systemd(["/b/llama-server", "-m", "/m.gguf", "--reasoning-budget-message", "100% $done",
                              "--foo", "50%"])
    assert 'Environment="LLAMA_ARG_THINK_BUDGET_MESSAGE=100%% $done"' in unit
    assert "--foo 50%%" in unit


def test_export_systemd_duplicate_flag_falls_back_to_args():
    unit = lk.export_systemd(["/b/llama-server", "-m", "/m.gguf", "-c", "4096", "--ctx-size", "8192"])
    assert "LLAMA_ARG_CTX_SIZE" not in unit
    assert "-c 4096 --ctx-size 8192" in unit


def test_export_docker_rocm_and_vulkan():
    d = lk.export_docker(ARGS, "rocm")
    assert "ghcr.io/ggml-org/llama.cpp:server-rocm" in d
    assert "--device /dev/kfd --device /dev/dri" in d
    assert "-p 127.0.0.1:8830:8830" in d
    assert "--host 0.0.0.0 --port 8830" in d
    assert "-v '/models/Qwen3 8B:/models/Qwen3 8B:ro'" in d
    assert "-v /models/draft:/models/draft:ro" in d
    assert "-v /home/u/.local/share/ic/slots:/home/u/.local/share/ic/slots" in d
    assert "-e LLAMA_API_KEY" in d and "sekrit" not in d
    assert "/opt/llama/bin/llama-server" not in d
    v = lk.export_docker(ARGS, "vulkan")
    assert "server-vulkan" in v and "/dev/kfd" not in v and "--device /dev/dri" in v
    with pytest.raises(HTTPException):
        lk.export_docker(ARGS, "cuda")


def test_export_docker_lan_host_binds_all():
    d = lk.export_docker(["/b/llama-server", "-m", "/m/x.gguf", "--host", "0.0.0.0", "--port", "8831"])
    assert "-p 0.0.0.0:8831:8831" in d


def test_preset_section():
    ini = lk.preset_section("/models/Qwen3 8B/Qwen3-8B-Q4_K_M.gguf", ARGS)
    lines = ini.splitlines()
    assert lines[0] == "[Qwen3-8B-Q4_K_M]"
    assert "model = /models/Qwen3 8B/Qwen3-8B-Q4_K_M.gguf" in lines
    for want in ["ctx-size = 32768", "n-gpu-layers = 99", "jinja = true",
                 "override-tensor = .ffn_.*_exps.=CPU,blk.1.=CPU", "tensor-split = 1,1",
                 "model-draft = /models/draft/d.gguf", "spec-type = draft-simple", "reasoning-budget = -1",
                 "LLAMA_ARG_KV_OFFLOAD = false", "LLAMA_ARG_UI = false", "sleep-idle-seconds = 600",
                 "mlock = true", "temp = 0.6"]:
        assert want in lines, want
    # router-controlled keys are left to the router
    assert not any(x.split(" = ")[0] in ("host", "port", "api-key", "alias") for x in lines)
    assert "sekrit" not in ini


def test_preset_section_accepts_args_without_binary():
    ini = lk.preset_section("/m/a.gguf", ["-c", "4096", "--swa-full"])
    assert ini == "[a]\nmodel = /m/a.gguf\nctx-size = 4096\nswa-full = true\n"


# ---------------------------------------------------------------- HTTP API (via the panel app)
@pytest.fixture
def client():
    panel._sessions["f1-tok"] = time.time() + 600
    c = TestClient(panel.app, cookies={panel.SESSION_COOKIE: "f1-tok"})
    yield c
    panel._sessions.pop("f1-tok", None)


class FakeResp:
    def __init__(self, code, body):
        self.status_code = code
        self._body = body
        self.text = body if isinstance(body, str) else json.dumps(body)

    def json(self):
        if isinstance(self._body, str):
            raise ValueError("not json")
        return self._body


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A running llama-server stub with --slot-save-path pointing at tmp_path/slots."""
    sd = tmp_path / "slots"
    sd.mkdir()
    st = {"running": True, "ready": True, "port": 8830, "model": "/m/Qwen3-8B.gguf", "alias": "Qwen3-8B",
          "cmd": f"llama-server -m /m/Qwen3-8B.gguf --slot-save-path {sd} --port 8830"}
    calls = []

    def req(method, url, **kw):
        calls.append((method, url, kw.get("json")))
        if url.endswith("/apply-template"):
            return FakeResp(200, {"prompt": "<|im_start|>user\n" + kw["json"]["messages"][1]["content"]})
        if url.endswith("/slots"):
            return FakeResp(200, [{"id": 0, "n_ctx": 8192, "is_processing": False, "id_task": 3},
                                  {"id": 1, "n_ctx": 8192, "is_processing": True}])
        if "action=save" in url:
            (sd / kw["json"]["filename"]).write_bytes(b"x" * 2048)
            return FakeResp(200, {"id_slot": 0, "filename": kw["json"]["filename"], "n_saved": 1745,
                                  "n_written": 2048})
        if "action=restore" in url:
            return FakeResp(200, {"id_slot": 0, "n_restored": 1745, "n_read": 2048})
        if "action=erase" in url:
            return FakeResp(200, {"id_slot": 0, "n_erased": 1745})
        return FakeResp(404, {"error": {"message": "nope"}})

    def get(url, **kw):
        if url.endswith("/metrics"):
            return FakeResp(200, "# HELP x\nllamacpp:spec_decode_num_draft_tokens_total 200\n"
                                 "llamacpp:spec_decode_num_accepted_tokens_total 150\n"
                                 "llamacpp:spec_decode_num_drafts_total 40\n"
                                 'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 30\n')
        return req("GET", url, **kw)

    monkeypatch.setattr(lk.httpx, "request", req)
    monkeypatch.setattr(lk.httpx, "get", get)
    monkeypatch.setitem(lk.DEPS, "status", lambda: dict(st))
    return types.SimpleNamespace(st=st, dir=sd, calls=calls)


def test_router_requires_csrf_header(client):
    client.headers.pop("x-ic")
    assert client.post("/api/launch-knobs/preview", json={}).status_code == 403


def test_caps_endpoint(client, monkeypatch):
    monkeypatch.setattr(lk, "_help_text", lambda b: HELP)
    r = client.get("/api/launch-knobs/caps").json()
    assert r["supported"]["spec_type"] is True and r["supported"]["fit_ctx"] is True
    assert "ngram-mod" in r["spec_types"] and r["tools"] == ["read_file", "grep_search", "get_info"]


def test_preview_endpoint_reports_errors_and_proposals(client, monkeypatch):
    monkeypatch.setattr(lk, "_help_text", lambda b: HELP)
    r = client.post("/api/launch-knobs/preview", json={"model": "/m/Qwen3-8B.gguf", "draft": "/m/d.gguf",
                                                       "knobs": {"tools": "all"}}).json()
    assert r["error"] is None and "--tools" in r["args"]
    assert any("draft-simple" in w for w in r["warnings"]) and any("--tools" in w for w in r["warnings"])
    assert r["propose"]["knobs"] == {"reasoning_format": "deepseek"}
    bad = client.post("/api/launch-knobs/preview", json={"knobs": {"spec_type": "nope"}}).json()
    assert "unsupported" in bad["error"]


def test_apply_template_proxies_sample_conversation(client, server):
    r = client.post("/api/launch-knobs/apply-template", json={})
    assert r.status_code == 200
    assert r.json()["prompt"] == "<|im_start|>user\nWhat is 2 + 2?"
    assert len(server.calls[-1][2]["messages"]) == 4
    assert server.calls[-1][0] == "POST" and server.calls[-1][1] == "http://127.0.0.1:8830/apply-template"


def test_apply_template_needs_running_server(client, monkeypatch):
    monkeypatch.setitem(lk.DEPS, "status", lambda: {"running": False})
    assert client.post("/api/launch-knobs/apply-template", json={}).status_code == 409


def test_slots_save_restore_erase_and_library(client, server):
    r = client.get("/api/launch-knobs/slots").json()
    assert [s["id"] for s in r["slots"]] == [0, 1] and r["slots"][1]["busy"] is True
    assert r["slot_dir"] == str(server.dir) and r["library"] == []

    r = client.post("/api/launch-knobs/slots/0", json={"action": "save", "filename": "repo-ctx"})
    assert r.status_code == 200, r.text
    lib = r.json()["library"]
    assert lib[0]["file"] == "repo-ctx.bin" and lib[0]["model"] == "/m/Qwen3-8B.gguf"
    assert lib[0]["size"] == 2048 and lib[0]["n_tokens"] == 1745
    assert json.loads((server.dir / "library.json").read_text())[0]["name"] == "repo-ctx"

    r = client.post("/api/launch-knobs/slots/1", json={"action": "restore", "filename": "repo-ctx.bin"})
    assert r.status_code == 200 and r.json()["n_restored"] == 1745
    assert server.calls[-1][2] == {"filename": "repo-ctx.bin"}

    r = client.post("/api/launch-knobs/slots/0", json={"action": "erase"})
    assert r.status_code == 200 and r.json()["n_erased"] == 1745

    r = client.delete("/api/launch-knobs/slots/library/repo-ctx.bin")
    assert r.status_code == 200 and r.json()["library"] == []
    assert not (server.dir / "repo-ctx.bin").exists()


def test_restore_refuses_other_model_and_unknown_files(client, server):
    client.post("/api/launch-knobs/slots/0", json={"action": "save", "filename": "a"})
    server.st["model"] = "/m/Llama-3.1-8B.gguf"
    r = client.post("/api/launch-knobs/slots/0", json={"action": "restore", "filename": "a"})
    assert r.status_code == 409 and "Qwen3-8B.gguf" in r.json()["detail"]
    (server.dir / "stray.bin").write_bytes(b"x")
    r = client.post("/api/launch-knobs/slots/0", json={"action": "restore", "filename": "stray"})
    assert r.status_code == 404
    assert not any("action=restore" in c[1] for c in server.calls)


@pytest.mark.parametrize("name", ["../etc/passwd", "a/b", "", "library.json", ".hidden", "x" * 90])
def test_slot_file_names_are_validated(client, server, name):
    r = client.post("/api/launch-knobs/slots/0", json={"action": "save", "filename": name})
    assert r.status_code == 400


def test_slot_save_needs_slot_save_path(client, server):
    server.st["cmd"] = "llama-server -m /m/Qwen3-8B.gguf --port 8830"
    r = client.post("/api/launch-knobs/slots/0", json={"action": "save", "filename": "a"})
    assert r.status_code == 409 and "--slot-save-path" in r.json()["detail"]


def test_bad_slot_action(client, server):
    assert client.post("/api/launch-knobs/slots/0", json={"action": "nuke"}).status_code == 400


def test_stats_reports_spec_acceptance(client, server):
    r = client.get("/api/launch-knobs/stats").json()
    assert r["spec"] == {"draft_tokens": 200.0, "accepted_tokens": 150.0, "drafts": 40.0, "accept_rate": 75.0}
    assert r["slot_save"] is True and r["webui"] is True
    server.st["cmd"] += " --no-webui"
    assert client.get("/api/launch-knobs/stats").json()["webui"] is False


def test_parse_metrics_without_spec():
    assert lk.parse_metrics("llamacpp:prompt_tokens_total 5\n")["accept_rate"] is None


def test_export_endpoint_from_launch_form(client, tmp_path, monkeypatch):
    mp = tmp_path / "Qwen3-8B.gguf"
    mp.write_bytes(b"GGUF")
    meta = {"path": str(mp), "name": mp.stem, "moe": False, "vl": False, "blocks": 32}
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": [meta], "mmproj": []})
    monkeypatch.setattr(panel, "bin_caps", lambda b: {"exists": True, "jinja": True, "metrics": True})
    monkeypatch.setattr(panel, "igpu_device", lambda refresh=False: (None, 0))
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    monkeypatch.setitem(panel.CFG, "server_binary", str(binary))
    monkeypatch.setattr(lk, "_help_text", lambda b: HELP)
    form = {"model": str(mp), "preset": "dense-gpu", "ctx": 8192, "ngl": 99, "threads": 0,
            "knobs": {"cache_reuse": 256, "no_webui": True}, "save_profile": True, "bogus": 1}
    r = client.post("/api/launch-knobs/export", json={"format": "systemd", "source": "form", "form": form})
    assert r.status_code == 200, r.text
    t = r.json()["text"]
    assert 'Environment="LLAMA_ARG_CACHE_REUSE=256"' in t and 'Environment="LLAMA_ARG_UI=false"' in t
    assert 'Environment="LLAMA_ARG_PORT=8830"' in t
    assert r.json()["filename"] == "llama-server-Qwen3-8B.service"
    r = client.post("/api/launch-knobs/export", json={"format": "ini", "form": form})
    assert r.json()["text"].startswith("[Qwen3-8B]\nmodel = ")
    r = client.post("/api/launch-knobs/export", json={"format": "docker", "backend": "vulkan", "form": form})
    assert "server-vulkan" in r.json()["text"]
    r = client.post("/api/launch-knobs/export", json={"format": "pdf", "form": form})
    assert r.status_code == 400


def test_export_endpoint_running_adopted_uses_cmd(client, server):
    server.st["cmd"] = "/b/llama-server -m /m/Qwen3-8B.gguf --port 8830 --api-key '***'"
    r = client.post("/api/launch-knobs/export", json={"format": "sh", "source": "running"})
    assert r.status_code == 200
    t = r.json()["text"]
    assert '--api-key "${LLAMA_API_KEY}"' in t and "***" not in t


def test_export_endpoint_running_rebuilds_from_launch_opts(client, server, monkeypatch):
    seen = {}
    monkeypatch.setitem(lk.DEPS, "launch_opts", lambda: {"preset": "dense-gpu", "knobs": {"cache_reuse": 64}})
    monkeypatch.setitem(lk.DEPS, "build_args", lambda m, o, p: seen.update(m=m, o=o, p=p) or
                        ["/b/llama-server", "-m", m, "--cache-reuse", "64", "--port", str(p)])
    r = client.post("/api/launch-knobs/export", json={"format": "ini", "source": "running"})
    assert r.status_code == 200
    assert seen == {"m": "/m/Qwen3-8B.gguf", "o": {"preset": "dense-gpu", "knobs": {"cache_reuse": 64}}, "p": 8830}
    assert "cache-reuse = 64" in r.json()["text"]


def test_fit_preview_cmd_includes_knobs(client, tmp_path, monkeypatch):
    mp = tmp_path / "Qwen3-8B.gguf"
    mp.write_bytes(b"GGUF")
    meta = {"path": str(mp), "name": mp.stem, "moe": False, "vl": False, "blocks": 32, "size": 4,
            "arch": "qwen3"}
    monkeypatch.setattr(panel, "scan_models", lambda: {"models": [meta], "mmproj": []})
    monkeypatch.setattr(panel, "estimate_vram", lambda *a, **k: {"status": "fit"})
    monkeypatch.setattr(panel, "bin_caps", lambda b: {"exists": True, "jinja": True})
    monkeypatch.setattr(panel, "igpu_device", lambda refresh=False: (None, 0))
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    monkeypatch.setitem(panel.CFG, "server_binary", str(binary))
    monkeypatch.setattr(lk, "_help_text", lambda b: HELP)
    r = client.post("/api/models/fit", json={"model": str(mp), "preset": "dense-gpu",
                                             "knobs": {"reasoning": "off", "spec_type": "ngram-mod"}})
    cmd = r.json()["cmd"]
    assert "--reasoning off" in cmd and "--spec-type ngram-mod" in cmd
    r = client.post("/api/models/fit", json={"model": str(mp), "preset": "dense-gpu",
                                             "knobs": {"reasoning": "sideways"}})
    assert r.json()["cmd"].startswith("# reasoning:")


def test_ui_block_is_marked_and_wraps_launch_form():
    html = panel.HTML
    assert html.count("/* ==== feature:launch-knobs ==== */") == 1
    assert html.count("/* ==== end feature:launch-knobs ==== */") == 1
    assert html.index("/* ==== end feature:launch-knobs ==== */") < html.index("/* ====" + "=" * 26 + " boot")
    assert 'id="lk-adv"' in html and "getLaunchForm=function()" in html
    for k in lk.KNOBS:
        assert f'data-lk="{k}"' in html, k
