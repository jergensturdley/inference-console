"""Deducing a launch profile from a llama-server started outside the panel."""
import json
import shlex
import time
from pathlib import Path

import launch_deduce as D

RPB = ("/home/u/llama.cpp-heretic/build-hip/bin/llama-server --device ROCm0 -m /m/rp/RP.Q4_K_M.gguf "
       "--host 0.0.0.0 --port 8090 -ngl 99 --ctx-size 65536 -fa on --jinja "
       "--chat-template-kwargs {\"enable_thinking\":false} --parallel 1 --cont-batching --cache-reuse 256 "
       "--temp 1.0 --top-k 64 --top-p 0.95 --min-p 0.05 --repeat-penalty 1.0 --dry-multiplier 0.8 "
       "--dry-base 1.75 --dry-allowed-length 2 --threads 8 --alias rp --api-key s3cret")


def test_rpbizkit_unit_command_line():
    d = D.deduce(RPB.split(), igpu_device="Vulkan1")
    p = d["profile"]
    assert d["model"] == "/m/rp/RP.Q4_K_M.gguf"
    assert (p["preset"], p["ctx"], p["ngl"], p["fa"], p["jinja"], p["parallel"], p["threads"]) == \
        ("dense-gpu", 65536, 99, "on", "on", 1, 8)
    assert p["knobs"] == {"cache_reuse": 256}
    ex = shlex.split(p["extra_args"])
    assert ex[:2] == ["--device", "ROCm0"]
    assert ex[ex.index("--chat-template-kwargs") + 1] == '{"enable_thinking":false}'
    for f in ("--cont-batching", "--temp", "--dry-allowed-length"):
        assert f in ex
    for gone in ("--host", "--port", "-m", "s3cret", "--api-key", "--no-mmproj"):
        assert gone not in ex
    assert ex[ex.index("--alias") + 1] == "rp"      # custom alias kept for clients
    assert "s3cret" not in json.dumps(d)
    assert any("API key" in n for n in d["notes"])
    assert d["sources"]["ctx"] == "--ctx-size 65536"


def test_presets_env_props_and_old_flags():
    # MoE expert offload via -ot, env-provided context, old bare -fa, --flag=value form
    d = D.deduce(["llama-server", "-m", "/m/moe.gguf", "-ot", ".ffn_.*_exps.=CPU", "-fa",
                  "--batch-size=1024", "-ctk", "q8_0", "--no-mmap", "--kv-unified"],
                 env={"LLAMA_ARG_CTX_SIZE": "32768", "LLAMA_ARG_N_PARALLEL": "2", "PATH": "/bin"})
    p = d["profile"]
    assert p["preset"] == "moe-split" and p["ot"] == ".ffn_.*_exps.=CPU" and p["fa"] == "on"
    assert (p["ctx"], p["parallel"], p["batch"], p["ctk"], p["no_mmap"]) == (32768, 2, 1024, "q8_0", True)
    assert p["knobs"] == {"kv_unified": "on"} and d["sources"]["ctx"].startswith("env ")
    # argv beats env
    assert D.deduce(["s", "-c", "4096"], env={"LLAMA_ARG_CTX_SIZE": "9"})["profile"]["ctx"] == 4096
    # no -c anywhere: the server's effective context from /props
    d = D.deduce(["s", "-m", "/m/a.gguf"], props={"default_generation_settings": {"n_ctx": 131072}, "total_slots": 1})
    assert d["profile"]["ctx"] == 131072 and "props" in d["sources"]["ctx"]
    assert D.deduce(["s", "-ngl", "0"])["profile"]["preset"] == "cpu-only"
    assert D.deduce(["s", "--mmproj", "/m/x/mm.gguf", "-m", "/m/y/a.gguf"])["profile"]["preset"] == "vision"
    ig = D.deduce(["s", "--device", "Vulkan1", "-ngl", "99"], igpu_device="Vulkan1")
    assert ig["profile"]["preset"] == "igpu-full" and "--device" not in ig["profile"]["extra_args"]
    # negative numbers stay with their flag
    assert "--top-n-sigma -1" in D.deduce(["s", "--top-n-sigma", "-1", "-c", "8"])["profile"]["extra_args"]


def test_alias_and_mmproj():
    d = D.deduce(["s", "-m", "/m/RP.gguf", "--alias", "RP"], sibling_mmproj="/m/mmproj.gguf")
    ex = shlex.split(d["profile"]["extra_args"])
    assert "--alias" not in ex and "--alias RP" in d["dropped"]   # same as the panel's default
    assert ex == ["--no-mmproj"] and any("mmproj" in n for n in d["notes"])
    d = D.deduce(["s", "-m", "/m/RP.gguf", "--mmproj", "/m/mmproj.gguf"], sibling_mmproj="/m/mmproj.gguf")
    assert d["profile"]["preset"] == "vision" and "--no-mmproj" not in d["profile"]["extra_args"]


def test_build_args_honours_no_mmproj(tmp_path, monkeypatch):
    from inference_console.engines import llama as L
    m = tmp_path / "RP.gguf"
    m.write_bytes(b"GGUF")
    mm = tmp_path / "mmproj-RP.gguf"
    mm.write_bytes(b"GGUF")
    monkeypatch.setattr(L, "find_mmproj", lambda model: str(mm))
    monkeypatch.setattr(L, "scan_models", lambda: {"models": []}, raising=False)
    monkeypatch.setattr(L, "bin_caps", lambda b: {"jinja": True, "metrics": False})
    monkeypatch.setattr(L.launch_knobs, "knob_caps", lambda b, c: {"lk_exists": False, "lk_flags": {}})
    a, _, _ = L.MGR.build_args(str(m), preset="dense-gpu", extra_args="--no-mmproj --temp 1.0")
    assert "--mmproj" not in a and "--no-mmproj" in a
    a, _, _ = L.MGR.build_args(str(m), preset="dense-gpu", extra_args="--temp 1.0")
    assert "--mmproj" in a


def test_diff():
    d = D.deduce(RPB.split())["profile"]
    assert D.diff(None, d) == []
    assert D.diff(dict(d, updated_at=1), d) == []
    keys = {x["key"] for x in D.diff(dict(d, ctx=8192), d)}
    assert keys == {"ctx"}


def test_manager_deduce_save_and_auto_profile(tmp_path, monkeypatch):
    """Adopting an outside server gives its model a launch profile when it has none, and
    never overwrites one the user saved."""
    import panel
    from inference_console.engines import llama as L
    profs = tmp_path / "launch-profiles.json"
    monkeypatch.setattr(L, "LAUNCH_PROFILES_PATH", profs)
    root = tmp_path / "proc"
    (root / "4242").mkdir(parents=True)
    argv = RPB.split()
    (root / "4242" / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    (root / "4242" / "environ").write_bytes(b"LLAMA_ARG_N_GPU_LAYERS=10\0HOME=/h\0")
    monkeypatch.setattr(L, "_PROC_ROOT", str(root))
    monkeypatch.setattr(L, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(L, "igpu_device", lambda: (None, 0))
    monkeypatch.setattr(L.httpx, "get", lambda *a, **k: (_ for _ in ()).throw(OSError("no server")))
    mgr = panel.MGR
    old = dict(mgr.info)
    try:
        mgr.info = {"pid": 4242, "port": 8090, "model": "/m/rp/RP.Q4_K_M.gguf", "unit": "llama-rp.service"}
        cand = {"model": "/m/rp/RP.Q4_K_M.gguf"}
        mgr._remember_deduced(cand)
        saved = json.loads(profs.read_text())["/m/rp/RP.Q4_K_M.gguf"]
        assert saved["ctx"] == 65536 and saved["ngl"] == 99   # argv -ngl beats env
        assert saved["deduced_from"]["unit"] == "llama-rp.service"
        # a user profile is kept
        profs.write_text(json.dumps({"/m/rp/RP.Q4_K_M.gguf": {"ctx": 8192, "preset": "dense-gpu"}}))
        mgr._remember_deduced(cand)
        assert json.loads(profs.read_text())["/m/rp/RP.Q4_K_M.gguf"]["ctx"] == 8192
        d = mgr.deduce()
        assert {x["key"] for x in d["diff"]} >= {"ctx"} and d["unit"] == "llama-rp.service"
    finally:
        mgr.info = old


def test_extra_args_keep_quoted_values(monkeypatch, tmp_path):
    """build_args passes deduced extra args through shlex, so JSON values stay one token."""
    from inference_console.engines import llama as L
    s = '--device ROCm0 --chat-template-kwargs \'{"enable_thinking": false}\' --temp 1.0'
    assert shlex.split(s)[3] == '{"enable_thinking": false}'
    src = Path(L.__file__).read_text()
    assert "shlex.split(extra_args)" in src
