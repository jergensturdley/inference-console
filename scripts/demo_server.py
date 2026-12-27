"""Run the panel with mock data for screenshots and UI work: no real engines, GPUs or
models, and nothing from this machine (temp HOME, fake library, fake vitals, a ComfyUI
double). Sign-in is skipped with a fixed session cookie.

    python scripts/demo_server.py [--port 8899] [--token demo] [--fresh]
    # then open http://127.0.0.1:<port>/demo-login (sets the session cookie)

Dev only: it imports the test suite's ComfyUI double from tests/.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8899)
ap.add_argument("--token", default="demo")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--fresh", action="store_true", help="a new install: no engine, no models; quick setup runs against fakes")
opt = ap.parse_args()

HOME = Path(tempfile.mkdtemp(prefix="ic-demo-"))
os.environ["HOME"] = str(HOME)
os.environ.setdefault("INFER_CONSOLE_PORT", str(opt.port))
(HOME / ".config/inference-console").mkdir(parents=True)
(HOME / ".config/inference-console/config.json").write_text(
    '{"model_dirs": ["/models"], "port_base": 8830, "model_server_host": "0.0.0.0", '
    '"proxy": {"enabled": false}, "bind_host": "127.0.0.1"}')
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402

import panel  # noqa: E402

GB = 1024 ** 3
MODELS = [
    # name, arch, quant, size GB, params, moe, vl, ctx, blocks, embd, heads, kv, experts
    ("Qwen3-30B-A3B-Instruct-2507-Q4_K_M", "qwen3moe", "Q4_K_M", 17.3, "30B-A3B", True, False, 262144, 48, 2048, 32, 4, 128),
    ("gemma-3-27b-it-Q4_K_M", "gemma3", "Q4_K_M", 15.6, "27B", False, True, 131072, 62, 5376, 32, 16, 0),
    ("Mistral-Small-3.2-24B-Instruct-Q5_K_M", "llama", "Q5_K_M", 15.6, "24B", False, False, 131072, 40, 5120, 32, 8, 0),
    ("gpt-oss-20b-MXFP4", "gpt-oss", "MXFP4", 11.3, "20B-A3.6B", True, False, 131072, 24, 2880, 64, 8, 32),
    ("Llama-3.1-8B-Instruct-Q8_0", "llama", "Q8_0", 7.95, "8B", False, False, 131072, 32, 4096, 32, 8, 0),
    ("Qwen2.5-Coder-14B-Instruct-Q6_K", "qwen2", "Q6_K", 11.3, "14B", False, False, 32768, 48, 5120, 40, 8, 0),
    ("Phi-4-mini-instruct-Q4_K_M", "phi3", "Q4_K_M", 2.5, "3.8B", False, False, 131072, 32, 3072, 24, 8, 0),
    ("DeepSeek-R1-Distill-Qwen-32B-IQ4_XS", "qwen2", "IQ4_XS", 16.4, "32B", False, False, 131072, 64, 5120, 40, 8, 0),
]
ACTIVE = "/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"


def fake_scan(*a, **k):
    out = []
    for n, arch, q, sz, params, moe, vl, ctx, blocks, embd, nh, nkv, ex in MODELS:
        d = f"/models/{n}"
        out.append({"path": f"{d}/{n}.gguf", "name": n, "arch": arch, "quant": q,
                    "size": int(sz * GB), "size_h": f"{sz:.1f} GB", "moe": moe, "vl": vl,
                    "params": params, "ctx_len": ctx, "blocks": blocks, "embd": embd,
                    "n_head": nh, "n_kv": nkv, "k_len": embd // nh, "v_len": embd // nh,
                    "attn_layers": 0, "experts": ex, "experts_used": 8 if ex else 0,
                    "imatrix": True, "mmproj": f"{d}/mmproj-{n}-F16.gguf" if vl else None})
    return {"models": out, "mmproj": []}


T0 = time.time()


def wave(lo, hi, period=40.0, jitter=0.04):
    x = (math.sin((time.time() - T0) / period * 2 * math.pi) + 1) / 2
    return (lo + (hi - lo) * x) * (1 + random.uniform(-jitter, jitter))


def fake_vitals(*a, **k):
    return {"gpu": {"name": "Radeon RX 7900 XTX", "total_mb": 24560, "used_mb": int(wave(19800, 20400, 60, 0.005)),
                    "temp": int(wave(58, 71)), "temp_mem": int(wave(70, 82)), "temp_edge": int(wave(52, 63)),
                    "power_w": int(wave(180, 305)), "fan_rpm": int(wave(1300, 1900)),
                    "sclk_mhz": int(wave(2250, 2600)), "mclk_mhz": 1250, "util": int(wave(55, 97)),
                    "source": "amdgpu-sysfs"},
            "mem": {"used_gb": round(wave(21.0, 23.5, 90, 0.01), 1), "total_gb": 62.6},
            "cpu": {"percent": int(wave(8, 26)), "cores": 16},
            "disk": {"home": {"used_gb": 1210.4, "total_gb": 1863.0, "free_gb": 652.6},
                     "root": {"used_gb": 1210.4, "total_gb": 1863.0, "free_gb": 652.6}}}


CMD = ("/opt/llama.cpp/build/bin/llama-server -m " + ACTIVE + " --host 0.0.0.0 -c 65536 "
       "--alias Qwen3-30B-A3B-Instruct-2507-Q4_K_M -ngl 99 -t 8 --jinja -fa on -ctk q8_0 -ctv q8_0 "
       "--parallel 2 --metrics --cache-reuse 256 --port 8830")


def fake_status(self=None):
    return {"running": True, "ready": True, "pid": 48213, "alias": "Qwen3-30B-A3B-Instruct-2507-Q4_K_M",
            "model": ACTIVE, "port": 8830, "preset": "dense-gpu", "ctx": 65536, "host": "0.0.0.0",
            "configured_host": "0.0.0.0", "cmd": CMD, "uptime": int(time.time() - T0) + 7380,
            "idle_sec": 4, "idle_unload_in": None, "idle_unload_min": 0, "idle_remaining_s": None,
            "adopted": False}


def fake_tele(self=None, port=None, api_key=""):
    gen, pp = round(wave(118, 142), 1), round(wave(2900, 3600), 0)
    kv = int(wave(14000, 41000, 70, 0.01))
    busy = 1 if wave(0, 1) > 0.25 else 2
    return {"ready": True, "running": True, "port": 8830, "active_slots": busy, "total_slots": 2,
            "kv_used_tokens": kv, "kv_total_tokens": 131072, "kv_pct": round(kv / 1310.72, 1),
            "tok_s": gen, "prompt_s": pp, "gen_tps": gen, "prompt_tps": pp, "kv_used": kv, "kv_max": 131072,
            "slots_busy": busy, "slots_total": 2, "requests_processing": busy, "requests_deferred": 0,
            "tokens_predicted_total": 1_482_311 + int(time.time() - T0) * 120,
            "tokens_prompted_total": 9_870_402 + int(time.time() - T0) * 900, "metric_keys": [],
            "slots": [{"id": 0, "busy": True, "n_ctx": 65536, "n_past": kv // 2},
                      {"id": 1, "busy": busy > 1, "n_ctx": 65536, "n_past": kv // 3}]}


# Replace the originals wherever a module imported them by name.
swaps = {}
from inference_console import hardware, library, procs  # noqa: E402
swaps[library.scan_models] = fake_scan
swaps[hardware.vitals] = fake_vitals
swaps[procs._lan_ip] = lambda *a, **k: "192.168.1.50"
for mod in list(sys.modules.values()):
    for name, val in list(getattr(mod, "__dict__", {}).items()):
        try:
            if val in swaps:
                setattr(mod, name, swaps[val])
        except TypeError:
            pass
panel.MGR.status = fake_status
panel.MGR.telemetry = fake_tele
panel.OPT_AGENT.host.scan_models = fake_scan      # the agent holds its own references
panel.OPT_AGENT.host.vitals = fake_vitals
library._model_cache.clear() if hasattr(library, "_model_cache") else None

# Benchmarks and recents so the library has history
from inference_console.config import _write_json  # noqa: E402
now = time.time()
_write_json(library.BENCHMARKS_PATH, [
    {"model_path": m["path"], "gen_tps": g, "prompt_tps": p, "ts": now - i * 86400}
    for i, (m, g, p) in enumerate(zip(fake_scan()["models"], (131, 34, 41, 156, 98, 62, 212, 29),
                                      (3400, 980, 1150, 4100, 5200, 1900, 7400, 820)))])
_write_json(library.MODEL_META_PATH, {"pins": [ACTIVE], "recents": {m["path"]: now - i * 3600 for i, m in enumerate(fake_scan()["models"][:4])}})

# Images: the test suite's ComfyUI double
import image_gen as IG  # noqa: E402
from test_feat_images import FakeComfy  # noqa: E402
IG._transport = httpx.MockTransport(FakeComfy())

# VRAM stack, work modes and the engines table: a made-up single-GPU box
import modes as WMODES  # noqa: E402
import vram_stack as VS  # noqa: E402


def fake_stack(*a, **k):
    segs = [{"id": "llama", "kind": "engine", "label": "llama.cpp", "detail": "Qwen3-30B-A3B-Instruct-2507-Q4_K_M",
             "evict": "llama", "pids": [48213], "used_mb": 19180},
            {"id": "comfy:studio", "kind": "comfy", "label": "ComfyUI", "detail": "studio-pc", "evict": "comfy:studio",
             "pids": [51022], "used_mb": 640},
            {"id": "proc:Xorg", "kind": "other", "label": "Xorg", "detail": "", "evict": None, "pids": [1201], "used_mb": 310},
            {"id": "proc:firefox", "kind": "other", "label": "firefox", "detail": "", "evict": None, "pids": [8812], "used_mb": 190}]
    used = sum(s["used_mb"] for s in segs)
    return {"gpus": [{"id": "0000:03:00.0", "name": "Radeon RX 7900 XTX", "vendor": "amd", "total_mb": 24560,
                      "used_mb": used, "free_mb": 24560 - used, "segments": segs, "reclaimable_mb": 19820}],
            "ts": time.time(), "reserve_mb": 512}


VS.stack = fake_stack
VS.build = fake_stack
_SVCS = [
    {"id": "unit:comfyui.service", "unit": "comfyui.service", "label": "comfyui", "description": "ComfyUI (ROCm)",
     "kind": "comfy", "port": 8188, "cpu": False, "active": True, "state": "active", "gpu": 0},
    {"id": "unit:llama-coder.service", "unit": "llama-coder.service", "label": "llama-coder",
     "description": "Qwen2.5-Coder-14B for coding agents", "kind": "llama", "port": 8090, "cpu": False,
     "active": False, "state": "inactive"},
    {"id": "unit:llama-vision-cpu.service", "unit": "llama-vision-cpu.service", "label": "llama-vision-cpu",
     "description": "Qwen2.5-VL-3B captioner (CPU)", "kind": "llama", "port": 8891, "cpu": True,
     "active": True, "state": "active"},
    {"id": "panel:llama", "label": "llama.cpp (panel)", "kind": "panel", "engine": "llama", "active": True,
     "unit_of": None, "detail": "Qwen3-30B-A3B-Instruct-2507-Q4_K_M"},
    {"id": "panel:avalon", "label": "Avalon (panel)", "kind": "panel", "engine": "avalon", "active": False, "unit_of": None, "detail": ""},
]
WMODES.services = lambda *a, **k: [dict(s) for s in _SVCS]
WMODES.gpu_choices = lambda: [{"index": 0, "name": "Radeon RX 7900 XTX", "integrated": False},
                              {"index": 1, "name": "Radeon 780M (integrated)", "integrated": True}]
WMODES.UNIT_DIR = HOME
panel.CFG["work_modes"] = [
    {"id": "chat0001", "name": "Chat", "services": {"unit:llama-coder.service": {"state": "off"},
                                                    "unit:comfyui.service": {"state": "on", "gpu": 0}}},
    {"id": "code0001", "name": "Coding", "services": {"panel:llama": {"state": "off"}, "unit:llama-coder.service": {"state": "on"},
                                                      "unit:comfyui.service": {"state": "on", "gpu": 1}}},
    {"id": "imgs0001", "name": "Image gen", "services": {"panel:llama": {"state": "off"}, "unit:llama-coder.service": {"state": "off"},
                                                          "unit:comfyui.service": {"state": "on", "gpu": 0}}},
    {"id": "idle0001", "name": "GPU free", "services": {"panel:llama": {"state": "off"}, "unit:llama-coder.service": {"state": "off"},
                                                         "unit:comfyui.service": {"state": "off"}}},
]


def _speeds(cfg):
    """Made-up benchmark: bigger batches and a full offload are a little faster."""
    return 52.0 + (6.4 if int(cfg.get("batch") or 0) >= 4096 else 0) - (24 if int(cfg.get("ngl") or 99) < 40 else 0)


_run: dict = {"cfg": {}}


def _fake_bench(b):
    time.sleep(1.2)
    t = _speeds(_run["cfg"])
    return {"tok_s": t, "prompt_s": t * 16, "ttft_ms": round(9000 / t), "vram_mb": 13000}


panel.api_benchmark_run = _fake_bench

if opt.fresh:
    import threading

    import quickstart as _QS
    _on: dict = {"engine": False, "models": [], "srv": {"running": False}}
    _fresh_models = lambda *a, **k: {"models": list(_on["models"]), "mmproj": []}
    panel.scan_models = _fresh_models
    panel.bin_caps = lambda b=None: {"exists": _on["engine"], "version": "13723"}
    panel.MGR.status = lambda *a: dict(_on["srv"])
    panel.MGR.stop = lambda *a: _on["srv"].clear() or _on["srv"].update(running=False) or {"stopped": True}
    panel.OPT_AGENT.host.scan_models = _fresh_models
    panel.OPT_AGENT.host.bin_caps = panel.bin_caps
    VS.stack = VS.build = lambda *a, **k: {"gpus": [], "ts": time.time(), "reserve_mb": 512}

    def _fresh_vitals(*a, **k):
        v = fake_vitals()
        v["gpu"]["used_mb"] = 18400 if _on["srv"].get("running") else 700
        return v
    panel.vitals = panel.OPT_AGENT.host.vitals = _fresh_vitals
    _write_json(library.BENCHMARKS_PATH, [])
    WMODES.services = lambda *a, **k: []

    def _fake_install(variant="auto"):
        for mb in (20, 60, 110):
            panel._setup_log(f"  … {mb} MB")
            time.sleep(1.2)
        _on["engine"] = True

    def _fake_pull(b):
        for f in b.files:
            panel.DOWNLOADS[f] = {"id": f, "file": f, "repo": b.repo, "status": "downloading", "done": 0, "total": b.sizes[f],
                                  "dest": f"/models/{f}", "cancel": False, "error": ""}

        def run():
            for i in range(1, 9):
                time.sleep(0.8)
                for f in b.files:
                    d = panel.DOWNLOADS[f]
                    if d["cancel"]:
                        d["status"] = "paused"
                        return
                    d["done"] = b.sizes[f] * i // 8
            name = b.files[0].removesuffix(".gguf")
            _on["models"] = [dict(fake_scan()["models"][4], path=f"/models/{b.files[0]}", name=name, size=b.sizes[b.files[0]])]
            for f in b.files:
                panel.DOWNLOADS[f]["status"] = "done"
        threading.Thread(target=run, daemon=True).start()
        return {"started": list(b.files)}

    def _fake_start(model, **k):
        _run["cfg"] = k
        _write_json(library.LAUNCH_PROFILES_PATH, {model: {x: v for x, v in k.items() if v is not None}})
        _on["srv"] = {**fake_status(), "model": model, "alias": model.split("/")[-1].removesuffix(".gguf"),
                      "ctx": k.get("ctx"), "preset": k.get("preset"), "ready": False}
        threading.Timer(2, lambda: _on["srv"].update(ready=True)).start()
        return dict(_on["srv"])

    panel._install_llama, panel.api_hf_pull, panel.MGR.start = _fake_install, _fake_pull, _fake_start
    panel.probe_engine_gpu = lambda ttl=60: {"name": "Radeon RX 7900 XTX"}
    panel.api_hf_files = lambda repo, recursive=False: [{"path": f, "size": int(gb * GB)} for e in _QS.CATALOG if e["repo"] == repo
                                       for f, gb in [*e["files"], *([e["mmproj"]] if e["mmproj"] else [])]]

panel._sessions[opt.token] = time.time() + 7 * 86400


from inference_console import auth as _auth  # noqa: E402
_auth.PUBLIC_ASSETS = _auth.PUBLIC_ASSETS | {"/demo-login"}   # demo only: skip sign-in


@panel.app.get("/demo-login", include_in_schema=False)
def _demo_login():
    r = RedirectResponse("/")
    r.set_cookie(panel.SESSION_COOKIE, opt.token)
    return r


print(f"demo panel on http://{opt.host}:{opt.port}  (cookie ic_sid={opt.token}, HOME={HOME})", flush=True)
uvicorn.run(panel.app, host=opt.host, port=opt.port, log_level="warning")
