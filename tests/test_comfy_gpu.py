"""Moving a local ComfyUI unit between GPUs (comfy_gpu + /api/images/<id>/gpu[s])."""
import types
from pathlib import Path

import comfy_gpu as CG

UNIT_TEXT = """[Unit]
Description=ComfyUI

[Service]
ExecStart=%h/ai-image/venv/bin/python %h/ai-image/ComfyUI/main.py \\
  --listen 0.0.0.0 --port 8188 \\
  --disable-smart-memory --enable-dynamic-vram --reserve-vram 8
Restart=on-failure
"""


def _kfd(tmp_path):
    k = tmp_path / "kfd"
    for n, gid, props in (("0", 0, "simd_count 0\n"),
                          ("1", 23276, "simd_count 168\ngfx_target_version 110000\nlocation_id 768\ndomain 0\n"),
                          ("2", 15878, "simd_count 24\ngfx_target_version 110003\nlocation_id 51200\ndomain 0\n")):
        (k / n).mkdir(parents=True)
        (k / n / "gpu_id").write_text(f"{gid}\n")
        (k / n / "properties").write_text(props)
    return k


def _fake_pci(monkeypatch, tmp_path):
    pci = tmp_path / "pci"
    for addr, vram, used, gtt in (("0000:03:00.0", 20 << 30, 18 << 30, 31 << 30), ("0000:c8:00.0", 1 << 30, 1 << 28, 31 << 30)):
        d = pci / addr
        d.mkdir(parents=True)
        (d / "mem_info_vram_total").write_text(str(vram))
        (d / "mem_info_vram_used").write_text(str(used))
        (d / "mem_info_gtt_total").write_text(str(gtt))
    real = Path.__truediv__

    def div(self, other):
        if str(self) == "/sys/bus/pci/devices":
            return real(pci, other)
        return real(self, other)
    monkeypatch.setattr(Path, "__truediv__", div)
    names = {"0000:03:00.0": "03:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XT/7900 XTX/7900 GRE/7900M] (rev cc)",
             "0000:c8:00.0": "c8:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] HawkPoint1 (rev c4)"}
    monkeypatch.setattr(CG.subprocess, "run", lambda argv, **kw: types.SimpleNamespace(stdout=names.get(argv[-1], ""), returncode=0))


def test_gpus_in_rocm_order(monkeypatch, tmp_path):
    _fake_pci(monkeypatch, tmp_path)
    g = CG.gpus(_kfd(tmp_path))
    assert [x["index"] for x in g] == [0, 1]
    assert g[0]["name"] == "Radeon RX 7900 XT" and not g[0]["integrated"] and g[0]["gfx"] == "gfx1100"
    assert g[1]["name"] == "Radeon 780M (integrated)" and g[1]["integrated"] and g[1]["gfx"] == "gfx1103"
    assert g[1]["memory_total"] == 31 << 30 and g[0]["memory_total"] == 20 << 30
    assert CG.hsa_override(110003) == "11.0.0" and CG.hsa_override(110000) is None


def _unit(monkeypatch, tmp_path):
    frag = tmp_path / "comfyui.service"
    frag.write_text(UNIT_TEXT)
    calls = []

    def ctl(*a, timeout=30):
        calls.append(a)
        return types.SimpleNamespace(returncode=0, stdout=str(frag) + "\n" if a[0] == "show" else "", stderr="")
    monkeypatch.setattr(CG, "_systemctl", ctl)
    monkeypatch.setattr(CG, "dropin_path", lambda unit: tmp_path / f"{unit}.d" / CG.DROPIN_NAME)
    return calls


DEVS = [{"index": 0, "name": "RX 7900 XT", "integrated": False, "gfx_version": 110000},
        {"index": 1, "name": "780M", "integrated": True, "gfx_version": 110003}]


def test_move_to_igpu_and_back(monkeypatch, tmp_path):
    calls = _unit(monkeypatch, tmp_path)
    assert CG.placement("comfyui.service") == {"unit": "comfyui.service", "default": 0, "current": 0, "dropin": False}
    pl = CG.move("comfyui.service", 1, DEVS)
    assert pl["current"] == 1 and pl["dropin"] and ("daemon-reload",) in calls
    d = (tmp_path / "comfyui.service.d" / CG.DROPIN_NAME).read_text()
    assert "Environment=HSA_OVERRIDE_GFX_VERSION=11.0.0" in d and "\nExecStart=\nExecStart=" in d
    ex = d.split("ExecStart=")[-1]
    assert "%h/ai-image/ComfyUI/main.py" in ex and "--cuda-device 1" in ex and "--port 8188" in ex
    assert "--reserve-vram" not in ex and "--enable-dynamic-vram" not in ex and "--disable-smart-memory" in ex
    pl = CG.move("comfyui.service", 0, DEVS)
    assert pl == {"unit": "comfyui.service", "default": 0, "current": 0, "dropin": False}
    try:
        CG.move("comfyui.service", 5, DEVS)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_gpu_routes(monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import image_gen as IG
    _unit(monkeypatch, tmp_path)
    devs = [dict(DEVS[0], vram_total=20 << 30, vram_used=18 << 30, memory_total=20 << 30),
            dict(DEVS[1], vram_total=1 << 30, vram_used=0, memory_total=31 << 30)]
    monkeypatch.setattr(CG, "gpus", lambda kfd=None: devs)
    h = {"id": "h1", "name": "omarchy", "base_url": "http://127.0.0.1:8188", "kind": "comfyui"}
    monkeypatch.setattr(IG, "_host_or_404", lambda hid: h)
    monkeypatch.setattr(IG, "comfy_unit", lambda host: "comfyui.service")
    monkeypatch.setattr(IG, "_busy", lambda host: 0)
    monkeypatch.setattr(IG, "_vram", lambda host: {"free": 1, "total": 2})
    ctl = []
    monkeypatch.setattr(IG, "_systemctl", lambda *a, timeout=30: ctl.append(a) or types.SimpleNamespace(returncode=0, stdout="inactive\n", stderr=""))
    app = FastAPI()
    app.include_router(IG.router)
    c = TestClient(app)
    base = IG.router.prefix
    r = c.get(f"{base}/h1/gpus").json()
    assert r["current"] == 0 and r["active"] == "inactive" and len(r["gpus"]) == 2
    r = c.post(f"{base}/h1/gpu", json={"index": 1})
    assert r.status_code == 200 and r.json()["current"] == 1 and ("restart", "comfyui.service") in ctl
    # back to the 7900 XT while a chat model holds 18 of its 20 GB: refused unless forced
    r = c.post(f"{base}/h1/gpu", json={"index": 0})
    assert r.status_code == 409 and "2.0 GB free" in r.json()["detail"]
    assert c.post(f"{base}/h1/gpu", json={"index": 0, "force": True}).json()["current"] == 0
    assert c.post(f"{base}/h1/gpu", json={"index": 9}).status_code == 400
