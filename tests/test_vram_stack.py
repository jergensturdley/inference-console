"""VRAM stack: per-process attribution (amdgpu fdinfo + KFD, nvidia-smi) and eviction."""
from pathlib import Path
from types import SimpleNamespace

import pytest

import vram_stack as V

REPO = Path(__file__).resolve().parents[1]
MB = 1048576


def _proc(root: Path, pid: int, argv: list[str], ppid: int = 1, fdinfo: list[str] = (), unit: str = "",
          comm: str = ""):
    d = root / str(pid)
    (d / "fdinfo").mkdir(parents=True)
    (d / "cmdline").write_bytes("\0".join(argv).encode() + b"\0")
    (d / "stat").write_text(f"{pid} (x y) S {ppid} 0 0")
    (d / "cgroup").write_text(f"0::/user.slice/user-1000.slice/user@1000.service/app.slice/{unit}\n" if unit else "0::/\n")
    (d / "comm").write_text((comm or Path(argv[0]).name) + "\n")
    for i, t in enumerate(fdinfo):
        (d / "fdinfo" / str(i + 3)).write_text(t)


def _fd(pdev: str, client: int, vram_kib: int) -> str:
    return (f"pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t{client}\ndrm-pdev:\t{pdev}\n"
            f"drm-memory-vram:\t{vram_kib} KiB\ndrm-memory-gtt: \t8000 KiB\n")


@pytest.fixture
def amd(tmp_path):
    proc, drm, kfd, nodes = (tmp_path / n for n in ("proc", "drm", "kfdproc", "nodes"))
    dgpu, igpu = "0000:03:00.0", "0000:c8:00.0"
    for card, pci, total, used in (("card1", dgpu, 20464, 10217), ("card2", igpu, 4096, 820)):
        dev = tmp_path / "pci" / pci
        dev.mkdir(parents=True)
        (dev / "mem_info_vram_total").write_text(str(total * MB))
        (dev / "mem_info_vram_used").write_text(str(used * MB))
        (drm / card).mkdir(parents=True)
        (drm / card / "device").symlink_to(dev)
    (drm / "card1-DP-1").mkdir()                              # connectors are skipped
    for nid, gid, loc in (("1", "23276", 768), ("2", "15878", 51200)):
        (nodes / nid).mkdir(parents=True)
        (nodes / nid / "gpu_id").write_text(gid)
        (nodes / nid / "properties").write_text(f"cpu_cores_count 0\nlocation_id {loc}\ndomain 0\n")
    (nodes / "0").mkdir()
    (nodes / "0" / "gpu_id").write_text("0")
    # ComfyUI: two fds of one DRM client on the dGPU (counted once), one on the iGPU; KFD 590 MB
    _proc(proc, 500, ["/venv/bin/python", "/ai/ComfyUI/main.py", "--port", "8188"], unit="comfyui.service",
          fdinfo=[_fd(dgpu, 1, 725000), _fd(dgpu, 1, 725000), _fd(igpu, 2, 179000)])
    (kfd / "500").mkdir(parents=True)
    (kfd / "500" / "vram_23276").write_text(str(590 * MB))
    (kfd / "500" / "vram_15878").write_text("0")
    _proc(proc, 600, ["Hyprland"], fdinfo=[_fd(igpu, 3, 250000), _fd(dgpu, 4, 0)])
    _proc(proc, 700, ["/opt/zen/zen-bin"], fdinfo=[_fd(igpu, 5, 150000)])
    _proc(proc, 701, ["/opt/zen/zen-bin", "-contentproc"], ppid=700, fdinfo=[_fd(igpu, 6, 6000)])
    (proc / "self").mkdir()
    return SimpleNamespace(proc=proc, drm=drm, kfd=kfd, nodes=nodes, dgpu=dgpu, igpu=igpu)


def test_kfd_topology_maps_gpu_ids_to_pci(amd):
    assert V.kfd_gpu_ids(amd.nodes) == {"23276": amd.dgpu, "15878": amd.igpu}


def test_amd_attribution_and_rocm_cache(amd, monkeypatch):
    monkeypatch.setattr(V, "_gpu_name", lambda pci: "GPU " + pci[5:])
    comfy = {"target": "comfy:omarchy", "pid": 500, "kind": "comfy", "label": "ComfyUI", "detail": "Omarchy"}
    st = V.build([comfy], proc=amd.proc, drm=amd.drm, kfd=amd.kfd, nodes=amd.nodes, nvidia=lambda: None)
    big, small = st["gpus"]
    assert big["id"] == amd.dgpu and big["total_mb"] == 20464
    seg = big["segments"][0]
    # fdinfo 708 MB (one client, deduped) beats KFD 590; the remainder is ROCm cache of the only
    # compute process on that GPU, so it is credited to ComfyUI
    assert seg["evict"] == "comfy:omarchy" and seg["used_mb"] == 10217 and seg["cached_mb"] == 10217 - 708
    assert big["reclaimable_mb"] == 10217 and len(big["segments"]) == 1
    labels = {s["label"]: s for s in small["segments"]}
    assert labels["ComfyUI"]["used_mb"] == 174 and "cached_mb" not in labels["ComfyUI"]
    assert labels["Hyprland"]["evict"] is None
    # browser processes with the same name are one segment; the iGPU's remainder is unattributed
    assert labels["zen-bin"]["used_mb"] == 146 + 5 and labels["zen-bin"]["pids"] == [700, 701]
    assert small["segments"][0]["label"] == "ComfyUI"            # managed holders first


def test_unattributed_when_no_single_compute_process(amd, monkeypatch):
    monkeypatch.setattr(V, "_gpu_name", lambda pci: pci)
    (amd.kfd / "500" / "vram_23276").unlink()
    (amd.kfd / "500" / "vram_15878").unlink()
    st = V.build([], proc=amd.proc, drm=amd.drm, kfd=amd.kfd, nodes=amd.nodes, nvidia=lambda: None)
    big = st["gpus"][0]
    other = {s["id"]: s for s in big["segments"]}
    assert other["other"]["used_mb"] == 10217 - 708 and other["other"]["evict"] is None
    assert big["reclaimable_mb"] == 0


def test_owner_by_ancestor_and_binary_name(tmp_path):
    proc = tmp_path / "proc"
    _proc(proc, 10, ["llama-server", "--router"])
    _proc(proc, 11, ["llama-server", "-m", "x.gguf"], ppid=10)
    _proc(proc, 20, ["/usr/bin/strata", "serve"])
    own = [{"target": "llama", "pid": 10, "kind": "engine", "label": "llama.cpp"},
           {"target": "strata", "pid": 0, "match": "strata", "kind": "engine", "label": "Strata"}]
    assert V._owner_for(11, own, proc)["target"] == "llama"      # a router-mode child
    assert V._owner_for(20, own, proc)["target"] == "strata"
    assert V._owner_for(99, own, proc) is None


def test_nvidia_probe_per_gpu():
    out = {"--query-gpu=pci.bus_id,name,memory.total,memory.used":
           "00000000:01:00.0, NVIDIA GeForce RTX 4090, 24564, 20000\n00000000:02:00.0, NVIDIA RTX A2000, 6138, 100\n",
           "--query-compute-apps=pid,used_memory,gpu_bus_id":
           "4242, 18000, 00000000:01:00.0\n4343, [N/A], 00000000:02:00.0\n"}
    g = V.nvidia_probe(lambda a: out[a[1]])
    assert [x["name"] for x in g] == ["NVIDIA GeForce RTX 4090", "NVIDIA RTX A2000"]
    assert g[0]["procs"] == {4242: 18000} and g[1]["procs"] == {}
    assert V.nvidia_probe(lambda a: (_ for _ in ()).throw(OSError())) is None


def test_evict_comfy_waits_for_queue(monkeypatch):
    import image_gen
    calls = []
    h = {"id": "h1", "name": "Omarchy"}
    monkeypatch.setattr(image_gen, "get_host", lambda i: h if i == "h1" else None)
    monkeypatch.setattr(image_gen, "comfy_unit", lambda h: "comfyui.service")
    monkeypatch.setattr(image_gen, "_restart_when_idle", lambda h, u, b: calls.append(("idle", u, b)))
    monkeypatch.setattr(image_gen, "_restart_now", lambda h, u: calls.append(("now", u)))
    monkeypatch.setattr(image_gen, "_busy", lambda h: 3)
    r = V.evict("comfy:h1")
    assert r["scheduled"] and not r["done"] and calls == [("idle", "comfyui.service", 3)]
    monkeypatch.setattr(image_gen, "_busy", lambda h: 0)
    assert V.evict("comfy:h1")["done"] and calls[-1] == ("now", "comfyui.service")
    with pytest.raises(Exception):
        V.evict("comfy:nope")
    with pytest.raises(Exception):
        V.evict("rm -rf")


def test_api_refuses_unknown_targets_and_reclaims(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI()
    app.include_router(V.router)
    c = TestClient(app)
    st = {"gpus": [{"id": "g", "name": "G", "used_mb": 9000, "total_mb": 20000, "segments": [
        {"evict": "llama", "label": "llama.cpp", "used_mb": 8000, "kind": "engine"},
        {"evict": None, "label": "Hyprland", "used_mb": 1000, "kind": "other"}]}]}
    done = []

    def fake_stack(refresh=False):
        d = {"gpus": [dict(g, used_mb=g["used_mb"] - (8000 if done else 0)) for g in st["gpus"]]}
        V._cache["data"] = d
        return d
    monkeypatch.setattr(V, "stack", fake_stack)
    monkeypatch.setattr(V, "evict", lambda t: done.append(t) or {"target": t, "done": True})
    assert c.post("/api/vram/evict", json={"target": "avalon"}).status_code == 409
    assert done == []
    r = c.post("/api/vram/reclaim", json={"gpu": "g"}).json()
    assert done == ["llama"] and r["freed_mb"] == 8000


def test_ui_wiring():
    html = (REPO / "web" / "index.html").read_text()
    js = (REPO / "web" / "static" / "app.js").read_text()
    assert 'id="hdrvram"' in html and 'id="vrampop" popover' in html
    for frag in ("'/api/vram/evict'", "'/api/vram/reclaim'", "data-vsevict", "Queued renders are kept", "vsToggle"):
        assert frag in js, frag


def test_small_igpu_carveout_is_skipped(amd):
    dev = (amd.drm / "card2" / "device").resolve()
    (dev / "mem_info_vram_total").write_text(str(1024 * MB))
    assert [g["id"] for g in V.amd_gpus(amd.drm)] == [amd.dgpu]
