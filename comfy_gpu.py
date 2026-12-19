"""Move a local ComfyUI systemd user unit between the machine's GPUs.

ComfyUI picks its GPU with --cuda-device N (N = ROCm/HIP device order). The unit file is
never edited: placing ComfyUI on another GPU writes a drop-in
(<unit>.d/panel-gpu.conf) that replaces ExecStart; returning it to the unit's own GPU
removes the drop-in. On an integrated GPU the drop-in also
- drops --reserve-vram and --enable-dynamic-vram (an iGPU borrows system RAM, so
  reserving 8 GB of it or paging weights in and out only slows it down), and
- sets HSA_OVERRIDE_GFX_VERSION when the chip's stepping has no rocBLAS kernels in
  PyTorch's ROCm build (the 780M is gfx1103; it runs fine as gfx1100).
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path

KFD = Path("/sys/class/kfd/kfd/topology/nodes")
DROPIN_NAME = "panel-gpu.conf"
IGPU_MAX_VRAM = 4 << 30          # an APU's carve-out is small; a discrete card's isn't
_STRIP_ON_IGPU = {"--enable-dynamic-vram": 0, "--reserve-vram": 1, "--highvram": 0, "--gpu-only": 0}


def _systemctl(*args, timeout=30):
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True,
                          timeout=timeout, stdin=subprocess.DEVNULL)


def _props(node: Path) -> dict:
    out = {}
    try:
        for line in (node / "properties").read_text().splitlines():
            k, _, v = line.partition(" ")
            if v.strip().lstrip("-").isdigit():
                out[k] = int(v)
    except OSError:
        pass
    return out


def _read_int(p: Path) -> int | None:
    try:
        return int(p.read_text().strip())
    except (OSError, ValueError):
        return None


def _pci_name(addr: str) -> str:
    try:
        out = subprocess.run(["lspci", "-s", addr], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    m = re.search(r"\[AMD/ATI\]\s*(.+?)(?:\s*\(rev [0-9a-f]+\))?$", out.strip())
    name = (m.group(1) if m else out.split(":", 2)[-1]).strip()
    m = re.search(r"\[([^\]]+)\]", name)        # "Navi 31 [Radeon RX 7900 XT/7900 XTX/...]"
    if m:
        name = m.group(1).split("/")[0]
    return name


def gpus(kfd: Path = KFD) -> list[dict]:
    """GPUs in ROCm device order (index = what --cuda-device takes)."""
    nodes = []
    for node in kfd.glob("*"):
        if not node.name.isdigit():
            continue
        p = _props(node)
        try:
            gid = int((node / "gpu_id").read_text().strip())
        except (OSError, ValueError):
            continue
        if gid and p.get("simd_count"):
            nodes.append((int(node.name), p))
    out = []
    for i, (_, p) in enumerate(sorted(nodes)):
        loc = p.get("location_id", 0)
        addr = f"{p.get('domain', 0):04x}:{loc >> 8:02x}:{(loc >> 3) & 0x1f:02x}.{loc & 7}"
        dev = Path("/sys/bus/pci/devices") / addr
        vram_total = _read_int(dev / "mem_info_vram_total")
        vram_used = _read_int(dev / "mem_info_vram_used")
        gtt_total = _read_int(dev / "mem_info_gtt_total")
        gv = p.get("gfx_target_version", 0)
        integrated = vram_total is not None and vram_total <= IGPU_MAX_VRAM
        name = _pci_name(addr) or f"GPU {i}"
        if integrated and ("HawkPoint" in name or "Phoenix" in name):
            name = "Radeon 780M (integrated)"
        elif integrated:
            name += " (integrated)"
        out.append({
            "index": i, "pci": addr, "name": name, "integrated": integrated,
            "gfx": f"gfx{gv // 10000}{(gv // 100) % 100:x}{gv % 100:x}" if gv else None,
            "gfx_version": gv,
            # an iGPU's usable memory is its GTT window (system RAM)
            "memory_total": (gtt_total if integrated else vram_total),
            "vram_used": vram_used, "vram_total": vram_total,
        })
    return out


def _unit_text(path: str | Path) -> str:
    return Path(path).read_text().replace("\\\n", " ")


def _exec_argv(text: str) -> list[str]:
    argv = []
    for line in text.replace("\\\n", " ").splitlines():
        line = line.strip()
        if line.startswith("ExecStart=") and line[len("ExecStart="):].strip():
            argv = shlex.split(line[len("ExecStart="):].strip().lstrip("-@:+!"))
    return argv


def _fragment(unit: str) -> Path | None:
    frag = _systemctl("show", unit, "-p", "FragmentPath", "--value").stdout.strip()
    return Path(frag) if frag and Path(frag).is_file() else None


def dropin_path(unit: str) -> Path:
    return Path(os.path.expanduser(f"~/.config/systemd/user/{unit}.d")) / DROPIN_NAME


def _device_of(argv: list[str]) -> int:
    for i, a in enumerate(argv):
        v = argv[i + 1] if a == "--cuda-device" and i + 1 < len(argv) else (a[14:] if a.startswith("--cuda-device=") else None)
        if v is not None:
            v = v.split(",")[0]
            return int(v) if v.isdigit() else 0
    return 0


def _with_device(argv: list[str], index: int, integrated: bool) -> list[str]:
    out, skip = [], 0
    for a in argv:
        if skip:
            skip -= 1
            continue
        if a == "--cuda-device":
            skip = 1
            continue
        if a.startswith("--cuda-device="):
            continue
        if integrated and a.split("=")[0] in _STRIP_ON_IGPU:
            skip = 0 if "=" in a else _STRIP_ON_IGPU[a.split("=")[0]]
            continue
        out.append(a)
    return out + ["--cuda-device", str(index)]


def hsa_override(gfx_version: int) -> str | None:
    """'11.0.0' for gfx1103 etc.: steppings other than .0 lack kernels in PyTorch's ROCm wheels."""
    if not gfx_version or gfx_version % 100 == 0:
        return None
    return f"{gfx_version // 10000}.{(gfx_version // 100) % 100}.0"


def placement(unit: str) -> dict:
    frag = _fragment(unit)
    if not frag:
        raise RuntimeError(f"{unit} has no unit file")
    base = _exec_argv(_unit_text(frag))
    d = dropin_path(unit)
    eff = _exec_argv(d.read_text()) if d.is_file() else base
    return {"unit": unit, "default": _device_of(base), "current": _device_of(eff), "dropin": d.is_file()}


def move(unit: str, index: int, devices: list[dict] | None = None) -> dict:
    """Point the unit at GPU `index` and reload systemd (the caller restarts the unit)."""
    devices = devices if devices is not None else gpus()
    dev = next((g for g in devices if g["index"] == index), None)
    if dev is None:
        raise ValueError(f"no GPU with index {index}")
    frag = _fragment(unit)
    if not frag:
        raise RuntimeError(f"{unit} has no unit file")
    base = _exec_argv(_unit_text(frag))
    if not base:
        raise RuntimeError(f"{unit} has no ExecStart")
    d = dropin_path(unit)
    if index == _device_of(base) and not dev["integrated"]:
        d.unlink(missing_ok=True)
    else:
        lines = ["# Written by Inference Console (Images > GPU). Delete to return ComfyUI to the unit's own GPU.",
                 "[Service]"]
        ov = hsa_override(dev["gfx_version"])
        if ov:
            lines.append(f"Environment=HSA_OVERRIDE_GFX_VERSION={ov}")
        lines += ["ExecStart=", "ExecStart=" + shlex.join(_with_device(base, index, dev["integrated"]))]
        d.parent.mkdir(parents=True, exist_ok=True)
        tmp = d.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, d)
    r = _systemctl("daemon-reload")
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "daemon-reload failed")
    return placement(unit)
