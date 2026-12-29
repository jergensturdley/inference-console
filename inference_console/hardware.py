"""System vitals: GPU/CPU/memory sampling and the shared "is the GPU busy" check.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import os, re, shutil, subprocess, time
from pathlib import Path

import vram_budget

from .config import BIN, CFG, HOME
from .engines.llama import MGR
from .engines.avalon import AVALON_PORT, SMGR
from .engines.keyhole import KMGR
from .engines.maya import MAYA

# Defined in modules that load after this one. panel.py binds them (_late_bind) as soon
# as they exist, so call sites resolve them at call time exactly as in the single file.
_LATE = ("strata_status",)
strata_status = None

def _gpu_busy(except_engine: str = "") -> str | None:
    """Name of another engine currently holding the eGPU, else None. Every GPU start path
    (llama.cpp, Avalon, Keyhole, Maya, Strata) asks this same question so they refuse each other
    consistently. A llama.cpp server on a CPU or iGPU preset doesn't count."""
    if except_engine != "llama":
        m = MGR.status()
        pr = str(m.get("preset") or "")
        if m.get("running") and m.get("port") != AVALON_PORT and pr != "cpu-only" and not pr.startswith("igpu"):
            return "the llama.cpp server"
    if except_engine != "avalon" and SMGR.status().get("running"):
        return "Avalon"
    if except_engine != "keyhole" and KMGR.status().get("running"):
        return "Keyhole"
    if except_engine != "maya" and MAYA.status(refresh=True).get("running"):
        return "Maya"
    if except_engine != "strata" and strata_status().get("running"):
        return "Strata"
    return None

# ---------------------------------------------------------------- vitals
_prev_cpu = None
_gpu_last = {"g": None, "ts": 0.0}

def _read_amdgpu(hp):
    dev = hp / "device"
    def rd(rel):
        last = None
        for _ in range(3):
            try:
                return (dev / rel).read_text().strip()
            except Exception as e:
                last = e; time.sleep(0.03)
        raise OSError(f"{rel}: {last}")
    g = dict(_gpu_last["g"]) if _gpu_last["g"] else {}
    vram_t, vram_u = int(rd("mem_info_vram_total")), int(rd("mem_info_vram_used"))
    if vram_t <= 0:
        raise OSError("no vram")
    g["total_mb"] = vram_t // 1048576
    # temps/fan/power/clocks live on the hwmon dir; util/mem_info on the device dir
    hw = lambda rel: (lambda f: f.read_text().strip())(hp / rel)
    failures = 0
    for key, rel, div in (("temp", "temp2_input", 1000), ("temp_mem", "temp3_input", 1000),
                          ("temp_edge", "temp1_input", 1000),
                          ("power_w", "power1_average", 1_000_000),
                          ("fan_rpm", "fan1_input", 1), ("sclk_mhz", "freq1_input", 1e6),
                          ("mclk_mhz", "freq2_input", 1e6)):
        try:
            val = int(hw(rel))
            g[key] = round(val / div) if div > 1 else val
        except Exception:
            failures += 1  # keep last-known for this field
    used_mb = vram_u // 1048576
    if failures >= 3 and used_mb < g.get("used_mb", used_mb) // 4:
        used_mb = g["used_mb"]  # asleep: VRAM counter resets; keep last-known usage
    g["used_mb"] = used_mb
    try:
        g["util"] = int(rd("gpu_busy_percent"))
    except Exception:
        pass
    if "temp" not in g:
        raise OSError("no base fields")
    return g

def _discrete_gpu_candidates():
    """Yield amdgpu hwmon paths for discrete GPUs; attrs may be EBUSY while the card sleeps."""
    for hp in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        try:
            nm = (hp / "name").read_text().strip()
        except FileNotFoundError:
            continue
        except Exception:
            nm = "amdgpu"  # asleep: assume candidate, let the read fail later
        if nm != "amdgpu":
            continue
        try:
            (hp / "fan1_input").read_text()
            yield hp                       # awake discrete GPU (has a fan)
        except FileNotFoundError:
            continue                       # iGPU: no fan attr at all
        except Exception:
            yield hp                       # asleep discrete GPU: attrs EBUSY

def _gpu_prime():
    import threading
    def work():
        while not _gpu_last["g"]:
            try:
                for hp in _discrete_gpu_candidates():
                    _gpu_last["g"] = _read_amdgpu(hp)
                    _gpu_last["ts"] = time.time()
                    return
            except Exception:
                pass
            time.sleep(15)  # sensors are EBUSY while the card sleeps; wait for it to wake
    threading.Thread(target=work, daemon=True).start()
_gpu_prime()

# ---------------------------------------------------------------- GPUs only the engine can see
# Apple, Intel and integrated GPUs answer neither nvidia-smi nor the amdgpu sensors, so the panel
# used to treat those machines as having no GPU. llama-server lists what it can really use.
_DEVICE_RE = re.compile(r"^\s*([A-Za-z]+\d*):\s*(.+?)\s*\((\d+) MiB, (\d+) MiB free\)", re.M)
_INTEGRATED_RE = re.compile(r"Apple|UHD|Iris|\bXe\b|Radeon(\(TM\))? (Graphics|\d{3}M)|integrated", re.I)
_engine_gpu = {"key": None, "ts": 0.0, "gpu": None}

def parse_devices(text: str) -> list[dict]:
    """`llama-server --list-devices` lines, e.g. "  MTL0: Apple M3 Max (49152 MiB, 49151 MiB free)"."""
    return [{"tag": t, "name": n, "total_mb": int(tot), "free_mb": int(free),
             "integrated": bool(_INTEGRATED_RE.search(n))}
            for t, n, tot, free in _DEVICE_RE.findall(text or "") if int(tot) > 0]

def probe_engine_gpu(ttl: float = 60.0) -> dict | None:
    """Refresh the device llama-server would use. Starts a process, so vitals() only reads the
    result; the panel's startup, the setup job and the Home page call this."""
    binary = str(CFG.get("server_binary") or BIN)
    try:
        key = (binary, os.stat(binary).st_mtime_ns)
    except OSError:
        _engine_gpu.update(key=None, gpu=None, ts=0.0)
        return None
    if _engine_gpu["key"] == key and time.time() - _engine_gpu["ts"] < ttl:
        return _engine_gpu["gpu"]
    try:
        r = subprocess.run([binary, "--list-devices"], capture_output=True, text=True, timeout=20)
        devs = parse_devices((r.stdout or "") + (r.stderr or ""))
    except (OSError, subprocess.SubprocessError):
        devs = []
    # a real card beats an integrated one, then the larger memory wins
    best = max(devs, key=lambda d: (not d["integrated"], d["total_mb"]), default=None)
    gpu = best and {"name": best["name"], "total_mb": best["total_mb"], "source": "llama-devices",
                    "used_mb": 0 if best["integrated"] else max(0, best["total_mb"] - best["free_mb"]),
                    "unified": best["integrated"]}
    _engine_gpu.update(key=key, ts=time.time(), gpu=gpu)
    return gpu

_VITALS_TTL = 1.0
_vitals_cache = {"ts": 0.0, "data": None}

def vitals(refresh: bool = False) -> dict:
    """Memoized vitals(): every miss forks nvidia-smi, and estimate_vram() runs per model,
    so without this a single /api/models page load forks one subprocess per model."""
    now = time.time()
    if not refresh and _vitals_cache["data"] is not None and now - _vitals_cache["ts"] < _VITALS_TTL:
        return _vitals_cache["data"]
    v = _vitals_now()
    _vitals_cache["ts"] = now
    _vitals_cache["data"] = v
    return v

def _vitals_now():
    global _prev_cpu, _gpu_last
    v = {}
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,memory.free,name",
                                       "--format=csv,noheader,nounits"], text=True, timeout=2)
        mu, mt, util, temp, mf, *name = [x.strip() for x in out.splitlines()[0].split(",")]
        v["gpu"] = {"used_mb": int(mu), "total_mb": int(mt), "util": int(util), "temp": int(temp),
                    "source": "nvidia-smi"}
        try:
            # memory.free excludes what the driver reserves, which memory.used does not count.
            v["gpu"]["free_mb"] = int(mf)
        except ValueError:
            v["gpu"]["free_mb"] = max(0, int(mt) - int(mu))
        if name and name[0]:
            v["gpu"]["name"] = ", ".join(name)
        # Per-process usage, so the fit estimator can tell the panel's own engine from
        # everything else holding VRAM (cached separately for a few seconds).
        procs = vram_budget.probe_compute_apps()
        if procs is not None:
            v["gpu"]["procs"] = procs
    except Exception:
        pass
    if "gpu" not in v:
        last_err = None
        for hp in _discrete_gpu_candidates():
            try:
                v["gpu"] = _read_amdgpu(hp)
                v["gpu"]["source"] = "amdgpu-sysfs"
                _gpu_last = {"g": v["gpu"], "ts": time.time()}
                break
            except Exception as e:
                last_err = e
        if "gpu" not in v and last_err is not None and _gpu_last["g"]:
            # card asleep (attrs EBUSY): serve last-known reading, flagged
            g = dict(_gpu_last["g"])
            g["stale"] = time.time() - _gpu_last["ts"] > 60
            v["gpu"] = g
    if "gpu" not in v and _engine_gpu["gpu"]:
        v["gpu"] = dict(_engine_gpu["gpu"])
    if "gpu" not in v and _engine_gpu["key"]:
        v["cpu_only"] = True        # llama-server itself found no device, so this is certain
    if Path("/proc/meminfo").exists():
        mi = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, val = line.partition(":")
            mi[k] = int(val.split()[0])
        total, avail = mi["MemTotal"], mi["MemAvailable"]
        v["mem"] = {"used_gb": round((total - avail) / 1048576, 1), "total_gb": round(total / 1048576, 1)}
    else:
        try:
            tot_b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip())
            vm_out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
            ps_m = re.search(r"page size of (\d+) bytes", vm_out)
            pg = int(ps_m.group(1)) if ps_m else 16384
            free_p = 0
            for k in ("Pages free", "Pages speculative"):
                m = re.search(rf"{k}:\s+(\d+)", vm_out)
                if m:
                    free_p += int(m.group(1))
            used_gb = max(0.5, (tot_b - free_p * pg) / (1024**3))
            v["mem"] = {"used_gb": round(used_gb, 1), "total_gb": round(tot_b / (1024**3), 1)}
        except Exception:
            v["mem"] = {"used_gb": 8.0, "total_gb": 16.0}
    if Path("/proc/stat").exists():
        cpu_now = Path("/proc/stat").read_text().splitlines()[0].split()[1:8]
        cur = list(map(int, cpu_now))
        if _prev_cpu:
            d = [c - p for c, p in zip(cur, _prev_cpu)]
            tot = sum(d)
            v["cpu"] = {"percent": round(100 * d[0] / tot) if tot else 0, "cores": os.cpu_count()}
        else:
            # first sample after start: no delta window yet — report honest idle
            v["cpu"] = {"percent": 0, "cores": os.cpu_count()}
        _prev_cpu = cur
    else:
        try:
            la = os.getloadavg()[0]
            cores = os.cpu_count() or 8
            v["cpu"] = {"percent": min(100, round(100 * la / cores)), "cores": cores}
        except Exception:
            v["cpu"] = {"percent": 0, "cores": os.cpu_count() or 8}
    for name, path in (("home", str(HOME)), ("root", "/")):
        try:
            u = shutil.disk_usage(path)
            v.setdefault("disk", {})[name] = {
                "used_gb": round(u.used / 2**30, 1),
                "total_gb": round(u.total / 2**30, 1),
                "free_gb": round(u.free / 2**30, 1),
            }
        except Exception:
            pass
    return v
