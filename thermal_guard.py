#!/usr/bin/env python3
"""Graduated Thermal & Shared-GPU Guard for Inference Console.

Escalation ladder (configurable thresholds & opt-in auto-actions):
  Level 0 (normal):     Healthy temps & VRAM. Restores fans/power cap to driver defaults once cooled.
  Level 1 (cool_hw):    a sensor >= its warn threshold -> alert + max GPU fans and/or lower power cap.
  Level 2 (downshift):  a sensor >= its throttle threshold (or sustained *external* VRAM pressure)
                        -> checkpoint + downshift to a cooler/low_vram profile.
  Level 3 (killswitch): a sensor >= its kill threshold -> emergency stop of inference engines.

Sensors are judged separately: edge (amdgpu temp1, or the single GPU temp elsewhere), junction
(amdgpu temp2 / hotspot) and memory (amdgpu temp3). Junction 85-95 C is normal for an RDNA3 card
under load, so it gets its own, higher thresholds. De-escalation needs every sensor to sit
`hysteresis_c` below the level's thresholds for `deescalate_polls` consecutive polls, and stale or
missing sensor data never de-escalates.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

SENSORS = ("edge", "junction", "mem")
_SENSOR_LABEL = {"edge": "edge", "junction": "junction", "mem": "memory"}
_LEVEL_STATE = {0: "normal", 1: "cool_hw", 2: "downshift", 3: "killswitch"}
# Old configs had one ladder (applied to max(junction, mem)); those keys now alias the edge ladder.
LEGACY_KEYS = {"warn_temp_c": "edge_warn_c", "throttle_temp_c": "edge_throttle_c", "kill_temp_c": "edge_kill_c"}

DEFAULT_GUARD_CONFIG: dict[str, Any] = {
    "enabled": False,
    "auto_act": False,            # False = alert + recommend; True = execute graduated ladder automatically
    "edge_warn_c": 80,            # edge (temp1) ladder
    "edge_throttle_c": 88,
    "edge_kill_c": 95,
    "junction_warn_c": 95,        # junction / hotspot (temp2): 85-95 C is normal under load on RDNA3
    "junction_throttle_c": 100,
    "junction_kill_c": 105,
    "mem_warn_c": 94,             # VRAM (temp3)
    "mem_throttle_c": 100,
    "mem_kill_c": 105,
    "warn_temp_c": 80,            # legacy aliases of edge_* (kept for older UIs / saved configs)
    "throttle_temp_c": 88,
    "kill_temp_c": 95,
    "cool_temp_c": 70,            # edge must also be <= this before fan/power overrides are restored
    "hysteresis_c": 5,            # de-escalate only once every sensor is this far below the level
    "deescalate_polls": 3,        # ...for this many consecutive polls
    "action_cooldown_sec": 120,   # min gap between repeated fan/power or downshift actions
    "power_throttle_pct": 15,     # Reduce GPU power cap by this % (of the driver default) at Level 1
    "vram_pressure_pct": 92,      # external (non-panel) VRAM use that triggers a downshift
    "vram_pressure_polls": 3,     # consecutive polls of VRAM pressure required
    "poll_sec": 5,
}

_CLAMPS: dict[str, tuple[int, int]] = {
    "hysteresis_c": (1, 15),
    "deescalate_polls": (1, 20),
    "action_cooldown_sec": (0, 3600),
    "power_throttle_pct": (5, 40),
    "vram_pressure_pct": (50, 100),
    "vram_pressure_polls": (1, 20),
    "poll_sec": (2, 60),
}


def _num(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x)


def read_sensors(g: dict[str, Any]) -> dict[str, float]:
    """Map a vitals()['gpu'] dict onto edge/junction/mem.

    panel.vitals on amdgpu reports temp=temp2 (junction), temp_mem=temp3, temp_edge=temp1;
    nvidia-smi (and unknown vendors) only report one core temperature, judged as edge."""
    amd = g.get("vendor") == "amdgpu" or "temp_edge" in g or "temp_mem" in g
    if amd:
        s = {"edge": _num(g.get("temp_edge")), "junction": _num(g.get("temp")), "mem": _num(g.get("temp_mem"))}
    else:
        s = {"edge": _num(g.get("temp")), "junction": None, "mem": _num(g.get("temp_mem"))}
    return {k: v for k, v in s.items() if v is not None}


def proc_vram_mb(pids: list[int], proc_root: Path = Path("/proc")) -> float | None:
    """VRAM held by the given processes (and their direct children) from DRM fdinfo.

    amdgpu exposes per-client usage in /proc/<pid>/fdinfo/<fd> (drm-memory-vram, or the newer
    drm-resident-vram / drm-total-vram). Clients are de-duplicated by (pdev, client-id) since one
    client can be reachable from several fds. Returns None when no fdinfo data is readable."""
    units = {"": 1 / 1048576, "B": 1 / 1048576, "KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0}
    seen: dict[tuple[str, str], float] = {}
    found = False
    all_pids: list[int] = []
    for pid in pids:
        all_pids.append(pid)
        try:
            for task in (proc_root / str(pid) / "task").iterdir():
                kids = (task / "children").read_text().split()
                all_pids.extend(int(k) for k in kids if k.isdigit())
        except Exception:
            pass
    for pid in dict.fromkeys(all_pids):
        try:
            fds = list((proc_root / str(pid) / "fdinfo").iterdir())
        except Exception:
            continue
        for fd in fds:
            try:
                txt = fd.read_text()
            except Exception:
                continue
            if "drm-client-id" not in txt:
                continue
            kv = dict(re.findall(r"^([\w-]+):\s*(.+?)\s*$", txt, re.M))
            raw = kv.get("drm-resident-vram") or kv.get("drm-memory-vram") or kv.get("drm-total-vram")
            if raw is None:
                continue
            m = re.match(r"(\d+)\s*([KMG]iB|B)?", raw)
            if not m:
                continue
            found = True
            seen[(kv.get("drm-pdev", ""), kv["drm-client-id"])] = int(m.group(1)) * units.get(m.group(2) or "", 1 / 1048576)
    return round(sum(seen.values()), 1) if found else None


class GPUHardwareController:
    """Safe, permission-checked wrapper for AMD hwmon sysfs & NVIDIA nvidia-smi fan/power controls.

    Overrides are recorded in an on-disk marker (written atomically) before the first write, so a
    panel restart while the card is capped still restores it. Restores always go to the driver
    defaults (power1_cap_default, pwm1_enable=2 auto, nvidia default power limit), never to values
    captured at runtime, so repeated throttles cannot compound."""

    def __init__(self, hwmon_root: Path = Path("/sys/class/hwmon"), state_path: Path | None = None):
        self.hwmon_root = hwmon_root
        self.state_path = state_path
        self._saved_hw: dict[str, Any] = {}
        self._overrides: set[str] = set()
        self._fan_probe: dict[str, Any] | None = None

    # ------------------------------------------------------------ override marker
    def _read_marker(self) -> dict[str, Any]:
        if not self.state_path:
            return {}
        try:
            d = json.loads(self.state_path.read_text())
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def _write_marker(self) -> None:
        if not self.state_path:
            return
        try:
            if not self._overrides:
                if self.state_path.exists():
                    self.state_path.unlink()
                return
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
            tmp.write_text(json.dumps({"overrides": sorted(self._overrides), "ts": time.time()}))
            os.replace(tmp, self.state_path)
        except Exception:
            pass

    def _mark(self, name: str) -> None:
        self._overrides.add(name)
        self._write_marker()

    def _unmark(self, name: str) -> None:
        self._overrides.discard(name)
        self._write_marker()

    def pending_overrides(self) -> list[str]:
        return sorted(self._overrides | set(self._read_marker().get("overrides") or []))

    # ------------------------------------------------------------ discovery
    def _find_amd_hwmon(self) -> Path | None:
        if not self.hwmon_root.exists():
            return None
        for hp in sorted(self.hwmon_root.glob("hwmon*")):
            try:
                if (hp / "name").read_text().strip() == "amdgpu" and (hp / "fan1_input").exists():
                    return hp
            except Exception:
                continue
        return None

    @staticmethod
    def _od_fan_ctrl(hp: Path) -> Path | None:
        """RDNA3 (SMU13) exposes fan control through the OverDrive interface instead of pwm1."""
        p = hp / "device" / "gpu_od" / "fan_ctrl"
        try:
            return p if p.is_dir() else None
        except Exception:
            return None

    def probe_fan_control(self, force: bool = False) -> dict[str, Any]:
        """Check once whether hwmon accepts manual pwm mode, leaving the original mode in place.

        Unverified on real RDNA3 hardware: Navi3x is reported to reject manual pwm1 writes
        (fan control moved to gpu_od/fan_ctrl). This probe writes pwm1_enable=1 and restores
        the original value immediately; a rejected or ignored write marks fan control
        unsupported so the guard never leaves the fan in manual mode."""
        if self._fan_probe is not None and not force:
            return self._fan_probe
        amd = self._find_amd_hwmon()
        res: dict[str, Any] = {"ok": False, "od_fan_ctrl": "", "error": ""}
        if not amd:
            res["error"] = "no amdgpu hwmon"
            self._fan_probe = res
            return res
        od = self._od_fan_ctrl(amd)
        res["od_fan_ctrl"] = str(od) if od else ""
        en = amd / "pwm1_enable"
        if not (en.exists() and os.access(en, os.W_OK)):
            res["error"] = "pwm1_enable not writable"
            self._fan_probe = res
            return res
        try:
            orig = en.read_text().strip()
        except Exception as e:
            res["error"] = f"pwm1_enable unreadable: {e}"
            self._fan_probe = res
            return res
        try:
            en.write_text("1")
            res["ok"] = en.read_text().strip() == "1"
            if not res["ok"]:
                res["error"] = "driver ignored manual pwm mode"
        except Exception as e:
            res["error"] = f"manual pwm mode rejected: {e}"
        finally:
            try:
                if en.read_text().strip() != orig:
                    en.write_text(orig)
            except Exception as e:
                res["ok"] = False
                res["error"] = (res["error"] + "; " if res["error"] else "") + f"could not restore pwm1_enable: {e}"
                self._mark("fan")
        self._fan_probe = res
        return res

    def probe_capabilities(self) -> dict[str, Any]:
        amd = self._find_amd_hwmon()
        if amd:
            pwm_en = amd / "pwm1_enable"
            pwm = amd / "pwm1"
            pcap = amd / "power1_cap"
            fan_w = bool(pwm_en.exists() and pwm.exists() and os.access(pwm_en, os.W_OK) and os.access(pwm, os.W_OK))
            pwr_w = bool(pcap.exists() and os.access(pcap, os.W_OK))
            od = self._od_fan_ctrl(amd)
            probe = self._fan_probe
            fan_supported = fan_w and (probe is None or bool(probe.get("ok")))
            hint = ""
            if not (fan_w and pwr_w):
                hint = (
                    f"Sysfs controls under {amd} are read-only for this user. "
                    "To enable fan/power control without root, add a udev rule granting group write access "
                    "to pwm1_enable, pwm1, and power1_cap (e.g. SUBSYSTEM==\"hwmon\", ATTR{name}==\"amdgpu\", ...)."
                )
            if fan_w and probe is not None and not probe.get("ok"):
                hint = (hint + " " if hint else "") + (
                    f"Fan control unsupported: hwmon pwm1 manual mode was rejected ({probe.get('error')})"
                    + (f"; this card exposes OverDrive fan control at {od} instead." if od else ".")
                )
            return {
                "vendor": "amdgpu",
                "hwmon": str(amd),
                "fan_writable": fan_supported,
                "power_writable": pwr_w,
                "fan_od_ctrl": str(od) if od else "",
                "fan_probe": probe,
                "setup_hint": hint,
            }

        if shutil.which("nvidia-smi"):
            # Writing nvidia-smi -pl typically requires root or CAP_SYS_ADMIN / sudoers
            pwr_w = (os.geteuid() == 0) if hasattr(os, "geteuid") else False
            hint = "" if pwr_w else (
                "NVIDIA power-limit throttling (`nvidia-smi -pl`) requires root or a passwordless sudoers rule "
                "for `nvidia-smi -pl`."
            )
            return {
                "vendor": "nvidia",
                "hwmon": "",
                "fan_writable": False,
                "power_writable": pwr_w,
                "setup_hint": hint,
            }

        return {
            "vendor": "none",
            "hwmon": "",
            "fan_writable": False,
            "power_writable": False,
            "setup_hint": "No writable discrete GPU fan/power interface detected on this host.",
        }

    # ------------------------------------------------------------ actions
    def set_max_fans(self) -> dict[str, Any]:
        caps = self.probe_capabilities()
        if caps["vendor"] == "amdgpu" and caps["fan_writable"]:
            probe = self.probe_fan_control()
            if not probe.get("ok"):
                return {"ok": False, "action": "max_fans", "hw_changed": False,
                        "error": self.probe_capabilities()["setup_hint"] or "Fan control unsupported"}
            hp = Path(caps["hwmon"])
            en, pwm = hp / "pwm1_enable", hp / "pwm1"
            try:
                orig_en = en.read_text().strip()
            except Exception as e:
                return {"ok": False, "action": "max_fans", "hw_changed": False, "error": str(e)}
            was_marked = "fan" in self._overrides
            self._saved_hw.setdefault("pwm1_enable", orig_en)
            self._mark("fan")   # persisted before touching the hardware

            def _undo_mark() -> None:
                if not was_marked:
                    self._saved_hw.pop("pwm1_enable", None)
                    self._unmark("fan")

            try:
                en.write_text("1")
            except Exception as e:
                _undo_mark()
                return {"ok": False, "action": "max_fans", "hw_changed": False, "error": str(e)}
            try:
                pwm.write_text("255")
            except Exception as e:
                # Never leave the fan in manual mode at an unknown duty (possibly 0 RPM).
                try:
                    en.write_text(orig_en)
                    _undo_mark()
                    rolled = True
                except Exception:
                    rolled = False
                return {
                    "ok": False, "action": "max_fans", "hw_changed": not rolled,
                    "error": f"pwm1 write failed ({e}); "
                             + ("restored pwm1_enable" if rolled else "COULD NOT restore pwm1_enable"),
                }
            return {"ok": True, "vendor": "amdgpu", "action": "max_fans", "hw_changed": True,
                    "detail": "Set amdgpu pwm1=255 (100% fan)"}
        return {"ok": False, "action": "max_fans", "hw_changed": False,
                "error": caps["setup_hint"] or "Fan control unavailable"}

    @staticmethod
    def _read_int(p: Path) -> int | None:
        try:
            return int(p.read_text().strip())
        except Exception:
            return None

    def _nvidia_limits(self) -> tuple[float, float, float | None]:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.limit,power.min_limit,power.default_limit", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).splitlines()[0]
        vals = [x.strip() for x in out.split(",")]
        cur_w, min_w = float(vals[0]), float(vals[1])
        try:
            dflt = float(vals[2])
        except (IndexError, ValueError):
            dflt = None
        return cur_w, min_w, dflt

    def throttle_power(self, pct: int = 15) -> dict[str, Any]:
        pct = max(5, min(40, int(pct or 15)))
        caps = self.probe_capabilities()
        if caps["vendor"] == "amdgpu" and caps["power_writable"]:
            hp = Path(caps["hwmon"])
            try:
                cur_uw = int((hp / "power1_cap").read_text().strip())
                if "power1_cap" not in self._saved_hw:
                    self._saved_hw["power1_cap"] = str(cur_uw)
                # Base on the driver default so a restart while capped can't compound the cut.
                base_uw = self._read_int(hp / "power1_cap_default") or int(self._saved_hw["power1_cap"])
                min_uw = self._read_int(hp / "power1_cap_min") or int(base_uw * 0.5)
                target_uw = max(min_uw, int(base_uw * (100 - pct) / 100))
                was_marked = "power" in self._overrides
                self._mark("power")
                try:
                    (hp / "power1_cap").write_text(str(target_uw))
                except Exception:
                    if not was_marked:
                        self._unmark("power")
                    raise
                return {
                    "ok": True,
                    "vendor": "amdgpu",
                    "action": "throttle_power",
                    "hw_changed": True,
                    "detail": f"Lowered amdgpu power1_cap from {base_uw // 1_000_000}W to {target_uw // 1_000_000}W (-{pct}%)",
                }
            except Exception as e:
                return {"ok": False, "action": "throttle_power", "hw_changed": False, "error": str(e)}

        if caps["vendor"] == "nvidia" and caps["power_writable"]:
            try:
                cur_w, min_w, dflt_w = self._nvidia_limits()
                if "nvidia_pl" not in self._saved_hw:
                    self._saved_hw["nvidia_pl"] = cur_w
                base_w = dflt_w or float(self._saved_hw["nvidia_pl"])
                target_w = max(min_w, round(base_w * (100 - pct) / 100.0, 1))
                self._mark("nvidia_pl")
                subprocess.run(["nvidia-smi", "-pl", str(target_w)], check=True, capture_output=True, timeout=5)
                return {
                    "ok": True,
                    "vendor": "nvidia",
                    "action": "throttle_power",
                    "hw_changed": True,
                    "detail": f"Lowered NVIDIA power limit from {base_w}W to {target_w}W (-{pct}%)",
                }
            except Exception as e:
                return {"ok": False, "action": "throttle_power", "hw_changed": False, "error": str(e)}

        return {"ok": False, "action": "throttle_power", "hw_changed": False,
                "error": caps["setup_hint"] or "Power cap control unavailable"}

    def restore_defaults(self) -> dict[str, Any]:
        pending = set(self.pending_overrides())
        if "pwm1_enable" in self._saved_hw:
            pending.add("fan")
        if "power1_cap" in self._saved_hw:
            pending.add("power")
        if "nvidia_pl" in self._saved_hw:
            pending.add("nvidia_pl")
        if not pending:
            return {"ok": True, "action": "restore_hw", "detail": "No active hardware overrides to restore"}
        self._overrides |= pending
        caps = self.probe_capabilities()
        restored: list[str] = []
        errors: list[str] = []
        if caps["vendor"] == "amdgpu":
            hp = Path(caps["hwmon"])
            if "fan" in pending:
                try:
                    (hp / "pwm1_enable").write_text("2")   # automatic fan control
                    restored.append("pwm1_enable=2 (auto)")
                    self._saved_hw.pop("pwm1_enable", None)
                    self._overrides.discard("fan")
                except Exception as e:
                    errors.append(f"fan: {e}")
            if "power" in pending:
                try:
                    dflt = self._read_int(hp / "power1_cap_default")
                    if dflt is None:
                        saved = self._saved_hw.get("power1_cap")
                        if saved is None:
                            raise OSError("power1_cap_default unreadable and no saved cap")
                        dflt = int(saved)
                    (hp / "power1_cap").write_text(str(dflt))
                    restored.append(f"power1_cap={dflt // 1_000_000}W")
                    self._saved_hw.pop("power1_cap", None)
                    self._overrides.discard("power")
                except Exception as e:
                    errors.append(f"power: {e}")
        elif caps["vendor"] == "nvidia" and "nvidia_pl" in pending:
            try:
                try:
                    _, _, dflt_w = self._nvidia_limits()
                except Exception:
                    dflt_w = None
                target = dflt_w or self._saved_hw.get("nvidia_pl")
                if target is None:
                    raise OSError("NVIDIA default power limit unknown")
                subprocess.run(["nvidia-smi", "-pl", str(target)], check=True, capture_output=True, timeout=5)
                restored.append(f"nvidia_pl={target}W")
                self._saved_hw.pop("nvidia_pl", None)
                self._overrides.discard("nvidia_pl")
            except Exception as e:
                errors.append(f"nvidia_pl: {e}")
        else:
            errors.append("GPU control interface not found; overrides kept for a later retry")
        self._write_marker()
        return {"ok": not errors, "action": "restore_hw", "restored": restored, "errors": errors}


class ThermalGuard:
    """Graduated thermal & shared-GPU watchdog with auto-restore and manual overrides."""

    def __init__(
        self,
        *,
        get_config: Callable[[], dict[str, Any]],
        save_config: Callable[[dict[str, Any]], None],
        vitals_fn: Callable[..., dict[str, Any]],
        downshift_fn: Callable[[], dict[str, Any]],
        killswitch_fn: Callable[[], dict[str, Any]],
        hw: GPUHardwareController | None = None,
        own_vram_fn: Callable[[], dict[str, Any] | None] | None = None,
        on_normal_fn: Callable[[], None] | None = None,
    ):
        self._get_cfg = get_config
        self._save_cfg = save_config
        self._vitals = vitals_fn
        self._downshift = downshift_fn
        self._killswitch = killswitch_fn
        self._own_vram = own_vram_fn
        self._on_normal = on_normal_fn
        self.hw = hw or GPUHardwareController()
        self._lock = threading.RLock()
        self._level = 0
        self._state = "normal"
        self._hw_active = False
        self._restore_pending = False
        self._deesc_count = 0
        self._vram_hits = 0
        self._vram_engaged = False
        self._idle_vram_mb: float | None = None
        self._acted = {2: False, 3: False}
        self._last_action_ts: dict[str, float] = {}
        self._action_busy = False
        self._events: list[dict[str, Any]] = []
        self._last_eval: dict[str, Any] = {}
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        # A previous run left the card capped / fan in manual mode: restore it now.
        try:
            if self.hw.pending_overrides():
                r = self.hw.restore_defaults()
                if not r.get("ok"):
                    self._hw_active = True
                    self._restore_pending = True
                self._log_event(0, "restore_hw:startup", str(r.get("restored") or r.get("errors")), bool(r.get("ok")))
        except Exception as e:
            self._log_event(0, "restore_hw:startup", f"error: {e}", False)

    # ------------------------------------------------------------ config
    def config(self) -> dict[str, Any]:
        c = dict(DEFAULT_GUARD_CONFIG)
        raw = self._get_cfg() or {}
        if isinstance(raw, dict):
            raw = dict(raw)
            for old, new in LEGACY_KEYS.items():
                if old in raw and new not in raw:
                    raw[new] = raw[old]
            c.update(raw)
        for old, new in LEGACY_KEYS.items():
            c[old] = c[new]
        return c

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            c = self.config()
            p = dict(patch or {})
            for old, new in LEGACY_KEYS.items():
                if p.get(old) is not None and p.get(new) is None:
                    p[new] = p[old]
            for k in DEFAULT_GUARD_CONFIG:
                if k in LEGACY_KEYS:
                    continue
                if k in p and p[k] is not None:
                    c[k] = p[k]
            # Keep each ladder monotonic
            c["cool_temp_c"] = max(40, min(90, int(c["cool_temp_c"])))
            c["edge_warn_c"] = max(c["cool_temp_c"] + 3, min(100, int(c["edge_warn_c"])))
            c["edge_throttle_c"] = max(c["edge_warn_c"] + 2, min(105, int(c["edge_throttle_c"])))
            c["edge_kill_c"] = max(c["edge_throttle_c"] + 2, min(110, int(c["edge_kill_c"])))
            for s in ("junction", "mem"):
                c[f"{s}_warn_c"] = max(60, min(105, int(c[f"{s}_warn_c"])))
                c[f"{s}_throttle_c"] = max(c[f"{s}_warn_c"] + 2, min(110, int(c[f"{s}_throttle_c"])))
                c[f"{s}_kill_c"] = max(c[f"{s}_throttle_c"] + 2, min(115, int(c[f"{s}_kill_c"])))
            for k, (lo, hi) in _CLAMPS.items():
                c[k] = max(lo, min(hi, int(c[k])))
            for old, new in LEGACY_KEYS.items():
                c[old] = c[new]
            self._save_cfg(c)
        if c["enabled"]:
            self.start_loop()
        else:
            self.stop_loop()
        return c

    def _log_event(self, level: int, action: str, detail: str, ok: bool = True) -> None:
        with self._lock:
            self._events.insert(0, {
                "ts": time.time(),
                "level": level,
                "action": action,
                "detail": detail,
                "ok": ok,
            })
            self._events = self._events[:50]

    # ------------------------------------------------------------ evaluation
    @staticmethod
    def _thresholds(cfg: dict[str, Any], sensor: str) -> tuple[float, float, float]:
        return (float(cfg[f"{sensor}_warn_c"]), float(cfg[f"{sensor}_throttle_c"]), float(cfg[f"{sensor}_kill_c"]))

    @staticmethod
    def _sensor_level(val: float, th: tuple[float, float, float], offset: float = 0.0) -> int:
        for lvl in (3, 2, 1):
            if val >= th[lvl - 1] - offset:
                return lvl
        return 0

    def _external_vram_pct(self, used_mb: float, total_mb: float) -> tuple[float | None, float | None]:
        """(external VRAM %, panel-engine MB). External = used minus what the panel's own
        engines hold (DRM fdinfo), falling back to the last idle baseline. None = unknown."""
        if total_mb <= 0:
            return None, None
        if self._own_vram is None:
            return round(100.0 * used_mb / total_mb, 1), None
        try:
            info = self._own_vram() or {}
        except Exception:
            info = {}
        running = bool(info.get("engines_running"))
        own = info.get("own_mb")
        if not running:
            self._idle_vram_mb = used_mb
            return round(100.0 * used_mb / total_mb, 1), 0.0
        if isinstance(own, (int, float)):
            ext = max(0.0, used_mb - float(own))
            return round(100.0 * ext / total_mb, 1), float(own)
        if self._idle_vram_mb is not None:
            return round(100.0 * self._idle_vram_mb / total_mb, 1), max(0.0, used_mb - self._idle_vram_mb)
        return None, None   # engines running, attribution unknown: don't guess

    def _cooldown_ok(self, key: str, cfg: dict[str, Any]) -> bool:
        ts = self._last_action_ts.get(key)
        return ts is None or (time.time() - ts) >= float(cfg["action_cooldown_sec"])

    def evaluate_once(self, vit: dict[str, Any] | None = None) -> dict[str, Any]:
        """Inspect current GPU vitals and advance/de-escalate the graduated ladder.

        Decisions are taken under the lock; downshift/killswitch/hardware actions then run
        outside it, single-flight, and every failure is logged and retried on a later poll."""
        cfg = self.config()
        if vit is None:
            try:
                vit = self._vitals(refresh=True)
            except Exception as e:
                self._log_event(self._level, "error", f"vitals read failed: {e}", False)
                vit = {}
        g = (vit or {}).get("gpu") or {}
        temps = read_sensors(g)
        stale = bool(g.get("stale")) or not temps
        used_mb = float(g.get("used_mb") or 0)
        total_mb = float(g.get("total_mb") or 0)
        vram_pct = round(100.0 * used_mb / total_mb, 1) if total_mb > 0 else 0.0

        planned: list[tuple[str, str]] = []
        recommended: list[str] = []
        # engine status probes for VRAM attribution run outside the guard lock
        ext_pct, own_mb = self._external_vram_pct(used_mb, total_mb) if not stale else (None, None)
        with self._lock:
            prev = self._level
            trigger = ""
            t_target = t_hold = 0
            if stale:
                # Never de-escalate (or act) on missing/stale sensor data.
                self._deesc_count = 0
                new = prev
            else:
                hyst = float(cfg["hysteresis_c"])
                for s, v in temps.items():
                    th = self._thresholds(cfg, s)
                    lv = self._sensor_level(v, th)
                    if lv > t_target:
                        t_target = lv
                        trigger = f"{_SENSOR_LABEL[s]} {v:g}°C >= {th[lv - 1]:g}°C"
                    t_hold = max(t_hold, self._sensor_level(v, th, hyst))
                vp = float(cfg["vram_pressure_pct"])
                if ext_pct is not None and ext_pct >= vp:
                    self._vram_hits += 1
                else:
                    self._vram_hits = 0
                v_target = 2 if self._vram_hits >= int(cfg["vram_pressure_polls"]) else 0
                v_hold = 2 if (self._vram_engaged and ext_pct is not None and ext_pct >= vp - 5) else 0
                self._vram_engaged = v_target >= 2 or v_hold >= 2
                if v_target > t_target:
                    trigger = f"external VRAM pressure {ext_pct}% >= {vp:g}%"
                target = max(t_target, v_target)
                hold = max(t_hold, v_hold, target)
                if target > prev:
                    new = target
                    self._deesc_count = 0
                elif hold < prev:
                    self._deesc_count += 1
                    if self._deesc_count >= int(cfg["deescalate_polls"]):
                        new = hold
                        self._deesc_count = 0
                    else:
                        new = prev
                else:
                    new = prev
                    self._deesc_count = 0

            for lvl in (2, 3):
                if new < lvl:
                    self._acted[lvl] = False
            self._level, self._state = new, _LEVEL_STATE[new]
            if new != prev:
                self._log_event(new, "level",
                                f"Level {prev} -> {new}" + (f": {trigger}" if trigger and new > prev else
                                                            " (cooled below thresholds minus hysteresis)"))

            thermal_driven = t_hold >= 1 or t_target >= 1
            if new == 3:
                recommended = [f"Emergency killswitch: stop active inference engines immediately ({trigger})"]
            elif new == 2:
                recommended = [("Max fans + power throttle, then downshift" if thermal_driven else "Downshift")
                               + f" to a low-VRAM/cooler profile ({trigger or 'holding'})"]
            elif new == 1:
                recommended = [f"Ramp GPU fans to 100% and lower power cap by {cfg['power_throttle_pct']}% ({trigger or 'holding'})"]

            if self._action_busy:
                recommended.append("(previous guard action still running; skipped this poll)")
            else:
                if cfg["auto_act"] and not stale:
                    if new >= 1 and thermal_driven and not self._hw_active and self._cooldown_ok("hw", cfg):
                        planned.append(("cool_hw", trigger))
                    if new == 2 and not self._acted[2] and self._cooldown_ok("downshift", cfg):
                        planned.append(("downshift", trigger))
                    if new == 3 and not self._acted[3]:
                        planned.append(("killswitch", trigger))
                if new == 0 and not stale and self._hw_active and (prev > 0 or self._restore_pending):
                    edge = temps.get("edge")
                    if edge is None or edge <= float(cfg["cool_temp_c"]):
                        planned.append(("restore_hw", ""))
                if planned:
                    self._action_busy = True

        actions_taken = self._execute(planned, cfg, temps) if planned else []

        if self._level == 0 and not stale and self._on_normal:
            try:
                self._on_normal()
            except Exception as e:
                self._log_event(0, "error", f"clearing thermal lockout failed: {e}", False)

        with self._lock:
            self._last_eval = {
                "ts": time.time(),
                "level": self._level,
                "state": self._state,
                "temp_c": g.get("temp"),
                "temp_mem_c": g.get("temp_mem"),
                "temp_edge_c": g.get("temp_edge"),
                "sensors": temps,
                "eff_temp_c": max(temps.values(), default=0),
                "sensor_stale": stale,
                "vram_pct": vram_pct,
                "vram_external_pct": ext_pct,
                "vram_own_mb": own_mb,
                "hw_override_active": self._hw_active,
                "recommended": recommended,
                "actions_taken": actions_taken,
            }
            return dict(self._last_eval)

    def _execute(self, planned: list[tuple[str, str]], cfg: dict[str, Any], temps: dict[str, float]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        try:
            for act, why in planned:
                try:
                    if act == "cool_hw":
                        r1 = self.hw.set_max_fans()
                        r2 = self.hw.throttle_power(cfg["power_throttle_pct"])
                        changed = any(r.get("ok") or r.get("hw_changed") for r in (r1, r2))
                        with self._lock:
                            self._last_action_ts["hw"] = time.time()
                            if changed:
                                self._hw_active = True
                        results.extend([r1, r2])
                        self._log_event(1, "cool_hw", f"{why} — fan={r1.get('ok')} power={r2.get('ok')}"
                                        + (f" ({r1.get('error')})" if r1.get("error") else ""), changed)
                    elif act == "downshift":
                        r = self._downshift() or {}
                        ok = r.get("ok", True) is not False
                        with self._lock:
                            if ok:
                                self._acted[2] = True
                                self._last_action_ts["downshift"] = time.time()
                        results.append({"action": "downshift", "result": r})
                        self._log_event(2, "downshift", f"{why} — " + str(r.get("detail") or r.get("error") or "downshifted"), ok)
                    elif act == "killswitch":
                        r = self._killswitch() or {}
                        ok = r.get("ok", True) is not False
                        with self._lock:
                            self._acted[3] = ok   # failed stops are retried next poll
                        results.append({"action": "killswitch", "result": r})
                        self._log_event(3, "killswitch", f"{why} — stopped {r.get('stopped') or []}"
                                        + (f", errors {r.get('errors')}" if r.get("errors") else ""), ok)
                    elif act == "restore_hw":
                        r = self.hw.restore_defaults()
                        with self._lock:
                            if r.get("ok"):
                                self._hw_active = False
                                self._restore_pending = False
                            else:
                                self._restore_pending = True   # keep the override flagged, retry next poll
                        results.append(r)
                        self._log_event(0, "restore_hw",
                                        f"GPU cooled ({', '.join(f'{k} {v:g}°C' for k, v in temps.items())}) — "
                                        + (f"restored {r.get('restored')}" if r.get("ok") else f"restore failed {r.get('errors')}"),
                                        bool(r.get("ok")))
                except Exception as e:
                    results.append({"action": act, "ok": False, "error": str(e)})
                    self._log_event({"cool_hw": 1, "downshift": 2, "killswitch": 3}.get(act, 0), act, f"{why} — error: {e}", False)
        finally:
            with self._lock:
                self._action_busy = False
        return results

    def run_manual_action(self, action: str) -> dict[str, Any]:
        cfg = self.config()
        if action in ("max_fans", "throttle_power", "restore_hw", "clear_lockout"):
            r: dict[str, Any] = {}
            with self._lock:
                if action == "max_fans":
                    r = self.hw.set_max_fans()
                    if r.get("ok") or r.get("hw_changed"):
                        self._hw_active = True
                    self._log_event(1, "manual:max_fans", r.get("detail") or r.get("error", ""), bool(r.get("ok")))
                    return r
                if action == "throttle_power":
                    r = self.hw.throttle_power(cfg["power_throttle_pct"])
                    if r.get("ok") or r.get("hw_changed"):
                        self._hw_active = True
                    self._log_event(1, "manual:throttle_power", r.get("detail") or r.get("error", ""), bool(r.get("ok")))
                    return r
                if action == "restore_hw":
                    r = self.hw.restore_defaults()
                    if r.get("ok"):
                        self._hw_active = False
                        self._restore_pending = False
                        self._level = 0
                        self._state = "normal"
                        self._acted = {2: False, 3: False}
                    self._log_event(0, "manual:restore_hw", str(r.get("restored") or r.get("errors") or r.get("detail") or ""), bool(r.get("ok")))
            if action == "clear_lockout" or (action == "restore_hw" and r.get("ok")):
                if self._on_normal:
                    self._on_normal()
                if action == "clear_lockout":
                    self._log_event(0, "manual:clear_lockout", "Thermal lockout cleared by user")
                    return {"ok": True, "action": "clear_lockout"}
            return r
        if action in ("downshift", "killswitch"):
            with self._lock:
                if self._action_busy:
                    return {"ok": False, "error": "Another thermal guard action is still running"}
                self._action_busy = True
            try:
                if action == "downshift":
                    r = self._downshift() or {}
                    self._log_event(2, "manual:downshift", str(r.get("detail") or r.get("error") or "downshifted"), r.get("ok", True) is not False)
                    return r
                r = self._killswitch() or {}
                with self._lock:
                    self._level = 3
                    self._state = "killswitch"
                    self._acted[3] = r.get("ok", True) is not False
                self._log_event(3, "manual:killswitch", "Emergency stop executed"
                                + (f" (errors {r.get('errors')})" if r.get("errors") else ""), r.get("ok", True) is not False)
                return r
            except Exception as e:
                self._log_event(3 if action == "killswitch" else 2, f"manual:{action}", f"error: {e}", False)
                return {"ok": False, "error": str(e)}
            finally:
                with self._lock:
                    self._action_busy = False
        return {"ok": False, "error": f"Unknown thermal guard action: {action}"}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "config": self.config(),
                "level": self._level,
                "state": self._state,
                "hw_override_active": self._hw_active,
                "hw_overrides_pending": self.hw.pending_overrides(),
                "hw_caps": self.hw.probe_capabilities(),
                "last_eval": self._last_eval,
                "events": self._events[:20],
            }

    # ------------------------------------------------------------ loop & shutdown
    def start_loop(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_ev.clear()
        try:
            self.hw.probe_fan_control()
        except Exception as e:
            self._log_event(0, "error", f"fan control probe failed: {e}", False)

        def _loop():
            while not self._stop_ev.is_set():
                cfg = self.config()
                if cfg.get("enabled"):
                    try:
                        self.evaluate_once()
                    except Exception as e:
                        self._log_event(self._level, "error", f"evaluation failed: {e}", False)
                self._stop_ev.wait(max(2, int(cfg.get("poll_sec") or 5)))

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def restore_hw_overrides(self) -> dict[str, Any]:
        """Put fans/power back to driver defaults if the guard (or a previous run) changed them."""
        with self._lock:
            if not (self._hw_active or self._restore_pending or self.hw.pending_overrides()):
                return {"ok": True, "action": "restore_hw", "detail": "No active hardware overrides to restore"}
            r = self.hw.restore_defaults()
            if r.get("ok"):
                self._hw_active = False
                self._restore_pending = False
            else:
                self._restore_pending = True
        self._log_event(0, "restore_hw", str(r.get("restored") or r.get("errors") or ""), bool(r.get("ok")))
        return r

    def stop_loop(self) -> None:
        self._stop_ev.set()
        try:
            self.restore_hw_overrides()
        except Exception as e:
            self._log_event(0, "error", f"restore on stop failed: {e}", False)

    def shutdown(self) -> None:
        """App shutdown hook: stop polling and never leave the card capped / fan manual."""
        self.stop_loop()
        t = self._thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2)
