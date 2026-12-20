"""llama.cpp engine: ServerManager and its singleton MGR.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import json, os, re, shlex, signal, socket, subprocess, threading, time
from collections import deque
from pathlib import Path

import httpx
from fastapi import HTTPException

import launch_knobs
import remote_engines
import router_mode

from ..config import _atomic_write, _read_json, _write_json, BIN, CFG, STATE_PATH
from ..procs import (_engine_locked, _exit_tail, _follow_engine_log, _host_from_cmd, _identity_ok,
                     _llama_ports, _normalize_model_host, _open_engine_log, _pid_alive,
                     _proc_identity, _PROC_ROOT, _reap, _REAPED, _redact_cmd, _stop_popen, _systemd_unit_of,
                     _tail_file_lines, ENGINE_LOCK, LLAMA_LOG_PATH, model_server_host)
from ..library import (bin_caps, find_mmproj, human_size, igpu_device, LAUNCH_PROFILES_PATH,
                       MODEL_META_PATH, scan_models)

# Defined in modules that load after this one. panel.py binds them (_late_bind) as soon
# as they exist, so call sites resolve them at call time exactly as in the single file.
_LATE = ("AVALON_BIN", "AVALON_PORT", "OPT_AGENT", "_gpu_busy")
AVALON_BIN = AVALON_PORT = OPT_AGENT = _gpu_busy = None

# llama.cpp counter names differ between builds, so match the family rather than one
# suffix, and record what a build actually exposed: an unrecognised counter then shows up
# in /api/server/telemetry's metric_keys instead of needing a hand scrape of /metrics.
_METRIC_TOK_TOTAL_RE = re.compile(r"^(?:llama[:_])?tokens_(predicted|prompted)_total$")
_METRIC_KEYS: dict = {}    # port -> counter names that build emitted (first scrape wins)


class ServerManager:
    def __init__(self):
        self.proc = None
        self.info = {}     # alias, model, port, preset, started_at, pid, extra, ctx, cmd
        self.logbuf = deque(maxlen=600)
        self.last_active = time.time()
        self.last_tok_s = 0.0
        self.last_prompt_s = 0.0
        self.last_exit = None   # {rc, ts, model, tail} of the last exit the panel didn't ask for
        self._log_gen = 0       # bumps per launch so an old log follower stops
        self._idle_tok = None   # token counters at the last watchdog tick
        self._load_state()
        threading.Thread(target=self._idle_watchdog, daemon=True).start()

    def touch(self):
        self.last_active = time.time()

    def _idle_tick(self):
        mins = int(CFG.get("idle_unload_min", 0) or 0)
        if mins <= 0 or not self.info:
            self._idle_tok = None
            return
        if self.info.get("mode") == "router":   # the router unloads models itself (LRU)
            return
        if self.info.get("external"):   # another build's server: only an explicit Stop ends it
            return
        st = self.status()
        if not st.get("running"):
            return
        # Agents talk to :883x directly, bypassing the panel's touch(); the server's own
        # token counters are the only sign of that traffic.
        tel = self.telemetry(st["port"])
        tok = int(tel.get("tokens_predicted_total") or 0) + int(tel.get("tokens_prompted_total") or 0)
        if self._idle_tok is not None and tok > self._idle_tok:
            self.touch()
        self._idle_tok = tok
        if time.time() - self.last_active < mins * 60:
            return
        # Don't unload if a slot is currently processing
        if tel.get("active_slots", 0) > 0:
            self.touch()
            return
        with ENGINE_LOCK:
            # Re-check under the lock: a start/stop may have run since the probe above.
            if not self.info or self.info.get("pid") != st.get("pid") \
                    or time.time() - self.last_active < mins * 60:
                return
            self.log(f"idle watchdog: unloading {st.get('alias')} after {mins}m of inactivity")
            self.stop()

    def _idle_watchdog(self):
        while True:
            time.sleep(15)
            try:
                self._idle_tick()
            except Exception:
                pass

    def _load_state(self):
        if STATE_PATH.exists():
            try:
                st = json.loads(STATE_PATH.read_text())
                pid, port = st.get("pid"), st.get("port")
                if pid and "boot_id" in st and not _identity_ok(st, st.get("cmd_marker") or ""):
                    self.log("discarding stale state: pid %s is not the server that wrote it" % pid)
                    STATE_PATH.unlink(missing_ok=True)
                elif pid and port and self._health(port, timeout=1.0):
                    self.proc = None
                    self.info = {**st, "adopted": True}
                    self.last_active = time.time()
                    self.log("adopted running server pid=%s port=%s" % (pid, port))
                    if not self.info.get("cmd"):
                        try:
                            raw = Path(_PROC_ROOT, str(int(pid)), "cmdline").read_bytes()
                            self.info["cmd"] = _redact_cmd(shlex.join(
                                [a.decode(errors="replace") for a in raw.split(b"\0") if a]))
                        except OSError:
                            pass
                    if self.info.get("external") or self.info.get("unit"):
                        self._remember_deduced({"model": self.info.get("model")})
                    self._follow_adopted()
                elif pid and not _pid_alive(pid):
                    self.log("discarding stale state: pid %s is gone" % pid)
                    STATE_PATH.unlink(missing_ok=True)
            except Exception:
                pass

    def _follow_adopted(self):
        """After a panel restart, keep the adopted server's log flowing into logbuf."""
        lp = self.info.get("log")
        if not lp or not Path(lp).exists():
            return
        # Replay the recent tail (logbuf is bounded), then keep following from there.
        self._start_follower(Path(lp), max(0, os.path.getsize(lp) - 65536), None, self.info.get("pid"))

    def _start_follower(self, path: Path, offset: int, proc, pid):
        self._log_gen += 1
        gen = self._log_gen
        alive = (lambda: proc.poll() is None) if proc is not None else (lambda: _pid_alive(pid))
        threading.Thread(target=_follow_engine_log, daemon=True,
                         args=(path, offset, self._ingest_line,
                               lambda: self._log_gen == gen and alive())).start()

    @staticmethod
    def _discover_running():
        """Find every running llama-server process via /proc; parse model, port, preset.
        A process counts if it is the configured server binary, or if it is some other
        llama-server build listening on a llama port (port_base or the optional
        llama_port setting), e.g. a systemd unit started from another llama.cpp
        build. Never Avalon's port or Avalon's build: Avalon's fork is also named
        llama-server, and adopting it here let llama.cpp Stop kill Avalon."""
        if not Path(_PROC_ROOT).is_dir():
            return []
        want_bin = os.path.realpath(str(CFG.get("server_binary") or BIN))
        avalon_bin = os.path.realpath(AVALON_BIN)
        llama_ports = _llama_ports()
        clk = os.sysconf("SC_CLK_TCK") or 100
        btime = 0
        try:
            with open(os.path.join(_PROC_ROOT, "stat")) as f:
                for ln in f:
                    if ln.startswith("btime"):
                        btime = int(ln.split()[1]); break
        except OSError:
            pass
        out = []
        for pdir in Path(_PROC_ROOT).iterdir():
            if not pdir.name.isdigit():
                continue
            try:
                argv = [a.decode(errors="replace")
                        for a in pdir.joinpath("cmdline").read_bytes().split(b"\0") if a]
            except OSError:
                continue
            if not argv or os.path.basename(argv[0]) != "llama-server":
                continue
            model = port = mmproj = ngl = dev = None
            host = "127.0.0.1"
            ot = False
            i = 1
            while i < len(argv):
                a = argv[i]
                if a in ("-m", "--mmproj", "-ngl", "--device", "--host") and i + 1 < len(argv):
                    v = argv[i + 1]; i += 1
                    if a == "-m": model = v
                    elif a == "--mmproj": mmproj = v
                    elif a == "--device": dev = v
                    elif a == "--host": host = v
                    else: ngl = v
                elif a == "--port" and i + 1 < len(argv):
                    try: port = int(argv[i + 1])
                    except ValueError: pass
                    i += 1
                elif a == "-ot":
                    ot = True
                i += 1
            if not (model and port) or port == AVALON_PORT:
                continue
            try:
                exe = os.readlink(pdir / "exe").removesuffix(" (deleted)")
            except OSError:
                exe = ""
            a0 = argv[0] if os.path.isabs(argv[0]) else ""
            bins = {os.path.realpath(p) for p in (exe, a0) if p}
            external = False
            unit = None
            if want_bin not in bins:
                # Another llama.cpp build, never Avalon's: on a llama port, or on any port when a
                # systemd service runs it on a GPU (e.g. an RP model's own unit). CPU-only
                # helpers (-ngl 0 / --device none) on other ports stay out of the way.
                if avalon_bin in bins:
                    continue
                if port not in llama_ports:
                    on_gpu = ngl not in ("0",) and (dev or "").lower() != "none"
                    owner = _systemd_unit_of(int(pdir.name))
                    if not (on_gpu and owner and owner[0].endswith(".service")):
                        continue
                    unit = owner
                external = True
            if ot:
                preset = "moe-split"
            elif mmproj:
                preset = "vision"
            elif ngl not in (None, "0"):
                preset = "dense-gpu"
            else:
                preset = "external"
            if dev and dev == igpu_device()[0] and preset != "external":
                preset = "igpu-vision" if mmproj else "igpu-full"
            started_at = time.time()
            try:
                with open(pdir / "stat") as f:
                    starttime = float(f.read().split(")", 1)[1].split()[19])
                if btime:
                    started_at = btime + starttime / clk
            except Exception:
                pass
            out.append({"pid": int(pdir.name), "port": port, "model": model,
                        "alias": Path(model).stem, "preset": preset, "host": host,
                        "started_at": started_at, "external": external, "argv": argv,
                        **({"unit": unit[0], "user_unit": unit[1]} if unit else {})})
        # the panel's own build first, then servers on llama ports, then unit-run ones
        out.sort(key=lambda c: (c["external"], "unit" in c, c["port"]))
        return out

    def deduce(self) -> dict:
        """The launch profile the running server corresponds to, from its argv, its
        LLAMA_ARG_* environment and its /props (see launch_deduce)."""
        import launch_deduce
        i = self.info
        pid = i.get("pid")
        if not pid or not _pid_alive(pid):
            raise HTTPException(409, "no llama-server is running")
        try:
            raw = Path(_PROC_ROOT, str(int(pid)), "cmdline").read_bytes()
            argv = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
        except OSError:
            argv = shlex.split(i.get("cmd") or "") if i.get("cmd") else []
        if not argv:
            raise HTTPException(409, "the running server's command line can't be read")
        env: dict[str, str] = {}
        try:
            for kv in Path(_PROC_ROOT, str(int(pid)), "environ").read_bytes().split(b"\0"):
                k, _, v = kv.decode(errors="replace").partition("=")
                if k.startswith("LLAMA_ARG_") or k == "LLAMA_API_KEY":
                    env[k] = v
        except OSError:
            pass   # another user's process: argv alone
        props = None
        try:
            r = httpx.get(f"http://127.0.0.1:{i['port']}/props", timeout=2.0)
            if r.status_code == 200:
                props = r.json()
        except Exception:
            pass
        try:
            igd = igpu_device()[0]
        except Exception:
            igd = None
        model = launch_deduce.deduce(argv, env)["model"] or (props or {}).get("model_path") or i.get("model") or ""
        try:
            sib = find_mmproj(model) if model else None
        except Exception:
            sib = None
        d = launch_deduce.deduce(argv, env, props, igpu_device=igd, sibling_mmproj=sib)
        saved = _read_json(LAUNCH_PROFILES_PATH, {}).get(model)
        d.update(model=model, saved=saved, diff=launch_deduce.diff(saved, d["profile"]),
                 unit=i.get("unit"), external=bool(i.get("external")),
                 own_binary=os.path.realpath(d["binary"]) == os.path.realpath(str(CFG.get("server_binary") or BIN)))
        return d

    def save_deduced(self) -> dict:
        d = self.deduce()
        if not d["model"]:
            raise HTTPException(409, "the running server's model path is unknown")
        prof = dict(d["profile"], updated_at=time.time(),
                    deduced_from={"unit": d.get("unit"), "binary": d["binary"], "ts": time.time()})
        profs = _read_json(LAUNCH_PROFILES_PATH, {})
        profs[d["model"]] = prof
        _write_json(LAUNCH_PROFILES_PATH, profs)
        self.log(f"saved the running server's launch config as {Path(d['model']).name}'s launch profile")
        return {"model": d["model"], "profile": prof}

    def _remember_deduced(self, cand: dict) -> None:
        """First sight of an outside server: give its model a launch profile when it has none,
        so the launch form opens with the settings it is actually running with."""
        try:
            model = cand.get("model") or ""
            if not model or model in _read_json(LAUNCH_PROFILES_PATH, {}):
                return
            self.save_deduced()
        except Exception as e:   # never let this break adoption
            self.log(f"could not deduce the launch config: {e}")

    def log(self, line):
        self.logbuf.append(f"[{time.strftime('%H:%M:%S')}] {_redact_cmd(line)}")

    @staticmethod
    def _health(port, timeout=1.5):
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=timeout)
            return r.status_code == 200
        except Exception:
            return False

    def telemetry(self, port=None, api_key: str = "") -> dict:
        """Fetch live slots & metrics from a running llama-server."""
        if port is None:
            st = self.status()
            if not st.get("running") or not st.get("ready"):
                return {"ready": False}
            port = st["port"]
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # F3 router mode: the router proxies /slots and /metrics to one child, named by ?model=
        rmodel = router_mode.model_for(port)
        params = {"model": rmodel} if rmodel else None
        out = {
            "ready": True, "port": port,
            "active_slots": 0, "total_slots": 0,
            "kv_used_tokens": 0, "kv_total_tokens": 0, "kv_pct": 0.0,
            "tok_s": round(self.last_tok_s, 1),
            "prompt_s": round(self.last_prompt_s, 1),
            "requests_processing": 0, "requests_deferred": 0,
            "tokens_predicted_total": 0, "tokens_prompted_total": 0,
            "metric_keys": list(_METRIC_KEYS.get(port, [])),
            "slots": [],
        }
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/slots", headers=headers, params=params, timeout=1.2)
            if r.status_code == 200 and isinstance(r.json(), list):
                slots = r.json()
                out["total_slots"] = len(slots)
                used_tok = 0
                tot_tok = 0
                slim = []
                for s in slots:
                    proc = bool(s.get("is_processing") or s.get("state", 0) != 0)
                    if proc:
                        out["active_slots"] += 1
                    n_ctx = int(s.get("n_ctx") or 0)
                    # Different llama.cpp builds report KV position in n_past or next_token[0].n_decoded
                    nt = s.get("next_token")
                    if isinstance(nt, list) and nt:
                        nt = nt[0]
                    n_past = int(s.get("n_past") or (nt.get("n_decoded", 0) if isinstance(nt, dict) else 0) or 0)
                    used_tok += max(0, n_past)
                    tot_tok += max(0, n_ctx)
                    slim.append({
                        "id": s.get("id", 0),
                        "busy": proc,
                        "n_ctx": n_ctx,
                        "n_past": max(0, n_past),
                    })
                out["slots"] = slim
                out["kv_used_tokens"] = used_tok
                out["kv_total_tokens"] = tot_tok
                if tot_tok > 0:
                    out["kv_pct"] = round(100.0 * used_tok / tot_tok, 1)
        except Exception:
            pass
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/metrics", headers=headers, params=params, timeout=1.2)
            if r.status_code == 200:
                seen = set()
                for ln in r.text.splitlines():
                    if ln.startswith("#") or not ln.strip():
                        continue
                    parts = ln.split()
                    if len(parts) < 2:
                        continue
                    k, v = parts[0], parts[-1]
                    try:
                        fv = float(v)
                    except ValueError:
                        continue
                    if k.startswith("llama") or "token" in k:
                        seen.add(k)
                    tok_total = _METRIC_TOK_TOTAL_RE.match(k)
                    if "predicted_seconds_total" in k or k.endswith("predicted_tokens_seconds"):
                        if fv > 0:
                            out["tok_s"] = round(fv, 1)
                            self.last_tok_s = fv
                    elif "prompted_seconds_total" in k or "prompt_tokens_seconds" in k:
                        if fv > 0:
                            out["prompt_s"] = round(fv, 1)
                            self.last_prompt_s = fv
                    elif tok_total:
                        if tok_total.group(1) == "predicted":
                            out["tokens_predicted_total"] = int(fv)
                        else:
                            out["tokens_prompted_total"] = int(fv)
                    elif "kv_cache_usage_ratio" in k:
                        out["kv_pct"] = max(out["kv_pct"], round(fv * 100.0, 1))
                    elif "requests_processing" in k:
                        out["requests_processing"] = int(fv)
                    elif "requests_deferred" in k:
                        out["requests_deferred"] = int(fv)
                if seen:
                    _METRIC_KEYS[port] = sorted(seen)[:80]
                out["metric_keys"] = _METRIC_KEYS.get(port, [])
        except Exception:
            pass
        if out["active_slots"] > 0 or out["requests_processing"] > 0:
            self.touch()
        out["running"] = True
        out["gen_tps"] = out["tok_s"]
        out["prompt_tps"] = out["prompt_s"]
        out["kv_used"] = out["kv_used_tokens"]
        out["kv_max"] = out["kv_total_tokens"]
        out["slots_busy"] = out["active_slots"]
        out["slots_total"] = out["total_slots"]
        return out

    def status(self):
        i = self.info
        idle_min = int(CFG.get("idle_unload_min", 0) or 0)
        if i:
            pid = i.get("pid")
            alive = (self.proc and self.proc.poll() is None) or _pid_alive(pid)
            if alive:
                idle_sec = int(max(0, time.time() - self.last_active))
                return router_mode.annotate_status(i, {
                    "running": True, "pid": pid, "alias": i.get("alias"), "model": i.get("model"),
                    "port": i.get("port"), "preset": i.get("preset"), "ctx": i.get("ctx"),
                    "host": i.get("host") or _host_from_cmd(i.get("cmd", "")),
                    "configured_host": model_server_host(),
                    "cmd": i.get("cmd", ""),
                    "uptime": int(time.time() - i.get("started_at", time.time())),
                    "idle_sec": idle_sec,
                    "idle_unload_in": max(0, idle_min * 60 - idle_sec) if idle_min > 0 else None,
                    "idle_unload_min": idle_min,
                    "idle_remaining_s": max(0, idle_min * 60 - idle_sec) if idle_min > 0 else None,
                    "ready": self._health(i["port"], timeout=1.0), "adopted": i.get("adopted", False),
                })
            self.log("server pid %s exited" % pid)
            self._record_exit(i)
            self.info = {}
            STATE_PATH.unlink(missing_ok=True)
            i = {}
        # Nothing tracked: reflect any llama-server actually running on this host.
        for cand in self._discover_running():
            if self._health(cand["port"], timeout=1.0):
                self.proc = None
                self.info = {"pid": cand["pid"], "port": cand["port"],
                             "alias": cand["alias"], "model": cand["model"],
                             "preset": cand["preset"], "host": cand.get("host", "127.0.0.1"),
                             "started_at": cand["started_at"],
                             "adopted": True}
                if cand.get("external"):
                    # Started outside the panel from another build: only an explicit Stop
                    # ends it (the idle watchdog leaves it alone).
                    self.info["external"] = True
                if cand.get("unit"):
                    self.info["unit"], self.info["user_unit"] = cand["unit"], cand["user_unit"]
                if cand.get("argv"):
                    self.info["cmd"] = _redact_cmd(shlex.join(cand["argv"]))
                    self._remember_deduced(cand)
                self.last_active = time.time()
                self._save_state()
                self.log("adopted running server pid=%s port=%s model=%s (discovered)"
                         % (cand["pid"], cand["port"], cand["alias"]))
                i = self.info
                break
        if not i:
            out = {"running": False, "configured_host": model_server_host()}
            if self.last_exit:
                out["last_exit"] = self.last_exit
            return out
        idle_sec = int(max(0, time.time() - self.last_active))
        return router_mode.annotate_status(i, {
            "running": True, "pid": i.get("pid"), "alias": i.get("alias"), "model": i.get("model"),
            "port": i.get("port"), "preset": i.get("preset"), "ctx": i.get("ctx"),
            "host": i.get("host") or _host_from_cmd(i.get("cmd", "")),
            "configured_host": model_server_host(),
            "cmd": i.get("cmd", ""),
            "uptime": int(time.time() - i.get("started_at", time.time())),
            "idle_sec": idle_sec,
            "idle_unload_in": max(0, idle_min * 60 - idle_sec) if idle_min > 0 else None,
            "idle_unload_min": idle_min,
            "idle_remaining_s": max(0, idle_min * 60 - idle_sec) if idle_min > 0 else None,
            "ready": self._health(i["port"], timeout=1.0), "adopted": i.get("adopted", False),
        })

    def build_args(self, model: str, preset: str = "auto", extra_args: str = "",
                   ctx: int | None = None, ngl: int | None = None, threads: int | None = None,
                   fa: str = "auto", ctk: str = "", ctv: str = "", parallel: int | None = None,
                   batch: int | None = None, ubatch: int | None = None,
                   ncmoe: int | None = None, mlock: bool = False, no_mmap: bool = False,
                   draft: str = "", draft_max: int = 16, draft_min: int = 0,
                   ot: str = "", tensor_split: str = "", tbatch: int | None = None,
                   keep: int | None = None, jinja: str = "on",
                   port: int | None = None, host: str | None = None, knobs: dict | None = None, rpc: str | bool = ""):
        mp = Path(model)
        meta = next((m for m in scan_models()["models"] if m["path"] == model), None)
        igpu = preset.startswith("igpu")
        dev = None
        if igpu:
            dev, free_mib = igpu_device()
            if not dev:
                raise HTTPException(400, "iGPU (AMD 780M) not found via llama-server --list-devices — Vulkan backend missing?")
            if free_mib and mp.stat().st_size + 4*1024*1024*1024 > free_mib*1024*1024:
                raise HTTPException(400,
                    f"model ({human_size(mp.stat().st_size)}) does not fully fit in iGPU memory "
                    f"({free_mib} MiB free, KV needs headroom) — use a dGPU preset instead")
        if preset in ("auto", ""):
            preset = "moe-split" if (meta and meta["moe"]) else ("vision" if (meta and meta["vl"] and find_mmproj(model)) else "dense-gpu")

        preset_defaults = {
            "dense-gpu": {"ngl": 99, "t": 8, "ot": None},
            "moe-split": {"ngl": 99, "t": 16, "ot": ".ffn_.*_exps.=CPU"},
            "vision":    {"ngl": 12, "t": 8, "ot": None},
            "cpu-only":  {"ngl": 0,  "t": max(4, (os.cpu_count() or 8)), "ot": None},
        }
        if igpu:
            preset_defaults["igpu-full"] = {"ngl": 99, "t": 8, "ot": None, "dev": dev}
            preset_defaults["igpu-vision"] = {"ngl": 99, "t": 8, "ot": None, "dev": dev}
        if preset not in preset_defaults:
            raise HTTPException(400, f"unknown preset {preset}")
        pd = preset_defaults[preset]
        eff_ctx = int(ctx or CFG.get("ctx", 8192) or 8192)
        eff_ngl = pd["ngl"] if ngl is None else int(ngl)
        # The UI's -t field is labelled "0 = auto", so 0 means "use the preset default".
        eff_t = int(threads) if threads else pd["t"]

        binary = CFG.get("server_binary", BIN)
        caps = bin_caps(binary)
        eff_host = _normalize_model_host(host) if host is not None else model_server_host()

        args = [binary, "-m", model, "--host", eff_host,
                "-c", str(eff_ctx), "--alias", mp.stem,
                "-ngl", str(eff_ngl), "-t", str(eff_t)]
        if jinja in ("on", "auto") and caps.get("jinja"):
            args += ["--jinja"]
        if pd.get("dev"):
            args += ["--device", pd["dev"]]
        # -ot: an explicit override wins over the preset default; the preset's own expert
        # split stays in play only when the user left the field blank and isn't using ncmoe.
        ot_val = [t for t in re.split(r"\s+", (ot or "").strip()) if t]
        if ot_val and caps.get("ot"):
            args += ["-ot"] + ot_val
        elif pd.get("ot") and not (ncmoe and ncmoe > 0) and caps.get("ot"):
            args += ["-ot", pd["ot"]]
        if ncmoe and int(ncmoe) > 0 and caps.get("ncmoe"):
            args += ["--n-cpu-moe", str(int(ncmoe))]
        if fa and fa in ("on", "off"):
            if caps.get("fa_value"):
                args += ["-fa", fa]
            elif fa == "on":
                args += ["-fa"]
        if ctk and ctk != "f16" and caps.get("ctk"):
            args += ["-ctk", ctk]
        if ctv and ctv != "f16" and caps.get("ctk"):
            args += ["-ctv", ctv]
        if parallel and int(parallel) > 1 and caps.get("parallel"):
            args += ["--parallel", str(int(parallel))]
        if batch and int(batch) > 0:
            args += ["-b", str(int(batch))]
        if ubatch and int(ubatch) > 0:
            args += ["-ub", str(int(ubatch))]
        # llama.cpp takes these as repeatable/positional argv values, so "0 1" or "0,1"
        # must be split into separate args rather than passed as one string.
        ts_vals = [t for t in re.split(r"[,\s]+", tensor_split.strip()) if t] if tensor_split else []
        if ts_vals and caps.get("tensor_split"):
            args += ["--tensor-split"] + ts_vals
        if tbatch and int(tbatch) > 0 and caps.get("tbatch"):
            args += ["--threads-batch", str(int(tbatch))]
        if keep and int(keep) > 0 and caps.get("keep"):
            args += ["--keep", str(int(keep))]
        if mlock and caps.get("mlock"):
            args += ["--mlock"]
        if no_mmap and caps.get("no_mmap"):
            args += ["--no-mmap"]
        if caps.get("metrics"):
            args += ["--metrics"]
        # Speculative decoding: an MTP shared-expert or classic draft file beside the weights.
        # Only emitted when the binary actually advertises a draft flag (--model-draft or the
        # newer --spec-type), so an old build never gets a flag it rejects.
        if draft and draft.strip():
            dp = Path(draft.strip()).expanduser()
            if not dp.exists():
                raise HTTPException(400, f"draft model not found: {dp}")
            if caps.get("draft"):
                args += ["--model-draft", str(dp)]
                if caps.get("spec_draft_n_max"):
                    args += ["--spec-draft-n-max", str(max(1, int(draft_max)))]
                    if caps.get("spec_draft_n_min"):
                        args += ["--spec-draft-n-min", str(max(0, int(draft_min)))]
                elif caps.get("draft_max"):
                    args += ["--draft-max", str(max(1, int(draft_max))),
                             "--draft-min", str(max(0, int(draft_min)))]
        mm = find_mmproj(model)
        if mm and re.search(r"(^|\s)--no-mmproj(\s|$)", extra_args or "") and preset not in ("vision", "igpu-vision"):
            mm = None   # the profile runs text-only on purpose (e.g. deduced from a unit)
        if preset in ("vision", "igpu-vision") and not mm:
            raise HTTPException(400, "vision preset needs an mmproj file next to the model")
        if mm:
            args += ["--mmproj", mm]
        args += launch_knobs.extra_args({"draft": draft, "knobs": knobs or {}},
                                        launch_knobs.knob_caps(binary, caps))
        if extra_args:
            # quoted values (e.g. a deduced --chat-template-kwargs '{"a": 1}') stay one token
            try:
                args += shlex.split(extra_args)
            except ValueError:
                args += extra_args.split()
        if rpc is True:   # saved profiles / launch_opts keep the checkbox; resolve hosts now
            rpc = remote_engines.rpc_endpoints()
        args += remote_engines.rpc_args(rpc if isinstance(rpc, str) else "", caps)   # EXPERIMENTAL (F4)
        if port is not None:
            args += ["--port", str(port)]
        return args, preset, eff_ctx

    @_engine_locked
    def start(self, model, preset="auto", extra_args="", ctx=None, ngl=None, threads=None,
              fa="auto", ctk="", ctv="", parallel=None, batch=None, ubatch=None,
              ncmoe=None, mlock=False, no_mmap=False, draft="", draft_max=16, draft_min=0,
              ot="", tensor_split="", tbatch=None, keep=None, jinja="on", save_profile=True,
              knobs=None, router=False, rpc=""):
        opt = globals().get("OPT_AGENT")
        if opt is not None and getattr(opt, "thermal_lockout", False):
            raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
        if router:   # F3: llama-server --models-preset instead of -m
            return self._start_router(model, save_profile, dict(
                preset=preset, extra_args=extra_args, ctx=ctx, ngl=ngl, threads=threads, fa=fa,
                ctk=ctk, ctv=ctv, parallel=parallel, batch=batch, ubatch=ubatch, ncmoe=ncmoe,
                mlock=mlock, no_mmap=no_mmap, draft=draft, draft_max=draft_max,
                draft_min=draft_min, ot=ot, tensor_split=tensor_split, tbatch=tbatch, keep=keep,
                jinja=jinja, knobs=knobs))
        if preset not in ("cpu-only",) and not str(preset).startswith("igpu"):
            busy = _gpu_busy("llama")
            if busy:
                raise HTTPException(409, f"Stop {busy} first — this model needs its GPU VRAM.")
        if self.status()["running"]:
            self.stop()
        if self.proc is not None and self.proc.poll() is None:
            _stop_popen(self.proc)   # never orphan a child the panel still owns
        self.proc = None
        mp = Path(model)
        if not mp.exists():
            raise HTTPException(404, f"model not found: {model}")
        base_port = int(CFG.get("port_base", 8830) or 8830)
        ports = list(range(base_port, base_port + 10))
        for port in ports:
            if not self._port_busy(port):
                break
        else:
            raise HTTPException(500, "no free child port")
        args, resolved_preset, eff_ctx = self.build_args(
            model, preset=preset, extra_args=extra_args, ctx=ctx, ngl=ngl, threads=threads,
            fa=fa, ctk=ctk, ctv=ctv, parallel=parallel, batch=batch, ubatch=ubatch,
            ncmoe=ncmoe, mlock=mlock, no_mmap=no_mmap, draft=draft, draft_max=draft_max,
            draft_min=draft_min, ot=ot, tensor_split=tensor_split, tbatch=tbatch, keep=keep,
            jinja=jinja, port=port, knobs=knobs, rpc=rpc,
        )
        if save_profile:
            profs = _read_json(LAUNCH_PROFILES_PATH, {})
            profs[model] = {
                "preset": preset, "ctx": eff_ctx, "ngl": ngl, "threads": threads,
                "fa": fa, "ctk": ctk, "ctv": ctv, "parallel": parallel,
                "batch": batch, "ubatch": ubatch, "ncmoe": ncmoe,
                "mlock": mlock, "no_mmap": no_mmap, "extra_args": extra_args,
                "draft": draft, "draft_max": draft_max, "draft_min": draft_min,
                "ot": ot, "tensor_split": tensor_split, "tbatch": tbatch, "keep": keep,
                "jinja": jinja, "knobs": knobs or {}, "rpc": bool(rpc),
                "updated_at": time.time(),
            }
            _write_json(LAUNCH_PROFILES_PATH, profs)
        # Track recent launches in model-meta
        mmeta = _read_json(MODEL_META_PATH, {"pins": [], "recents": {}})
        mmeta.setdefault("recents", {})[model] = time.time()
        _write_json(MODEL_META_PATH, mmeta)

        cmd_str = shlex.join(args)
        self.log("starting: " + cmd_str)
        log_fh = _open_engine_log(LLAMA_LOG_PATH)
        try:
            self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log_fh,
                                         stderr=subprocess.STDOUT, start_new_session=True)
        except FileNotFoundError:
            raise HTTPException(503, f"llama-server binary not found at {args[0]} — check Settings")
        finally:
            log_fh.close()
        self.last_exit = None
        self._idle_tok = None
        self.last_active = time.time()
        self.last_tok_s = 0.0
        self.last_prompt_s = 0.0
        self._start_follower(LLAMA_LOG_PATH, 0, self.proc, self.proc.pid)
        eff_host = _host_from_cmd(cmd_str)
        launch_opts = {
            "preset": preset, "extra_args": extra_args, "ctx": eff_ctx, "ngl": ngl,
            "threads": threads, "fa": fa, "ctk": ctk, "ctv": ctv, "parallel": parallel,
            "batch": batch, "ubatch": ubatch, "ncmoe": ncmoe, "mlock": mlock,
            "no_mmap": no_mmap, "draft": draft, "draft_max": draft_max,
            "draft_min": draft_min, "ot": ot, "tensor_split": tensor_split,
            "tbatch": tbatch, "keep": keep, "jinja": jinja, "knobs": knobs or {},
            "rpc": bool(rpc),
        }
        self.info = {"pid": self.proc.pid, "port": port, "alias": mp.stem, "model": model,
                     "preset": resolved_preset, "ctx": eff_ctx, "host": eff_host,
                     "cmd": _redact_cmd(cmd_str), "launch_opts": launch_opts,
                     "log": str(LLAMA_LOG_PATH),
                     "started_at": time.time(), "adopted": False}
        self._save_state()
        return self.status()

    @_engine_locked
    def _start_router(self, model: str = "", save_profile: bool = True, opts: dict | None = None):
        """Router mode launch (F3): same lock, GPU and thermal guards as start(); `model`, if
        given, gets its profile saved and load-on-startup in the generated preset."""
        opt = globals().get("OPT_AGENT")
        if opt is not None and getattr(opt, "thermal_lockout", False):
            raise HTTPException(409, "thermal lockout active: wait for the thermal guard to return to normal")
        busy = _gpu_busy("llama")
        if busy:
            raise HTTPException(409, f"Stop {busy} first — this model needs its GPU VRAM.")
        if model and not Path(model).exists():
            raise HTTPException(404, f"model not found: {model}")
        if self.status()["running"]:
            self.stop()
        if self.proc is not None and self.proc.poll() is None:
            _stop_popen(self.proc)
        self.proc = None
        if model:
            if save_profile and opts:
                profs = _read_json(LAUNCH_PROFILES_PATH, {})
                profs[model] = {**opts, "updated_at": time.time()}
                _write_json(LAUNCH_PROFILES_PATH, profs)
            mmeta = _read_json(MODEL_META_PATH, {"pins": [], "recents": {}})
            mmeta.setdefault("recents", {})[model] = time.time()
            _write_json(MODEL_META_PATH, mmeta)
        base_port = int(CFG.get("port_base", 8830) or 8830)
        port = next((p for p in range(base_port, base_port + 10) if not self._port_busy(p)), None)
        if port is None:
            raise HTTPException(500, "no free child port")
        binary = CFG.get("server_binary", BIN)
        args = router_mode.prepare_launch(binary, port, model_server_host(), model)
        cmd_str = shlex.join(args)
        self.log("starting router: " + cmd_str)
        log_fh = _open_engine_log(LLAMA_LOG_PATH)
        try:
            self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log_fh,
                                         stderr=subprocess.STDOUT, start_new_session=True)
        except FileNotFoundError:
            raise HTTPException(503, f"llama-server binary not found at {args[0]} — check Settings")
        finally:
            log_fh.close()
        self.last_exit = None
        self._idle_tok = None
        self.last_active = time.time()
        self.last_tok_s = self.last_prompt_s = 0.0
        self._start_follower(LLAMA_LOG_PATH, 0, self.proc, self.proc.pid)
        self.info = {"pid": self.proc.pid, "port": port, "alias": "router", "model": "",
                     "mode": "router", "preset": "router", "ctx": None,
                     "preset_file": str(router_mode.preset_path()),
                     "host": _host_from_cmd(cmd_str), "cmd": _redact_cmd(cmd_str),
                     "log": str(LLAMA_LOG_PATH), "started_at": time.time(), "adopted": False}
        self._save_state()
        return self.status()

    @_engine_locked
    def restart(self):
        if self.info.get("mode") == "router":
            self.stop()
            return {"restarted": True, "status": self.start("", router=True)}
        st = self.status()
        if not st.get("running") or not st.get("model"):
            return {"restarted": False, "reason": "not running"}
        model = st["model"]
        if not Path(model).exists():
            return {"restarted": False, "reason": f"model not found: {model}"}
        opts = dict(self.info.get("launch_opts") or {})
        if not opts:
            profs = _read_json(LAUNCH_PROFILES_PATH, {})
            saved = profs.get(model) or {}
            opts = {k: saved[k] for k in (
                "preset", "extra_args", "ctx", "ngl", "threads", "fa", "ctk", "ctv",
                "parallel", "batch", "ubatch", "ncmoe", "mlock", "no_mmap", "draft",
                "draft_max", "draft_min", "ot", "tensor_split", "tbatch", "keep", "jinja", "knobs", "rpc",
            ) if k in saved}
            if "preset" not in opts and st.get("preset") and st["preset"] != "external":
                opts["preset"] = st["preset"]
        self.stop()
        new_st = self.start(model, save_profile=False, **opts)
        return {"restarted": True, "status": new_st}

    @staticmethod
    def _port_busy(port):
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) == 0

    def _ingest_line(self, line):
        s = _redact_cmd(line.rstrip())
        self.logbuf.append(s)
        # Parse tok/s from llama-server log lines when /metrics isn't scraped yet
        # llama.cpp prints "( 2.00 ms per token, 42.50 tokens per second)"
        m = re.search(r"eval time\s*=.*?[(,]\s*([0-9.]+)\s*tokens per second\)", s)
        if m:
            try:
                v = float(m.group(1))
                if "prompt eval" in s:
                    self.last_prompt_s = v
                else:
                    self.last_tok_s = v
            except ValueError:
                pass

    def _record_exit(self, i: dict):
        """Remember why a tracked server went away (crash during load, OOM, ...) for the UI.
        Panel-initiated stops never land here as a 'last_exit'."""
        pid = i.get("pid")
        if not pid or pid == getattr(self, "_stop_pid", None):
            return
        rc = None
        if self.proc is not None and self.proc.pid == pid:
            rc = self.proc.returncode
        if pid in _REAPED:
            rc = _REAPED[pid] if _REAPED[pid] is not None else rc
        lp = i.get("log")
        lines = _tail_file_lines(Path(lp), 200) if lp and Path(lp).exists() else list(self.logbuf)
        self.last_exit = {"rc": rc, "ts": time.time(), "model": i.get("model") or "",
                          "tail": _exit_tail(lines)}

    @_engine_locked
    def stop(self):
        i = self.info
        if not i:
            return {"stopped": False}
        pid = i.get("pid")
        self._stop_pid = pid
        self.last_exit = None
        if self.proc is not None and pid == self.proc.pid:
            _stop_popen(self.proc)
        if i.get("unit") and i.get("user_unit") and pid and _pid_alive(pid):
            # a systemd user unit's server: stop the unit, so systemd agrees it is stopped
            try:
                subprocess.run(["systemctl", "--user", "stop", i["unit"]], stdin=subprocess.DEVNULL,
                               capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                pass
        if pid and _pid_alive(pid):
            try: os.kill(pid, signal.SIGTERM)
            except ProcessLookupError: pass
            except PermissionError:
                # Adopted server owned by another user: stop tracking it rather than
                # failing the request, so the panel never believes it owns the process.
                self.log(f"pid {pid} is owned by another user — cannot signal it")
                self.proc, self.info = None, {}
                STATE_PATH.unlink(missing_ok=True)
                raise HTTPException(403, f"pid {pid} is owned by another user; stop it outside the panel")
            for _ in range(50):
                if not _pid_alive(pid): break
                time.sleep(0.1)
            else:
                try: os.kill(pid, signal.SIGKILL)
                except ProcessLookupError: pass
                except PermissionError:
                    self.log(f"pid {pid} survived SIGTERM and cannot be SIGKILLed (foreign owner)")
            _reap(pid)
        self.log(f"stopped {i.get('alias')} (pid {pid})")
        self.proc, self.info = None, {}
        self.last_exit = None
        STATE_PATH.unlink(missing_ok=True)
        return {"stopped": True}

    def _save_state(self):
        st = dict(self.info)
        if st.get("pid") and "boot_id" not in st:
            st.update(_proc_identity(st["pid"], os.path.basename(str(CFG.get("server_binary") or BIN))))
            if st.get("starttime"):
                self.info.update({k: st[k] for k in ("boot_id", "starttime", "cmd_marker")})
            else:   # no /proc: nothing to verify against later
                for k in ("boot_id", "starttime", "cmd_marker"):
                    st.pop(k, None)
        _atomic_write(STATE_PATH, json.dumps(st))

MGR = ServerManager()
