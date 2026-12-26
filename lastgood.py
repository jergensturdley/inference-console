"""Last-good launch configs per model x build, A/B compare, and the post-upgrade
regression check for the Inference Console.

LAST-GOOD. When a benchmark of the panel's llama-server (or Avalon) succeeds while the
engine is up, ready and has not crashed or logged an OOM, the launch is recorded as the
last-good config for (engine, model, build). The build id comes from the server's
GET /props `build_info` (upstream: "b<number>-<commit>") or the binary's --version
(bin_caps(), cached per binary mtime), normalised to "b<number>-<commit>". Stored with
_atomic_write in APP_DIR/lastgood.json.

A/B COMPARE. Two configs (launch profile, last-good entry, optimizer checkpoint or the
current launch) each get launched on the same llama-server and benchmarked `runs` times
(first run warmed up, each run with a ~2048-token prefill probe). Per metric the job
reports median, min/max and a within-noise marker when the two ranges overlap. The
original engine state is restored at the end (optimizer checkpoint for config files,
then the exact original launch options).

REGRESSION CHECK. When the llama-server build id changes (checked at startup and after
an engine setup job), and CFG["lastgood"]["auto_regress_check"] is on, the panel OFFERS
(a toast plus a notification; never automatic) to re-bench the last-good configs of the
three most recently used models on the new build. A drop over 10% in decode or prefill
tok/s is flagged and sent as a "regression" notification.

The module is bound to the panel with bind(panel_module); every panel object is read
through that reference at call time, so tests can monkeypatch the panel.
"""
from __future__ import annotations

import copy
import json
import re
import statistics
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

import notify

P: Any = None
LOCK = threading.RLock()
_TL = threading.local()            # _TL.suppress: a job's own benches don't record last-good

CFG_DEFAULTS = {"auto_regress_check": True}
REGRESS_DROP_PCT = 10.0
REGRESS_MODELS = 3
READY_TIMEOUT_S = 600.0
POLL_S = 1.0
WATCH_EVERY_S = 5.0
STARTUP_DELAY_S = 5.0
_OOM_RE = re.compile(r"out of memory|\bOOM\b|failed to allocate|cudaMalloc failed|"
                     r"ErrorOutOfDeviceMemory|hipErrorOutOfMemory|unable to allocate", re.I)
LAUNCH_KEYS = ("preset", "extra_args", "ctx", "ngl", "threads", "fa", "ctk", "ctv", "parallel",
               "batch", "ubatch", "ncmoe", "mlock", "no_mmap", "draft", "draft_max", "draft_min",
               "ot", "tensor_split", "tbatch", "keep", "jinja", "knobs", "rpc")
METRICS = [  # key, label, higher_is_better
    ("decode_tps", "Decode tok/s", True),
    ("prefill_tps", "Prefill tok/s", True),
    ("ttft_ms", "TTFT ms", False),
    ("vram_peak_mb", "VRAM peak MB", False),
    ("draft_accept", "Draft acceptance", True),
]


def bind(panel_module):
    global P
    P = panel_module


# ---------------------------------------------------------------- config & storage
def cfg() -> dict:
    raw = P.CFG.get("lastgood")
    out = dict(CFG_DEFAULTS)
    if isinstance(raw, dict):
        out.update({k: raw[k] for k in CFG_DEFAULTS if k in raw})
    return out


def store_path() -> Path:
    return Path(P.APP_DIR) / "lastgood.json"


def _load() -> dict:
    d = P._read_json(store_path(), {})
    if not isinstance(d, dict):
        d = {}
    if not isinstance(d.get("entries"), dict):
        d["entries"] = {}
    if not isinstance(d.get("builds"), dict):
        d["builds"] = {}
    d.setdefault("offer", None)
    d.setdefault("last_regress", None)
    return d


def _save(d: dict):
    P._atomic_write(store_path(), json.dumps(d, indent=1))


# ---------------------------------------------------------------- build ids
_PROPS_RE = re.compile(r"\bb?(\d{2,7})-([0-9a-f]{6,40})\b", re.I)
_VER_RE = re.compile(r"(\d{2,7})\s*\(([0-9a-f]{6,40})\)", re.I)


def norm_build(s: str) -> str:
    """'b4567-abc1234' (from /props) and 'version: 4567 (abc1234)' (from --version) are the
    same build; both normalise to 'b4567-abc1234'."""
    s = str(s or "").strip()
    if not s:
        return ""
    m = _PROPS_RE.search(s) or _VER_RE.search(s)
    if m:
        return f"b{int(m.group(1))}-{m.group(2).lower()[:7]}"
    return s[:64]


def binary_build_id(engine: str = "llama") -> str:
    binary = P.AVALON_BIN if engine == "avalon" else (P.CFG.get("server_binary") or P.BIN)
    try:
        caps = P.bin_caps(binary) or {}
    except Exception:
        return ""
    return norm_build(caps.get("version") or "")


def server_build_id(port, key: str = "") -> str:
    try:
        hdr = {"Authorization": f"Bearer {key}"} if key else {}
        r = httpx.get(f"http://127.0.0.1:{port}/props", headers=hdr, timeout=2.0)
        if r.status_code == 200:
            return norm_build((r.json() or {}).get("build_info") or "")
    except Exception:
        pass
    return ""


def build_id(engine: str = "llama", port=None, key: str = "") -> str:
    return (server_build_id(port, key) if port else "") or binary_build_id(engine) or "unknown"


# ---------------------------------------------------------------- entries
def _key(engine: str, model: str, build: str) -> str:
    return f"{engine}|{model}|{build}"


def _bench_summary(b: dict) -> dict:
    out = {k: b.get(k) for k in ("tok_s", "prompt_s", "ttft_ms", "prefill_long_tps", "vram_mb",
                                 "runs", "id", "draft_accept") if b.get(k) is not None}
    return out


def record(engine: str, model: str, build: str, args: str, profile: dict, bench: dict) -> dict:
    e = {"engine": engine, "model": model, "build_id": build or "unknown", "args": args,
         "profile": profile, "bench": _bench_summary(bench), "ts": time.time()}
    e["key"] = _key(engine, model, e["build_id"])
    with LOCK:
        d = _load()
        d["entries"][e["key"]] = e
        _save(d)
    return e


def entries() -> list[dict]:
    return sorted(_load()["entries"].values(), key=lambda e: -float(e.get("ts") or 0))


def latest_for(model: str, engine: str = "llama", build: str | None = None) -> dict | None:
    """Same-build entry first, else the most recent entry for the model on any build."""
    es = [e for e in entries() if e.get("model") == model and e.get("engine") == engine]
    if build:
        same = [e for e in es if e.get("build_id") == build]
        if same:
            return same[0]
    return es[0] if es else None


def delete(model: str, build: str | None = None, engine: str | None = None) -> int:
    with LOCK:
        d = _load()
        drop = [k for k, e in d["entries"].items() if e.get("model") == model
                and (build is None or e.get("build_id") == build)
                and (engine is None or e.get("engine") == engine)]
        for k in drop:
            d["entries"].pop(k, None)
        _save(d)
    return len(drop)


def _oom_in_log(lines) -> bool:
    return any(_OOM_RE.search(str(ln)) for ln in list(lines)[-300:])


def on_bench(entry: dict) -> dict | None:
    """Hook called by /api/benchmarks/run after a successful benchmark. Never raises."""
    if getattr(_TL, "suppress", False):
        return None
    try:
        eng = (entry.get("engine") or "").lower()
        src = entry.get("source") or ""
        if eng == "llama" or (not eng and src == "panel"):
            st = P.MGR.status()
            if not (st.get("running") and st.get("ready")) or P.MGR.last_exit:
                return None
            model = st.get("model") or ""
            if not model or (entry.get("model_path") and entry["model_path"] != model):
                return None
            opts = dict((P.MGR.info or {}).get("launch_opts") or {})
            if not opts:            # adopted server: its launch options are unknown
                return None
            if _oom_in_log(P.MGR.logbuf):
                return None
            return record("llama", model, build_id("llama", st.get("port")),
                          st.get("cmd") or "", opts, entry)
        if eng == "avalon" or (not eng and src == "avalon"):
            st = P.SMGR.status()
            if not (st.get("running") and st.get("state") == "ready") or P.SMGR.last_exit:
                return None
            prof = st.get("profile")
            if not prof or _oom_in_log(P.SMGR.logbuf):
                return None
            tune = copy.deepcopy((P.CFG.get("avalon_tune") or {}).get(prof))
            model = str(P._avalon_target().get("model") or st.get("model") or "")
            if not model:
                return None
            key = P.CFG.get("avalon_api_key", "")
            return record("avalon", model, build_id("avalon", P.AVALON_PORT, key),
                          st.get("cmd") or "", {"profile": prof, "tune": tune}, entry)
    except Exception as e:
        try:
            P.MGR.log(f"last-good: record failed: {e}")
        except Exception:
            pass
    return None


# ---------------------------------------------------------------- launching
def _check_lockout():
    if getattr(P.OPT_AGENT, "thermal_lockout", False):
        raise HTTPException(409, "thermal lockout active: launches are refused until the guard returns to normal")


def start_kwargs(opts: dict) -> dict:
    return {k: opts[k] for k in LAUNCH_KEYS if k in opts and opts[k] is not None}


def launch_entry(e: dict) -> dict:
    """Relaunch a last-good entry through the panel's normal launch path."""
    _check_lockout()
    if e.get("engine") == "avalon":
        prof = (e.get("profile") or {}).get("profile")
        return P.SMGR.start(prof, (e.get("profile") or {}).get("tune"))
    model = e.get("model") or ""
    if not Path(model).exists():
        raise HTTPException(404, f"model not found: {model}")
    body = P.StartBody(model=model, **start_kwargs(e.get("profile") or {}))
    return P.api_start(body)


# ---------------------------------------------------------------- jobs (A/B + regress)
JOB: dict = {"state": "idle"}
_CANCEL = threading.Event()


class JobCancelled(Exception):
    pass


def job_status() -> dict:
    with LOCK:
        j = copy.deepcopy(JOB)
    j["running"] = j.get("state") == "running"
    return j


def _jlog(msg: str):
    with LOCK:
        JOB.setdefault("log", []).append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        del JOB["log"][:-200]
    try:
        P.MGR.log(f"[{JOB.get('kind')}] {msg}")
    except Exception:
        pass


def _stage(s: str):
    with LOCK:
        JOB["stage"] = s
    _jlog(s)


def _check_cancel():
    if _CANCEL.is_set():
        raise JobCancelled("cancelled")


def _preflight():
    _check_lockout()
    try:
        if (P.OPT_AGENT.tune_status() or {}).get("running"):
            raise HTTPException(409, "an auto-tune session is running: wait for it or stop it first")
    except HTTPException:
        raise
    except Exception:
        pass
    try:
        if (P.EVAL.progress() or {}).get("running"):
            raise HTTPException(409, "an eval run is in progress: wait for it or cancel it first")
    except HTTPException:
        raise
    except Exception:
        pass


def start_job(kind: str, fn, *args) -> dict:
    with LOCK:
        if JOB.get("state") == "running":
            raise HTTPException(409, f"a {JOB.get('kind')} job is already running")
        _preflight()
        _CANCEL.clear()
        JOB.clear()
        JOB.update(id=uuid.uuid4().hex[:10], kind=kind, state="running", stage="starting",
                   started=time.time(), finished=None, log=[], result=None, error="")
        th = threading.Thread(target=_job_wrap, args=(fn,) + args, daemon=True, name=f"f5-{kind}")
    th.start()
    return job_status()


def _job_wrap(fn, *args):
    state, err = "done", ""
    try:
        fn(*args)
    except JobCancelled:
        state = "cancelled"
    except HTTPException as e:
        state, err = "failed", str(e.detail)
    except Exception as e:
        state, err = "failed", f"{type(e).__name__}: {e}"
    with LOCK:
        JOB.update(state=state, error=err, finished=time.time(), stage=state)
    _jlog(f"job {state}" + (f": {err}" if err else ""))


def cancel_job() -> dict:
    with LOCK:
        running = JOB.get("state") == "running"
        if running:
            _CANCEL.set()
            JOB["cancel_requested"] = True
    return {"ok": running, "cancel_requested": running}


# --- engine helpers used by the jobs
def _capture_original() -> dict:
    st = P.MGR.status()
    orig = {"running": bool(st.get("running")), "model": st.get("model"),
            "opts": dict((P.MGR.info or {}).get("launch_opts") or {}), "cp_id": None,
            "router": (P.MGR.info or {}).get("mode") == "router"}
    if orig["running"] and not orig["opts"]:
        profs = P._read_json(P.LAUNCH_PROFILES_PATH, {})
        orig["opts"] = start_kwargs(profs.get(orig["model"]) or {})
        if st.get("preset") and st["preset"] != "external":
            orig["opts"].setdefault("preset", st["preset"])
    try:
        cp = P.OPT_AGENT.capture_checkpoint(engine="llama", label=f"Before {JOB.get('kind')} job",
                                            reason="last-good A/B or regression check")
        orig["cp_id"] = (cp or {}).get("id")
    except Exception as e:
        _jlog(f"checkpoint capture failed ({e}); restoring from the recorded launch options only")
    return orig


def _restore(orig: dict) -> dict:
    out: dict = {"checkpoint": orig.get("cp_id")}
    if orig.get("cp_id"):
        try:
            P.OPT_AGENT.restore_checkpoint(orig["cp_id"], relaunch=False)
        except Exception as e:
            out["checkpoint_error"] = str(e)[:200]
    try:
        if orig.get("running") and (orig.get("model") or orig.get("router")):
            if getattr(P.OPT_AGENT, "thermal_lockout", False):
                P.MGR.stop()
                out["relaunched"] = False
                out["error"] = "thermal lockout: original config not relaunched"
            elif orig.get("router"):   # F3 router: relaunch it, not a single model
                P.MGR.start("", router=True)
                out["relaunched"] = True
            else:
                P.MGR.start(orig["model"], save_profile=False, **start_kwargs(orig["opts"]))
                out["relaunched"] = True
        else:
            P.MGR.stop()
            out["relaunched"] = False
    except HTTPException as e:
        out["error"] = str(e.detail)[:200]
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    _jlog("restored original config" + (f" (error: {out['error']})" if out.get("error") else ""))
    return out


def _wait_ready(timeout: float | None = None) -> tuple[bool, str]:
    t0 = time.time()
    timeout = READY_TIMEOUT_S if timeout is None else timeout
    while time.time() - t0 < timeout:
        _check_cancel()
        st = P.MGR.status()
        if not st.get("running"):
            le = P.MGR.last_exit or {}
            tail = "; ".join((le.get("tail") or [])[-2:])
            return False, f"llama-server exited during load (rc {le.get('rc')})" + (f": {tail}" if tail else "")
        if st.get("ready"):
            return True, ""
        time.sleep(POLL_S)
    return False, f"llama-server not ready after {int(timeout)}s"


_SPEC_DRAFT = re.compile(r"^llamacpp:spec_decode_num_draft_tokens_total\b")
_SPEC_ACC = re.compile(r"^llamacpp:spec_decode_num_accepted_tokens_total\b")


def spec_counters(port) -> tuple[float, float] | None:
    """(draft tokens, accepted tokens) counters from /metrics (upstream names
    llamacpp:spec_decode_num_draft_tokens_total / _accepted_tokens_total)."""
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=1.5)
        if r.status_code != 200:
            return None
        drafted = accepted = None
        for ln in r.text.splitlines():
            if ln.startswith("#"):
                continue
            parts = ln.split()
            if len(parts) < 2:
                continue
            if _SPEC_DRAFT.match(parts[0]):
                drafted = float(parts[-1])
            elif _SPEC_ACC.match(parts[0]):
                accepted = float(parts[-1])
        if drafted is None or accepted is None:
            return None
        return drafted, accepted
    except Exception:
        return None


class _VramSampler:
    """Samples GPU used_mb while a benchmark runs, for the peak."""

    def __init__(self, every: float = 0.5):
        self.every, self.peak = every, 0.0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                g = (P.vitals(refresh=True) or {}).get("gpu") or {}
                self.peak = max(self.peak, float(g.get("used_mb") or 0))
            except Exception:
                pass
            self._stop.wait(self.every)

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._th.join(timeout=3)


def summarize(vals) -> dict | None:
    v = [float(x) for x in vals if x is not None]
    if not v:
        return None
    med = statistics.median(v)
    lo, hi = min(v), max(v)
    return {"median": round(med, 3), "min": round(lo, 3), "max": round(hi, 3),
            "spread": round(hi - lo, 3), "spread_pct": round(100 * (hi - lo) / med, 1) if med else None,
            "n": len(v)}


def bench_config(c: dict, runs: int, prefill: int) -> dict:
    """Launch one config, wait for ready, run the panel benchmark `runs` times."""
    res = {"label": c.get("label"), "model": c["model"], "opts": c["opts"], "samples": [],
           "summary": {}, "error": ""}
    _check_lockout()
    _check_cancel()
    _stage(f"launching {c.get('label')}")
    try:
        P.MGR.start(c["model"], save_profile=False, **start_kwargs(c["opts"]))
    except HTTPException as e:
        res["error"] = f"launch refused: {e.detail}"
        return res
    ok, err = _wait_ready()
    if not ok:
        res["error"] = err
        return res
    st = P.MGR.status()
    pid, port = st.get("pid"), st.get("port")
    res["build_id"] = build_id("llama", port)
    for i in range(runs):
        _check_cancel()
        _check_lockout()
        cur = P.MGR.status()
        if not cur.get("running") or cur.get("pid") != pid:
            res["error"] = "engine stopped or was replaced during the run"
            return res
        _stage(f"{c.get('label')}: run {i + 1}/{runs}")
        pre = spec_counters(port)
        _TL.suppress = True
        try:
            with _VramSampler() as vs:
                e = P.api_benchmark_run(P.BenchRunBody(engine="llama", runs=1, warmup=(i == 0),
                                                       prefill_tokens=prefill, max_tokens=160))
        except HTTPException as ex:
            res["error"] = f"benchmark failed: {ex.detail}"
            return res
        finally:
            _TL.suppress = False
        post = spec_counters(port)
        acc = None
        if pre and post and post[0] - pre[0] > 0:
            acc = round((post[1] - pre[1]) / (post[0] - pre[0]), 3)
        res["samples"].append({
            "decode_tps": e.get("tok_s"),
            "prefill_tps": e.get("prefill_long_tps") or e.get("prompt_s"),
            "ttft_ms": e.get("ttft_ms"),
            "vram_peak_mb": max(vs.peak, float(e.get("vram_mb") or 0)) or None,
            "draft_accept": acc,
        })
    after = P.MGR.status()
    if not after.get("running") or after.get("pid") != pid:
        res["error"] = "engine exited after the benchmark"
    elif _oom_in_log(P.MGR.logbuf):
        res["error"] = "out-of-memory reported in the engine log"
    res["summary"] = {k: summarize(s.get(k) for s in res["samples"]) for k, _, _ in METRICS}
    return res


def compare(a: dict, b: dict) -> list[dict]:
    rows = []
    for k, label, higher in METRICS:
        sa, sb = (a.get("summary") or {}).get(k), (b.get("summary") or {}).get(k)
        row = {"metric": k, "label": label, "higher_is_better": higher, "a": sa, "b": sb,
               "within_noise": None, "delta_pct": None, "better": None}
        if sa and sb:
            row["within_noise"] = sa["min"] <= sb["max"] and sb["min"] <= sa["max"]
            if sa["median"]:
                row["delta_pct"] = round(100 * (sb["median"] - sa["median"]) / sa["median"], 1)
            if not row["within_noise"]:
                b_wins = (sb["median"] > sa["median"]) == higher
                row["better"] = "B" if b_wins else "A"
        rows.append(row)
    return rows


# --- config sources
def resolve(spec: dict) -> dict:
    src = (spec or {}).get("source") or ""
    over = spec.get("overrides") if isinstance(spec.get("overrides"), dict) else {}
    if src == "current":
        st = P.MGR.status()
        if not st.get("running") or not st.get("model"):
            raise HTTPException(409, "'current' needs a running llama-server")
        opts = dict((P.MGR.info or {}).get("launch_opts") or {})
        if not opts:
            opts = dict(P._read_json(P.LAUNCH_PROFILES_PATH, {}).get(st["model"]) or {})
        model, label = st["model"], "current"
    elif src == "profile":
        model = spec.get("model") or ""
        opts = dict(P._read_json(P.LAUNCH_PROFILES_PATH, {}).get(model) or {})
        if not opts:
            raise HTTPException(404, f"no saved launch profile for {model}")
        label = "profile " + Path(model).stem
    elif src == "lastgood":
        e = _load()["entries"].get(spec.get("key") or "")
        if not e or e.get("engine") != "llama":
            raise HTTPException(404, "last-good entry not found (A/B supports llama.cpp entries)")
        model, opts = e["model"], dict(e.get("profile") or {})
        label = f"last-good {Path(model).stem} @ {e.get('build_id')}"
    elif src == "checkpoint":
        cp = P.AGENT_STORE.get_checkpoint(spec.get("id") or "")
        if not cp:
            raise HTTPException(404, "checkpoint not found")
        snap = cp.get("snapshot") or {}
        st = snap.get("llama_status") or {}
        model = spec.get("model") or st.get("model") or ""
        if not model:
            raise HTTPException(400, "checkpoint has no llama.cpp model: pass model as well")
        opts = dict((snap.get("launch_profiles") or {}).get(model) or {})
        if st.get("preset") and st.get("preset") != "external":
            opts.setdefault("preset", st["preset"])
        label = f"checkpoint {cp.get('label') or cp.get('id')}"
    elif src == "custom":
        model, opts = spec.get("model") or "", dict(spec.get("opts") or {})
        label = "custom " + Path(model).stem
    else:
        raise HTTPException(400, "source must be current, profile, lastgood, checkpoint or custom")
    if not model or not Path(model).exists():
        raise HTTPException(404, f"model not found: {model}")
    opts = start_kwargs({**opts, **over})
    return {"label": spec.get("label") or label, "model": model, "opts": opts, "source": src}


def sources() -> dict:
    st = P.MGR.status()
    profs = P._read_json(P.LAUNCH_PROFILES_PATH, {})
    cps = []
    try:
        for cp in P.AGENT_STORE.list_checkpoints(limit=20):
            m = ((cp.get("snapshot") or {}).get("llama_status") or {}).get("model")
            if m:
                cps.append({"id": cp.get("id"), "label": cp.get("label"), "model": m, "ts": cp.get("ts")})
    except Exception:
        pass
    return {
        "current": {"running": bool(st.get("running")), "model": st.get("model")},
        "profiles": [{"model": m, "name": Path(m).stem, "opts": start_kwargs(o or {})}
                     for m, o in profs.items() if isinstance(o, dict)],
        "lastgood": [{"key": e["key"], "model": e["model"], "build_id": e.get("build_id"),
                      "label": f"{Path(e['model']).stem} @ {e.get('build_id')}"}
                     for e in entries() if e.get("engine") == "llama"],
        "checkpoints": cps,
    }


def run_ab(a_spec: dict, b_spec: dict, runs: int, prefill: int):
    A, B = resolve(a_spec), resolve(b_spec)
    A["label"] = "A: " + A["label"]
    B["label"] = "B: " + B["label"]
    orig = _capture_original()
    results: list[dict] = []
    try:
        for c in (A, B):
            results.append(bench_config(c, runs, prefill))
            if results[-1]["error"]:
                _jlog(f"{c['label']}: {results[-1]['error']}")
    finally:
        _stage("restoring original config")
        restore = _restore(orig)
        with LOCK:
            JOB["result"] = {"a": results[0] if results else None,
                             "b": results[1] if len(results) > 1 else None,
                             "rows": compare(results[0], results[1]) if len(results) == 2 else [],
                             "runs": runs, "prefill_tokens": prefill, "restore": restore}


# --- regression check
def regress_candidates(new_build: str, n: int = REGRESS_MODELS) -> list[dict]:
    """Last-good llama entries of the n most recently used models (one per model, from a
    build other than new_build)."""
    mmeta = P._read_json(P.MODEL_META_PATH, {"recents": {}})
    recents = sorted((mmeta.get("recents") or {}).items(), key=lambda kv: -float(kv[1] or 0))
    out = []
    for model, _ in recents:
        es = [e for e in entries() if e.get("engine") == "llama" and e.get("model") == model
              and e.get("build_id") != new_build]
        if es and Path(model).exists():
            out.append(es[0])
        if len(out) >= n:
            break
    return out


def check_build_change(reason: str = "") -> dict | None:
    """Compare the llama-server binary's build id with the last one seen; on a change,
    record an offer to re-bench (never runs it). Returns the offer or None."""
    new = binary_build_id("llama")
    if not new:
        return None
    offer = None
    with LOCK:
        d = _load()
        old = d["builds"].get("llama")
        d["builds"]["llama"] = new
        if old and old != new:
            cands = regress_candidates(new)
            if cfg().get("auto_regress_check") and cands:
                offer = {"old": old, "new": new, "ts": time.time(), "reason": reason,
                         "models": [e["model"] for e in cands], "keys": [e["key"] for e in cands]}
                d["offer"] = offer
        _save(d)
    if offer:
        notify.send("regression", f"llama.cpp build changed: {offer['old']} -> {offer['new']}",
                    f"Re-bench the last-good configs of {len(offer['models'])} recent model(s) "
                    "from the Inference Console to check for a regression.")
    return offer


def dismiss_offer():
    with LOCK:
        d = _load()
        d["offer"] = None
        _save(d)


def run_regress(keys: list[str], runs: int, prefill: int):
    d = _load()
    todo = [d["entries"][k] for k in keys if k in d["entries"]]
    if not todo:
        raise HTTPException(404, "no last-good entries to re-bench")
    orig = _capture_original()
    rows = []
    new_build = binary_build_id("llama") or "unknown"
    try:
        for e in todo:
            _check_cancel()
            c = {"label": Path(e["model"]).stem, "model": e["model"], "opts": start_kwargs(e.get("profile") or {})}
            r = bench_config(c, runs, prefill)
            base = e.get("bench") or {}
            row = {"model": e["model"], "old_build": e.get("build_id"), "new_build": r.get("build_id") or new_build,
                   "error": r["error"], "flagged": bool(r["error"]), "metrics": []}
            if not r["error"]:
                for k, bk, label in (("decode_tps", "tok_s", "decode"),
                                     ("prefill_tps", "prefill_long_tps", "prefill")):
                    # a baseline without a long-prefill probe has no comparable prefill figure
                    old = base.get(bk)
                    new = ((r["summary"] or {}).get(k) or {}).get("median")
                    drop = round(100 * (old - new) / old, 1) if old and new is not None else None
                    bad = drop is not None and drop > REGRESS_DROP_PCT
                    row["metrics"].append({"metric": label, "old": old, "new": new, "drop_pct": drop, "flagged": bad})
                    row["flagged"] = row["flagged"] or bad
                if not row["flagged"]:
                    med = {k: ((r["summary"] or {}).get(k) or {}).get("median") for k, _, _ in METRICS}
                    record("llama", e["model"], row["new_build"], e.get("args") or "", e.get("profile") or {},
                           {"tok_s": med["decode_tps"], "prefill_long_tps": med["prefill_tps"],
                            "ttft_ms": med["ttft_ms"], "vram_mb": med["vram_peak_mb"],
                            "draft_accept": med["draft_accept"], "runs": runs})
            rows.append(row)
            with LOCK:
                JOB["result"] = {"rows": list(rows), "runs": runs}
    finally:
        _stage("restoring original config")
        restore = _restore(orig)
        summary = {"ts": time.time(), "build": new_build, "rows": rows, "restore": restore}
        with LOCK:
            JOB["result"] = summary
            dd = _load()
            dd["last_regress"] = summary
            dd["offer"] = None
            _save(dd)
    bad = [r for r in rows if r["flagged"]]
    if bad:
        lines = []
        for r in bad:
            if r["error"]:
                lines.append(f"{Path(r['model']).stem}: {r['error']}")
            else:
                worst = max((m for m in r["metrics"] if m["drop_pct"] is not None),
                            key=lambda m: m["drop_pct"], default=None)
                if worst:
                    lines.append(f"{Path(r['model']).stem}: {worst['metric']} -{worst['drop_pct']}%")
        notify.send("regression", f"Regression on llama.cpp {new_build}", "\n".join(lines))


# ---------------------------------------------------------------- watcher (events)
class Watcher:
    """Polls panel state every few seconds for notification events that have no hook of
    their own (tune/eval end, engine crash, setup job end) and for build changes."""

    def __init__(self):
        self._stop = threading.Event()
        self._th: threading.Thread | None = None
        self.tune_seen: tuple | None = None
        self.eval_running: bool | None = None
        self.eval_run_id = None
        self.exit_ts = {"llama": None, "avalon": None}
        self.setup_state = None

    def start(self):
        if self._th and self._th.is_alive():
            return
        self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True, name="f5-watch")
        self._th.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        if self._stop.wait(STARTUP_DELAY_S):
            return
        try:
            check_build_change("startup")
        except Exception:
            pass
        self.tick(seed=True)
        while not self._stop.wait(WATCH_EVERY_S):
            try:
                self.tick()
            except Exception:
                pass

    def tick(self, seed: bool = False):
        for fn in (self._tune, self._eval, self._crash, self._setup):
            try:
                fn(seed)
            except Exception:
                pass

    def _tune(self, seed):
        ts = P.OPT_AGENT.tune_status() or {}
        s = ts.get("session") or {}
        cur = (s.get("id"), s.get("state"))
        prev, self.tune_seen = self.tune_seen, cur
        if seed or prev is None or cur == prev or not s.get("id"):
            return
        if prev[0] == cur[0] and prev[1] == "running" or prev[0] != cur[0]:
            what = f"{s.get('engine') or 'engine'} / {s.get('goal') or 'tune'}"
            if cur[1] == "done":
                best = s.get("best") or {}
                rep = s.get("report") or {}
                notify.send("tune_done", "Auto-tune finished", ". ".join([rep["headline"], *rep["gains"]]) if rep else
                            f"{what}: winner {best.get('label') or '?'}"
                            + (f" (score {best.get('score')})" if best.get("score") is not None else ""))
            elif cur[1] == "failed":
                notify.send("tune_failed", "Auto-tune failed",
                            f"{what}: {s.get('winner_error') or 'no successful trial'}; rolled back")

    def _eval(self, seed):
        p = P.EVAL.progress() or {}
        running = bool(p.get("running"))
        was, self.eval_running = self.eval_running, running
        if running:
            self.eval_run_id = p.get("run_id")
        if seed or was is None or not (was and not running):
            return
        rid = p.get("run_id") or self.eval_run_id
        row = next((r for r in (P.EVAL.results() or []) if r.get("id") == rid), None) or {}
        verdict = "cancelled" if p.get("cancelled") else ("passed" if row.get("passed") else "failed")
        notify.send("eval_done", f"Eval {verdict}: {row.get('task') or p.get('task') or '?'}",
                    f"model {row.get('model') or '?'} · {row.get('turns', '?')} turn(s) · "
                    f"{int(row.get('seconds') or p.get('elapsed') or 0)}s")

    def _crash(self, seed):
        for eng, mgr in (("llama", P.MGR), ("avalon", P.SMGR)):
            if getattr(mgr, "info", None):
                mgr.status()        # an exit is only noticed (and recorded) by status()
            le = getattr(mgr, "last_exit", None) or {}
            ts = le.get("ts")
            prev, self.exit_ts[eng] = self.exit_ts[eng], ts
            if seed or ts is None or ts == prev:
                continue
            rc = le.get("rc")
            if rc in (None, 0, -15, 143):     # unknown / clean / SIGTERM (a stop, not a crash)
                continue
            name = Path(str(le.get("model") or "")).name or eng
            tail = (le.get("tail") or [""])[-1]
            has_lg = latest_for(le.get("model") or "", eng) is not None
            notify.send("engine_crash", f"{eng} crashed (rc {rc}): {name}",
                        str(tail)[:300] + ("\nA last-good config exists: relaunch it from the panel." if has_lg else ""))

    def _setup(self, seed):
        job = P.SETUP_JOB
        st, name = job.get("state"), str(job.get("name") or "")
        prev, self.setup_state = self.setup_state, st
        if not seed and prev == "running" and st == "done" and name.lower().startswith("llama"):
            check_build_change("engine update")


WATCHER = Watcher()


def install_thermal_hook(guard):
    """Wrap the thermal guard's event log so a level change to >= 2 notifies."""
    if getattr(guard, "_f5_hooked", False):
        return
    orig = guard._log_event

    def hooked(level, action, detail, ok=True):
        orig(level, action, detail, ok)
        try:
            m = re.match(r"Level (\d+) -> (\d+)", str(detail))
            if action == "level" and m and int(m.group(2)) >= 2 and int(m.group(2)) > int(m.group(1)):
                notify.send("thermal_level", f"Thermal guard: level {m.group(2)}", str(detail)[:300])
        except Exception:
            pass

    guard._log_event = hooked
    guard._f5_hooked = True


def install(panel_module):
    """Bind and wire everything that needs no panel edit. Call once at import."""
    bind(panel_module)
    try:
        install_thermal_hook(panel_module.THERMAL_GUARD)
    except Exception:
        pass


# ---------------------------------------------------------------- api
router = APIRouter()


class LastGoodCfgBody(BaseModel):
    auto_regress_check: bool | None = None


class RegressStartBody(BaseModel):
    keys: list[str] | None = None      # default: the pending offer, else the 3 most recent
    runs: int = 3
    prefill_tokens: int = 2048


class ABStartBody(BaseModel):
    a: dict
    b: dict
    runs: int = 3
    prefill_tokens: int = 2048


def _public_entry(e: dict) -> dict:
    return {k: e.get(k) for k in ("key", "engine", "model", "build_id", "args", "profile", "bench", "ts")}


@router.get("/api/lastgood")
def api_lastgood():
    cur = binary_build_id("llama")
    es = entries()
    by_model: dict = {}
    for e in es:
        m = e.get("model")
        if m in by_model:
            continue
        by_model[m] = {"key": e["key"], "engine": e.get("engine"), "build_id": e.get("build_id"),
                       "current_build": e.get("build_id") == cur, "ts": e.get("ts"),
                       "tok_s": (e.get("bench") or {}).get("tok_s")}
    d = _load()
    return {"build_id": cur, "entries": [_public_entry(e) for e in es], "by_model": by_model,
            "offer": d.get("offer"), "last_regress": d.get("last_regress"),
            "job": job_status(), "config": cfg()}


@router.post("/api/lastgood/config")
def api_lastgood_config(b: LastGoodCfgBody):
    cur = P.CFG.get("lastgood") if isinstance(P.CFG.get("lastgood"), dict) else {}
    if b.auto_regress_check is not None:
        cur = {**cur, "auto_regress_check": bool(b.auto_regress_check)}
    P.CFG["lastgood"] = cur
    P._save_config_secure()
    return cfg()


@router.post("/api/lastgood/regress/start")
def api_regress_start(b: RegressStartBody):
    keys = b.keys
    if not keys:
        offer = _load().get("offer") or {}
        keys = offer.get("keys") or [e["key"] for e in regress_candidates(binary_build_id("llama") or "")]
    if not keys:
        raise HTTPException(404, "no last-good configs from an older build to re-bench")
    runs = max(1, min(5, int(b.runs or 3)))
    prefill = max(0, min(8192, int(b.prefill_tokens or 0)))
    return start_job("regress", run_regress, list(keys), runs, prefill)


@router.post("/api/lastgood/regress/dismiss")
def api_regress_dismiss():
    dismiss_offer()
    return {"ok": True}


@router.post("/api/lastgood/check-build")
def api_lastgood_check_build():
    return {"offer": check_build_change("manual"), "build_id": binary_build_id("llama")}


@router.post("/api/lastgood/{model:path}/launch")
def api_lastgood_launch(model: str, engine: str = "llama", build: str = ""):
    e = latest_for(model, engine, build or binary_build_id(engine) or None)
    if not e:
        raise HTTPException(404, f"no last-good config for {model}")
    return {"entry": _public_entry(e), "status": launch_entry(e)}


@router.delete("/api/lastgood/{model:path}")
def api_lastgood_delete(model: str, build: str = "", engine: str = ""):
    n = delete(model, build or None, engine or None)
    if not n:
        raise HTTPException(404, f"no last-good config for {model}")
    return {"deleted": n}


@router.get("/api/abtest/sources")
def api_ab_sources():
    return sources()


@router.post("/api/abtest/start")
def api_ab_start(b: ABStartBody):
    runs = max(1, min(5, int(b.runs or 3)))
    prefill = max(0, min(8192, int(b.prefill_tokens or 0)))
    resolve(b.a)      # validate both sides before the job starts
    resolve(b.b)
    return start_job("ab", run_ab, b.a, b.b, runs, prefill)


@router.get("/api/abtest/status")
def api_ab_status():
    return job_status()


@router.post("/api/abtest/cancel")
def api_ab_cancel():
    return cancel_job()
