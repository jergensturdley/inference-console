"""Vitals, settings, panel ping/restart and the setup (install/build) jobs.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import hashlib, os, platform, re, shlex, shutil, signal, subprocess, sys, tarfile, threading, time, zipfile
from collections import deque
from pathlib import Path

import httpx
from fastapi import HTTPException
from pydantic import BaseModel

from ..routing import RouteTable
from ..config import _save_config_secure, APP_DIR, BIN, CFG, CONFIG_PATH, HOME, PORT
from ..procs import _lan_ip, _normalize_model_host, _redact_cmd, _signal_group, model_server_host
from ..library import _model_cache, bin_caps
from ..engines.avalon import AVALON_BIN
from ..engines.keyhole import keyhole_bin, KEYHOLE_HOME
from ..engines.maya import MAYA
from ..hardware import probe_engine_gpu, vitals
from ..engines.strata import strata_bin, STRATA_INSTALL_CMD
from ..auth import _save_sessions

vitals_router = RouteTable()
router = RouteTable()

@vitals_router.get("/api/vitals")
def api_vitals():
    return vitals()

# ---------------------------------------------------------------- settings api
class SettingsBody(BaseModel):
    model_dirs: list[str] | None = None
    server_binary: str | None = None
    ctx: int | None = None
    port_base: int | None = None
    model_server_host: str | None = None
    idle_unload_min: int | None = None
    vram_reserve_mb: int | None = None
    hf_token: str | None = None
    strata_bin: str | None = None
    strata_alias: str | None = None
    strata_api_key: str | None = None
    agent_llm_provider: str | None = None
    agent_llm_url: str | None = None
    agent_llm_key: str | None = None
    agent_llm_model: str | None = None
    agent_llm_headers: str | None = None
    agent_llm_fallback_local: bool | None = None
    agent_llm_local_min_params_b: float | None = None
    agent_llm_local_min_file_gb: float | None = None

@router.get("/api/settings")
def api_settings_get():
    bin_path = CFG.get("server_binary", BIN)
    caps = bin_caps(bin_path)
    dirs_info = []
    for d in CFG.get("model_dirs", []):
        p = Path(d).expanduser()
        exists = p.is_dir()
        free_gb = None
        if exists:
            try:
                free_gb = round(shutil.disk_usage(str(p)).free / 2**30, 1)
            except Exception:
                pass
        dirs_info.append({"path": d, "exists": exists, "free_gb": free_gb})
    tok = CFG.get("hf_token", "")
    env_tok = bool(os.environ.get("HF_TOKEN"))
    masked = (tok[:4] + "…" + tok[-4:]) if len(tok) >= 8 else ("(from $HF_TOKEN)" if env_tok else "")
    skey = CFG.get("strata_api_key", "")
    skey_masked = (skey[:4] + "…" + skey[-4:]) if len(skey) >= 8 else ""
    akey = CFG.get("agent_llm_key", "")
    akey_masked = (akey[:4] + "…" + akey[-4:]) if len(akey) >= 8 else ""
    sbin = strata_bin()
    return {
        "model_dirs": CFG.get("model_dirs", []),
        "dirs_info": dirs_info,
        "disks": dirs_info,
        "server_binary": bin_path,
        "bin_caps": caps,
        "caps": caps,
        "ctx": int(CFG.get("ctx", 8192) or 8192),
        "port_base": int(CFG.get("port_base", 8830) or 8830),
        "model_server_host": model_server_host(),
        "model_server_lan": model_server_host() == "0.0.0.0",
        "lan_ip": _lan_ip(),
        "idle_unload_min": int(CFG.get("idle_unload_min", 0) or 0),
        "vram_reserve_mb": int(CFG.get("vram_reserve_mb", 512) or 512),
        "hf_token_set": bool(tok) or env_tok,
        "hf_token_masked": masked,
        "hf_token_preview": masked,
        "config_path": str(CONFIG_PATH),
        "strata_bin": CFG.get("strata_bin", ""),
        "strata_bin_resolved": sbin or "",
        "strata_installed": bool(sbin),
        "strata_alias": CFG.get("strata_alias", ""),
        "strata_api_key_set": bool(skey),
        "strata_api_key_masked": skey_masked,
        "strata_ctx": int(CFG.get("strata_ctx", 8192) or 8192),
        "agent_llm_provider": CFG.get("agent_llm_provider", "custom"),
        "agent_llm_url": CFG.get("agent_llm_url", ""),
        "agent_llm_model": CFG.get("agent_llm_model", ""),
        "agent_llm_headers": CFG.get("agent_llm_headers", ""),
        "agent_llm_key_set": bool(akey),
        "agent_llm_key_masked": akey_masked,
        "agent_llm_fallback_local": bool(CFG.get("agent_llm_fallback_local", True)),
        "agent_llm_local_min_params_b": CFG.get("agent_llm_local_min_params_b", 7),
        "agent_llm_local_min_file_gb": CFG.get("agent_llm_local_min_file_gb", 4),
    }

@router.post("/api/settings")
def api_settings_set(b: SettingsBody):
    if b.model_dirs is not None:
        cleaned = [d.strip() for d in b.model_dirs if d and d.strip()]
        if not cleaned:
            raise HTTPException(400, "At least one model directory is required")
        CFG["model_dirs"] = cleaned
        _model_cache.clear()
    if b.server_binary is not None and b.server_binary.strip():
        CFG["server_binary"] = str(Path(b.server_binary.strip()).expanduser())
    if b.ctx is not None:
        CFG["ctx"] = max(512, min(1048576, int(b.ctx)))
    if b.port_base is not None:
        CFG["port_base"] = max(1024, min(65000, int(b.port_base)))
    if b.model_server_host is not None:
        host = _normalize_model_host(b.model_server_host)
        CFG["model_server_host"] = host
        CFG["avalon_lan"] = (host == "0.0.0.0")
    if b.idle_unload_min is not None:
        CFG["idle_unload_min"] = max(0, min(1440, int(b.idle_unload_min)))
    if b.vram_reserve_mb is not None:
        CFG["vram_reserve_mb"] = max(0, min(16384, int(b.vram_reserve_mb)))
    if b.hf_token is not None:
        val = b.hf_token.strip()
        if val == "clear":
            CFG["hf_token"] = ""
        elif val and val != "__keep__":
            CFG["hf_token"] = val
    if b.strata_bin is not None:
        CFG["strata_bin"] = b.strata_bin.strip()
    if b.strata_alias is not None:
        CFG["strata_alias"] = b.strata_alias.strip()
    if b.strata_api_key is not None:
        val = b.strata_api_key.strip()
        if val == "clear":
            CFG["strata_api_key"] = ""
        elif val and val != "__keep__":
            CFG["strata_api_key"] = val
    if b.agent_llm_provider is not None:
        CFG["agent_llm_provider"] = b.agent_llm_provider.strip() or "custom"
    if b.agent_llm_url is not None:
        CFG["agent_llm_url"] = b.agent_llm_url.strip()
    if b.agent_llm_model is not None:
        CFG["agent_llm_model"] = b.agent_llm_model.strip()
    if b.agent_llm_headers is not None:
        CFG["agent_llm_headers"] = b.agent_llm_headers.strip()
    if b.agent_llm_key is not None:
        val = b.agent_llm_key.strip()
        if val == "clear":
            CFG["agent_llm_key"] = ""
        elif val and val != "__keep__":
            CFG["agent_llm_key"] = val
    if b.agent_llm_fallback_local is not None:
        CFG["agent_llm_fallback_local"] = bool(b.agent_llm_fallback_local)
    if b.agent_llm_local_min_params_b is not None:
        CFG["agent_llm_local_min_params_b"] = max(0.0, min(2000.0, float(b.agent_llm_local_min_params_b)))
    if b.agent_llm_local_min_file_gb is not None:
        CFG["agent_llm_local_min_file_gb"] = max(0.0, min(2000.0, float(b.agent_llm_local_min_file_gb)))
    _save_config_secure()
    return api_settings_get()

# ---------------------------------------------------------------- panel process (restart)
PANEL_STARTED_AT = time.time()

def _self_argv() -> list:
    """argv that re-launches this panel exactly as it was invoked, with a resolved
    interpreter and script/shim path so execv works after a cd or a PATH change."""
    argv = list(sys.argv) or [str(Path(__file__).resolve().parents[2] / "panel.py")]
    first = Path(argv[0])
    if first.exists():
        argv[0] = str(first.resolve())
    else:
        found = shutil.which(argv[0])
        if found:
            argv[0] = found
    return [sys.executable] + argv

def _restart_self(argv: list, delay: float):
    """Replace this process image in place. Nothing else is forked, so the PID stays the
    same (systemd keeps tracking it) and the llama-server/Avalon/Strata children, which run
    in their own sessions, keep serving; the panel re-adopts them from its state files."""
    time.sleep(delay)
    print(f"panel: restarting in place: {' '.join(argv)}", flush=True)
    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except Exception:
            pass
    try:
        os.execv(sys.executable, argv)
    except OSError as e:
        # Do not exit: a failed restart must leave the running panel serving.
        print(f"panel: restart failed, still serving: {e}", flush=True)

class RestartBody(BaseModel):
    delay_ms: int = 600

@router.get("/api/panel/ping")
def api_panel_ping():
    argv = _self_argv()
    return {"ok": True, "pid": os.getpid(), "port": PORT,
            "started_at": PANEL_STARTED_AT, "uptime_s": round(time.time() - PANEL_STARTED_AT, 1),
            "argv": argv, "restartable": Path(argv[0]).exists()}

@router.post("/api/panel/restart")
def api_panel_restart(b: RestartBody | None = None):
    argv = _self_argv()
    if not Path(argv[0]).exists():
        raise HTTPException(400, f"cannot restart: interpreter not found: {argv[0]}")
    delay = max(0.0, min(5.0, (b.delay_ms if b else 600) / 1000))
    _save_sessions()  # keep the tab signed in across the re-exec
    threading.Thread(target=_restart_self, args=(argv, delay), daemon=True).start()
    return {"ok": True, "pid": os.getpid(), "argv": argv, "delay_s": delay}

# ---------------------------------------------------------------- engine setup (one-click installs)
# One background job at a time: download/build runs stream log lines the UI polls.
# The panel admin API can already launch arbitrary binaries, so installing official
# upstream artifacts here stays inside the same trust boundary — but every install
# still requires an explicit confirm from the UI.
SETUP_JOB = {"name": None, "state": "idle", "log": deque(maxlen=500), "started": 0.0}
_SETUP_LOCK = threading.Lock()

def _setup_log(line: str):
    SETUP_JOB["log"].append(line)

def _llama_asset_name(sysname: str, machine: str, variant: str = "auto") -> str | None:
    """Which official llama.cpp release asset fits this host + backend variant."""
    machine = (machine or "").lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    if sysname.startswith("darwin"):
        return f"bin-macos-{'arm64' if arch == 'arm64' else 'x64'}.tar.gz"
    if sysname.startswith("win"):
        if variant == "cpu":
            return f"bin-win-cpu-{arch}.zip"
        return f"bin-win-vulkan-{arch}.zip"
    if sysname.startswith("linux"):
        if variant == "cpu":
            return f"bin-ubuntu-{arch}.tar.gz"
        return f"bin-ubuntu-vulkan-{arch}.tar.gz"
    return None

def _cuda_asset(name: str, sysname: str, machine: str) -> bool:
    arch = "arm64" if (machine or "").lower() in ("arm64", "aarch64") else "x64"
    osname = "-win-" if sysname.startswith("win") else "-ubuntu-"
    return osname in name and "-cuda-" in name and name.endswith((f"-{arch}.tar.gz", f"-{arch}.zip"))

def _cudart_for(asset_name: str, assets: list[dict]) -> dict | None:
    """The CUDA runtime libraries matching a CUDA build. Without them (or a CUDA toolkit) the
    build starts but silently runs on the CPU."""
    m = re.search(r"-bin-(.*-cuda-.*)$", asset_name)
    return next((a for a in assets if a.get("name", "").startswith("cudart-") and m
                 and a["name"].endswith("-bin-" + m.group(1))), None)

def _pick_llama_asset(assets: list[dict], sysname: str, machine: str,
                      variant: str = "auto") -> dict | None:
    """assets = [{name, browser_download_url}]. cuda variants match any cuda build."""
    want = _llama_asset_name(sysname, machine, variant)
    if not want:
        return None
    names = [a.get("name", "") for a in assets]
    if variant.startswith("cuda"):
        # sorted: the oldest CUDA runtime on offer works with the widest range of drivers
        n = next(iter(sorted(n for n in names if n.startswith("llama-") and _cuda_asset(n, sysname, machine))), None)
        return next((a for a in assets if a.get("name") == n), None)
    for a in assets:
        if a.get("name", "").endswith(want) and a["name"].startswith("llama-"):
            return a
    return None

def _latest_llama_release() -> tuple[str, dict] | None:
    """First recent release that actually carries binary assets (the 'latest' endpoint
    sometimes points at an assets-less nightly tag)."""
    try:
        r = httpx.get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8",
                      headers={"User-Agent": "inference-console"}, timeout=20)
        r.raise_for_status()
        for rel in r.json():
            assets = rel.get("assets") or []
            if assets:
                return rel.get("tag_name", ""), {a["name"]: a.get("browser_download_url", "") for a in assets}
    except Exception as e:
        _setup_log(f"llama.cpp: release lookup failed: {type(e).__name__}: {e}")
    return None

def _unpack(archive: Path, dest: Path):
    if archive.name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(dest, filter="data")
    else:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    archive.unlink(missing_ok=True)

def _setup_download(url: str, path: Path, who: str = "llama.cpp"):
    _setup_log(f"{who}: downloading {path.name}")
    got, last_report = 0, 0.0
    with httpx.stream("GET", url, timeout=httpx.Timeout(30, read=300), follow_redirects=True) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
                got += len(chunk)
                if time.time() - last_report > 2:
                    last_report = time.time()
                    _setup_log(f"  … {got / 2**20:.0f} MB")

def _install_llama(variant: str = "auto"):
    """auto picks CUDA for an NVIDIA card, and falls back to Vulkan if that build can't see it."""
    nvidia = variant == "auto" and not sys.platform.startswith("darwin") and bool(shutil.which("nvidia-smi"))
    if not nvidia:
        return _install_llama_build(variant)
    try:
        _install_llama_build("cuda")
        if probe_engine_gpu(ttl=0):
            return
        _setup_log("llama.cpp: the CUDA build does not see the graphics card, trying the Vulkan build")
    except HTTPException as e:
        _setup_log(f"llama.cpp: no CUDA build ({e.detail}), using the Vulkan build")
    _install_llama_build("vulkan")

def _install_llama_build(variant: str):
    rel = _latest_llama_release()
    if not rel:
        raise HTTPException(503, "could not reach the llama.cpp releases API")
    tag, urls = rel
    assets = [{"name": n, "browser_download_url": u} for n, u in urls.items()]
    asset = _pick_llama_asset(assets, sys.platform, platform.machine(), variant)
    if not asset or not asset.get("browser_download_url"):
        raise HTTPException(400, f"no llama.cpp build for {sys.platform}/{platform.machine()} variant={variant}")
    name = asset["name"]
    dest = APP_DIR / f"llama-{tag}{'-cuda' if variant.startswith('cuda') else ''}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    archive = dest / name
    _setup_download(asset["browser_download_url"], archive)
    _setup_log(f"llama.cpp: extracting into {dest}")
    _unpack(archive, dest)
    exe = "llama-server.exe" if sys.platform.startswith("win") else "llama-server"
    hits = [p for p in dest.rglob(exe) if p.is_file()]
    if not hits:
        raise HTTPException(500, "archive extracted but no llama-server binary found")
    binary = hits[0]
    binary.chmod(0o755)
    rt = _cudart_for(name, assets)
    if rt:                                  # next to the binary, where its loader looks first
        _setup_download(rt["browser_download_url"], binary.parent / rt["name"])
        _unpack(binary.parent / rt["name"], binary.parent)
    CFG["server_binary"] = str(binary)
    _save_config_secure()
    caps = bin_caps(str(binary))
    _setup_log(f"llama.cpp: installed {caps.get('version') or tag} at {binary}")
    _setup_log("server_binary updated in config — the llama.cpp tab now uses this build")
    gpu = probe_engine_gpu(ttl=0)
    _setup_log(f"llama.cpp: will run on {gpu['name']}" if gpu
               else "llama.cpp: no graphics card found by this build, models will run on the processor")

def _setup_stream(argv: list[str], cwd: str, env: dict | None = None):
    """Run a long setup command, logging each line as it comes. It gets its own process group so
    Cancel stops the compilers it started too."""
    _setup_log("$ " + _redact_cmd(shlex.join(argv)))
    p = subprocess.Popen(argv, cwd=cwd, env={**os.environ, **(env or {})}, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                         start_new_session=True)
    SETUP_JOB["proc"] = p
    try:
        for ln in p.stdout:
            if ln.strip():
                _setup_log(_redact_cmd(ln.rstrip()[:400]))
        rc = p.wait()
    finally:
        SETUP_JOB["proc"] = None
    if SETUP_JOB.pop("cancelled", False):
        raise HTTPException(409, "cancelled")
    if rc != 0:
        what = argv[1] if len(argv) > 1 and not argv[1].startswith("-") else argv[0]
        raise HTTPException(502, f"{Path(what).name} exited {rc}")

def _install_strata():
    _setup_log("Strata: running the official installer")
    try:
        p = subprocess.run(["sh", "-c", STRATA_INSTALL_CMD], capture_output=True, text=True,
                           timeout=900)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Strata installer timed out after 900s")
    for ln in ((p.stdout or "") + "\n" + (p.stderr or "")).splitlines():
        if ln.strip():
            _setup_log(ln)
    if p.returncode != 0:
        raise HTTPException(502, f"Strata installer exited {p.returncode}")
    b = strata_bin()
    if not b:
        raise HTTPException(502, "installer finished but no strata binary was found")
    _setup_log(f"Strata: installed at {b}")

def _build_avalon():
    src = (HOME / "avalon").resolve()       # cmake remembers the real path
    if not src.is_dir():
        raise HTTPException(400, f"no Avalon source at {src} — clone it there first")
    _setup_log("Avalon: configuring cmake build")
    steps = [["cmake", "-B", "build"], ["cmake", "--build", "build", "--config", "Release",
                                        "--target", "llama-server", "-j", str(os.cpu_count() or 4)]]
    for cmd in steps:
        _setup_stream(cmd, cwd=str(src))
    if Path(AVALON_BIN).exists():
        _setup_log(f"Avalon: built {AVALON_BIN}")
    else:
        raise HTTPException(502, "build finished but build/bin/llama-server is missing")

# The release and draft model this panel was tested with. Keyhole releases almost daily: to move on, test
# the new one, check its .sig (Keyhole's SECURITY.md) and change the version and hash together. The Update
# button (routes/updates.py) gets a newer one next to it, and the newest in ~/keyhole is what starts.
KEYHOLE_VERSION = "0.1.34"
KEYHOLE_FILES = (
    (f"https://github.com/iTroy0/Keyhole/releases/download/v{KEYHOLE_VERSION}/Keyhole-{KEYHOLE_VERSION}-linux-x64.tar.gz",
     "173910e0c349f3dcf040ffc5b33710227850555f9adb45ea8ae9869c9e7abedc"),
    ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
     "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6"),
)

# Muse Glimmer's draft model: with it Keyhole wrote code four times as fast here, and chat one and a half times.
GLIMMER_DRAFT = ("https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/910b6e20c9764098ef08b708df2e2be98a3c8394/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
                 "0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745")

def _keyhole_supported() -> bool:
    return sys.platform == "linux" and platform.machine().lower() in ("x86_64", "amd64")

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()

def _fetch_checked(url: str, sha: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    _setup_download(url, part, "Keyhole")
    if _sha256(part) != sha:
        part.unlink()
        raise HTTPException(502, f"{path.name} is not the file this panel was tested with, so it was deleted")
    part.replace(path)

def _install_keyhole():
    """The engine, and the draft model that makes Qwen4 35B write about twice as fast."""
    if not _keyhole_supported():
        raise HTTPException(400, "Keyhole's engine for this panel is for Linux on an x86-64 processor")
    (engine, engine_sha), (draft, draft_sha) = KEYHOLE_FILES
    binary = KEYHOLE_HOME / f"Keyhole-{KEYHOLE_VERSION}/bin/keyhole-engine"
    if not binary.exists():
        archive = KEYHOLE_HOME / engine.rsplit("/", 1)[1]
        _fetch_checked(engine, engine_sha, archive)
        _unpack(archive, KEYHOLE_HOME)
        if not binary.exists():
            raise HTTPException(500, "archive extracted but no keyhole-engine was found")
    small = KEYHOLE_HOME / "drafts/mtp-Qwen4-35B-A3B-Q4_0.gguf"
    if not small.exists():
        big = small.with_name("mtp-Qwen4-35B-A3B-Q8_0.gguf")
        if not big.exists():
            _fetch_checked(draft, draft_sha, big)
        made = small.with_name("making.tmp")        # a half-written one must not be picked up
        _setup_stream([str(binary), "make", "head-q4", str(big), str(made)], cwd=str(KEYHOLE_HOME))
        made.replace(small)
        big.unlink()
    _setup_log(f"Keyhole: installed at {binary}")

def _install_glimmer_draft():
    if not keyhole_bin():
        raise HTTPException(400, "Install Keyhole first")
    url, sha = GLIMMER_DRAFT
    path = KEYHOLE_HOME / "drafts" / url.rsplit("/", 1)[1]
    if not path.exists():
        _fetch_checked(url, sha, path)
    _setup_log(f"Keyhole: the draft model for Muse Glimmer is at {path}")

def _setup_job_wrap(fn):
    try:
        fn()
        SETUP_JOB["state"] = "done"
        _setup_log("done.")
    except HTTPException as e:
        SETUP_JOB["state"] = "failed"
        _setup_log(f"failed: {e.detail}")
    except Exception as e:
        SETUP_JOB["state"] = "failed"
        _setup_log(f"failed: {type(e).__name__}: {e}")

def _setup_start(name: str, fn):
    with _SETUP_LOCK:
        if SETUP_JOB["state"] == "running":
            raise HTTPException(409, f"setup job already running: {SETUP_JOB['name']}")
        SETUP_JOB.update(name=name, state="running", started=time.time())
        SETUP_JOB["log"].clear()
        SETUP_JOB.pop("cancelled", None)
    threading.Thread(target=_setup_job_wrap, args=(fn,), daemon=True).start()
    return {"started": name}

class SetupInstallBody(BaseModel):
    engine: str                 # llama | strata | avalon | keyhole | keyhole-glimmer (its draft model)
    variant: str = "auto"       # llama only: auto | cpu | vulkan | cuda
    confirm: bool = False

_release_cache: dict = {"ts": 0.0, "rel": None}

def _cached_release():
    """The UI polls the status every 1.5 s during a job; GitHub allows 60 anonymous calls an hour."""
    c = _release_cache
    if not c["ts"] or time.time() - c["ts"] > (900 if c["rel"] else 120):
        c.update(rel=_latest_llama_release(), ts=time.time())
    return c["rel"]

def llama_update_known() -> bool:
    """Whether a newer llama.cpp is known, from the cached lookup only: never goes online."""
    rel = _release_cache["rel"]
    return bool(rel) and _build_differs(rel[0], bin_caps(CFG.get("server_binary", BIN)))

def _build_differs(tag: str, caps: dict) -> bool:
    # Release tags look like "b12430"; `--version` reports "build 12430" —
    # compare the build number, not the raw tag substring.
    build = re.sub(r"^[A-Za-z]+", "", tag or "")
    return bool(caps.get("exists") and build and build not in (caps.get("version") or ""))

@router.get("/api/setup/status")
def api_setup_status():
    bin_path = CFG.get("server_binary", BIN)
    caps = bin_caps(bin_path)
    latest = None
    updatable = False
    if caps.get("exists"):
        rel = _cached_release()
        if rel:
            latest = rel[0]
            updatable = _build_differs(latest, caps)
    sbin = strata_bin()
    return {
        "llama": {"installed": bool(caps.get("exists")), "binary": bin_path,
                  "version": caps.get("version", ""), "latest": latest or "",
                  "update_available": updatable,
                  "platform": f"{sys.platform}/{platform.machine()}"},
        "strata": {"installed": bool(sbin), "binary": sbin or "",
                   "install_cmd": STRATA_INSTALL_CMD},
        "avalon": {"installed": Path(AVALON_BIN).exists(), "binary": AVALON_BIN,
                   "source": str(HOME / "avalon"), "source_exists": (HOME / "avalon").is_dir()},
        "keyhole": {"installed": bool(keyhole_bin()), "binary": keyhole_bin() or "", "supported": _keyhole_supported(),
                    "draft": any((KEYHOLE_HOME / "drafts").glob("mtp-*Q4_0.gguf"))},
        "maya": {"installed": MAYA._maya_dir().is_dir(), "dir": str(MAYA._maya_dir())},
        "job": {"name": SETUP_JOB["name"], "state": SETUP_JOB["state"],
                "log": list(SETUP_JOB["log"])[-60:], "started": SETUP_JOB["started"],
                "cancellable": SETUP_JOB.get("proc") is not None},
    }

@router.post("/api/setup/cancel")
def api_setup_cancel():
    p = SETUP_JOB.get("proc")
    if p is None or p.poll() is not None:
        raise HTTPException(409, "no cancellable setup is running")
    SETUP_JOB["cancelled"] = True
    _signal_group(p.pid, signal.SIGTERM)
    return {"cancelling": SETUP_JOB["name"]}

@router.post("/api/setup/install")
def api_setup_install(b: SetupInstallBody):
    if not b.confirm:
        raise HTTPException(400, "install requires confirm: true")
    if b.engine == "llama":
        return _setup_start(f"llama.cpp ({b.variant})", lambda: _install_llama(b.variant))
    if b.engine == "strata":
        return _setup_start("Strata", _install_strata)
    if b.engine == "avalon":
        return _setup_start("Avalon build", _build_avalon)
    if b.engine == "keyhole":
        return _setup_start("Keyhole", _install_keyhole)
    if b.engine == "keyhole-glimmer":
        return _setup_start("Muse Glimmer draft model", _install_glimmer_draft)
    raise HTTPException(400, f"unknown engine: {b.engine}")
