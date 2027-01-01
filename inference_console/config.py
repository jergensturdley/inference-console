"""Paths, ports, default config, config load/save and the atomic JSON writers.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import json, os, secrets, shutil, sys, threading, time
from pathlib import Path

HOME = Path.home()
APP_DIR = HOME / ".local/share/inference-console"
CONFIG_PATH = HOME / ".config/inference-console/config.json"
STATE_PATH = APP_DIR / "state.json"
BIN = str(APP_DIR / "bin/llama-server")
PORT = int(os.environ.get("INFER_CONSOLE_PORT") or os.environ.get("LFM_PANEL_PORT") or "8817")
CHILD_PORTS = list(range(8830, 8840))

DEFAULT_CONFIG = {
    "model_dirs": [str(HOME / "models")],
    "server_binary": BIN,
    "ctx": 8192,
    "port_base": 8830,
    "bind_host": "0.0.0.0",      # the admin API can launch arbitrary binaries — use 127.0.0.1 for local-only
    "model_server_host": "127.0.0.1",  # 127.0.0.1 (local) or 0.0.0.0 (LAN) for model servers
    "avalon_lan": False,
    "avalon_api_key": "",
    "idle_unload_min": 0,        # 0 = never auto-unload the panel's llama-server
    "hf_token": "",              # falls back to $HF_TOKEN
    "vram_reserve_mb": 512,      # headroom kept free by the fit estimator / optimizer
    "avalon_tune": {},           # overrides for the Avalon launch line (see AVALON_TUNE_DEFAULTS)
    "avalon_snapshots": [],      # saved one-click launch profiles (exact tune per snapshot)
    "avalon_model": "",          # pin the Avalon tab to one pack path (empty = auto: newest complete Flash-Next)
    "avalon_draft": "",          # MTP draft override (empty = first mtp-*.gguf next to the detected pack)
    "keyhole_ctx": 131072,       # conversation length Keyhole was last started with
    "keyhole_fast": True,        # Keyhole reads long prompts rounded to 16 bits, about 40% faster
    # Strata (github.com/Niko1221/Strata). strata_bin empty means "find it on PATH".
    # strata_api_key is only used if you set it deliberately; Strata owns its own key.
    "strata_bin": "",
    "strata_port": 0,            # 0 = take the address the launch reported
    "strata_alias": "",          # model name to advertise to coding agents
    "strata_ctx": 8192,
    "strata_api_key": "",
    "strata_last": {},           # address/model reported by the last successful launch
    # Optional LLM provider for the Optimization Agent (empty = deterministic + local fallback)
    "agent_llm_provider": "custom",
    "agent_llm_url": "",
    "agent_llm_key": "",
    "agent_llm_model": "",
    "agent_llm_headers": "",
    "agent_llm_fallback_local": True,
    # Fallback commentary from the served model is skipped below this size (params from the
    # GGUF size label, else file size): small models hallucinate launch advice.
    "agent_llm_local_min_params_b": 7,
    "agent_llm_local_min_file_gb": 4,
    "thermal_guard": {},         # graduated GPU thermal & VRAM pressure guard settings
    # Private coding eval (eval_bench.py): real repo tasks graded by their own test command.
    "eval_tasks": "",            # manifest path; empty = ~/.local/share/inference-console/evals/tasks.json
    "eval_max_turns": 4,         # fix attempts per task before the run is scored a fail
    "eval_verifier_timeout": 900,
    # Project Maya (~/project-maya). Empty means use MAYA_DIR / MAYA_ROCM_PATH defaults.
    "maya_dir": "",
    "maya_rocm_path": "",
}

# ---------------------------------------------------------------- config
LEGACY_APP_DIR = HOME / ".local/share/lfm-panel"
LEGACY_CONFIG = HOME / ".config/lfm-panel/config.json"

def _migrate_legacy_paths():
    """One-time rename from the old lfm-panel install layout. Only moves when the new
    location is absent, so it is a no-op after the first run and never clobbers."""
    try:
        if not CONFIG_PATH.exists() and LEGACY_CONFIG.exists():
            CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(LEGACY_CONFIG), str(CONFIG_PATH))
        if not APP_DIR.exists() and LEGACY_APP_DIR.exists():
            shutil.move(str(LEGACY_APP_DIR), str(APP_DIR))
    except OSError:
        pass  # a failed migration must not brick the panel; it just starts with defaults

def _atomic_write(path, data, mode=None, backup=False):
    """Crash-safe replace of `path` with `data` (str or bytes).

    Writes the real target when `path` is a symlink (so dotfile managers keep their link),
    optionally copies the original to `<name>.bak` first, creates the temp file with the
    final permissions (`mode`, else the existing file's mode, else 0o644) so a secret file is
    never briefly world-readable, fsyncs it, renames it over the target and fsyncs the
    directory best-effort. Returns the path actually written."""
    real = Path(os.path.realpath(Path(path).expanduser()))
    real.parent.mkdir(parents=True, exist_ok=True)
    try:
        cur_mode = os.stat(real).st_mode & 0o7777
    except FileNotFoundError:
        cur_mode = None
    if backup and cur_mode is not None:
        shutil.copy2(real, real.with_name(real.name + ".bak"))
    perm = mode if mode is not None else (cur_mode if cur_mode is not None else 0o644)
    buf = data.encode() if isinstance(data, str) else bytes(data)
    tmp = real.with_name(f".{real.name}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC | os.O_EXCL, perm)
    try:
        try:
            os.fchmod(fd, perm)  # umask may have narrowed the create mode
        except (AttributeError, OSError):
            pass
        view = memoryview(buf)
        while view:
            n = os.write(fd, view)
            view = view[n:]
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.close(fd)
    try:
        os.replace(tmp, real)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:
        dfd = os.open(real.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
    return real

def load_config():
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CONFIG_PATH.exists():
        _atomic_write(CONFIG_PATH, json.dumps(DEFAULT_CONFIG, indent=2), mode=0o600)
    try:
        cfg = json.loads(CONFIG_PATH.read_text())
        if not isinstance(cfg, dict):
            raise ValueError("config root is not a JSON object")
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
        # A torn or hand-broken config must not crash-loop the unit under systemd: park it
        # next to the original for inspection and start from defaults.
        bad = CONFIG_PATH.with_name(f"{CONFIG_PATH.name}.corrupt-{int(time.time())}")
        try:
            os.replace(CONFIG_PATH, bad)
        except OSError:
            bad = None
        print(f"config: {CONFIG_PATH} is unreadable ({e}); moved to {bad}, using defaults",
              file=sys.stderr, flush=True)
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        try:
            _atomic_write(CONFIG_PATH, json.dumps(cfg, indent=2), mode=0o600)
        except OSError:
            pass
    for k, v in DEFAULT_CONFIG.items():
        cfg.setdefault(k, v)
    return cfg

_migrate_legacy_paths()
CFG = load_config()
APP_DIR.mkdir(parents=True, exist_ok=True)

def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default

def _write_json(path: Path, data):
    _atomic_write(path, json.dumps(data, indent=1))

# ---------------------------------------------------------------- avalon access
_cfg_lock = threading.RLock()

def _save_config_secure():
    """CFG holds secrets and is mutated from several request threads: serialise a snapshot
    under the lock and write it atomically at 0600 (the temp file is born 0600 too)."""
    import copy
    with _cfg_lock:
        for attempt in range(3):
            try:
                text = json.dumps(copy.deepcopy(CFG), indent=2)
                break
            except RuntimeError:  # another thread resized a nested dict mid-copy
                if attempt == 2:
                    raise
                time.sleep(0.01)
        _atomic_write(CONFIG_PATH, text, mode=0o600)
