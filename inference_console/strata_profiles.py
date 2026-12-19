"""Switch which run config the strata-server systemd user unit serves.

The unit's own ExecStart names the default config (prod). Choosing another profile writes
a drop-in (strata-server.service.d/panel-profile.conf) that replaces ExecStart with the
same command line and a different --config, then restarts the unit. Choosing the default
removes the drop-in. The unit file itself is never edited, so removing the drop-in by hand
always restores prod.
"""
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

UNIT = "strata-server.service"
CONFIG_DIR = Path(os.path.expanduser("~/.config/strata"))
DROPIN_DIR = Path(os.path.expanduser(f"~/.config/systemd/user/{UNIT}.d"))
DROPIN = DROPIN_DIR / "panel-profile.conf"
_NAME_RE = re.compile(r"strata-[A-Za-z0-9._-]+\.json")


def _systemctl(*args, timeout=30):
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True,
                          timeout=timeout, stdin=subprocess.DEVNULL)


def _exec_argv(unit_text: str) -> list[str]:
    """argv of the unit's own ExecStart (the last non-empty one in the unit file)."""
    argv = []
    for line in unit_text.splitlines():
        line = line.strip()
        if line.startswith("ExecStart=") and line[len("ExecStart="):].strip():
            argv = shlex.split(line[len("ExecStart="):].strip().lstrip("-@:+!"))
    return argv


def _base_argv() -> list[str]:
    """ExecStart of the unit file proper (drop-ins excluded)."""
    r = _systemctl("show", UNIT, "-p", "FragmentPath", "--value")
    frag = r.stdout.strip()
    if not frag or not Path(frag).is_file():
        return []
    return _exec_argv(Path(frag).read_text())


def _config_of(argv: list[str]) -> str:
    for i, a in enumerate(argv[:-1]):
        if a == "--config":
            return argv[i + 1]
        if a.startswith("--config="):
            return a.split("=", 1)[1]
    return ""


def _describe(path: Path) -> dict:
    try:
        cfg = json.loads(path.read_text())
    except (OSError, ValueError):
        return {"name": path.name, "path": str(path), "model": "", "valid": False}
    args = [str(a) for a in cfg.get("args") or []]
    ctx = ""
    for flag in ("--max-context", "--max-ctx"):
        if flag in args[:-1]:
            ctx = args[args.index(flag) + 1]
    return {"name": path.name, "path": str(path), "valid": True,
            "model": cfg.get("model_name") or "", "context": ctx,
            "engine": Path(str(cfg.get("exe") or "")).name}


def unit_api_key() -> dict:
    """API key the strata-server unit serves with: --api-key in its effective ExecStart,
    else the active run config's "api_key". {"found": unit seen, "key": "" when none}."""
    base = _base_argv()
    if not base:
        return {"found": False, "key": ""}
    argv = _exec_argv(DROPIN.read_text()) if DROPIN.is_file() else base
    if "--no-api-key" in argv:
        return {"found": True, "key": ""}
    for i, a in enumerate(argv):
        if a == "--api-key" and i + 1 < len(argv):
            return {"found": True, "key": argv[i + 1]}
        if a.startswith("--api-key="):
            return {"found": True, "key": a.split("=", 1)[1]}
    try:
        cfg = json.loads(Path(_config_of(argv)).read_text())
    except (OSError, ValueError):
        cfg = {}
    key = cfg.get("api_key")
    return {"found": True, "key": key if isinstance(key, str) else ""}


def profiles() -> dict:
    base = _base_argv()
    default = _config_of(base)
    active = default
    if DROPIN.is_file():
        active = _config_of(_exec_argv(DROPIN.read_text())) or default
    items = []
    for p in sorted(CONFIG_DIR.glob("strata-*.json")):
        if not _NAME_RE.fullmatch(p.name):
            continue
        d = _describe(p)
        d["default"] = str(p) == default
        d["active"] = str(p) == active
        items.append(d)
    state = _systemctl("is-active", UNIT).stdout.strip()
    return {"unit": UNIT, "unit_found": bool(base), "state": state,
            "default": default, "active": active, "profiles": items}


def switch(name: str) -> dict:
    if not _NAME_RE.fullmatch(name or ""):
        raise ValueError("invalid profile name")
    target = CONFIG_DIR / name
    if not target.is_file() or not _describe(target)["valid"]:
        raise ValueError(f"{name} is not a readable run config")
    base = _base_argv()
    default = _config_of(base)
    if not base or not default:
        raise RuntimeError(f"{UNIT} not found, or its ExecStart has no --config")
    if str(target) == default:
        DROPIN.unlink(missing_ok=True)
    else:
        argv = list(base)
        i = argv.index("--config") if "--config" in argv else None
        if i is not None:
            argv[i + 1] = str(target)
        else:
            argv = [a if not a.startswith("--config=") else f"--config={target}" for a in argv]
        DROPIN_DIR.mkdir(parents=True, exist_ok=True)
        tmp = DROPIN.with_suffix(".tmp")
        tmp.write_text("# written by Inference Console: Strata server profile. Delete to restore the default.\n"
                       "[Service]\nExecStart=\nExecStart=" + shlex.join(argv) + "\n")
        os.replace(tmp, DROPIN)
    r = _systemctl("daemon-reload")
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "daemon-reload failed")
    r = _systemctl("restart", UNIT, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "restart failed")
    return profiles()
