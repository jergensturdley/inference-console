"""Engine updates: what is newer than the installed engine, and one button that gets it.

Each engine is updated the way its own project does it, and the version that works stays until the new
one has proved itself. llama.cpp is not here: its Install button already fetches the newest release."""
import os, re, shutil, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from fastapi import HTTPException
from pydantic import BaseModel

from ..routing import RouteTable
from ..config import HOME
from ..hardware import _gpu_busy
from ..engines.avalon import AVALON_BIN, SMGR
from ..engines.keyhole import keyhole_bin, KEYHOLE_HOME, keyhole_models, keyhole_takes
from ..engines.maya import MAYA
from ..engines.strata import _strata_run, _strata_why, strata_bin
from .system import _build_avalon, _keyhole_supported, _setup_download, _setup_log, _setup_start, _setup_stream, _sha256, _unpack

router = RouteTable()

# Who may sign a Keyhole release: KEYS in its app/host/update-key.mjs (the key in use, and the spare).
KEYHOLE_KEYS = ("MCowBQYDK2VwAyEAKC1HfnX6P8S3zJ2Qt3LyKlpbhk55VtJtUuOV3zws3r0=",
                "MCowBQYDK2VwAyEAVFtIByP1zOTyid8/NTiowAWvTBA6CgZ5CxCVu1yshxo=")


def _numbers(version: str) -> list[int]:
    return [int(n) for n in re.findall(r"\d+", version or "")]


def _latest_release(repo: str) -> str:
    """The version of a GitHub project's newest release, without its v."""
    r = httpx.get(f"https://api.github.com/repos/{repo}/releases/latest", headers={"User-Agent": "inference-console"},
                  timeout=20, follow_redirects=True)        # a project that was renamed
    r.raise_for_status()
    tag = str(r.json().get("tag_name") or "")
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):       # it becomes part of paths and git arguments
        raise RuntimeError("the newest release has no version number the panel knows")
    return tag[1:]


def _git(folder: Path, *args: str, timeout: int = 60) -> str:
    try:
        r = subprocess.run(["git", "-C", str(folder), *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=timeout, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    except FileNotFoundError:
        raise RuntimeError("git is not installed")
    except subprocess.TimeoutExpired:
        raise RuntimeError("git did not answer in time")
    if r.returncode:
        raise RuntimeError(((r.stderr or r.stdout).strip().splitlines() or ["git failed"])[-1][:200])
    return r.stdout.strip()


def _edited(folder: Path) -> str:
    """Why a checkout must not be updated: somebody's own changes are in it."""
    files = [ln.split(maxsplit=1)[-1] for ln in _git(folder, "status", "--porcelain", "--untracked-files=no").splitlines()]
    return f"Files in {folder} were changed by hand, and an update could lose that: {', '.join(files[:3])}" \
           f"{' and more' if len(files) > 3 else ''}" if files else ""


# ---------------------------------------------------------------- is there a newer one
def _check_strata() -> dict:
    r = _strata_run(["update", "--check", "--output", "json"], timeout=60)
    j = r["json"] if isinstance(r["json"], dict) else {}
    if not j.get("ok"):
        raise RuntimeError(_strata_why(r, "Strata could not check for an update"))
    ver = lambda v: str((v.get("version") if isinstance(v, dict) else v) or "")
    parts = [p for p in (j.get("engine"), j.get("control"), *(j.get("shape_engines") or [])) if isinstance(p, dict)]
    new = [p for p in parts if p.get("status") == "available"]
    lead = (new or parts or [{}])[0]
    mb = sum(int(p.get("download_bytes") or 0) for p in new) / 1e6
    return {"installed": ver(lead.get("installed")), "latest": ver(lead.get("offered")), "update": bool(new),
            "note": f"{mb:.0f} MB to download" if mb else ""}


def _avalon_src() -> Path:
    return (HOME / "avalon").resolve()


def _avalon_before() -> Path:
    """The build from before an update, kept until the new one works. Still there: an update was cut off."""
    return _avalon_src() / "build/bin.before"


def _check_avalon() -> dict:
    src = _avalon_src()
    if not (src / ".git").exists():
        raise RuntimeError(f"{src} was not downloaded with git, so the panel cannot update it")
    _git(src, "fetch", "-q", timeout=120)
    named = lambda ref: _git(src, "log", "-1", "--format=%h (%cs)", ref)
    behind = int(_git(src, "rev-list", "--count", "HEAD..@{u}"))
    cut = _avalon_before().exists()
    own = int(_git(src, "rev-list", "--count", "@{u}..HEAD")) if behind else 0
    return {"installed": named("HEAD"), "latest": named("@{u}"), "update": bool(behind) or cut,
            "note": "The last update was cut off" if cut else f"{behind} change{'s' * (behind != 1)} behind" if behind else "",
            "blocked": _edited(src) or (f"{src} has commits of its own, so it cannot simply move on" if own else "")}


def _check_keyhole() -> dict:
    have, new = re.findall(r"Keyhole-([\d.]+)/", keyhole_bin() or "")[-1], _latest_release("iTroy0/Keyhole")
    return {"installed": have, "latest": new, "update": _keyhole_supported() and _numbers(new) > _numbers(have), "note": ""}


def _check_maya() -> dict:
    root = MAYA._maya_dir()
    if not (root / ".git").exists():
        raise RuntimeError(f"{root} was not downloaded with git, so the panel cannot update it")
    repo = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(?:\.git)?/?$", _git(root, "remote", "get-url", "origin"))
    if not repo:
        raise RuntimeError("this Maya does not come from GitHub, so the panel cannot look for a newer one")
    have, new = (root / "VERSION").read_text().strip(), _latest_release(repo.group(1))
    newer = _numbers(new) > _numbers(have)
    return {"installed": have, "latest": new, "update": newer, "note": "", "blocked": _edited(root) if newer else ""}


# ---------------------------------------------------------------- getting it
def _update_strata():
    """Strata's own updater: a signed feed, and the new engine must load a model before it takes over."""
    _setup_stream([strata_bin(), "update", "--yes"], cwd=str(HOME))


def _update_avalon():
    src, before = _avalon_src(), _avalon_before()
    build = src / "build/bin"
    if build.is_dir() and not before.exists():
        copy = before.with_name("bin.copying")
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(build, copy, symlinks=True)
        (copy / "source-commit").write_text(_git(src, "rev-parse", "HEAD"))
        copy.rename(before)                             # whole, or not there
    old = (before / "source-commit").read_text() if before.exists() else _git(src, "rev-parse", "HEAD")
    try:
        _setup_log(_git(src, "merge", "--ff-only", "@{u}", timeout=120).splitlines()[0])
        _build_avalon()
        _setup_stream([AVALON_BIN, "--version"], cwd=str(src))
    except Exception as e:
        if before.exists():
            shutil.rmtree(build, ignore_errors=True)
            before.rename(build)
            (build / "source-commit").unlink()
        _git(src, "reset", "--keep", old)
        why = e.detail if isinstance(e, HTTPException) else e
        raise HTTPException(502, "cancelled" if why == "cancelled" else f"{why}. The Avalon you had is back in place")
    shutil.rmtree(before, ignore_errors=True)


def _keyhole_signed(version: str, name: str, sha: str, signature: str) -> bool:
    """Whether Keyhole's maker signed this file (its SECURITY.md, "The signature of an update")."""
    if not re.fullmatch(r"[A-Za-z0-9+/]{86}==\s*", signature):
        return False
    if not shutil.which("openssl"):
        raise HTTPException(503, "openssl is needed to check who made the download, and it is not installed")
    with tempfile.TemporaryDirectory() as t:
        key, text, sig = Path(t, "key.pem"), Path(t, "text"), Path(t, "sig")
        text.write_text(f"Keyhole release\nversion {version}\nfile {name}\nsha256 {sha}\n")
        subprocess.run(["openssl", "base64", "-d", "-A", "-out", str(sig)], input=signature.strip().encode(), check=True, timeout=20)
        for k in KEYHOLE_KEYS:
            key.write_text(f"-----BEGIN PUBLIC KEY-----\n{k}\n-----END PUBLIC KEY-----\n")
            if subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(key), "-rawin", "-in", str(text),
                               "-sigfile", str(sig)], capture_output=True, timeout=20).returncode == 0:
                return True
    return False


def _update_keyhole():
    """The newest release, next to the one in use. It takes over once it is in place: the newest is what starts."""
    version = _check_keyhole()["latest"]
    name = f"Keyhole-{version}-linux-x64.tar.gz"
    url = f"https://github.com/iTroy0/Keyhole/releases/download/v{version}/{name}"
    work = KEYHOLE_HOME / "updating"                    # keyhole_bin() does not look in here
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        _setup_download(url, work / name, "Keyhole")
        sig = httpx.get(url + ".sig", follow_redirects=True, timeout=30)
        sig.raise_for_status()
        if not _keyhole_signed(version, name, _sha256(work / name), sig.text):
            raise HTTPException(502, "the download is not signed by Keyhole's maker, so it was deleted")
        _setup_log("Keyhole: signature checked")
        _unpack(work / name, work)
        new = work / f"Keyhole-{version}"
        lost = [m["name"] for m in keyhole_models() if not keyhole_takes(new, m["path"], m["draft"], m["arch"])]
        if lost:
            raise HTTPException(409, f"Keyhole {version} does not start {lost[0]} the way this panel does, so the version you have stays")
        new.rename(KEYHOLE_HOME / new.name)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    _setup_log(f"Keyhole: {version} is used from the next start. To go back, delete {KEYHOLE_HOME / new.name}")


def _update_maya():
    root, version = MAYA._maya_dir(), _check_maya()["latest"]
    _setup_log(f"Maya: getting {version}")
    _git(root, "fetch", "-q", "--tags", "origin", timeout=600)
    _setup_log(_git(root, "merge", "--ff-only", f"refs/tags/v{version}", timeout=120).splitlines()[0])
    _setup_log("Maya: updated. Its next start compiles what changed first, which can take several minutes")


ENGINES = {     # name: (label, installed, check, update)
    "strata": ("Strata", lambda: bool(strata_bin()), _check_strata, _update_strata),
    "avalon": ("Avalon", lambda: Path(AVALON_BIN).exists(), _check_avalon, _update_avalon),
    "keyhole": ("Keyhole", lambda: bool(keyhole_bin()), _check_keyhole, _update_keyhole),
    "maya": ("Maya", lambda: MAYA._maya_dir().is_dir(), _check_maya, _update_maya),
}
_update_checks: dict = {}       # name: (time, result)


def _check_engine(name: str) -> dict:
    try:
        out = {"error": "", "blocked": "", **ENGINES[name][2]()}
    except Exception as e:      # offline, GitHub's hourly limit, a checkout git cannot read
        out = {"installed": "", "latest": "", "update": False, "note": "", "blocked": "",
               "error": "could not reach the project's site" if isinstance(e, httpx.HTTPError) else str(e)[:300]}
    _update_checks[name] = (time.time(), out)
    return out


@router.get("/api/setup/updates")
def api_setup_updates(refresh: bool = False):
    """Installed engines only. Answers are kept for 15 minutes: GitHub allows 60 anonymous calls an hour."""
    names = [n for n, e in ENGINES.items() if e[1]()]
    fresh = lambda n: n in _update_checks and time.time() - _update_checks[n][0] < (120 if _update_checks[n][1]["error"] else 900)
    old = [n for n in names if refresh or not fresh(n)]
    if old:
        with ThreadPoolExecutor(len(old)) as pool:
            list(pool.map(_check_engine, old))
    return {"engines": {n: _update_checks[n][1] for n in names}}


class EngineUpdateBody(BaseModel):
    engine: str                 # strata | avalon | keyhole | maya
    confirm: bool = False


@router.post("/api/setup/update")
def api_setup_update(b: EngineUpdateBody):
    if not b.confirm:
        raise HTTPException(400, "an update requires confirm: true")
    if b.engine not in ENGINES or not ENGINES[b.engine][1]():
        raise HTTPException(400, f"not an installed engine the panel updates: {b.engine}")
    label, _, _, update = ENGINES[b.engine]
    busy = _gpu_busy() if b.engine == "strata" else None
    if busy:
        raise HTTPException(409, f"Stop {busy} first. Strata tries the new version on the graphics card before it switches.")
    if b.engine == "avalon" and SMGR.status().get("running") or b.engine == "maya" and MAYA.status(refresh=True).get("running"):
        raise HTTPException(409, f"Stop {label} first, then update it.")

    def job():
        now = _check_engine(b.engine)
        try:
            if now["error"] or now["blocked"]:
                raise HTTPException(409, now["error"] or now["blocked"])
            if now["update"]:
                update()
            else:
                _setup_log(f"{label}: {now['installed']} is the newest")
        except RuntimeError as e:
            raise HTTPException(502, str(e))
        finally:
            _update_checks.pop(b.engine, None)
    return _setup_start(f"{label} update", job)
