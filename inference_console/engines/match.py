"""Which engines can run which models: links library GGUFs to Strata, Avalon, Keyhole and Maya, and lists
the models those engines already have that are not in the library.

File headers, names and each engine's own configs pick the candidates. For Strata its read-only
`--plan` then has the last word, since it runs only some builds of an architecture. Maya's setup
checks the files itself."""
import json, os, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import CFG
from ..library import human_size, llama_knows_arch, llama_knows_tokenizer, llama_loads
from .avalon import _avalon_scan, AVALON_BIN, NO_IMAGES
from .keyhole import keyhole_bin, keyhole_check, KEYHOLE_FAMILIES, KEYHOLE_TEXT_ONLY
from .maya import MAYA
from .strata import _strata_run, strata_bin, strata_build_args, StrataLaunchBody

# general.architecture values Strata's engines read (upstream: engine/include/strata/artifact/
# model_family.hpp, plus the DeepSeek and NemoChonk loaders).
STRATA_ARCHS = {"qwen4exp", "qwen35moe", "hy_v4_flash", "inkling2", "inkling2_loop", "inkling2_loop_text",
                "bailing_moe_v3", "bailing_moe_v3_vl", "ling_3_2_air", "muse-glimmer", "muse_glimmer",
                "deepseek41", "nemochonk"}
# setup's run-config tag -> `--family` (upstream: strata_control/custom_models.py FAMILY_TAGS)
STRATA_TAGS = {"swift-": "swift", "coder-": "coder", "unsloth-": "unsloth", "gyro-": "gyro", "qwen36-": "qwen36",
               "ornith-1.5-35b-a3b-": "ornith", "hy4-flash-": "hy4-flash", "inkling-2-mini-": "inkling-2-mini",
               "ling-3.2-air-": "ling-3.2-air", "qwen4-35b-a3b-": "qwen4-35b-a3b", "nemochonk-": "nemochonk",
               "glimmer-": "glimmer", "nvfp4-": "nvfp4"}
MAYA_GLM_ARCHS = {"glm5-next", "glm5next", "glm-dsa"}
# Maya's published quants: `--model` takes the file's own name, e.g. MiniMax-M3.1-Flash-Maya-XS
MAYA_PUBLISHED_RE = re.compile(r"^((?:GLM|DeepSeek|MiniMax|Hy4|Ling|Qwen4|Inkling|NemoChonk)[\w.-]*?-Maya-(?:XS|S24|S|M|L)(?:-Derisked)?)"
                               r"(?=$|[-_.])", re.I)
MAYA_EXL3_TYPES = {"glm5_next": "GLM-5.3-Flash", "minimax_m3_vl": "MiniMax-M3.1-Flash"}
_STRATA_LIST_TTL = 60.0
_strata_list_cache: dict = {"ts": 0.0, "bin": None, "rows": [], "error": ""}
_STRATA_REFUSED = (2, 5)     # its exit codes for "no such model" and "these files cannot be used"
_strata_plan_cache: dict = {}        # launch form + file stamps -> (expires, reason)
_strata_plan_lock = threading.Lock()


# ---------------------------------------------------------------- Strata
def strata_installed(refresh: bool = False) -> dict:
    """Rows of `strata models list --installed`, cached: every call forks the CLI."""
    b, now = strata_bin(), time.time()
    c = _strata_list_cache
    if not b:
        return {"rows": [], "error": ""}
    if refresh or c["bin"] != b or now - c["ts"] > _STRATA_LIST_TTL:
        r = _strata_run(["models", "list", "--installed", "--output", "json"], timeout=20)
        j = r["json"] if isinstance(r["json"], dict) else {}
        rows = [x for x in j.get("models") or [] if isinstance(x, dict) and x.get("id")]
        err = "" if r["ok"] else str(r["error"] or r["stderr"] or "strata models list failed")[:300]
        c.update(ts=now, bin=b, rows=rows, error=err)
    return {"rows": c["rows"], "error": c["error"]}


def _strata_launch_for(row: dict) -> tuple[dict, str]:
    """(launch form fields, the person's own files or "") for one installed Strata model."""
    source = ""
    if row.get("custom"):
        try:
            source = str(json.loads(Path(row["source_config"]).read_text()).get("custom_source") or "")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            source = ""
        if source:
            return {"model_path": source}, source
    mid = str(row["id"])
    for tag, family in STRATA_TAGS.items():
        if mid.lower().startswith(tag):
            return {"family": family, "model": mid[len(tag):]}, source
    return {"model": mid}, source


def _strata_plan_key(form: dict) -> tuple:
    stamps = [strata_bin()]
    for p in filter(None, (form.get("model_path"), form.get("model_path") and str(Path(form["model_path"]).parent))):
        try:
            st = os.stat(p)
            stamps.append((st.st_mtime_ns, st.st_size))
        except OSError:
            stamps.append(None)
    return (tuple(sorted(form.items())), *stamps)


def _strata_refusal(form: dict) -> tuple[str, float]:
    """(why Strata will not run this or "", how long that answer holds). Only a clear refusal counts: a
    timeout or any other failure says nothing about the model, so it stays startable."""
    r = _strata_run(strata_build_args(StrataLaunchBody(**form), plan=True), timeout=40)
    j = r["json"] if isinstance(r["json"], dict) else {}
    if j.get("ok") is True:
        return "", 3600.0
    err = j.get("error") if isinstance(j.get("error"), dict) else {}
    if err.get("code") not in _STRATA_REFUSED:
        return "", 60.0
    msg = str(err.get("message") or "Strata cannot run this model")
    inner = re.match(r"These files cannot be used as they are \((.*)\)\.", msg, re.S)
    msg = re.split(r" Models: ", inner.group(1) if inner else msg)[0]     # drop its list of every model
    return (msg if len(msg) <= 300 else msg[:299] + "…"), 3600.0


def _strata_check(entries: list[dict], refresh: bool) -> None:
    """Ask Strata about every entry marked ready and turn the refused ones off with its reason. A plan
    loads and downloads nothing; it takes from 0.1 s (refused) to several seconds, hence the cache."""
    todo = {_strata_plan_key(e["form"]): e["form"] for e in entries if e["state"] == "ready"}
    with _strata_plan_lock:
        now = time.time()
        for k in [k for k, v in _strata_plan_cache.items() if v[0] < now]:
            del _strata_plan_cache[k]
        ask = [k for k in todo if refresh or k not in _strata_plan_cache]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for k, (why, ttl) in zip(ask, pool.map(lambda k: _strata_refusal(todo[k]), ask)):
                _strata_plan_cache[k] = (time.time() + ttl, why)
        answers = {k: _strata_plan_cache[k][1] for k in todo}
    for e in entries:
        why = e["state"] == "ready" and answers[_strata_plan_key(e["form"])]
        if why:
            e.update(state="off", refused=True, reason=why)


# ---------------------------------------------------------------- Maya
def _maya_paths(raw: dict, base: Path) -> list[Path]:
    """Every model file or folder a Maya config points at."""
    inst = raw.get("installer") if isinstance(raw.get("installer"), dict) else {}
    args = raw.get("args") if isinstance(raw.get("args"), list) else []
    vals = [inst.get("gguf"), inst.get("model_dir")] + [str(a).split("=", 1)[-1] for a in args]
    out = []
    for v in vals:
        if v and "/" in str(v):
            p = Path(str(v)).expanduser()
            out.append(Path(os.path.realpath(p if p.is_absolute() else base / p)))
    return out


def _uses_model(paths: list[Path], files: set, folder: Path, alone: bool) -> bool:
    """A config serves a model when it names one of its files, or (for the only model in a folder)
    the folder itself or the pack Maya built inside it."""
    if any(p in files for p in paths):
        return True
    return alone and any(p == folder or (p.parent == folder and p.is_dir() and not any(p.glob("*.gguf")))
                         for p in paths)


def _maya_setup_args(m: dict) -> list[str] | None:
    """`maya.sh --setup` options that use this library file where it is, or None."""
    path, name, arch = m["path"], m["name"], m.get("arch")
    if m.get("adapter"):
        return None
    if arch in MAYA_GLM_ARCHS:
        return ["--gguf-dir", path]
    pub = MAYA_PUBLISHED_RE.match(name)
    if pub:
        return ["--model", pub.group(1), "--model-dir", str(Path(path).parent)]
    if arch == "qwen4exp" and re.search(r"qwen[-_. ]?4", name, re.I):
        return ["--model", "qwen4", "--model-dir", path]
    return None


def _roots() -> list[Path]:
    return [p for p in (Path(d).expanduser() for d in CFG.get("model_dirs") or []) if p.is_dir()]


def _exl3_folders() -> list[dict]:
    """EXL3 folders of the two model types Maya sets up from any folder (--model-dir)."""
    out = []
    for root in _roots():
        for idx in sorted(root.rglob("model.safetensors.index.json")):
            try:
                conf = json.loads((idx.parent / "config.json").read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(conf, dict) or conf.get("model_type") not in MAYA_EXL3_TYPES:
                continue
            if "exl3" not in json.dumps(conf.get("quantization_config") or {}).lower():
                continue
            size = sum(f.stat().st_size for f in idx.parent.glob("*.safetensors") if f.is_file())
            out.append({"path": str(idx.parent), "name": idx.parent.name, "size": size})
    return out


def maya_setup_ready() -> bool:
    d = MAYA._maya_dir()
    try:
        return "--gguf-dir" in (d / "maya.py").read_text(errors="replace")
    except OSError:
        return False


# ---------------------------------------------------------------- the answer
def engine_matches(models: list[dict], binary: str, refresh: bool = False) -> dict:
    """{"by_path": {library path: {"llama": bool|None, "engines": [entry]}}, "extra": [entry], "engines": {...}}

    An entry's `state` is "ready" (launch it), "setup" (Maya prepares the files first) or "off" (with
    `reason`; `refused` when Strata itself said no). `form`, `config` or `path` is what the matching
    launch call needs."""
    s_ok, a_ok = bool(strata_bin()), Path(AVALON_BIN).exists()
    m_dir = MAYA._maya_dir()
    m_ok, m_setup = m_dir.is_dir(), maya_setup_ready()
    packs = {p["path"]: p for p in _avalon_scan()}
    configs = []
    for c in MAYA.discover_configs():
        raw = MAYA._read_config_raw(Path(c["path"])) or {}
        configs.append({"pub": c, "paths": _maya_paths(raw, m_dir), "used": False})
    per_dir: dict = {}
    for m in models:
        d = os.path.realpath(Path(m["path"]).parent)
        per_dir[d] = per_dir.get(d, 0) + 1

    def config_entry(c: dict) -> dict:
        return {"engine": "maya", "state": "ready" if c["available"] else "off", "config": c["path"],
                "name": c["model_name"], "detail": c["filename"], "size_h": c["dir_size_h"], "ctx": c["ctx"],
                "reason": "" if c["available"] else f"engine not built: {Path(c['missing']).name}"}

    by_path, lib_files = {}, set()
    for m in models:
        shards = [s["path"] for s in m.get("shards") or []] or [m["path"]]
        files = {Path(os.path.realpath(p)) for p in shards}
        folder = Path(os.path.realpath(Path(m["path"]).parent))
        lib_files |= files | ({folder} if per_dir[str(folder)] == 1 else set())
        out = []
        if m.get("arch") in STRATA_ARCHS and not m.get("adapter"):
            out.append({"engine": "strata", "state": "ready" if s_ok else "off", "form": {"model_path": m["path"]},
                        "reason": "" if s_ok else "Strata is not installed"})
        if m["path"] in packs:
            out.append({"engine": "avalon", "state": "ready" if a_ok else "off", "path": m["path"],
                        "profile": "" if packs[m["path"]]["flash_next"] else "everyday",
                        "note": NO_IMAGES if packs[m["path"]]["no_images"] else "",
                        "reason": "" if a_ok else "Avalon is not built"})
        elif a_ok and llama_knows_arch(AVALON_BIN, m.get("arch") or "") and llama_knows_tokenizer(AVALON_BIN, m) is False:
            out.append({"engine": "avalon", "state": "off", "refused": True, "path": m["path"],
                        "reason": "this Avalon build is too old for it: it does not know how the model splits text. Update Avalon"})
        arch = m.get("arch")
        k = keyhole_check(m["path"], arch) if arch in KEYHOLE_FAMILIES and not m.get("adapter") else None
        # It answers for its other models too, which were never tried here. A refused Muse Glimmer has no family.
        if k and (k["family"] == KEYHOLE_FAMILIES[arch] or arch == "muse-glimmer" and not k["ok"]):
            out.append({"engine": "keyhole", "state": "ready" if k["ok"] else "off", "refused": not k["ok"], "path": m["path"],
                        "note": KEYHOLE_TEXT_ONLY if m.get("mmproj") else "", "reason": k["reason"]})
        hits = [c for c in configs if _uses_model(c["paths"], files, folder, per_dir[str(folder)] == 1)]
        for c in hits:
            c["used"] = True
            out.append(config_entry(c["pub"]))
        if not hits and _maya_setup_args(m):
            out.append({"engine": "maya", "state": "setup" if m_setup else "off", "path": m["path"],
                        "reason": "" if m_setup else ("this Maya checkout cannot set up your own files; update it"
                                                      if m_ok else f"Maya was not found at {m_dir}")})
        by_path[m["path"]] = {"llama": llama_loads(binary, m), "engines": out}

    extra, seen = [], set()
    listed = strata_installed(refresh)
    for row in listed["rows"]:
        form, source = _strata_launch_for(row)
        if source:
            seen.add(os.path.realpath(source))
            if Path(os.path.realpath(source)) in lib_files:
                continue            # already on its library row
        ok = row.get("component_status") == "present"
        extra.append({"engine": "strata", "state": "ready" if ok else "off", "form": form,
                      "name": str(row.get("name") or row["id"]), "detail": str(row["id"]), "ctx": row.get("context_tokens"),
                      "size_h": human_size(row["custom_bytes"]) if row.get("custom_bytes") else "",
                      "reason": "" if ok else str(row.get("refusal") or row.get("error") or "model files are missing")[:200]})
    for root in _roots():
        for f in sorted(root.rglob("*.strata")):
            if re.search(r"vision|engram|mmproj|mtp|draft", f.name, re.I) or os.path.realpath(f) in seen:
                continue
            seen.add(os.path.realpath(f))
            extra.append({"engine": "strata", "state": "ready" if s_ok else "off", "form": {"model_path": str(f)},
                          "name": f.stem, "detail": str(f), "size_h": human_size(f.stat().st_size),
                          "reason": "" if s_ok else "Strata is not installed"})
    for d in _exl3_folders():
        folder = Path(os.path.realpath(d["path"]))
        hits = [c for c in configs if _uses_model(c["paths"], set(), folder, True)]
        if not hits:
            extra.append({"engine": "maya", "state": "setup" if m_setup else "off", "path": d["path"], "name": d["name"],
                          "detail": d["path"], "size_h": human_size(d["size"]),
                          "reason": "" if m_setup else f"Maya was not found at {m_dir}"})
    extra += [config_entry(c["pub"]) for c in configs if not c["used"]]
    _strata_check([e for e in [x for v in by_path.values() for x in v["engines"]] + extra
                   if e["engine"] == "strata"], refresh)
    return {"by_path": by_path, "extra": extra,
            "engines": {"strata": {"installed": s_ok, "error": listed["error"]},
                        "avalon": {"installed": a_ok}, "keyhole": {"installed": bool(keyhole_bin())}, "maya": {"installed": m_ok, "dir": str(m_dir)}}}


def maya_setup_argv(path: str, models: list[dict]) -> list[str]:
    """Command that prepares one model for Maya without questions, downloads or a start. `path` must be
    a library model or a recognised EXL3 folder; anything else raises ValueError."""
    m = next((x for x in models if x["path"] == path), None)
    opts = _maya_setup_args(m) if m else \
        ["--model-dir", path] if any(d["path"] == path for d in _exl3_folders()) else None
    if not opts:
        raise ValueError("Maya cannot set up this model from its files")
    d = MAYA._maya_dir()
    py = d / ".venv/bin/python"
    head = [str(py), str(d / "maya.py")] if py.exists() else ["sh", str(d / "maya.sh")]
    # Port: Maya's default is 8080, which the panel refuses to start (see MayaMgr.start).
    return head + ["--setup", "--yes", "--plain", "--no-start", "--port", "8098"] + opts
