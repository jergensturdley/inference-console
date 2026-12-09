"""llama.cpp launch knobs (F1): speculation, reasoning/template, cache and slots, misc,
plus config export (bash, systemd --user, docker, --models-preset INI section).

Flag names, env vars and endpoints follow the upstream server README
(ggml-org/llama.cpp tools/server/README.md). Every knob is emitted only when the
binary's `--help` advertises a live (not removed) spelling of the flag.

panel.py glue:
  * `init(...)` injects the panel's helpers (status, build_args, atomic writes);
  * `router` is mounted with app.include_router;
  * ServerManager.build_args calls `extra_args(profile, knob_caps(binary, caps))`.
Per-model knob values live in the existing launch profile under the "knobs" key.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, NoReturn

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

# ---------------------------------------------------------------- upstream reference data
# Fallbacks used when `--help` can't be parsed (unknown build): the upstream lists.
SPEC_TYPES = ["none", "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash", "draft-dspark",
              "draft-dflash2", "draft-lilicorr", "ngram-simple", "ngram-map-k", "ngram-map-k4v",
              "ngram-mod", "ngram-cache"]
CHAT_TEMPLATES = [
    "bailing", "bailing-think", "bailing2", "chatglm3", "chatglm4", "chatml", "command-r", "deepseek",
    "deepseek-ocr", "deepseek2", "deepseek3", "exaone-moe", "exaone3", "exaone4", "falcon3", "gemma",
    "gigachat", "glmedge", "gpt-oss", "granite", "granite-4.0", "granite-4.1", "grok-2",
    "hunyuan-dense", "hunyuan-moe", "hunyuan-vl", "kimi-k2", "llama2", "llama2-sys", "llama2-sys-bos",
    "llama2-sys-strip", "llama3", "llama4", "megrez", "minicpm", "mistral-v1", "mistral-v3",
    "mistral-v3-tekken", "mistral-v7", "mistral-v7-tekken", "monarch", "openchat", "orion",
    "pangu-embedded", "phi3", "phi4", "rwkv-world", "seed_oss", "smolvlm", "solar-open", "vicuna",
    "vicuna-orca", "yandex", "zephyr"]
TOOLS = ["read_file", "file_glob_search", "grep_search", "exec_shell_command", "write_file",
         "edit_file", "get_info"]
REASONING = ["on", "off", "auto"]
REASONING_FORMATS = ["none", "deepseek", "deepseek-legacy", "auto"]
REASONING_EFFORTS = ["default", "minimal", "low", "medium", "high", "xhigh", "max"]
DRAFT_KV_TYPES = ["f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"]
DOCKER_IMAGES = {"rocm": "ghcr.io/ggml-org/llama.cpp:server-rocm",
                 "vulkan": "ghcr.io/ggml-org/llama.cpp:server-vulkan"}

# Knob table: key -> (flag spellings, newest first; kind; extra).
# kinds: choice (one of list), multi (comma list of choices), int (min), str, path, bool, tri.
KNOBS: dict[str, tuple] = {
    # speculation
    "spec_type":         (("--spec-type",), "multi", "spec_types"),
    "device_draft":      (("--spec-draft-device", "--device-draft", "-devd"), "str", r"^[\w.,:/-]{1,120}$"),
    "gpu_layers_draft":  (("--spec-draft-ngl", "--gpu-layers-draft", "-ngld"), "str", r"^(\d{1,4}|auto|all)$"),
    "n_cpu_moe_draft":   (("--spec-draft-n-cpu-moe", "--n-cpu-moe-draft", "-ncmoed"), "int", 0),
    "ctk_draft":         (("--spec-draft-type-k", "--cache-type-k-draft", "-ctkd"), "choice", DRAFT_KV_TYPES),
    "ctv_draft":         (("--spec-draft-type-v", "--cache-type-v-draft", "-ctvd"), "choice", DRAFT_KV_TYPES),
    # reasoning / template / tools
    "reasoning":         (("--reasoning", "-rea"), "choice", REASONING),
    "reasoning_format":  (("--reasoning-format",), "choice", REASONING_FORMATS),
    "reasoning_budget":  (("--reasoning-budget",), "int", -1),
    "reasoning_budget_message": (("--reasoning-budget-message",), "str", r"^[^\n\r]{1,400}$"),
    "reasoning_effort":  (("--reasoning-effort",), "choice", REASONING_EFFORTS),
    "chat_template":     (("--chat-template",), "choice", "chat_templates"),
    "chat_template_file": (("--chat-template-file",), "path", None),
    "tools":             (("--tools",), "multi", "tools"),
    # cache
    "cache_reuse":       (("--cache-reuse",), "int", 0),
    "cache_ram":         (("--cache-ram", "-cram"), "int", -1),
    "ctx_checkpoints":   (("--ctx-checkpoints", "--swa-checkpoints", "-ctxcp"), "int", 0),
    "swa_full":          (("--swa-full",), "bool", None),
    "kv_unified":        ((("--kv-unified", "-kvu"), ("--no-kv-unified", "-no-kvu")), "tri", None),
    "slot_save_path":    (("--slot-save-path",), "slots", None),
    # misc
    "sleep_idle_seconds": (("--sleep-idle-seconds",), "int", 1),
    "fit_target":        (("--fit-target", "-fitt"), "str", r"^\d{1,6}(,\d{1,6}){0,15}$"),
    "fit_ctx":           (("--fit-ctx", "-fitc"), "int", 0),
    "no_kv_offload":     (("--no-kv-offload", "-nkvo"), "bool", None),
    "no_webui":          (("--no-webui", "--no-ui"), "bool", None),
}
FAMILY_REASONING_RE = re.compile(r"qwen3|qwq|deepseek[-_.]?r1|glm[-_.]?(4\.[5-9]|z1|5)|glm[-_.]?4[-_.]?moe", re.I)

# ---------------------------------------------------------------- export flag table
# (aliases, takes_value, env var or None, negative aliases, preset key). From upstream README.
_F = [
    (("-m", "--model"), True, "LLAMA_ARG_MODEL", (), "model"),
    (("--host",), True, "LLAMA_ARG_HOST", (), "host"),
    (("--port",), True, "LLAMA_ARG_PORT", (), "port"),
    (("-c", "--ctx-size"), True, "LLAMA_ARG_CTX_SIZE", (), "ctx-size"),
    (("-a", "--alias"), True, "LLAMA_ARG_ALIAS", (), "alias"),
    (("-ngl", "--gpu-layers", "--n-gpu-layers"), True, "LLAMA_ARG_N_GPU_LAYERS", (), "n-gpu-layers"),
    (("-t", "--threads"), True, "LLAMA_ARG_THREADS", (), "threads"),
    (("-tb", "--threads-batch"), True, None, (), "threads-batch"),
    (("--jinja", "--no-jinja"), False, "LLAMA_ARG_JINJA", ("--no-jinja",), "jinja"),
    (("-dev", "--device"), True, "LLAMA_ARG_DEVICE", (), "device"),
    (("-ot", "--override-tensor"), True, "LLAMA_ARG_OVERRIDE_TENSOR", (), "override-tensor"),
    (("-ncmoe", "--n-cpu-moe"), True, "LLAMA_ARG_N_CPU_MOE", (), "n-cpu-moe"),
    (("-fa", "--flash-attn"), True, "LLAMA_ARG_FLASH_ATTN", (), "flash-attn"),
    (("-ctk", "--cache-type-k"), True, "LLAMA_ARG_CACHE_TYPE_K", (), "cache-type-k"),
    (("-ctv", "--cache-type-v"), True, "LLAMA_ARG_CACHE_TYPE_V", (), "cache-type-v"),
    (("-np", "--parallel"), True, "LLAMA_ARG_N_PARALLEL", (), "parallel"),
    (("-b", "--batch-size"), True, "LLAMA_ARG_BATCH", (), "batch-size"),
    (("-ub", "--ubatch-size"), True, "LLAMA_ARG_UBATCH", (), "ubatch-size"),
    (("-ts", "--tensor-split"), True, "LLAMA_ARG_TENSOR_SPLIT", (), "tensor-split"),
    (("--keep",), True, None, (), "keep"),
    (("--mlock",), False, None, (), "mlock"),
    (("--no-mmap",), False, None, (), "no-mmap"),
    (("--metrics",), False, "LLAMA_ARG_ENDPOINT_METRICS", (), "metrics"),
    (("-mm", "--mmproj"), True, "LLAMA_ARG_MMPROJ", (), "mmproj"),
    (("--api-key",), True, "LLAMA_API_KEY", (), "api-key"),
    (("--spec-draft-model", "-md", "--model-draft"), True, "LLAMA_ARG_SPEC_DRAFT_MODEL", (), "model-draft"),
    (("--spec-draft-n-max",), True, "LLAMA_ARG_SPEC_DRAFT_N_MAX", (), "spec-draft-n-max"),
    (("--spec-draft-n-min",), True, "LLAMA_ARG_SPEC_DRAFT_N_MIN", (), "spec-draft-n-min"),
    (("--draft-max", "--draft", "--draft-n"), True, None, (), "draft-max"),
    (("--draft-min", "--draft-n-min"), True, None, (), "draft-min"),
    (("--spec-type",), True, "LLAMA_ARG_SPEC_TYPE", (), "spec-type"),
    (("--spec-draft-device", "-devd", "--device-draft"), True, None, (), "device-draft"),
    (("--spec-draft-ngl", "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft"), True,
     "LLAMA_ARG_N_GPU_LAYERS_DRAFT", (), "gpu-layers-draft"),
    (("--spec-draft-n-cpu-moe", "--spec-draft-ncmoe", "-ncmoed", "--n-cpu-moe-draft"), True,
     "LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE", (), "n-cpu-moe-draft"),
    (("--spec-draft-type-k", "-ctkd", "--cache-type-k-draft"), True,
     "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", (), "cache-type-k-draft"),
    (("--spec-draft-type-v", "-ctvd", "--cache-type-v-draft"), True,
     "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", (), "cache-type-v-draft"),
    (("-rea", "--reasoning"), True, "LLAMA_ARG_REASONING", (), "reasoning"),
    (("--reasoning-format",), True, "LLAMA_ARG_THINK", (), "reasoning-format"),
    (("--reasoning-budget",), True, "LLAMA_ARG_THINK_BUDGET", (), "reasoning-budget"),
    (("--reasoning-budget-message",), True, "LLAMA_ARG_THINK_BUDGET_MESSAGE", (), "reasoning-budget-message"),
    (("--reasoning-effort",), True, "LLAMA_ARG_REASONING_EFFORT", (), "reasoning-effort"),
    (("--chat-template",), True, "LLAMA_ARG_CHAT_TEMPLATE", (), "chat-template"),
    (("--chat-template-file",), True, "LLAMA_ARG_CHAT_TEMPLATE_FILE", (), "chat-template-file"),
    (("--tools",), True, "LLAMA_ARG_TOOLS", (), "tools"),
    (("--cache-reuse",), True, "LLAMA_ARG_CACHE_REUSE", (), "cache-reuse"),
    (("-cram", "--cache-ram"), True, "LLAMA_ARG_CACHE_RAM", (), "cache-ram"),
    (("-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"), True, "LLAMA_ARG_CTX_CHECKPOINTS", (), "ctx-checkpoints"),
    (("--swa-full",), False, "LLAMA_ARG_SWA_FULL", (), "swa-full"),
    (("-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified"), False, "LLAMA_ARG_KV_UNIFIED",
     ("-no-kvu", "--no-kv-unified"), "kv-unified"),
    (("--slot-save-path",), True, "LLAMA_ARG_SLOT_SAVE_PATH", (), "slot-save-path"),
    (("--sleep-idle-seconds",), True, None, (), "sleep-idle-seconds"),
    (("-fitt", "--fit-target"), True, "LLAMA_ARG_FIT_TARGET", (), "fit-target"),
    (("-fitc", "--fit-ctx"), True, "LLAMA_ARG_FIT_CTX", (), "fit-ctx"),
    (("-fit", "--fit"), True, "LLAMA_ARG_FIT", (), "fit"),
    (("-kvo", "--kv-offload", "-nkvo", "--no-kv-offload"), False, "LLAMA_ARG_KV_OFFLOAD",
     ("-nkvo", "--no-kv-offload"), "kv-offload"),
    (("--ui", "--webui", "--no-ui", "--no-webui"), False, "LLAMA_ARG_UI", ("--no-ui", "--no-webui"), "webui"),
]
FLAGS: dict[str, dict] = {}
for _al, _val, _env, _neg, _key in _F:
    for _a in _al:
        FLAGS[_a] = {"value": _val, "env": _env, "neg": _a in _neg, "key": _key}
# Values that llama.cpp takes as one comma list but the panel passes as separate tokens.
_COMMA_JOIN = {"override-tensor", "tensor-split"}
# Router-controlled preset keys (upstream: removed or overwritten on load).
_PRESET_SKIP = {"host", "port", "api-key", "alias"}
_PATH_KEYS = {"model", "mmproj", "model-draft", "chat-template-file"}

# ---------------------------------------------------------------- dependency injection
DEPS: dict[str, Any] = {
    "app_dir": Path.home() / ".local/share/inference-console",
    "status": lambda: {"running": False},          # MGR.status()-shaped dict
    "launch_opts": lambda: {},                      # running server's launch opts (incl. knobs)
    "build_args": None,                             # (model, opts: dict, port) -> argv list
    "default_port": lambda: 8830,
    "atomic_write": None,                           # panel._atomic_write
    "server_binary": lambda: "llama-server",
}


def init(**kw) -> None:
    DEPS.update({k: v for k, v in kw.items() if v is not None})


def slot_dir() -> Path:
    return Path(DEPS["app_dir"]) / "slots"


def _write(path: Path, data: str) -> None:
    w = DEPS.get("atomic_write")
    if w:
        w(path, data)
    else:   # standalone use (tests without the panel)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(data)
        os.replace(tmp, path)


# ---------------------------------------------------------------- capabilities
_help_cache: dict = {}


def _help_text(binary: str) -> str | None:
    """`--help` once per binary build; None when the binary is missing."""
    try:
        st = os.stat(binary)
    except OSError:
        return None
    key = (binary, st.st_mtime_ns)
    if key not in _help_cache:
        try:
            txt = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=20).stdout or ""
        except Exception:
            txt = ""
        _help_cache.clear()
        _help_cache[key] = txt
    return _help_cache[key]


def _flag_live(help_txt: str, flag: str) -> bool:
    """Advertised in the flag column of --help and not marked removed/deprecated
    (same rule as panel.bin_caps)."""
    lines = help_txt.splitlines()
    for i, ln in enumerate(lines):
        # short aliases are padded ("-kvu,  --kv-unified"): keep the alias list together
        head = re.split(r"\s{2,}", re.sub(r",\s+", ", ", ln.strip()), maxsplit=1)[0]
        if re.search(r"(?:^|[\s,])" + re.escape(flag) + r"(?![\w-])", head):
            entry = ln
            if i + 1 < len(lines) and not lines[i + 1].lstrip().startswith("-"):
                entry += " " + lines[i + 1]
            return not re.search(r"\b(removed|deprecated)\b", entry, re.I)
    return False


def _help_list(help_txt: str, pattern: str) -> list[str]:
    m = re.search(pattern, help_txt, re.S)
    if not m:
        return []
    return [t for t in re.split(r"[\s,]+", m.group(1).strip()) if re.match(r"^[\w.-]+$", t)]


def parse_help(help_txt: str | None) -> dict:
    """Knob capabilities from --help text. Empty text (unknown build) assumes modern upstream,
    except `slot_save_default`, which needs the flag to be seen for real."""
    out: dict[str, Any] = {"lk_known": bool(help_txt)}
    if help_txt is None:
        out.update(lk_exists=False, lk_flags={}, spec_types=[], chat_templates=[], tools=[])
        return out
    out["lk_exists"] = True
    flags = {}
    for key, (spell, kind, _x) in KNOBS.items():
        cands = spell[0] + spell[1] if kind == "tri" else spell
        if not help_txt:
            flags[key] = cands[0]
            continue
        live = next((f for f in cands if _flag_live(help_txt, f)), None)
        if kind == "tri" and live:
            pos = next((f for f in spell[0] if _flag_live(help_txt, f)), None)
            neg = next((f for f in spell[1] if _flag_live(help_txt, f)), None)
            live = (pos, neg) if pos and neg else None
        flags[key] = live
    if not help_txt:
        flags["kv_unified"] = ("--kv-unified", "--no-kv-unified")
    out["lk_flags"] = flags
    st = _help_list(help_txt, r"--spec-type\s+([\w,-]+)") if help_txt else []
    out["spec_types"] = st or (SPEC_TYPES if not help_txt or flags.get("spec_type") else [])
    ct = _help_list(help_txt, r"list of built-in templates:\s*\n?\s*([\w.,\s-]+?)(?:\n\s*\n|\n\s*\(env|\n\s*-|$)") if help_txt else []
    out["chat_templates"] = ct or CHAT_TEMPLATES
    tl = _help_list(help_txt, r"available tools:\s*([\w,\s]+?)(?:\n\s*note|\n\s*\(env|\n\s*-|$)") if help_txt else []
    out["tools"] = tl or TOOLS
    out["slot_save_default"] = bool(help_txt) and bool(flags.get("slot_save_path"))
    return out


def knob_caps(binary: str, caps: dict | None = None) -> dict:
    """bin_caps() plus the knob flags this module needs (parsed from the same --help)."""
    merged = dict(caps or {})
    merged.update(parse_help(_help_text(binary)))
    return merged


# ---------------------------------------------------------------- arg builder
def _bad(msg: str) -> NoReturn:
    raise HTTPException(400, msg)


def _blank(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def normalize(knobs: dict | None, caps: dict) -> dict:
    """Validate and coerce user knob values; unknown keys and blanks are dropped."""
    out: dict[str, Any] = {}
    for key, val in (knobs or {}).items():
        if key not in KNOBS or _blank(val) or val is False:
            continue
        _spell, kind, extra = KNOBS[key]
        if kind == "bool":
            out[key] = bool(val)
        elif kind == "int":
            try:
                iv = int(val)
            except (TypeError, ValueError):
                _bad(f"{key}: expected an integer")
            if iv < extra:
                _bad(f"{key}: must be >= {extra}")
            out[key] = iv
        elif kind == "choice":
            allowed = caps.get(extra) if isinstance(extra, str) else extra
            sval = str(val).strip()
            if allowed and sval not in allowed:
                _bad(f"{key}: {sval!r} is not one of {', '.join(allowed)}")
            out[key] = sval
        elif kind == "multi":
            allowed = list(caps.get(extra) or [])
            if extra == "tools":
                allowed.append("all")
            items = [t for t in re.split(r"[,\s]+", str(val).strip()) if t]
            bad = [t for t in items if allowed and t not in allowed]
            if bad:
                _bad(f"{key}: unsupported value(s) {', '.join(bad)}"
                     + (f" (this build accepts: {', '.join(allowed)})" if allowed else ""))
            out[key] = ",".join(items)
        elif kind == "str":
            sval = str(val).strip()
            if not re.match(extra, sval):
                _bad(f"{key}: invalid value {sval!r}")
            out[key] = sval
        elif kind == "path":
            p = Path(str(val).strip()).expanduser()
            if not p.is_file():
                _bad(f"{key}: file not found: {p}")
            out[key] = str(p)
        elif kind == "tri":
            sval = str(val).strip().lower()
            if sval in ("on", "off"):
                out[key] = sval
            elif sval not in ("", "auto", "default"):
                _bad(f"{key}: expected on, off or auto")
        elif kind == "slots":
            sval = str(val).strip()
            if sval.lower() in ("off", "none", "disabled"):
                out[key] = "off"
            elif sval:
                out[key] = str(Path(sval).expanduser())
    if "chat_template" in out and "chat_template_file" in out:
        _bad("set either chat_template or chat_template_file, not both")
    return out


def extra_args(profile: dict, caps: dict) -> list[str]:
    """Launch flags for the knobs in profile["knobs"], filtered by caps (from knob_caps()).
    profile["draft"] is the draft model the core builder already passed as --model-draft."""
    if not caps.get("lk_exists", True) and "lk_flags" in caps:
        return []
    flags = caps.get("lk_flags") or {}
    kn = normalize(profile.get("knobs") or {}, caps)
    draft = str(profile.get("draft") or "").strip()
    args: list[str] = []
    # Upstream defaults --spec-type to none, so a draft model alone would not speculate.
    # An MTP head is not a standalone draft model: loading one as draft-simple crashes
    # llama-server (SIGSEGV during load), so MTP files get draft-mtp like propose() offers.
    if draft and caps.get("draft", True) and "spec_type" not in kn and flags.get("spec_type"):
        allowed = caps.get("spec_types") or SPEC_TYPES
        want = "draft-mtp" if re.search(r"mtp", Path(draft).name, re.I) else "draft-simple"
        if want in allowed:
            kn = {"spec_type": want, **kn}
    for key in KNOBS:
        if key == "slot_save_path":
            continue
        if key not in kn:
            continue
        flag = flags.get(key)
        if not flag:
            continue    # this build doesn't support it: never emit a flag it would reject
        kind = KNOBS[key][1]
        val = kn[key]
        if kind == "bool":
            args.append(flag)
        elif kind == "tri":
            args.append(flag[0] if val == "on" else flag[1])
        else:
            args += [flag, str(val)]
    ssp = kn.get("slot_save_path")
    if flags.get("slot_save_path") and ssp != "off":
        if ssp:
            args += [flags["slot_save_path"], ssp]
        elif caps.get("slot_save_default"):
            # llama-server rejects a missing directory and exits, so a fresh install
            # could not launch anything until the user saved a slot by hand.
            try:
                slot_dir().mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            args += [flags["slot_save_path"], str(slot_dir())]
    return args


def warnings(profile: dict, caps: dict) -> list[str]:
    out = []
    kn = normalize(profile.get("knobs") or {}, caps)
    flags = caps.get("lk_flags") or {}
    draft = str(profile.get("draft") or "").strip()
    st = [t for t in kn.get("spec_type", "").split(",") if t]
    needs_draft = [t for t in st if t in ("draft-simple", "draft-eagle3", "draft-dflash", "draft-dspark",
                                          "draft-dflash2", "draft-lilicorr")]
    if needs_draft and not draft:
        out.append(f"{', '.join(needs_draft)} needs a draft model; n-gram modes do not")
    if draft and not st and flags.get("spec_type"):
        out.append("no --spec-type chosen: draft-simple will be used (upstream default is none)")
    for k in kn:
        if KNOBS[k][1] != "slots" and not flags.get(k):
            out.append(f"{KNOBS[k][0][0] if KNOBS[k][1] != 'tri' else '--kv-unified'} is not supported "
                       "by this llama-server build and will be skipped")
    if kn.get("tools"):
        out.append("--tools exposes file and shell access over the API; keep the server on 127.0.0.1")
    return out


def propose(model_path: str, draft: str = "") -> dict:
    """Per-family defaults the UI offers; nothing is applied without the user's confirmation."""
    name = Path(model_path or "").name
    prop, why = {}, []
    if FAMILY_REASONING_RE.search(name):
        prop["reasoning_format"] = "deepseek"
        why.append("thinking model: --reasoning-format deepseek puts thoughts in reasoning_content")
    if draft and re.search(r"mtp", Path(draft).name, re.I):
        prop["spec_type"] = "draft-mtp"
        why.append("draft file looks like an MTP head: --spec-type draft-mtp")
    return {"knobs": prop, "notes": why}


# ---------------------------------------------------------------- export
def _split_groups(args: list[str]) -> tuple[str, list[tuple[str, list[str]]]]:
    """argv -> (binary, [(flag, values)]). Known value flags take the next token even if it
    starts with '-' (e.g. --reasoning-budget -1); extra bare tokens attach to the flag."""
    binary = args[0] if args and not args[0].startswith("-") else "llama-server"
    rest = args[1:] if args and not args[0].startswith("-") else list(args)
    groups: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(rest):
        a = rest[i]
        if a.startswith("-") and not re.match(r"^-\d", a):
            vals: list[str] = []
            if "=" in a and a.startswith("--"):
                a, v = a.split("=", 1)
                vals.append(v)
            elif FLAGS.get(a, {}).get("value") and i + 1 < len(rest):
                vals.append(rest[i + 1]); i += 1
            while i + 1 < len(rest) and (not rest[i + 1].startswith("-") or re.match(r"^-\d", rest[i + 1])):
                vals.append(rest[i + 1]); i += 1
            groups.append((a, vals))
        elif groups:
            groups[-1][1].append(a)
        i += 1
    return binary, groups


def _mask(groups):
    """Drop --api-key from the groups; report whether one was present."""
    had = any(f == "--api-key" for f, _ in groups)
    return [(f, v) for f, v in groups if f != "--api-key"], had


def _group_val(f: str, vals: list[str]) -> str | None:
    info = FLAGS.get(f) or {}
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    if info.get("key") in _COMMA_JOIN:
        return ",".join(vals)
    return None


def _model_alias(groups) -> str:
    for f, v in groups:
        if f in ("-a", "--alias") and v:
            return v[0]
    for f, v in groups:
        if f in ("-m", "--model") and v:
            return Path(v[0]).stem
    return "llama-server"


def export_sh(args: list[str]) -> str:
    binary, groups = _split_groups(args)
    groups, had_key = _mask(groups)
    lines = ["#!/usr/bin/env bash", "# llama-server launch exported by Inference Console", "set -euo pipefail"]
    if had_key:
        lines.append(': "${LLAMA_API_KEY:?export LLAMA_API_KEY first}"')
    parts = [shlex.quote(binary)] + [" ".join([shlex.quote(f)] + [shlex.quote(x) for x in v]) for f, v in groups]
    if had_key:
        parts.append('--api-key "${LLAMA_API_KEY}"')
    lines.append("exec " + " \\\n  ".join(parts))
    return "\n".join(lines) + "\n"


def _sd_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")


def _sd_word(s: str) -> str:
    e = _sd_escape(s).replace("$", "$$")
    return f'"{e}"' if (not s or re.search(r"[\s\"';\\]", s)) else e


def export_systemd(args: list[str]) -> str:
    binary, groups = _split_groups(args)
    groups, had_key = _mask(groups)
    alias = _model_alias(groups)
    env: dict[str, str] = {}
    exec_rest: list[str] = []
    seen_env: set[str] = set()
    counts: dict[str, int] = {}
    for f, _v in groups:
        e = (FLAGS.get(f) or {}).get("env")
        if e:
            counts[e] = counts.get(e, 0) + 1
    for f, vals in groups:
        info = FLAGS.get(f) or {}
        e = info.get("env")
        val = _group_val(f, vals) if info.get("value") else None
        ok = e and counts.get(e) == 1 and e not in seen_env
        if ok and info.get("value") and val is not None:
            env[e] = val
        elif ok and not info.get("value") and not vals:
            env[e] = "false" if info.get("neg") else "true"
        else:
            exec_rest += [f] + vals
            continue
        seen_env.add(e)
    out = ["# ~/.config/systemd/user/llama-server-%s.service" % re.sub(r"[^\w.-]", "_", alias),
           "# systemctl --user daemon-reload && systemctl --user enable --now "
           "llama-server-%s" % re.sub(r"[^\w.-]", "_", alias),
           "[Unit]", f"Description=llama-server ({alias})", "After=network-online.target", "",
           "[Service]", "Type=simple"]
    for k, v in env.items():
        out.append(f'Environment="{k}={_sd_escape(v)}"')
    if had_key:
        out.append("# put LLAMA_API_KEY=... in this file (chmod 600)")
        out.append("EnvironmentFile=%h/.config/llama-server/env")
    out.append("ExecStart=" + " ".join(_sd_word(x) for x in [binary] + exec_rest))
    out += ["Restart=on-failure", "RestartSec=5", "", "[Install]", "WantedBy=default.target"]
    return "\n".join(out) + "\n"


def export_docker(args: list[str], backend: str = "rocm") -> str:
    if backend not in DOCKER_IMAGES:
        _bad(f"backend must be one of {', '.join(DOCKER_IMAGES)}")
    _binary, groups = _split_groups(args)
    groups, had_key = _mask(groups)
    alias = _model_alias(groups)
    host, port = "127.0.0.1", "8080"
    mounts: dict[str, str] = {}
    rest: list[tuple[str, list[str]]] = []
    for f, vals in groups:
        key = (FLAGS.get(f) or {}).get("key")
        if key == "host":
            host = vals[0] if vals else host
            continue
        if key == "port":
            port = vals[0] if vals else port
            continue
        if key in _PATH_KEYS and vals:
            d = str(Path(vals[0]).parent)
            mounts.setdefault(d, "ro")
        if key == "slot-save-path" and vals:
            mounts[vals[0]] = "rw"
        rest.append((f, vals))
    bind = "0.0.0.0" if host in ("0.0.0.0", "::") else "127.0.0.1"
    lines = ["docker run -d --name " + shlex.quote("llama-" + re.sub(r"[^\w.-]", "_", alias)),
             "--restart unless-stopped"]
    if backend == "rocm":
        lines.append("--device /dev/kfd --device /dev/dri")
        lines.append("--security-opt seccomp=unconfined")
    else:
        lines.append("--device /dev/dri")
    lines.append('--group-add video --group-add "$(getent group render | cut -d: -f3)"')
    lines.append(f"-p {bind}:{shlex.quote(port)}:{shlex.quote(port)}")
    for d, mode in mounts.items():
        lines.append("-v " + shlex.quote(f"{d}:{d}" + (":ro" if mode == "ro" else "")))
    if had_key:
        lines.append("-e LLAMA_API_KEY")
    lines.append(DOCKER_IMAGES[backend])
    lines.append("--host 0.0.0.0 --port " + shlex.quote(port))
    for f, vals in rest:
        lines.append(" ".join([shlex.quote(f)] + [shlex.quote(v) for v in vals]))
    head = "# needs LLAMA_API_KEY exported in this shell\n" if had_key else ""
    return head + " \\\n  ".join(lines) + "\n"


def preset_section(model_path: str, args: list[str]) -> str:
    """One `--models-preset` INI section for this model and argv (F3 builds the full file).
    Router-controlled keys (host, port, api-key, alias) are left out, as upstream drops them."""
    _binary, groups = _split_groups(list(args))
    name = re.sub(r"[\[\]\n\r]", "_", Path(model_path).stem) or "model"
    lines = [f"[{name}]", f"model = {model_path}"]
    seen = {"model"}
    for f, vals in groups:
        info = FLAGS.get(f)
        key = info["key"] if info else f.lstrip("-")
        if key in _PRESET_SKIP or key == "model":
            continue
        if info and not info["value"] and not vals:
            if info["neg"] and info["env"]:
                k, v = info["env"], "false"     # env names are valid preset keys
            else:
                k, v = (f.lstrip("-") if info["neg"] else key), "true"
        else:
            v = _group_val(f, vals) if info else (" ".join(vals) if vals else "true")
            if v is None:
                v = ",".join(vals)
            k = key
        if k in seen:
            continue
        seen.add(k)
        lines.append(f"{k} = {str(v).replace(chr(10), ' ')}")
    return "\n".join(lines) + "\n"


def export(fmt: str, args: list[str], model_path: str, backend: str = "rocm") -> dict:
    alias = re.sub(r"[^\w.-]", "_", Path(model_path).stem or "llama-server")
    if fmt == "sh":
        return {"text": export_sh(args), "filename": f"llama-{alias}.sh", "mime": "text/x-shellscript"}
    if fmt == "systemd":
        return {"text": export_systemd(args), "filename": f"llama-server-{alias}.service", "mime": "text/plain"}
    if fmt == "docker":
        return {"text": export_docker(args, backend), "filename": f"llama-{alias}-docker.sh", "mime": "text/x-shellscript"}
    if fmt == "ini":
        return {"text": preset_section(model_path, args), "filename": f"{alias}.ini", "mime": "text/plain"}
    _bad("format must be sh, systemd, docker or ini")


# ---------------------------------------------------------------- slots
_SLOT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def _running() -> dict:
    st = DEPS["status"]() or {}
    if not st.get("running") or not st.get("port"):
        raise HTTPException(409, "no llama.cpp server is running")
    return st


def _server_slot_dir(st: dict) -> Path | None:
    """--slot-save-path from the running command; None when the server has none."""
    try:
        argv = shlex.split(st.get("cmd") or "")
    except ValueError:
        argv = []
    for i, a in enumerate(argv):
        if a == "--slot-save-path" and i + 1 < len(argv):
            return Path(argv[i + 1])
        if a.startswith("--slot-save-path="):
            return Path(a.split("=", 1)[1])
    return None


def _lib_path(d: Path) -> Path:
    return d / "library.json"


def library(d: Path | None = None) -> list[dict]:
    d = d or slot_dir()
    try:
        items = json.loads(_lib_path(d).read_text())
    except Exception:
        items = []
    out = []
    for it in items if isinstance(items, list) else []:
        f = d / str(it.get("file", ""))
        if f.is_file():
            it = {**it, "size": f.stat().st_size}
            out.append(it)
    return out


def _lib_save(d: Path, items: list[dict]) -> None:
    _write(_lib_path(d), json.dumps(items, indent=1))


def _slot_file(name: str) -> str:
    name = (name or "").strip()
    if not _SLOT_NAME_RE.match(name) or ".." in name:
        _bad("slot file name: letters, digits, . _ - only (max 80)")
    if name == "library.json":
        _bad("reserved name")
    return name if name.endswith(".bin") else name + ".bin"


def _srv(st: dict, method: str, path: str, **kw):
    url = f"http://127.0.0.1:{st['port']}{path}"
    try:
        r = httpx.request(method, url, timeout=kw.pop("timeout", 120.0), **kw)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"llama-server unreachable: {e}")
    try:
        body = r.json()
    except Exception:
        body = {"text": r.text[:400]}
    if r.status_code >= 400:
        if not isinstance(body, dict):
            body = {"text": str(body)[:400]}
        msg = body.get("error", {}).get("message") if isinstance(body.get("error"), dict) else None
        raise HTTPException(r.status_code if r.status_code < 500 else 502,
                            msg or body.get("error") or body.get("text") or f"HTTP {r.status_code}")
    return body


def slot_action(slot_id: int, action: str, filename: str = "") -> dict:
    if action not in ("save", "restore", "erase"):
        _bad("action must be save, restore or erase")
    st = _running()
    d = _server_slot_dir(st)
    if action != "erase" and d is None:
        raise HTTPException(409, "this server was launched without --slot-save-path; relaunch it "
                                 "(Advanced > Cache) to save or restore slots")
    if action == "erase" or d is None:
        return _srv(st, "POST", f"/slots/{int(slot_id)}?action=erase", json={})
    fn = _slot_file(filename)
    items = library(d) if d.is_dir() else []
    if action == "restore":
        ent = next((x for x in items if x.get("file") == fn), None)
        if not ent:
            raise HTTPException(404, f"{fn} is not in the slot library")
        if ent.get("model") != st.get("model"):
            raise HTTPException(409, f"{fn} was saved from {Path(ent.get('model') or '?').name}; "
                                     f"the running model is {Path(st.get('model') or '?').name}")
        return _srv(st, "POST", f"/slots/{int(slot_id)}?action=restore", json={"filename": fn})
    res = _srv(st, "POST", f"/slots/{int(slot_id)}?action=save", json={"filename": fn})
    items = [x for x in items if x.get("file") != fn]
    size = (d / fn).stat().st_size if (d / fn).is_file() else int(res.get("n_written") or 0)
    items.append({"file": fn, "name": fn[:-4], "model": st.get("model") or "",
                  "alias": st.get("alias") or "", "slot": int(slot_id),
                  "n_tokens": int(res.get("n_saved") or 0), "size": size, "date": time.time()})
    d.mkdir(parents=True, exist_ok=True)
    _lib_save(d, items)
    return {**res, "library": library(d)}


def library_delete(fn: str, d: Path | None = None) -> dict:
    d = d or slot_dir()
    fn = _slot_file(fn)
    items = [x for x in library(d) if x.get("file") != fn]
    try:
        (d / fn).unlink()
    except FileNotFoundError:
        pass
    _lib_save(d, items)
    return {"deleted": fn, "library": items}


# ---------------------------------------------------------------- telemetry
def parse_metrics(text: str) -> dict:
    """Speculative acceptance from upstream /metrics counters."""
    vals: dict[str, float] = {}
    for ln in text.splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        parts = ln.split()
        name = parts[0].split("{")[0]
        if "{" in parts[0]:
            continue    # skip per-position labelled series
        try:
            vals[name] = float(parts[-1])
        except (ValueError, IndexError):
            pass
    g = lambda k: vals.get("llamacpp:" + k, vals.get("llamacpp_" + k))
    drafted, accepted = g("spec_decode_num_draft_tokens_total"), g("spec_decode_num_accepted_tokens_total")
    out = {"draft_tokens": drafted, "accepted_tokens": accepted,
           "drafts": g("spec_decode_num_drafts_total"), "accept_rate": None}
    if drafted:
        out["accept_rate"] = round(100.0 * (accepted or 0) / drafted, 1)
    return out


def stats() -> dict:
    st = DEPS["status"]() or {}
    if not st.get("running") or not st.get("port") or not st.get("ready"):
        return {"running": False}
    out: dict[str, Any] = {"running": True, "port": st["port"], "model": st.get("model"),
                           "slot_save": _server_slot_dir(st) is not None}
    try:
        r = httpx.get(f"http://127.0.0.1:{st['port']}/metrics", timeout=1.2)
        if r.status_code == 200:
            out["spec"] = parse_metrics(r.text)
    except httpx.HTTPError:
        pass
    try:
        r = httpx.get(f"http://127.0.0.1:{st['port']}/slots", timeout=1.2)
        if r.status_code == 200 and isinstance(r.json(), list):
            out["slots"] = [{"id": s.get("id", i), "busy": bool(s.get("is_processing")),
                             "n_ctx": s.get("n_ctx"), "speculative": s.get("speculative")}
                            for i, s in enumerate(r.json())]
    except (httpx.HTTPError, ValueError):
        pass
    try:
        argv = shlex.split(st.get("cmd") or "")
    except ValueError:
        argv = []
    out["webui"] = not any(a in ("--no-webui", "--no-ui") for a in argv)
    return out


# ---------------------------------------------------------------- API
router = APIRouter(prefix="/api/launch-knobs")

SAMPLE_CONVERSATION = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2 + 2?"},
    {"role": "assistant", "content": "4."},
    {"role": "user", "content": "And times 3?"},
]


class PreviewBody(BaseModel):
    model: str = ""
    draft: str = ""
    knobs: dict = {}


class ApplyTemplateBody(BaseModel):
    messages: list[dict] | None = None


class SlotBody(BaseModel):
    action: str
    filename: str = ""


class ExportBody(BaseModel):
    format: str = "sh"           # sh | systemd | docker | ini
    backend: str = "rocm"        # docker image: rocm | vulkan
    source: str = "form"         # form (launch dialog) | running
    form: dict = {}              # launch-dialog body (same shape as /api/server/start)


def _caps() -> dict:
    return knob_caps(DEPS["server_binary"]())


@router.get("/caps")
def api_caps():
    c = _caps()
    return {"exists": c.get("lk_exists", False), "known": c.get("lk_known", False),
            "supported": {k: bool(v) for k, v in (c.get("lk_flags") or {}).items()},
            "spec_types": c.get("spec_types") or [], "chat_templates": c.get("chat_templates") or [],
            "tools": c.get("tools") or [], "reasoning": REASONING, "reasoning_formats": REASONING_FORMATS,
            "reasoning_efforts": REASONING_EFFORTS, "draft_kv_types": DRAFT_KV_TYPES,
            "slot_dir": str(slot_dir()), "docker_backends": list(DOCKER_IMAGES)}


@router.post("/preview")
def api_preview(b: PreviewBody):
    c = _caps()
    prof = {"draft": b.draft, "knobs": b.knobs}
    try:
        args = extra_args(prof, c)
        warn = warnings(prof, c)
        err = None
    except HTTPException as e:
        args, warn, err = [], [], str(e.detail)
    return {"args": args, "warnings": warn, "error": err, "propose": propose(b.model, b.draft)}


@router.post("/apply-template")
def api_apply_template(b: ApplyTemplateBody):
    st = _running()
    res = _srv(st, "POST", "/apply-template", json={"messages": b.messages or SAMPLE_CONVERSATION},
               timeout=15.0)
    return {"prompt": res.get("prompt", ""), "model": st.get("model")}


@router.get("/slots")
def api_slots():
    st = _running()
    raw = _srv(st, "GET", "/slots", timeout=5.0)
    d = _server_slot_dir(st)
    slots = [{"id": s.get("id", i), "busy": bool(s.get("is_processing")), "n_ctx": s.get("n_ctx"),
              "id_task": s.get("id_task")} for i, s in enumerate(raw if isinstance(raw, list) else [])]
    return {"slots": slots, "slot_dir": str(d) if d else None, "model": st.get("model"),
            "library": library(d) if d else []}


@router.post("/slots/{slot_id}")
def api_slot_action(slot_id: int, b: SlotBody):
    return slot_action(slot_id, b.action, b.filename)


@router.get("/slots/library")
def api_slot_library():
    st = DEPS["status"]() or {}
    d = (_server_slot_dir(st) if st.get("running") else None) or slot_dir()
    return {"slot_dir": str(d), "library": library(d), "model": st.get("model")}


@router.delete("/slots/library/{fn}")
def api_slot_library_delete(fn: str):
    st = DEPS["status"]() or {}
    d = (_server_slot_dir(st) if st.get("running") else None) or slot_dir()
    return library_delete(fn, d)


@router.get("/stats")
def api_stats():
    return stats()


@router.post("/export")
def api_export(b: ExportBody):
    build = DEPS.get("build_args")
    if build is None:
        raise HTTPException(500, "export is not wired to the panel")
    if b.source == "running":
        st = _running()
        model = st.get("model") or ""
        opts = dict(DEPS["launch_opts"]() or {})
        port = st.get("port")
        if not opts:   # adopted server: export its actual command line
            try:
                args = shlex.split(st.get("cmd") or "")
            except ValueError:
                args = []
            if not args:
                raise HTTPException(409, "no launch options recorded for the running server")
            return export(b.format, args, model, b.backend)
    else:
        f = dict(b.form or {})
        model = str(f.pop("model", "") or "")
        if not model:
            _bad("form.model is required")
        f.pop("save_profile", None)
        opts, port = f, DEPS["default_port"]()
    args = build(model, opts, port)
    return export(b.format, args, model, b.backend)
