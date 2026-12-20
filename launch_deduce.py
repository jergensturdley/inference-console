"""Deduce a panel launch profile from a llama-server that was started outside the panel.

Inputs are what the running process exposes: its argv (/proc/<pid>/cmdline), its LLAMA_ARG_*
environment (/proc/<pid>/environ, how systemd units and docker often pass settings) and the
server's own /props (the effective context size when no flag set it). The result has the
same shape as a saved launch profile (launch-profiles.json), so it pre-fills the model's
launch form and a later panel launch reproduces the external one.

Flags the profile has a field for are mapped onto it; flags it has no field for (samplers,
--chat-template-kwargs, --cont-batching, --device ...) are carried over verbatim in
extra_args. Flags the panel always sets itself (model, host, port, alias, metrics) are
dropped, and the API key is never copied into a profile.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

from launch_knobs import FLAGS, KNOBS, _F

# preset key (from launch_knobs._F) -> launch-profile field
_PROFILE_KEYS = {
    "ctx-size": "ctx", "n-gpu-layers": "ngl", "threads": "threads", "threads-batch": "tbatch",
    "flash-attn": "fa", "cache-type-k": "ctk", "cache-type-v": "ctv", "parallel": "parallel",
    "batch-size": "batch", "ubatch-size": "ubatch", "n-cpu-moe": "ncmoe", "keep": "keep",
    "mlock": "mlock", "no-mmap": "no_mmap", "override-tensor": "ot", "tensor-split": "tensor_split",
    "jinja": "jinja", "model-draft": "draft", "spec-draft-n-max": "draft_max",
    "spec-draft-n-min": "draft_min", "draft-max": "draft_max", "draft-min": "draft_min",
}
_INT_FIELDS = {"ctx", "threads", "tbatch", "parallel", "batch", "ubatch", "ncmoe", "keep",
               "draft_max", "draft_min"}
# set by the panel itself on every launch, so not part of a profile
_PANEL_OWNED = {"model", "host", "port", "alias", "metrics"}
_SECRET = {"api-key", "api-key-file"}
_ON = {"1", "true", "on", "yes", "enabled"}
_OFF = {"0", "false", "off", "no", "disabled"}

# every spelling of every knob -> (knob key, kind, is the negative spelling)
_KNOB_SPELL: dict[str, tuple[str, str, bool]] = {}
for _k, (_spell, _kind, _x) in KNOBS.items():
    if _kind == "tri":
        for _s in _spell[0]:
            _KNOB_SPELL[_s] = (_k, _kind, False)
        for _s in _spell[1]:
            _KNOB_SPELL[_s] = (_k, _kind, True)
    else:
        for _s in _spell:
            _KNOB_SPELL[_s] = (_k, _kind, False)
# env var -> first spelling of the flag (only flags whose env var upstream documents)
_ENV_FLAG = {env: aliases[0] for aliases, _v, env, _n, _key in _F if env}
_ENV_FLAG.update({"LLAMA_ARG_N_GPU_LAYERS": "-ngl", "LLAMA_ARG_CTX_SIZE": "-c"})


def env_to_argv(env: dict[str, str]) -> list[str]:
    """LLAMA_ARG_* variables as the equivalent flags (llama-server reads both; argv wins)."""
    out: list[str] = []
    for name, val in sorted((env or {}).items()):
        flag = _ENV_FLAG.get(name)
        if not flag:
            continue
        meta = FLAGS.get(flag) or {}
        if meta.get("value", True):
            out += [flag, str(val)]
        elif str(val).strip().lower() in _ON:
            out.append(flag)
        elif str(val).strip().lower() in _OFF:
            neg = next((a for a in FLAGS if FLAGS[a]["key"] == meta.get("key") and FLAGS[a]["neg"]), None)
            if neg:
                out.append(neg)
    return out


def _groups(argv: list[str]) -> list[tuple[str, list[str]]]:
    """Split argv (binary excluded) into (flag, values). A flag the tables know takes exactly
    its arity; an unknown flag takes every following token that is not itself a flag."""
    out: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if "=" in tok and tok.startswith("--"):
            f, v = tok.split("=", 1)
            out.append((f, [v]))
            i += 1
            continue
        known = FLAGS.get(tok)
        kn = _KNOB_SPELL.get(tok)
        takes = known["value"] if known else (kn[1] not in ("bool", "tri") if kn else None)
        if tok in ("-fa", "--flash-attn"):
            # older builds: bare -fa means on; newer take on|off|auto
            nxt = argv[i + 1] if i + 1 < len(argv) else ""
            takes = nxt.lower() in ("on", "off", "auto", "1", "0", "true", "false")
        if takes is None:   # unknown flag: keep its values with it
            j = i + 1
            while j < len(argv) and not re.match(r"^--?[A-Za-z]", argv[j]):
                j += 1
            out.append((tok, argv[i + 1:j]))
            i = j
        elif takes:
            out.append((tok, argv[i + 1:i + 2]))
            i += 2
        else:
            out.append((tok, []))
            i += 1
    return out


def deduce(argv: list[str], env: dict[str, str] | None = None, props: dict | None = None,
           igpu_device: str | None = None, sibling_mmproj: str | None = None) -> dict[str, Any]:
    """Profile + a per-setting account of where each value came from.

    argv[0] is the binary. Returns {"profile", "model", "binary", "sources", "extra",
    "dropped", "notes"}; "profile" is ready for launch-profiles.json."""
    env_args = env_to_argv(env or {})
    groups = _groups(env_args) + _groups(list(argv[1:]))   # argv after env: last one wins
    prof: dict[str, Any] = {"preset": "dense-gpu", "fa": "auto", "ctk": "f16", "ctv": "f16",
                            "jinja": "off", "mlock": False, "no_mmap": False, "ot": "",
                            "tensor_split": "", "draft": "", "draft_max": 16, "draft_min": 0,
                            "extra_args": "", "knobs": {}}
    sources: dict[str, str] = {}
    extra: list[list[str]] = []
    dropped: list[str] = []
    notes: list[str] = []
    model = mmproj = device = alias = ""
    no_mmproj = False
    ot: list[str] = []
    n_env = len(_groups(env_args))
    for idx, (flag, vals) in enumerate(groups):
        src = ("env " if idx < n_env else "") + " ".join([flag] + vals)
        meta = FLAGS.get(flag)
        key = meta["key"] if meta else None
        v = vals[0] if vals else ""
        if key == "model":
            model = v
            continue
        if key in _SECRET or flag in ("--api-key", "--api-key-file"):
            dropped.append(flag + " ***")
            notes.append("The API key is not copied into the profile; the panel's own key setting applies.")
            continue
        if key == "alias":
            alias = v
            continue
        if flag in ("--no-mmproj", "-nommproj"):
            no_mmproj = True
            continue
        if key in _PANEL_OWNED:
            dropped.append(" ".join([flag] + vals))
            continue
        if key == "mmproj":
            mmproj = v
            continue
        if key == "device":
            device = v
            continue
        field = _PROFILE_KEYS.get(key or "")
        if field:
            if field in ("mlock", "no_mmap"):
                prof[field] = True
            elif field == "jinja":
                prof["jinja"] = "off" if meta["neg"] else "on"
            elif field == "fa":
                prof["fa"] = {"1": "on", "true": "on", "0": "off", "false": "off"}.get(v.lower(), v.lower()) if vals else "on"
            elif field == "ngl":
                prof["ngl"] = 99 if v.lower() in ("all", "auto", "-1") else int(v) if v.isdigit() else 99
            elif field == "ot":
                ot += [x for x in re.split(r"[,\s]+", v) if x]
            elif field == "tensor_split":
                prof[field] = " ".join(x for x in re.split(r"[,\s]+", v) if x)
            elif field in _INT_FIELDS:
                try:
                    prof[field] = int(v)
                except ValueError:
                    extra.append([flag] + vals)
                    continue
            else:
                prof[field] = v
            sources[field] = src
            continue
        kn = _KNOB_SPELL.get(flag)
        if kn:
            k, kind, neg = kn
            if kind == "bool":
                prof["knobs"][k] = True
            elif kind == "tri":
                prof["knobs"][k] = "off" if neg else "on"
            elif kind == "int":
                try:
                    prof["knobs"][k] = int(v)
                except ValueError:
                    extra.append([flag] + vals)
                    continue
            else:
                prof["knobs"][k] = v
            sources["knobs." + k] = src
            continue
        extra.append([flag] + vals)
    if ot:
        prof["ot"] = " ".join(ot)
    # the effective context when no flag set it (the model's trained size, or a fit)
    if "ctx" not in sources and props:
        dgs = props.get("default_generation_settings") or {}
        n = dgs.get("n_ctx") or props.get("n_ctx")
        if isinstance(n, int) and n > 0:
            prof["ctx"] = n
            sources["ctx"] = "server /props (no -c flag)"
    # preset: how the panel would describe this layout
    gpu_off = prof.get("ngl") == 0
    expert_ot = any(re.search(r"exps.*=CPU", x, re.I) for x in ot)
    if igpu_device and device and device == igpu_device and not gpu_off:
        prof["preset"] = "igpu-vision" if mmproj else "igpu-full"
        sources["preset"] = f"--device {device} (the iGPU)"
        device = ""
    elif gpu_off:
        prof["preset"] = "cpu-only"
        sources["preset"] = "-ngl 0"
    elif mmproj:
        prof["preset"] = "vision"
        sources["preset"] = "--mmproj"
    elif expert_ot or prof.get("ncmoe"):
        prof["preset"] = "moe-split"
        sources["preset"] = "-ot expert offload" if expert_ot else "--n-cpu-moe"
    else:
        sources["preset"] = "all layers on GPU" if prof.get("ngl") is not None else "default"
    if device and device.lower() != "none":
        extra.insert(0, ["--device", device])   # which GPU matters on a multi-GPU host
        notes.append(f"Pinned to --device {device}; kept in extra args.")
    elif device.lower() == "none" and not gpu_off:
        prof["preset"] = "cpu-only"
    # clients address the server by its alias: keep a custom one (the panel's default is the
    # file name), so a panel relaunch answers to the same model name
    if alias and alias != Path(model).stem:
        extra.append(["--alias", alias])
        notes.append(f"Keeps the alias {alias!r} that clients use (the panel would name it "
                     f"{Path(model).stem!r}).")
    elif alias:
        dropped.append("--alias " + alias)
    # the panel loads an mmproj found beside the weights; this server runs without one
    if (sibling_mmproj or no_mmproj) and not mmproj:
        extra.append(["--no-mmproj"])
        if sibling_mmproj:
            notes.append("Runs without the mmproj next to the model (text only); --no-mmproj "
                         "keeps a panel launch from loading it.")
    if mmproj and model and Path(mmproj).parent != Path(model).parent:
        notes.append("The mmproj is not next to the model; the panel looks for one beside the "
                     "weights, so copy or link it there for the vision preset.")
    if prof.get("parallel") is None:
        prof["parallel"] = int((props or {}).get("total_slots") or 1)
    prof["extra_args"] = " ".join(shlex.join(g) for g in extra)
    if prof["extra_args"]:
        notes.append("Flags the launch form has no field for are carried in extra args, so a "
                     "panel launch passes them unchanged.")
    prof = {k: v for k, v in prof.items() if v is not None}
    return {"profile": prof, "model": model, "binary": argv[0] if argv else "",
            "sources": sources, "extra": [" ".join(g) for g in extra], "dropped": dropped,
            "notes": list(dict.fromkeys(notes))}


def diff(saved: dict | None, deduced: dict) -> list[dict]:
    """Settings where a saved launch profile and the deduced one disagree."""
    if not saved:
        return []
    out = []
    for k in sorted(set(deduced) | set(saved)):
        if k in ("updated_at", "deduced_from", "rpc"):
            continue
        a, b = saved.get(k), deduced.get(k)
        if a in (None, "", {}, False) and b in (None, "", {}, False):
            continue
        if str(a) != str(b):
            out.append({"key": k, "saved": a, "running": b})
    return out
