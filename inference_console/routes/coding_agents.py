"""Coding-agent registry: config writers for each agent and the sync routes.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import json, re, time
from pathlib import Path

import httpx
import yaml
from fastapi import HTTPException
from pydantic import BaseModel

from ..routing import RouteTable
from ..config import _atomic_write, _read_json, _write_json, APP_DIR, HOME
from ..engines.llama import MGR
from ..engines.avalon import AVALON_PORT, SMGR
from ..engines.keyhole import KMGR
from ..engines.maya import MAYA
from ..engines.strata import strata_status
from ..engines.targets import _current_llm

# Defined in modules that load after this one. panel.py binds them (_late_bind) as soon
# as they exist, so call sites resolve them at call time exactly as in the single file.
_LATE = ("PROXY",)
PROXY = None

router = RouteTable()

# ------------------------------------------------------- coding-agent registry
AGENTS_STATE_PATH = APP_DIR / "agent-registry.json"
PANEL_PROVIDER_ID = "inference-console"

def _load_agents_state():
    st = _read_json(AGENTS_STATE_PATH, {})
    if not isinstance(st, dict):
        st = {}
    if not isinstance(st.get("agents"), dict):
        st["agents"] = {}
    return st

def _save_agents_state(st):
    """Atomic, and never fatal: the agent configs are already written by the time this runs,
    so a read-only state dir must not turn a successful sync into a 500."""
    try:
        _write_json(AGENTS_STATE_PATH, st)
    except OSError as e:
        print(f"agent registry not saved: {e}", flush=True)

def _yaml_dump_block(val, col):
    s = yaml.safe_dump(val, sort_keys=False, default_flow_style=False).rstrip("\n")
    if s.endswith("\n..."):
        s = s[:-4].rstrip("\n")
    pad = " " * col
    return "\n".join(pad + ln if ln.strip() else ln for ln in s.splitlines())

def _yaml_set_top(text, key, value):
    """Replace (or append) one top-level key of a block-mapping YAML document, leaving
    every other byte alone. Returns None when the document shape is not one we can edit
    textually (flow mapping, non-mapping root, duplicate keys)."""
    try:
        root = yaml.compose(text) if text.strip() else None
    except yaml.YAMLError:
        return None
    if root is None:
        return _yaml_dump_block({key: value}, 0) + "\n"
    if not isinstance(root, yaml.MappingNode) or root.flow_style:
        return None
    pairs = [(k, v) for k, v in root.value if isinstance(k, yaml.ScalarNode) and k.value == key]
    if len(pairs) > 1:
        return None
    if not pairs:
        return (text.rstrip("\n") + "\n" if text.strip() else "") + _yaml_dump_block({key: value}, 0) + "\n"
    knode, old = pairs[0]
    start, end = old.start_mark.index, old.end_mark.index
    scalar_new = not isinstance(value, (dict, list))
    if isinstance(old, yaml.ScalarNode) or old.flow_style:
        if scalar_new or (isinstance(value, (dict, list)) and not value):
            inline = yaml.safe_dump([value], default_flow_style=True).strip()[1:-1].strip()
            return text[:start] + inline + text[end:]
        return text[:start].rstrip(" \t") + "\n" + _yaml_dump_block(value, 2) + text[end:]
    # Block collection: PyYAML ends it at the next token, which swallows any blank or
    # comment lines that precede the following key. Give those back to the text.
    lines = text[start:end].splitlines(keepends=True)
    while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("#")):
        lines.pop()
    end = start + sum(len(ln) for ln in lines)
    line_start = text.rfind("\n", 0, start) + 1
    if text[line_start:start].strip() == "":
        new = _yaml_dump_block(value, start - line_start) if not scalar_new else None
        if new is None:
            inline = yaml.safe_dump([value], default_flow_style=True).strip()[1:-1].strip()
            return text[:line_start].rstrip("\n").rstrip() + " " + inline + "\n" + text[end:]
        return text[:line_start] + new + "\n" + text[end:]
    return None

def _yaml_merge(path, apply):
    """Apply `apply(cfg)` to a YAML file. Changed top-level keys are rewritten textually so
    the user's comments and layout survive; if that is impossible the file is re-dumped and
    the result carries a warning naming the .bak copy. The original is always backed up."""
    path = Path(path)
    text = path.read_text() if path.exists() else ""
    try:
        cfg = yaml.safe_load(text) if text.strip() else {}
    except yaml.YAMLError:
        raise HTTPException(400, f"{path} is not valid YAML — fix it first")
    cfg = cfg or {}
    if not isinstance(cfg, dict):
        raise HTTPException(400, f"{path} is not a YAML mapping — fix it first")
    import copy
    new = copy.deepcopy(cfg)
    apply(new)
    out, warn = text, ""
    if any(k not in new for k in cfg):
        out = None
    else:
        for k, v in new.items():
            if k in cfg and cfg[k] == v:
                continue
            out = _yaml_set_top(out, k, v)
            if out is None:
                break
    if out is not None:
        try:
            if (yaml.safe_load(out) or {}) != new:
                out = None
        except yaml.YAMLError:
            out = None
    if out is None:
        out = yaml.safe_dump(new, sort_keys=False)
        if "#" in text:
            warn = f" (warning: could not edit in place, comments were dropped; original saved as {path.name}.bak)"
    _atomic_write(path, out if out.endswith("\n") else out + "\n", backup=True)
    return str(path) + warn

def _jsonc_load(text):
    """json.loads that survives JSONC (// and /* */ comments, trailing commas) — Zed and
    opencode both ship comment-bearing settings files, and a plain json.loads turns a
    perfectly good settings file into a hard "Expecting value: line 1" failure."""
    out, inner, i, n = [], [], 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                j += 1
            out.extend(text[i:j]); inner.extend([True] * (j - i)); i = j
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            out.append(c); inner.append(False); i += 1
    chars = []
    for idx, ch in enumerate(out):
        if ch == "," and not inner[idx]:
            k = idx + 1
            while k < len(out) and out[k] in " \t\r\n":
                k += 1
            if k < len(out) and out[k] in "}]":
                continue  # trailing comma
        chars.append(ch)
    return json.loads("".join(chars))

def _jsonc_skip(text, i):
    """Index of the next significant char at/after i, skipping whitespace and comments.
    Returns (index, saw_comment)."""
    n, saw = len(text), False
    while i < n:
        if text[i] in " \t\r\n":
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i, saw = (n if j < 0 else j), True
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i, saw = (n if j < 0 else j + 2), True
        else:
            break
    return i, saw

def _jsonc_string_end(text, i):
    j = i + 1
    while j < len(text):
        if text[j] == "\\":
            j += 2
            continue
        if text[j] == '"':
            return j + 1
        j += 1
    raise ValueError("unterminated string")

def _jsonc_members(text):
    """Top-level members of a JSONC object: ({key: (val_start, val_end, has_comment)},
    open_brace, end_of_last_member_or_its_comma). None if the root is not an object."""
    i, _ = _jsonc_skip(text, 0)
    if i >= len(text) or text[i] != "{":
        return None
    brace = i
    i += 1
    members, after_last = {}, i
    while True:
        i, _ = _jsonc_skip(text, i)
        if i >= len(text):
            return None
        if text[i] == "}":
            return members, brace, after_last
        if text[i] != '"':
            return None
        kend = _jsonc_string_end(text, i)
        key = json.loads(text[i:kend])
        i, _ = _jsonc_skip(text, kend)
        if i >= len(text) or text[i] != ":":
            return None
        i, _ = _jsonc_skip(text, i + 1)
        vstart, depth, last, has_c = i, 0, i, False
        while i < len(text):
            c = text[i]
            if c == '"':
                i = _jsonc_string_end(text, i)
                last = i
                continue
            if text.startswith("//", i) or text.startswith("/*", i):
                i, _ = _jsonc_skip(text, i)
                has_c = True
                continue
            if c in "{[":
                depth += 1
            elif c in "}]":
                if depth == 0:
                    break
                depth -= 1
            elif c == "," and depth == 0:
                break
            if c not in " \t\r\n":
                last = i + 1
            i += 1
        if key in members:
            return None  # duplicate keys: too ambiguous to edit textually
        members[key] = (vstart, last, has_c)
        after_last = last
        if i < len(text) and text[i] == ",":
            after_last = i + 1
            i += 1

def _jsonc_edit(text, old, new, path):
    """Rewrite only the changed top-level members of a JSONC document so comments elsewhere
    survive. Refuses (HTTP 409) rather than silently dropping a comment."""
    if any(k not in new for k in old):
        raise HTTPException(409, f"{path} has comments; refusing to remove keys from it automatically")
    for k, v in new.items():
        if k in old and old[k] == v:
            continue
        found = _jsonc_members(text)
        if found is None:
            raise HTTPException(409, f"{path} has comments and an unusual layout; not rewriting it "
                                     f"(would drop comments). Add the '{k}' entry by hand.")
        members, brace, after_last = found
        if k in members:
            vs, ve, has_c = members[k]
            if has_c:
                raise HTTPException(409, f"{path}: '{k}' contains comments; not rewriting it "
                                         f"(would drop them). Update '{k}' by hand or remove its comments.")
            ls = text.rfind("\n", 0, vs) + 1
            indent = re.match(r"[ \t]*", text[ls:vs]).group(0)
            val = json.dumps(v, indent=2).replace("\n", "\n" + indent)
            text = text[:vs] + val + text[ve:]
        else:
            m = re.search(r"\n([ \t]+)\S", text[brace:])
            indent = m.group(1) if m else "  "
            entry = "\n" + indent + json.dumps(k) + ": " + json.dumps(v, indent=2).replace("\n", "\n" + indent)
            if members and not text[:after_last].rstrip().endswith(","):
                entry = "," + entry
            text = text[:after_last] + entry + text[after_last:]
            if not members:
                close = _jsonc_skip(text, after_last + len(entry))[0]
                if text[after_last + len(entry):close].find("\n") < 0:
                    text = text[:after_last + len(entry)] + "\n" + text[after_last + len(entry):]
    try:
        ok = _jsonc_load(text) == new
    except ValueError:
        ok = False
    if not ok:
        raise HTTPException(409, f"{path} has comments and could not be edited safely; not rewriting it")
    return text

def _json_merge(path, apply, default=None):
    """Apply `apply(cfg)` to a JSON settings file, atomically and with a .bak copy. Plain
    JSON is re-dumped; JSONC (comments) gets a targeted textual edit so comments survive,
    or a clear refusal when the change would land on top of a comment."""
    import copy
    path = Path(path)
    cfg, text, strict = (copy.deepcopy(default) if default is not None else {}), None, True
    if path.exists():
        text = path.read_text()
        try:
            cfg = json.loads(text)
        except json.JSONDecodeError:
            cfg = _jsonc_load(text)  # raises with a usable message if it really is broken
            strict = False
        if not isinstance(cfg, dict):
            raise HTTPException(400, f"{path} is not a JSON object")
    new = copy.deepcopy(cfg)
    apply(new)
    if text is None or strict:
        out = json.dumps(new, indent=2)
    else:
        out = _jsonc_edit(text, cfg, new, path)
    _atomic_write(path, out, backup=True)
    return str(path)

def _yaml_upsert(path, parent, key, value):
    """Set <parent>.<key> in a YAML file and leave every other byte alone. Round-tripping the
    whole document through safe_load/safe_dump (the old approach) re-indented and stripped
    the comments out of files like ~/.hermes/config.yaml on every single sync."""
    path = Path(path)
    text = path.read_text() if path.exists() else ""
    try:
        root = yaml.compose(text) if text.strip() else None
    except yaml.YAMLError:
        raise HTTPException(400, f"{path} is not valid YAML — fix it first")

    def dump_block(val, col):
        s = yaml.safe_dump(val, sort_keys=False, default_flow_style=False).rstrip("\n")
        pad = " " * col
        return "\n".join(pad + ln if ln.strip() else ln for ln in s.splitlines())

    if isinstance(root, yaml.MappingNode):
        tops = {k.value: v for k, v in root.value if isinstance(k, yaml.ScalarNode)}
        pval = tops.get(parent)
        if isinstance(pval, yaml.MappingNode) and not pval.flow_style:
            pair = next(((kn, vn) for kn, vn in pval.value
                         if isinstance(kn, yaml.ScalarNode) and kn.value == key), None)
            if pair:
                knode, old = pair
                start, end = old.start_mark.index, old.end_mark.index
                line_start = text.rfind("\n", 0, start) + 1
                seg = text[start:end]
                tail_nl = "\n" if seg.endswith("\n") else ""
                if text[line_start:start].strip() == "":     # value sits on its own lines
                    text = text[:line_start] + dump_block(value, start - line_start) + tail_nl + text[end:]
                else:                                        # inline value after `key: `
                    col = knode.start_mark.column + 2
                    text = text[:start] + "\n" + dump_block(value, col) + "\n" + text[end:].lstrip("\n")
            elif pval.value:
                col = pval.value[0][0].start_mark.column
                at = pval.value[-1][1].end_mark.index
                tail = text[at:]
                if tail.startswith("\n"):
                    tail = tail[1:]
                text = text[:at].rstrip("\n") + "\n" + dump_block({key: value}, col) + "\n" + tail
            else:
                root = None  # empty/flow-style parent: fall through to the full rewrite
        elif parent not in tops:
            text = (text.rstrip("\n") + "\n" if text.strip() else "") + \
                f"{parent}:\n" + dump_block({key: value}, 2)
        else:
            root = None  # parent is a scalar/flow mapping: full rewrite below
    else:
        root = None
    if root is None:
        cfg = yaml.safe_load(text) or {}
        if not isinstance(cfg, dict):
            raise HTTPException(400, f"{path} is not a YAML mapping — fix it first")
        sub = cfg.setdefault(parent, {})
        if not isinstance(sub, dict):
            raise HTTPException(400, f"{path}: '{parent}' is not a mapping — fix it first")
        sub[key] = value
        text = yaml.safe_dump(cfg, sort_keys=False)
    _atomic_write(path, text if text.endswith("\n") else text + "\n", backup=True)
    return str(path)

def _toml_strip_section(text, headers):
    out, skip = [], False
    for ln in text.splitlines():
        head = ln.split("#", 1)[0].strip()
        if head.startswith("[") and head.endswith("]"):
            skip = head in headers
        if not skip:
            out.append(ln)
    return "\n".join(out).rstrip() + "\n"

def _w_omp(alias, base, ctx, key=""):
    prov = {"baseUrl": base + "/v1", "api": "openai-completions",
            "auth": "apiKey" if key else "none",
            "models": [{"id": alias, "name": alias, "api": "openai-completions",
                        "reasoning": False, "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "contextWindow": max(ctx, 8192), "maxTokens": min(8192, max(ctx, 8192))}]}
    if key:
        prov["apiKey"] = key
    return _yaml_upsert(HOME / ".omp/agent/models.yml", "providers", PANEL_PROVIDER_ID, prov) \
        + " — omp: omp --model inference-console/" + alias

def _w_opencode(alias, base, ctx, key=""):
    def apply(cfg):
        opts = {"baseURL": base + "/v1"}
        if key:
            opts["apiKey"] = key
        cfg.setdefault("provider", {})[PANEL_PROVIDER_ID] = {
            "npm": "@ai-sdk/openai-compatible",
            "options": opts,
            "models": {alias: {"name": alias}}}
    return _json_merge(HOME / ".config/opencode/opencode.json", apply) + " — opencode: provider inference-console"

def _w_codex(alias, base, ctx, key=""):
    path = Path(HOME / ".codex/config.toml")
    old = path.read_text() if path.exists() else ""
    old = _toml_strip_section(old, {"[model_providers." + PANEL_PROVIDER_ID + "]", "[profiles." + PANEL_PROVIDER_ID + "]"})
    key_ln = f"experimental_bearer_token = \"{key}\"\n" if key else ""
    block = (f"\n[model_providers.{PANEL_PROVIDER_ID}]\nname = \"Inference Console\"\n"
             f"base_url = \"{base}/v1\"\nwire_api = \"chat\"\n{key_ln}"
             f"\n[profiles.{PANEL_PROVIDER_ID}]\nmodel_provider = \"{PANEL_PROVIDER_ID}\"\nmodel = \"{alias}\"\n")
    try:
        import tomllib
    except ModuleNotFoundError:   # Python 3.10
        import tomli as tomllib
    merged = old + block
    tomllib.loads(merged)  # validate before touching the user's config
    _atomic_write(path, merged, backup=True)
    return str(path) + " — codex: codex --profile inference-console"

def _w_aider(alias, base, ctx, key=""):
    def apply(cfg):
        cfg["openai-api-base"] = base + "/v1"
        cfg["openai-api-key"] = key or "panel"
        cfg["model"] = "openai/" + alias
    return _yaml_merge(HOME / ".aider.conf.yml", apply) + " — aider: aider (model openai/" + alias + ")"

def _w_zed(alias, base, ctx):
    def apply(cfg):
        lm = cfg.setdefault("language_models", {}).setdefault("openai", {})
        lm["api_url"] = base + "/v1"
        # Merge instead of replacing: available_models is the user's own list of models
        # behind the openai provider, and wiping it unregisters everything else they had.
        keep = [m for m in (lm.get("available_models") or []) if (m or {}).get("name") != alias]
        lm["available_models"] = [{"name": alias, "max_tokens": max(ctx, 8192), "tool_call": True}] + keep
    return _json_merge(HOME / ".config/zed/settings.json", apply) + " — zed: openai provider model " + alias

def _w_continue(alias, base, ctx, key=""):
    def apply(cfg):
        models = [m for m in cfg.get("models", []) if m.get("name") != alias]
        models.append({"name": alias, "provider": "openai", "model": alias,
                       "apiBase": base + "/v1", "apiKey": key or "panel", "capabilities": ["tool_use"]})
        cfg["models"] = models
    return _yaml_merge(HOME / ".continue/config.yaml", apply) + " — continue: model " + alias

def _w_claude(alias, base, ctx, key):
    tok = key or "panel"
    try:
        r = httpx.post(base + "/v1/messages", json={"model": alias, "max_tokens": 1,
                       "messages": [{"role": "user", "content": "hi"}]},
                       headers={"anthropic-version": "2023-06-01",
                                "x-api-key": tok,
                                "Authorization": f"Bearer {tok}"}, timeout=20)
    except httpx.HTTPError:
        raise HTTPException(400, "server unreachable for /v1/messages probe")
    if r.status_code == 404:
        raise HTTPException(400, "this server has no Anthropic-compat /v1/messages endpoint")
    if r.status_code >= 400:
        # 401/403 here almost always means a mismatched key; writing the env block anyway
        # leaves Claude Code pointing at a server that will refuse every request.
        raise HTTPException(400, f"/v1/messages returned {r.status_code}: {(r.text or '')[:200]}")
    def apply(cfg):
        cfg.setdefault("env", {}).update({
            "ANTHROPIC_BASE_URL": base,
            "ANTHROPIC_AUTH_TOKEN": tok,
            "ANTHROPIC_MODEL": alias})
    return _json_merge(HOME / ".claude/settings.json", apply) + " — claude-code: env points at " + base

def _w_pi(alias, base, ctx, key):
    path = HOME / ".pi/agent/models.json"
    def apply(cfg):
        cfg.setdefault("providers", {})[PANEL_PROVIDER_ID] = {
            "baseUrl": base + "/v1", "api": "openai-completions", "apiKey": key or "none",
            "models": [{"id": alias, "name": alias, "api": "openai-completions",
                        "provider": PANEL_PROVIDER_ID, "reasoning": False, "input": ["text"],
                        "contextWindow": max(ctx, 8192), "maxTokens": min(8192, max(ctx, 8192))}]}
    _json_merge(path, apply, default={"$schema": "https://pi.dev/schemas/models.schema.json", "providers": {}})
    return str(path) + " — pi: provider inference-console"

def _w_hermes(alias, base, ctx, key):
    prov = {"name": "Inference Console", "base_url": base + "/v1",
            "default_model": alias, "model": alias,
            "models": {alias: {}}, "models_discovered": True}
    if key:
        prov["api_key"] = key
    return _yaml_upsert(HOME / ".hermes/config.yaml", "providers", PANEL_PROVIDER_ID, prov) \
        + " — hermes: pick /model custom:inference-console"

def _w_kimi(alias, base, ctx, key):
    path = HOME / ".kimi-code/config.toml"
    old = path.read_text() if path.exists() else ""
    old = _toml_strip_section(old, {"[providers." + PANEL_PROVIDER_ID + "]", '[models."' + alias + '"]'})
    block = (f"\n[providers.{PANEL_PROVIDER_ID}]\nname = \"Inference Console\"\ntype = \"openai\"\n"
             f"baseUrl = \"{base}/v1\"\napiKey = \"{key or 'panel'}\"\n"
             f"\n[models.\"{alias}\"]\nprovider = \"{PANEL_PROVIDER_ID}\"\nname = \"{alias} via Inference Console\"\n")
    try:
        import tomllib
    except ModuleNotFoundError:   # Python 3.10
        import tomli as tomllib
    merged = old + block
    tomllib.loads(merged)  # validate before touching the user's config
    _atomic_write(path, merged, backup=True)
    return str(path) + " — kimi: model inference-console/" + alias

AGENTS = {
    "omp":         ("omp (oh-my-pi)",     lambda a, b, c, k: _w_omp(a, b, c, k),      "selector inference-console/<alias>"),
    "pi":          ("pi",                 lambda a, b, c, k: _w_pi(a, b, c, k),       "selector inference-console/<alias>"),
    "opencode":    ("OpenCode",           lambda a, b, c, k: _w_opencode(a, b, c, k), "provider inference-console"),
    "codex":       ("Codex CLI",          lambda a, b, c, k: _w_codex(a, b, c, k),    "codex --profile inference-console"),
    "aider":       ("Aider",              lambda a, b, c, k: _w_aider(a, b, c, k),    "openai/<alias>"),
    "zed":         ("Zed",                lambda a, b, c, k: _w_zed(a, b, c),         "merges into Zed openai available_models"),
    "continue":    ("Continue",           lambda a, b, c, k: _w_continue(a, b, c, k), "adds model row"),
    "claude-code": ("Claude Code",        _w_claude,                                  "needs /v1/messages; rewrites ANTHROPIC_BASE_URL"),
    "hermes":      ("Hermes Agent",       lambda a, b, c, k: _w_hermes(a, b, c, k),   "then pick /model custom:inference-console"),
    "kimi":        ("Kimi Code",          lambda a, b, c, k: _w_kimi(a, b, c, k),     "model inference-console/<alias>"),
}

@router.get("/api/agents")
def api_agents(source: str | None = None):
    m = MGR.status()
    a = SMGR.status()
    s = strata_status()
    my = MAYA.status()
    sources = {
        "panel": bool(m.get("running") and m["port"] != AVALON_PORT),
        "avalon": bool(a.get("running") or (m.get("running") and m["port"] == AVALON_PORT)),
        "keyhole": bool(KMGR.status().get("running")),
        "strata": bool(s.get("running") and s.get("port")),
        "maya": bool(my.get("running") and my.get("port")),
    }
    targets = {}
    for src_name, up in sources.items():
        if not up:
            targets[src_name] = None
            continue
        cur = _current_llm(src_name)
        targets[src_name] = {"alias": cur[0], "port": cur[1], "ctx": cur[2], "source": cur[4]} if cur else None
    src = (source or "auto").lower()
    running = _current_llm(None if src == "auto" else src)
    return {"agents": [{"id": k, "label": v[0], "hint": v[2]} for k, v in AGENTS.items()],
            "registry": _load_agents_state(),
            "running": [running[0], running[1], running[2], running[4]] if running else None,
            "sources": sources,
            "targets": targets,
            "proxy": PROXY.status()}

class AgentSyncBody(BaseModel):
    agents: list[str]
    source: str | None = None  # auto | panel | avalon | keyhole | strata | maya
    proxy: bool = False        # point agents at the stable proxy port instead of the engine

@router.post("/api/agents/sync")
def api_agents_sync(b: AgentSyncBody):
    src = (b.source or "auto").lower()
    cur = _current_llm(None if src == "auto" else src)
    if not cur:
        if src == "auto":
            raise HTTPException(409, "no running server — start a model first")
        raise HTTPException(409, f"the {src} server isn't running — start it on its tab first")
    alias, port, ctx, key, source = cur
    base = f"http://127.0.0.1:{port}"
    if b.proxy:
        via = PROXY.agent_target()
        if not via:
            raise HTTPException(409, "the stable proxy is not listening — enable it on the Requests tab")
        base, key = via
        port = PROXY.settings()["port"]
    st = _load_agents_state()
    out = {}
    for aid in b.agents:
        if aid not in AGENTS:
            out[aid] = {"ok": False, "detail": "unknown agent"}
            continue
        try:
            detail = AGENTS[aid][1](alias, base, ctx, key)
            st.setdefault("agents", {})[aid] = {"alias": alias, "port": port, "synced_at": time.time()}
            out[aid] = {"ok": True, "detail": detail}
        except HTTPException as e:
            out[aid] = {"ok": False, "detail": str(e.detail)}
        except Exception as e:
            out[aid] = {"ok": False, "detail": f"{type(e).__name__}: {e}"}
    if any(v["ok"] for v in out.values()):
        st.update(alias=alias, port=port, source=source, synced_at=time.time())
        _save_agents_state(st)
    return {"results": out, "alias": alias, "port": port, "source": source}
