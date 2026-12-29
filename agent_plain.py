"""Plain-language layer of the optimization agent.

Everything the agent says about settings, benchmarks and problems goes through here, so a person
who has never run a local model can act on it. Pure functions over plain dicts: no engine calls,
no LLM. That is what makes the auto-tune report a guarantee instead of a prompt.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

# goal id -> (name, what it means). The UI and the agent use the same words.
GOALS_PLAIN: dict[str, tuple[str, str]] = {
    "balanced": ("Balanced", "good speed with enough memory for normal use"),
    "fastest": ("Fastest replies", "writes answers as quickly as this computer can"),
    "low_latency": ("Quickest to start", "shortest wait before the first word appears"),
    "max_context": ("Longest conversations", "remembers as much text as will fit"),
    "low_vram": ("Lightest", "leaves graphics memory free for games or other apps, and runs cooler"),
    "multi_user": ("Several people or apps", "answers more than one request at the same time"),
}

GLOSSARY: dict[str, str] = {
    "model": "The AI itself: one large file. Bigger models are usually smarter but need more memory.",
    "engine": "The program that runs a model. llama.cpp works on almost every computer; the others are for specific setups.",
    "vram": "Memory on your graphics card. A model that fits in it runs many times faster than one that does not.",
    "context": "How much text the model can keep in mind at once: your messages, its answers and any files. Longer needs more memory.",
    "token": "A piece of a word. 100 tokens is about 75 words. Speeds are given in tokens per second (tok/s).",
    "quant": "A compressed version of a model. Q4 is about a quarter of the original size and is the usual choice; Q8 is larger and slightly more accurate.",
    "gguf": "The file format local models come in. If a download page says GGUF, it works here.",
    "offload": "Putting part of a model on the graphics card and the rest in normal memory. More on the card means faster.",
    "moe": "Mixture of Experts: a large model that uses only a small part of itself for each word, so it can run well even when it does not fully fit on the graphics card.",
    "kv cache": "Where the model keeps the conversation while it works. It grows with the context length and can be compressed.",
    "flash attention": "A faster way of doing the same math. It saves memory and has no downside on supported cards.",
    "draft model": "A tiny helper that guesses the next few words so the main model only has to check them. Can make replies faster.",
    "slots": "How many requests are answered at the same time. One is right for one person.",
    "thermal guard": "Watches the graphics card temperature and slows things down before it gets too hot.",
    "checkpoint": "A saved copy of your settings, made before every change, so you can go back.",
}


def words(tokens: float) -> int:
    return int(round(float(tokens or 0) * 0.75, -2 if tokens and tokens >= 1000 else 0))


def speed_feel(tok_s: float) -> str:
    t = float(tok_s or 0)
    if t <= 0:
        return "not measured"
    if t < 4:
        return "very slow"
    if t < 8:
        return "slower than most people read"
    if t < 20:
        return "about as fast as you can read"
    if t < 60:
        return "faster than you can read"
    return "close to instant"


def gb(mb: float) -> str:
    v = float(mb or 0) / 1024
    return f"{v:.0f} GB" if v >= 10 else f"{v:.1f} GB"


def _num(v: Any, d: float = 0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def _ctx(cfg: dict) -> int:
    v = cfg.get("ctx") or cfg.get("context") or 0
    s = str(v).strip().lower()
    return int(_num(s[:-1]) * 1024) if s.endswith("k") else int(_num(v))


_KV_WORDS = {"": "off", "f16": "off", "fp16": "off", "bf16": "off", "f32": "off", "q8_0": "light", "int8": "light",
             "k8v4": "medium", "q5_1": "medium", "q4_0": "strong", "iq4_nl": "strong"}


def placement(cfg: dict, blocks: int = 0) -> tuple[str, str]:
    """(where the model runs, why that matters) for a llama.cpp config."""
    if cfg.get("preset") == "cpu-only" or cfg.get("ngl") == 0:
        return "On the processor", "The graphics card is not used, so replies are slower"
    ncmoe = int(_num(cfg.get("ncmoe")))
    if cfg.get("preset") == "moe-split" and not ncmoe:
        return "Shared: graphics card + normal memory", "The rarely used parts of this model sit in normal memory because it is too big for the card"
    if ncmoe:
        of = f" of {blocks}" if blocks else ""
        return "Shared: graphics card + normal memory", f"Rarely used parts of {ncmoe}{of} layers sit in normal memory so the rest fits on the card"
    ngl = cfg.get("ngl")
    if blocks and ngl is not None and int(_num(ngl)) < blocks:
        return f"Split: {int(_num(ngl))} of {blocks} layers on the graphics card", "The rest runs on the processor, which slows replies"
    return "Fully on the graphics card", "The fastest way to run a model"


def explain_config(cfg: dict[str, Any], *, engine: str = "llama", blocks: int = 0) -> list[dict[str, str]]:
    """The settings that matter, as [{key, label, value, why}] in everyday words."""
    cfg = cfg or {}
    out: list[dict[str, str]] = []

    def add(key: str, label: str, value: str, why: str) -> None:
        out.append({"key": key, "label": label, "value": value, "why": why})

    ctx = _ctx(cfg)
    if ctx:
        add("ctx", "Conversation length", f"{ctx:,} tokens (about {words(ctx):,} words)",
            "How much text it can keep in mind at once")
    if engine == "llama":
        where, why = placement(cfg, blocks)
        add("placement", "Where it runs", where, why)
    kv = cfg.get("kv") or cfg.get("ctv") or cfg.get("ctk")
    if kv:
        lvl = _KV_WORDS.get(str(kv).lower(), str(kv))
        k = _KV_WORDS.get(str(cfg.get("ctk") or "").lower(), lvl)
        lvl = "medium" if {k, lvl} == {"light", "strong"} else lvl
        add("kv", "Conversation compression", lvl.capitalize(), {
            "off": "Full precision, uses the most memory",
            "light": "Halves the memory a conversation needs with no visible quality loss",
            "medium": "Saves more memory with little quality loss",
            "strong": "Quarters the memory a conversation needs; very long chats can lose some detail"}.get(lvl, "Memory format of the conversation"))
    batch = int(_num(cfg.get("batch")))
    if batch:
        add("batch", "Reading chunk size", f"{batch:,} tokens", "Bigger chunks read long prompts faster but need more memory")
    par = int(_num(cfg.get("parallel"), 1) or 1)
    if par > 1:
        add("parallel", "Requests at once", str(par), "They share the conversation length between them")
    draft = cfg.get("draft") or cfg.get("draft_n") or (str(cfg.get("drafting") or "") not in ("", "off") and cfg.get("drafting")) \
        or (cfg.get("mtp") in (True, "on") and "on")
    if draft:
        add("draft", "Word-guessing helper", "On", "Guesses the next words so replies can come faster")
    elif any(k in cfg for k in ("draft", "draft_n", "drafting", "mtp")):
        add("draft", "Word-guessing helper", "Off", "Not available for this model, or it did not help")
    thr = int(_num(cfg.get("threads")))
    if thr and engine == "llama" and out and any(o["key"] == "placement" and o["value"] != "Fully on the graphics card" for o in out):
        add("threads", "Processor threads", str(thr), "How much of your processor it may use")
    if cfg.get("reasoning_effort"):
        add("reasoning", "Thinking time", str(cfg["reasoning_effort"]).capitalize(), "More thinking gives better answers, but slower")
    return out


def config_changes(old: dict, new: dict, *, engine: str = "llama", blocks: int = 0) -> list[dict[str, str]]:
    a = {x["key"]: x for x in explain_config(old, engine=engine, blocks=blocks)}
    b = {x["key"]: x for x in explain_config(new, engine=engine, blocks=blocks)}
    gone = {"parallel": "1", "kv": "Off", "threads": "Automatic", "draft": "Off"}
    out = []
    for k in list(b) + [k for k in a if k not in b]:
        frm = a[k]["value"] if k in a else gone.get(k, "Default")
        to = b[k]["value"] if k in b else gone.get(k, "Default")
        if frm != to:
            out.append({"label": (b.get(k) or a[k])["label"], "from": frm, "to": to, "why": (b.get(k) or a[k])["why"]})
    return out


def advice_summary(rec: dict[str, Any], blocks: int = 0) -> dict[str, Any]:
    """Headline, verdict and settings for one recommendation, in plain words."""
    engine, cfg, fit = rec.get("engine") or "llama", rec.get("config") or {}, rec.get("fit") or {}
    name, meaning = GOALS_PLAIN.get(rec.get("goal") or "", ("Custom", "the settings you asked for"))
    model = rec.get("model_key") or "this model"
    settings = explain_config(cfg, engine=engine, blocks=blocks)
    where = next((s["value"] for s in settings if s["key"] == "placement"), "")
    need, have = _num(fit.get("total_vram_mb")), _num(fit.get("usable_mb"))
    infeasible = (rec.get("moe") or {}).get("feasible") is False
    if engine != "llama" or not have:
        verdict, tone = "The engine decides how to place this model when it starts", "ok"
    elif infeasible or need > have:
        verdict, tone = (f"This model is too big for this computer: it needs about {gb(need)} and {gb(have)} is available. "
                         "Pick a smaller version of it"), "err"
    elif where.startswith("Fully"):
        tight = need > 0.85 * have
        verdict = f"Fits{' tightly' if tight else ''}: uses about {gb(need)} of the {gb(have)} available" + (
            ". Close other apps that use the graphics card if it fails to start" if tight else "")
        tone = "warn" if tight else "ok"
    elif where == "On the processor":
        verdict, tone = f"Runs on your processor, because no graphics card was found (uses {gb(need)} of {gb(have)})", "warn"
    else:
        verdict, tone = f"Runs, but not fully on the graphics card, so expect slower replies (uses {gb(need)} of {gb(have)})", "warn"
    return {"headline": f"{name} settings for {model}", "goal": name, "goal_meaning": meaning,
            "verdict": verdict, "tone": tone, "settings": settings}


def advice_text(rec: dict[str, Any], blocks: int = 0) -> str:
    s = advice_summary(rec, blocks)
    return (f"**{s['headline']}** ({s['goal_meaning']})\n{s['verdict']}.\n\n"
            + "\n".join(f"- **{x['label']}:** {x['value']}. {x['why']}." for x in s["settings"]))


# ---------------------------------------------------------------- auto-tune
CURRENT_LABEL = "current-settings"
TRIALS_PLAIN: dict[str, tuple[str, str]] = {
    CURRENT_LABEL: ("Your current settings", "What you have now, measured first for a fair comparison"),
    "advisor-baseline": ("Recommended settings", "What the agent worked out from your hardware"),
    "larger-batch-4096": ("Bigger reading chunks", "Reads long prompts in larger pieces"),
    "batch-4096": ("Bigger reading chunks", "Reads long prompts in larger pieces"),
    "prefill-4096": ("Bigger reading chunks", "Reads long prompts in larger pieces"),
    "tight-ubatch-512": ("Smaller reading chunks", "Reads prompts in smaller pieces to start sooner"),
    "f16-kv-cache": ("No conversation compression", "Uses more memory, sometimes faster"),
    "k8v4-kv": ("More conversation compression", "Saves memory for a small cost in precision"),
    "no-speculation-compare": ("Without the word-guessing helper", "Checks whether the helper really helps"),
    "no-draft-compare": ("Without the word-guessing helper", "Checks whether the helper really helps"),
    "no-mtp-compare": ("Without the word-guessing helper", "Checks whether the helper really helps"),
    "toggle-mtp": ("Word-guessing helper switched", "Checks whether the helper really helps"),
    "dflash2-draft": ("A different word-guessing helper", "Tries the engine's second guessing method"),
    "draft-16": ("Bolder word guessing", "Lets the helper guess further ahead"),
    "tight-16k-mtp": ("Shorter conversations, less thinking", "Trades length for speed"),
    "more-moe-on-gpu": ("More on the graphics card", "Moves part of the model from normal memory to the card"),
    "fewer-threads": ("Fewer processor threads", "Too many threads can get in each other's way"),
    "ctx-1.5x": ("50% longer conversations", "Checks whether a longer memory still fits"),
    "ctx-2x": ("Twice as long conversations", "Checks whether a longer memory still fits"),
    "ctx-q4-kv": ("Twice as long, strongly compressed", "Compresses the conversation to make room"),
    "ctx-2x-q4kv": ("Twice as long, strongly compressed", "Compresses the conversation to make room"),
    "256k-q4-kv": ("Very long conversations", "Compresses the conversation to make room"),
    "ctx-2x-no-mtp": ("Twice as long conversations", "Drops the word-guessing helper to make room"),
}

ERRORS_PLAIN: dict[str, tuple[str, str]] = {
    "vram_oom": ("Ran out of graphics memory", "Close other apps using the graphics card, or use a shorter conversation length or a smaller model"),
    "kv_alloc_oom": ("The conversation length does not fit in memory", "Use a shorter conversation length"),
    "device_lost": ("The graphics driver crashed and reset", "Start it again with gentler settings; update your graphics driver if it keeps happening"),
    "unknown_flag": ("The engine does not know one of the settings", "Remove custom flags, or update the engine in Settings"),
    "fa_required_for_kv": ("Two settings do not work together", "Turn on flash attention, or turn off conversation compression"),
    "draft_mismatch": ("The word-guessing helper does not match this model", "Turn the helper off"),
    "port_in_use": ("Another program is using the same network port", "Stop the other program, or change the port in Settings"),
    "engine_too_old": ("This engine is too old for this model. The model file is fine", "Update the engine, or start the model in another one"),
    "model_missing": ("The model file is missing or damaged", "Download the model again"),
}


def trial_plain(label: str) -> tuple[str, str]:
    if label == "no-draft (baseline)":
        return TRIALS_PLAIN["no-speculation-compare"][0], "Measured first for a fair comparison"
    if " (max=" in str(label):
        name, n = str(label).rsplit(" (max=", 1)
        return f"With helper {name.removesuffix('.gguf')}", f"Guesses up to {n.rstrip(')')} words ahead"
    return TRIALS_PLAIN.get(label, (str(label or "Option").replace("-", " ").capitalize(), "A variation of the recommended settings"))


def error_plain(trial: dict[str, Any]) -> str:
    pid = ((trial.get("diagnosis") or {}).get("pattern_id")) or ""
    if pid in ERRORS_PLAIN:
        return ERRORS_PLAIN[pid][0]
    e = str(trial.get("error") or "").lower()
    if "cancel" in e:
        return "Stopped before it finished"
    if "within" in e or "timeout" in e or "timed out" in e:
        return "Took too long to start"
    if "exited" in e:
        return "The engine closed while starting"
    return "Did not work"


def _score_gain(new: float, old: float) -> float:
    return (new - old) / max(1e-9, abs(old))


def pick_winner(trials: list[dict[str, Any]], min_gain: float = 0.03) -> dict[str, Any] | None:
    """Best successful trial, keeping the user's current settings unless something beats them by
    more than benchmark noise."""
    ok = [t for t in trials if t.get("ok")]
    if not ok:
        return None
    best = max(ok, key=lambda t: t.get("score", 0))
    cur = next((t for t in ok if t.get("label") == CURRENT_LABEL), None)
    if cur and best is not cur and _score_gain(_num(best.get("score")), _num(cur.get("score"))) < min_gain:
        return cur
    return best


def _pct(new: float, old: float) -> int:
    return round(100 * (new - old) / old) if old else 0


def tune_progress(session: dict[str, Any]) -> str:
    n, done = int(session.get("max_trials") or 0), int(session.get("completed_trials") or 0)
    if session.get("state") != "running":
        return ""
    if session.get("cancel_requested"):
        return "Stopping and putting your settings back…"
    label = session.get("current_label")
    if done >= n:
        return "Done testing. Starting the best settings…"
    return f"Testing option {done + 1} of {n}" + (f": {trial_plain(label)[0].lower()}" if label else "") + "…"


def tune_report(session: dict[str, Any], blocks: int = 0) -> dict[str, Any]:
    """The result of a tuning run for someone who does not know the terms. Every field is always
    filled in, whatever happened."""
    trials = session.get("trials") or []
    best, state = session.get("best"), session.get("state")
    engine = session.get("engine") or "llama"
    goal, meaning = GOALS_PLAIN.get(session.get("goal") or "", ("Custom", ""))
    cur = next((t for t in trials if t.get("label") in (CURRENT_LABEL, "no-draft (baseline)") and t.get("ok")), None)
    base = cur or next((t for t in trials if t.get("ok")), None)
    ok = [t for t in trials if t.get("ok")]
    restored = session.get("restore") or {}
    put_back = "Your previous settings are back in place" if restored.get("ok", True) else \
        "Your previous settings could not be restarted automatically; use Undo below"
    m = lambda t: (t or {}).get("metrics") or {k: (t or {}).get(k) for k in ("tok_s", "ttft_ms")}
    speed = lambda t: _num(m(t).get("tok_s"))

    def snap(t: dict | None) -> dict[str, Any] | None:
        return t and {"tok_s": speed(t), "feel": speed_feel(speed(t)), "wait_ms": round(_num(m(t).get("ttft_ms"))),
                      "memory": gb(_num(m(t).get("vram_mb"))) if _num(m(t).get("vram_mb")) else "",
                      "ctx": _ctx(t.get("config") or {})}

    gains: list[str] = []
    changes: list[dict[str, str]] = []
    if state == "cancelled":
        verdict, headline = "cancelled", "Stopped. Nothing was changed"
        sentence = f"{put_back}."
    elif state != "done" or not best:
        verdict = "failed"
        why = error_plain(trials[-1]) if trials and not ok else ""
        if session.get("winner_error"):
            why = "The best settings did not start a second time"
        headline = "Auto-tune could not find working settings" if not ok else "The best settings would not start again"
        sentence = (why + ". " if why else "") + put_back + "."
    else:
        is_cur = bool(cur) and best.get("label") == cur.get("label")
        changes = [] if is_cur or not base or base is best else config_changes(
            base.get("config") or {}, best.get("config") or {}, engine=engine, blocks=blocks)
        if base and base is not best:
            a, b = speed(base), speed(best)
            d = _pct(b, a)
            if a and abs(d) >= 3:
                gains.append(f"Writes {abs(d)}% {'faster' if d > 0 else 'slower'} ({a:g} → {b:g} tokens per second)")
            wa, wb = _num(m(base).get("ttft_ms")), _num(m(best).get("ttft_ms"))
            if wa and wb and abs(wa - wb) >= 50 and abs(_pct(wb, wa)) >= 5:
                gains.append(f"Starts answering {'sooner' if wb < wa else 'later'} ({wa / 1000:.1f} → {wb / 1000:.1f} seconds)")
            ca, cb = _ctx(base.get("config") or {}), _ctx(best.get("config") or {})
            if ca and cb and ca != cb:
                gains.append(f"Remembers {'more' if cb > ca else 'less'} text ({words(ca):,} → {words(cb):,} words)")
            va, vb = _num(m(base).get("vram_mb")), _num(m(best).get("vram_mb"))
            if va and vb and abs(va - vb) >= 256:
                gains.append(f"Uses {gb(abs(va - vb))} {'less' if vb < va else 'more'} memory")
        s = speed(best)
        now = f"It now writes about {s:g} tokens per second, {speed_feel(s)}" if s else "It is running now"
        if is_cur:
            verdict, headline = "already_best", "Your settings were already the best"
            sentence = f"None of the other {max(0, len(trials) - 1)} options was clearly better for “{goal.lower()}”, so nothing changed. {now}."
        elif cur:
            verdict, headline = "improved", "Found better settings, and they are running now"
            sentence = f"{now}. Tuned for “{goal.lower()}”."
        else:
            verdict, headline = "tuned", "Your model is tuned and running"
            sentence = f"{now}. Tuned for “{goal.lower()}”."

    tried = []
    for t in trials:
        name, what = trial_plain(t.get("label", ""))
        win = bool(state == "done" and best and t.get("label") == best.get("label"))
        tried.append({"name": name, "what": what, "ok": bool(t.get("ok")), "winner": win,
                      "tok_s": speed(t) if t.get("ok") else None,
                      "result": (f"{speed(t):g} tokens per second" + (" (picked)" if win else "")) if t.get("ok") else error_plain(t)})
    nxt = {"improved": ["Try a chat to see the difference", "Not happy with it? Undo puts your old settings back"],
           "tuned": ["Open Chat and try it", "Not happy with it? Undo puts your old settings back"],
           "already_best": ["For more speed, try a smaller version of this model", "For longer chats, tune for “Longest conversations”"],
           "cancelled": ["Run it again any time. Each option takes about a minute, longer for big models"],
           "failed": [next((ERRORS_PLAIN[p][1] for t in reversed(trials)
                            if (p := (t.get("diagnosis") or {}).get("pattern_id")) in ERRORS_PLAIN),
                           "Ask the agent “what went wrong?” for a diagnosis")]}[verdict]
    return {"verdict": verdict, "headline": headline, "sentence": sentence, "goal": goal, "goal_meaning": meaning,
            "model": session.get("model_key") or "", "before": snap(cur), "after": snap(best if state == "done" else None),
            "gains": gains, "changes": changes, "tried": tried, "next": nxt,
            "settings": explain_config((best or {}).get("config") or {}, engine=engine, blocks=blocks) if state == "done" else [],
            "undo_checkpoint": session.get("checkpoint_id") if verdict in ("improved", "tuned", "failed") else None}


def report_text(r: dict[str, Any]) -> str:
    """The same report as chat Markdown."""
    parts = [f"**{r['headline']}**\n{r['sentence']}"]
    if r["gains"]:
        parts.append("**What you get**\n" + "\n".join(f"- {g}" for g in r["gains"]))
    if r["changes"]:
        parts.append("**What changed**\n" + "\n".join(f"- {c['label']}: {c['from']} → {c['to']}" for c in r["changes"]))
    if r["tried"]:
        parts.append("**What I tried**\n" + "\n".join(f"- {t['name']}: {t['result']}" for t in r["tried"]))
    parts.append("**Next**\n" + "\n".join(f"- {n}" for n in r["next"]))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- checkup
_ORDER = {"problem": 0, "warn": 1, "tip": 2, "ok": 3}


def machine_sentence(m: dict[str, Any]) -> str:
    ram = f"{_num(m.get('ram_total_gb')):.0f} GB of memory" if m.get("ram_total_gb") else "an unknown amount of memory"
    if m.get("gpu_kind") == "unified":
        return f"{m.get('gpu_name')}, with {ram} shared between the processor and graphics"
    if m.get("gpu_name") or m.get("gpu_total_mb"):
        return f"{m.get('gpu_name') or 'A graphics card'} with {gb(m.get('gpu_total_mb'))} of graphics memory, and {ram}"
    return f"No supported graphics card found, {ram}. Models will run on the processor"


def checkup(env: dict[str, Any]) -> list[dict[str, Any]]:
    """What is wrong or could be better, most urgent first. Each finding says what it means and
    carries the one button that deals with it (same action format as the chat)."""
    out: list[dict[str, Any]] = []

    def add(fid: str, level: str, title: str, detail: str, action: dict | None = None) -> None:
        out.append({"id": fid, "level": level, "title": title, "detail": detail, "action": action})

    mach, eng, act = env.get("machine") or {}, env.get("engine") or {}, env.get("active") or {}
    n_models = int(env.get("models_count") or 0)
    running = env.get("running") or []
    setup = {"label": "Set it up for me", "type": "open_tab", "tab": "home"}
    if env.get("thermal_lockout"):
        add("lockout", "problem", "Paused because the graphics card got too hot",
            "Models can't start until it has cooled down. This clears by itself.", {"label": "See temperatures", "type": "open_tab", "tab": "vitals"})
    if not eng.get("installed") and not running:
        add("engine", "problem", "The program that runs models is not installed yet",
            "Quick setup downloads it for your computer.", setup)
    if not n_models and not running:
        add("models", "problem", "You don't have a model yet", "Quick setup picks one that suits this computer.", setup)
    crash = env.get("last_exit") or {}
    if crash and not act:
        p = ERRORS_PLAIN.get(crash.get("pattern_id") or "")
        add("crash", "problem", f"{crash.get('name') or 'The last model'} stopped unexpectedly",
            f"{p[0]}. {p[1]}." if p else "The agent can read the log and suggest a fix.",
            {"label": "Find out why and fix it", "type": "send_chat", "message": "Diagnose last crash"})
    temp = _num(mach.get("temp_c"))
    if temp >= 88:
        add("hot", "warn", f"The graphics card is hot ({temp:.0f}°C)", "Check that its fans can breathe. The thermal guard can slow it down for you.",
            {"label": "Open the thermal guard", "type": "open_section", "tab": "agent", "section": "ag-thermal"})
    free = mach.get("disk_free_gb")
    if free is not None and _num(free) < 15:
        add("disk", "warn", f"Only {_num(free):.0f} GB of disk space left", "Models are large files. Delete ones you don't use from the Models page.",
            {"label": "Open Models", "type": "open_tab", "tab": "models"})
    if act:
        name = act.get("name") or "Your model"
        if not act.get("ready", True):
            add("loading", "ok", f"{name} is starting", "Large models can take a few minutes.")
        else:
            tok = _num(act.get("tok_s"))
            where = act.get("placement") or ""
            has_gpu = bool(mach.get("gpu_total_mb"))
            tune = None if act.get("engine") == "keyhole" else {"label": "Tune it for me", "type": "start_tune", "engine": act.get("engine") or "llama", "goal": "balanced", "model": act.get("model") or ""}
            if act.get("engine") == "llama" and has_gpu and where == "On the processor":
                add("no_gpu", "warn", f"{name} is not using your graphics card", "It runs on the processor, which is much slower.", tune)
            elif where.startswith("Split") and act.get("could_fit"):
                add("partial", "warn", f"{name} is only partly on the graphics card", "There is room for all of it. Retuning should make it faster.", tune)
            if tok and tok < 8:
                add("slow", "warn", f"Replies are slow ({tok:g} tokens per second)",
                    "A smaller model, or a smaller version of this one, would be much faster." if where != "Fully on the graphics card"
                    else "Tuning may help. Otherwise try a smaller model.", tune)
            if act.get("engine") == "llama" and not act.get("tuned"):
                add("untuned", "tip", f"{name} has not been tuned for this computer", "Auto-tune tests a few settings and keeps the best. It takes a few minutes and can be undone.", tune)
            ctx, room = int(_num(act.get("ctx"))), int(_num(act.get("ctx_room")))
            if ctx and room >= 2 * ctx:
                add("ctx", "tip", "It could remember longer conversations",
                    f"It is set to about {words(ctx):,} words. There is memory for about {words(room):,}.",
                    {"label": "Make conversations longer", "type": "send_chat", "message": f"restart it with {room // 1024}k context"})
    elif n_models and not running and eng.get("installed"):
        add("idle", "tip", "No model is running", "Load one to start chatting.", {"label": "Choose a model", "type": "open_tab", "tab": "home"})
    used, tot = _num(mach.get("gpu_used_mb")), _num(mach.get("gpu_total_mb"))
    if not running and tot and used > 0.4 * tot:
        add("vram", "warn", f"Something else is using {gb(used)} of graphics memory",
            "A game, browser or image generator may be holding it. Models need that space.", {"label": "See what is using it", "type": "open_vram"})
    if env.get("lan"):
        add("lan", "tip", "Other devices on your network can use your models",
            "That is fine at home. Turn it off on public or shared networks.", {"label": "Change it", "type": "open_section", "tab": "settings", "section": "set-modelhost"})
    if eng.get("update"):
        add("update", "tip", "A newer version of llama.cpp is available", "Updates add support for new models.", {"label": "Open engine setup", "type": "open_tab", "tab": "settings"})
    if not any(f["level"] in ("problem", "warn") for f in out):
        if act and act.get("ready", True):
            t = _num(act.get("tok_s"))
            add("fine", "ok", f"{act.get('name') or 'Your model'} is running well", (f"{t:g} tokens per second, {speed_feel(t)}." if t else "It is ready to chat."),
                {"label": "Open chat", "type": "open_tab", "tab": "chat"})
        else:
            add("fine", "ok", "Everything looks good", "No problems found.")
    out.sort(key=lambda f: _ORDER[f["level"]])
    return out


def checkup_text(env: dict[str, Any], findings: list[dict[str, Any]]) -> str:
    icon = {"problem": "Needs attention", "warn": "Worth fixing", "tip": "Optional", "ok": "Good"}
    head = f"**Your computer:** {machine_sentence(env.get('machine') or {})}."
    return head + "\n\n" + "\n".join(f"- **{icon[f['level']]}: {f['title']}.** {f['detail']}" for f in findings)


def define(term: str) -> str | None:
    t = term.lower()
    alias = {"kv": "kv cache", "ctx": "context", "context window": "context", "context length": "context", "quantization": "quant",
             "quantisation": "quant", "quants": "quant", "tokens": "token", "tok/s": "token", "mixture of experts": "moe",
             "graphics memory": "vram", "speculative decoding": "draft model", "ngl": "offload", "gpu layers": "offload",
             "parallel": "slots", "models": "model", "engines": "engine", "llama.cpp": "engine", "checkpoints": "checkpoint"}
    for k in sorted([*GLOSSARY, *alias], key=len, reverse=True):
        if re_word(k, t):
            return GLOSSARY[alias.get(k, k)]
    return None


def re_word(word: str, text: str) -> bool:
    i = text.find(word)
    while i >= 0:
        before, after = text[i - 1:i], text[i + len(word):i + len(word) + 1]
        if not (before.isalnum() or after.isalnum()):
            return True
        i = text.find(word, i + 1)
    return False


def model_label(path_or_name: str) -> str:
    return Path(str(path_or_name)).name.removesuffix(".gguf")
