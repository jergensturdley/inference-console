"""Benchmarks: prompts, request runner and the benchmark routes.

Moved verbatim from panel.py; panel.py re-exports every name here (see its facade)."""
import json, statistics, time, uuid

import httpx
from fastapi import HTTPException
from pydantic import BaseModel

import remote_engines
import router_mode

from ..routing import RouteTable
from ..config import _read_json, _write_json, CFG
from ..library import BENCHMARKS_PATH
from ..engines.llama import MGR
from ..engines.avalon import _avalon_target, AVALON_PORT, SMGR
from ..engines.keyhole import KMGR
from ..engines.maya import MAYA
from ..hardware import vitals
from ..engines.strata import strata_status
from ..engines.targets import _chat_target, _current_llm
from .strata import with_strata_key

# Defined in modules that load after this one. panel.py binds them (_late_bind) as soon
# as they exist, so call sites resolve them at call time exactly as in the single file.
_LATE = ("lastgood",)
lastgood = None

router = RouteTable()

# ---------------------------------------------------------------- benchmarks

BENCH_PROMPTS = {
    "standard": (
        "Explain the architecture of a modern Transformer language model, comparing multi-head attention, "
        "grouped-query attention, and Mixture-of-Experts routing, and provide a concise Python implementation "
        "of scaled dot-product attention with causal masking."
    ),
    "code": (
        "Write a complete, dependency-free Python 3 LRU cache class with TTL expiration, thread-safety via RLock, "
        "O(1) get/put operations using a doubly-linked list, and unit tests demonstrating eviction order."
    ),
    "short": (
        "Summarize the trade-offs between KV-cache quantization (Q8_0 vs Q4_0) and Flash Attention during "
        "long-context local LLM inference in five crisp bullet points."
    ),
}

class BenchRunBody(BaseModel):
    prompt_key: str = "standard"
    max_tokens: int = 160
    runs: int = 1              # measured runs, median reported (UI one-click: 1, auto-tune: 3)
    warmup: bool = False       # send one discarded request first (cold caches, lazy allocs)
    prefill_tokens: int = 0    # >0: extra long-prompt (~N tokens) prefill probe for batch/ubatch
    engine: str = ""           # pin the engine to measure (llama/avalon/keyhole/strata/maya); "" = chat target

@router.get("/api/benchmarks")
def api_benchmarks():
    return _read_json(BENCHMARKS_PATH, [])

@router.delete("/api/benchmarks")
def api_benchmarks_clear():
    _write_json(BENCHMARKS_PATH, [])
    return {"cleared": True}

def _bench_engine_target(engine: str):
    """(port, api_key) of one specific engine when it is up and ready, else None.

    The auto-tuner must measure the engine it just launched, not whichever engine
    _chat_target() happens to prefer (llama wins over avalon/strata/maya there)."""
    engine = (engine or "").lower()
    if engine == "llama":
        m = MGR.status()
        if m.get("running") and m.get("ready") and m.get("port") and m["port"] != AVALON_PORT:
            return m["port"], ""
        return None
    if engine == "avalon":
        a = SMGR.status()
        if a.get("running") and a.get("state") == "ready":
            return AVALON_PORT, CFG.get("avalon_api_key", "")
        m = MGR.status()
        if m.get("running") and m.get("ready") and m.get("port") == AVALON_PORT:
            return AVALON_PORT, CFG.get("avalon_api_key", "")
        return None
    if engine == "strata":
        s = strata_status()
        if s.get("running") and s.get("port") and s.get("health") == "ready":
            return s["port"], CFG.get("strata_api_key", "")
        return None
    if engine == "keyhole":
        k = KMGR.status()
        return (k["port"], "") if k.get("running") and k.get("state") == "ready" else None
    if engine == "maya":
        my = MAYA.status()
        if my.get("running") and my.get("state") == "ready" and my.get("port"):
            return my["port"], MAYA.active_api_key()
        return None
    return _chat_target()

_BENCH_FILLER = (
    "Section {i}: the scheduler assigns each request a slot, tokenizes the prompt, evaluates it in "
    "micro-batches, stores keys and values in the cache, then samples one token at a time until a stop "
    "condition or the token budget is reached. "
)

def _bench_long_prompt(n_tokens: int) -> str:
    """Deterministic filler of roughly n_tokens tokens (~4 chars/token) for a prefill probe."""
    parts, chars, i = [], 0, 0
    while chars < n_tokens * 4:
        s = _BENCH_FILLER.format(i=i)
        parts.append(s)
        chars += len(s)
        i += 1
    return "".join(parts) + "\nReply with the single word OK."

def _bench_request(port, headers, prompt_txt, max_toks, *, no_cache: bool, model: str | None = None) -> dict:
    """One streamed completion. A random nonce prefix defeats prefix/prompt caching so every
    run pays the full prefill; llama-server based engines also get cache_prompt=false."""
    payload = {
        "messages": [{"role": "user", "content": f"[bench {uuid.uuid4().hex[:12]}] {prompt_txt}"}],
        "max_tokens": max_toks,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if no_cache:
        payload["cache_prompt"] = False
    if model:   # router mode routes by the body's model field
        payload["model"] = model
    t_start = time.perf_counter()
    t_first = None
    gen_chars = 0
    usage = {}
    timings = {}
    with httpx.stream(
        "POST", f"{remote_engines.target_base(port)}/v1/chat/completions",
        headers=headers, json=payload,
        timeout=httpx.Timeout(15.0, read=120.0),
    ) as r:
        r.raise_for_status()
        for raw in r.iter_lines():
            if not raw or not raw.startswith("data: "):
                continue
            dat = raw[6:].strip()
            if dat == "[DONE]":
                break
            try:
                j = json.loads(dat)
            except Exception:
                continue
            if "timings" in j and isinstance(j["timings"], dict):
                timings = j["timings"]
            if "usage" in j and isinstance(j["usage"], dict):
                usage = j["usage"]
            ch = (j.get("choices") or [{}])[0]
            dl = ch.get("delta") or {}
            piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
            if piece:
                if t_first is None:
                    t_first = time.perf_counter()
                gen_chars += len(piece)
    t_end = time.perf_counter()
    total_s = max(0.001, t_end - t_start)
    ttft_ms = round((t_first - t_start) * 1000) if t_first else round(total_s * 250)
    gen_s = max(0.001, t_end - (t_first or t_start))
    comp_toks = int(timings.get("predicted_n") or usage.get("completion_tokens") or max(1, round(gen_chars / 3.8)))
    prompt_toks = int(timings.get("prompt_n") or usage.get("prompt_tokens") or max(1, round(len(prompt_txt) / 3.8)))
    tok_s = round(float(timings.get("predicted_per_second") or (comp_toks / gen_s)), 1)
    prompt_s = round(float(timings.get("prompt_per_second") or (prompt_toks / max(0.005, (t_first - t_start) if t_first else total_s * 0.2))), 1)
    return {"tok_s": tok_s, "prompt_s": prompt_s, "ttft_ms": ttft_ms, "total_s": total_s,
            "prompt_toks": prompt_toks, "comp_toks": comp_toks}

@router.post("/api/benchmarks/run")
def api_benchmark_run(b: BenchRunBody):
    eng = (b.engine or "").lower()
    tgt = _bench_engine_target(eng) if eng else _chat_target()
    if not tgt:
        if eng:
            raise HTTPException(409, f"{eng} is not ready — cannot benchmark it")
        raise HTTPException(409, "No server ready — load a model or start Avalon first")
    port, key = with_strata_key(tgt)
    rmodel = router_mode.model_for(port)
    cur = _current_llm()
    alias = cur[0] if cur else "model"
    source = cur[4] if cur else "panel"
    if eng:
        source = "panel" if eng == "llama" else eng
    srv = MGR.status()
    model_path = srv.get("model", "") if source == "panel" else str(_avalon_target().get("model") or "")
    preset = srv.get("preset", "avalon") if source == "panel" else (SMGR.status().get("profile") or "avalon")
    if source == "keyhole":
        k = KMGR.status()
        alias, model_path, preset = k.get("model") or alias, k.get("model_path") or "", "keyhole"
    if rmodel:
        alias, model_path = rmodel, (router_mode.path_for(rmodel) or model_path)

    prompt_txt = BENCH_PROMPTS.get(b.prompt_key, BENCH_PROMPTS["standard"])
    max_toks = max(32, min(512, int(b.max_tokens or 160)))
    n_runs = max(1, min(7, int(b.runs or 1)))
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    # cache_prompt is a llama-server extension; other engines only get the nonce prefix
    no_cache = source in ("panel", "avalon", "llama")
    MGR.touch()

    t_all = time.perf_counter()
    try:
        if b.warmup:
            _bench_request(port, headers, prompt_txt, 16, no_cache=no_cache, model=rmodel)   # discarded
        samples = [_bench_request(port, headers, prompt_txt, max_toks, no_cache=no_cache, model=rmodel)
                   for _ in range(n_runs)]
    except Exception as e:
        raise HTTPException(502, f"Benchmark request failed: {e}")
    med = lambda k: statistics.median(s[k] for s in samples)
    tok_s = round(float(med("tok_s")), 1)
    prompt_s = round(float(med("prompt_s")), 1)
    ttft_ms = round(float(med("ttft_ms")))
    prompt_toks = int(med("prompt_toks"))
    comp_toks = int(med("comp_toks"))

    prefill = {}
    if b.prefill_tokens and int(b.prefill_tokens) > 0:
        n_pf = max(256, min(8192, int(b.prefill_tokens)))
        try:
            pf = _bench_request(port, headers, _bench_long_prompt(n_pf), 1, no_cache=no_cache, model=rmodel)
            prefill = {"prefill_long_tps": pf["prompt_s"], "prefill_long_tokens": pf["prompt_toks"],
                       "prefill_long_ttft_ms": pf["ttft_ms"]}
        except Exception as e:   # e.g. ctx smaller than the probe: keep the short-prompt result
            prefill = {"prefill_long_error": str(e)[:200]}

    MGR.last_tok_s = tok_s
    MGR.last_prompt_s = prompt_s
    vit = vitals(refresh=True)   # post-run VRAM must not come from a cached sample
    vram_mb = (vit.get("gpu") or {}).get("used_mb", 0)

    entry = {
        "id": uuid.uuid4().hex[:12],
        "ts": time.time(),
        "alias": alias,
        "model": alias,
        "model_path": model_path,
        "preset": preset,
        "source": source,
        "prompt_key": b.prompt_key,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "tok_s": tok_s,
        "gen_tps": tok_s,
        "prompt_s": prompt_s,
        "prompt_tps": prompt_s,
        "ttft_ms": ttft_ms,
        "total_s": round(time.perf_counter() - t_all, 2),
        "vram_mb": vram_mb,
        "runs": n_runs,
        "warmup": bool(b.warmup),
        "samples": [{"tok_s": s["tok_s"], "prompt_s": s["prompt_s"], "ttft_ms": s["ttft_ms"]} for s in samples],
        **prefill,
    }
    if eng:
        entry["engine"] = eng
    benches = _read_json(BENCHMARKS_PATH, [])
    benches.insert(0, entry)
    _write_json(BENCHMARKS_PATH, benches[:100])
    lastgood.on_bench(entry)
    return entry
