#!/usr/bin/env python3
"""Hybrid Engine Config Optimization Agent for Inference Console.

Supports all three engines (llama.cpp, Avalon, Strata) with:
- Deep MoE mechanics (attention/router/KV on GPU vs routed experts in RAM; never dismisses MoE
  just because total file size exceeds VRAM).
- Documentation-grounded flag validation & error diagnosis (`--help`, `strata doctor`, bundled guides).
- Dry-Run Advisor (instant, zero restarts) & Active Empirical Auto-Tune (bounded launch -> bench -> iterate).
- Automatic pre-optimization checkpoints & rollback, reusable presets, persistent experience memory,
  real-world VRAM calibration, and Crash/OOM self-healing.
- Optional OpenAI-compatible LLM layer (with fallback to the currently running local engine for
  dry-run advice/debugging).
"""
from __future__ import annotations

import copy
import inspect
import json
import os
import re
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

import agent_plain as plain
from agent_memory import AgentStore

GOALS = ("fastest", "low_latency", "max_context", "balanced", "low_vram", "multi_user")
ENGINES = ("llama", "avalon", "strata", "maya")


# seconds a tuning trial waits for an engine to answer its health check
ENGINE_READY_TIMEOUT_S = {"llama": 300.0, "strata": 600.0, "avalon": 900.0, "maya": 900.0}


def _net_error(e: Exception, url: str) -> str:
    """A provider error a person can act on: which address, what failed, what to check."""
    from urllib.parse import urlsplit
    try:
        host = urlsplit(url).netloc or url
    except ValueError:
        host = url
    name = type(e).__name__
    if name == "ConnectTimeout":
        return (f"no answer from {host} (connection timed out): the address is wrong, the server is down, "
                "or a firewall on that machine blocks the port")
    if name == "ConnectError":
        msg = str(e).lower()
        if "refused" in msg:
            return f"{host} refused the connection: nothing is listening on that port"
        if "name or service" in msg or "nodename" in msg or "getaddrinfo" in msg:
            return f"cannot resolve {host}: check the Base URL"
        return f"cannot connect to {host}: {e}"
    if name in ("ReadTimeout", "WriteTimeout", "PoolTimeout"):
        return (f"{host} accepted the request but did not answer in time: the model may be loading or busy "
                "with another request")
    if name == "HTTPStatusError":
        r = getattr(e, "response", None)
        code = getattr(r, "status_code", "?")
        hint = {401: " (wrong or missing API key)", 403: " (key not allowed)", 404: " (check the Base URL path, usually ending in /v1)"}
        return f"{host} answered HTTP {code}{hint.get(code, '')}"
    return f"{name}: {e}"


def _k_tokens(n: int) -> int:
    """"65k" / "128k" / "32k" mean the power of two (65,536 / 131,072 / 32,768) when one is that close; otherwise
    n x 1024 ("100k" -> 102,400)."""
    for p in (2 ** i for i in range(10, 21)):
        if abs(p - n * 1000) / p < 0.03 or p == n * 1024:
            return p
    return n * 1024


def _thinking_budget_in(msg: str) -> int | None:
    """"thinking budget 8k" -> 8192; "no thinking budget" / "unlimited thinking" -> 0; else None."""
    low = msg.lower()
    if not re.search(r"\bthink|reasoning budget|\bbudget\b", low):
        return None
    if re.search(r"\b(no|unlimited|remove|disable|without)\b[^.,]{0,20}(think|budget)|(think\w*|budget)[^.,]{0,15}\b(off|unlimited|none)\b", low):
        return 0
    m = re.search(r"(?:think\w*|reasoning)(?:\s+(?:budget|limit|cap|tokens?))?\s*(?:to|of|=|at|:)?\s*(\d[\d,]*)\s*(k\b)?", low) \
        or re.search(r"budget\s*(?:to|of|=|at|:)?\s*(\d[\d,]*)\s*(k\b)?", low)
    if not m:
        return None
    n = int(m.group(1).replace(",", ""))
    return _k_tokens(n) if m.group(2) else n

class ThermalLockoutError(RuntimeError):
    """Raised when a launch/tune is refused because the thermal killswitch fired."""


class _TuneCancelled(Exception):
    """Internal: a tune/speculation session was cancelled between steps."""

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "custom":         {"label": "Custom OpenAI-Compatible",  "url": "",                                                   "api": "openai",    "key_optional": True},
    "openai":         {"label": "OpenAI",                    "url": "https://api.openai.com/v1",                          "api": "openai",    "key_optional": False},
    "anthropic":      {"label": "Anthropic (Claude)",        "url": "https://api.anthropic.com/v1",                       "api": "anthropic", "key_optional": False},
    "openrouter":     {"label": "OpenRouter",                "url": "https://openrouter.ai/api/v1",                       "api": "openai",    "key_optional": False},
    "google":         {"label": "Google Gemini",             "url": "https://generativelanguage.googleapis.com/v1beta/openai", "api": "openai", "key_optional": False},
    "deepseek":       {"label": "DeepSeek",                  "url": "https://api.deepseek.com/v1",                        "api": "openai",    "key_optional": False},
    "xai":            {"label": "xAI (Grok)",                "url": "https://api.x.ai/v1",                                "api": "openai",    "key_optional": False},
    "groq":           {"label": "Groq",                      "url": "https://api.groq.com/openai/v1",                     "api": "openai",    "key_optional": False},
    "together":       {"label": "Together AI",               "url": "https://api.together.xyz/v1",                        "api": "openai",    "key_optional": False},
    "fireworks":      {"label": "Fireworks AI",              "url": "https://api.fireworks.ai/inference/v1",              "api": "openai",    "key_optional": False},
    "mistral":        {"label": "Mistral AI",                "url": "https://api.mistral.ai/v1",                          "api": "openai",    "key_optional": False},
    "moonshot":       {"label": "Moonshot / Kimi",           "url": "https://api.moonshot.ai/v1",                         "api": "openai",    "key_optional": False},
    "zai":            {"label": "Z.ai / Zhipu (GLM)",        "url": "https://api.z.ai/api/paas/v4",                       "api": "openai",    "key_optional": False},
    "nous":           {"label": "Nous Portal (Hermes)",      "url": "https://inference-api.nousresearch.com/v1",          "api": "openai",    "key_optional": False},
    "ollama":         {"label": "Ollama (local)",            "url": "http://127.0.0.1:11434/v1",                          "api": "openai",    "key_optional": True},
    "lmstudio":       {"label": "LM Studio (local)",         "url": "http://127.0.0.1:1234/v1",                           "api": "openai",    "key_optional": True},
    "vllm":           {"label": "vLLM / llama-server (local)", "url": "http://127.0.0.1:8000/v1",                         "api": "openai",    "key_optional": True},
    "local_fallback": {"label": "Active Local Engine Only",  "url": "",                                                   "api": "local",     "key_optional": True},
}

# ----------------------------------------------------------------------------
# Deep MoE mechanics (baked-in domain knowledge)
# ----------------------------------------------------------------------------

def analyze_moe_mechanics(
    model_meta: dict[str, Any],
    usable_vram_mb: float,
    avail_ram_mb: float,
    kv_vram_mb: float = 0.0,
    compute_mb: float = 400.0,
) -> dict[str, Any]:
    """Analyze MoE memory layout & feasibility.

    Crucial rule: NEVER reject an MoE model simply because total file size > VRAM.
    In Mixture-of-Experts GGUFs, embeddings + shared attention + router + KV cache form
    the GPU-critical hot path (~20-26% of weights), while routed FFN experts (~74-80%
    of weights) can sit in system RAM (`--n-cpu-moe` / `-ot ".ffn_.*_exps.=CPU"` / `-fit on`)
    because only `experts_used / experts` (typically 2-8 of 64-128) are touched per token.
    """
    is_moe = bool(model_meta.get("moe"))
    size_mb = float(model_meta.get("size") or 0) / 1048576.0
    blocks = int(model_meta.get("blocks") or 32)
    experts = int(model_meta.get("experts") or 0)
    experts_used = int(model_meta.get("experts_used") or 0)

    if not is_moe:
        fits_vram = (size_mb + kv_vram_mb + compute_mb) <= usable_vram_mb
        return {
            "is_moe": False,
            "feasible": fits_vram or (avail_ram_mb >= size_mb * 0.5),
            "strategy": "dense_full_gpu" if fits_vram else "dense_partial_offload",
            "total_weights_mb": round(size_mb),
            "gpu_hot_path_mb": round(size_mb + kv_vram_mb + compute_mb),
            "cpu_cold_experts_mb": 0,
            "recommended_ncmoe": 0,
            "notes": [
                "Dense architecture: every parameter is active on every token; full GPU offload (-ngl 99) is strongly preferred."
            ],
        }

    # MoE breakdown: shared/attention/router/embed ~24% of weights; routed experts ~76%
    shared_frac = 0.24
    expert_frac = 1.0 - shared_frac
    shared_mb = size_mb * shared_frac
    all_experts_mb = size_mb * expert_frac
    hot_base_mb = shared_mb + kv_vram_mb + compute_mb

    active_ratio = (experts_used / experts) if (experts > 0 and experts_used > 0) else 0.125
    per_layer_expert_mb = (all_experts_mb / max(1, blocks)) if blocks > 0 else 0.0

    # Check if ALL experts fit in VRAM alongside attention + KV
    if (size_mb + kv_vram_mb + compute_mb) <= usable_vram_mb:
        return {
            "is_moe": True,
            "feasible": True,
            "strategy": "moe_full_gpu",
            "experts": experts,
            "experts_used": experts_used,
            "active_expert_ratio": round(active_ratio, 4),
            "total_weights_mb": round(size_mb),
            "gpu_hot_path_mb": round(size_mb + kv_vram_mb + compute_mb),
            "cpu_cold_experts_mb": 0,
            "recommended_ncmoe": 0,
            "notes": [
                f"MoE model ({experts_used or '?'}/{experts or '?'} active experts/tok) fits entirely in VRAM "
                f"({round(size_mb + kv_vram_mb + compute_mb)} / {round(usable_vram_mb)} MB) — full GPU offload yields peak tok/s."
            ],
        }

    # Hybrid MoE split: keep attention + router + KV on GPU, spill only as many expert layers to CPU as needed!
    spare_vram_for_experts = max(0.0, usable_vram_mb - hot_base_mb)
    gpu_expert_layers = int(spare_vram_for_experts // per_layer_expert_mb) if per_layer_expert_mb > 0 else 0
    gpu_expert_layers = max(0, min(blocks, gpu_expert_layers))
    cpu_expert_layers = max(0, blocks - gpu_expert_layers)

    gpu_total_mb = hot_base_mb + gpu_expert_layers * per_layer_expert_mb
    cpu_total_mb = cpu_expert_layers * per_layer_expert_mb

    hot_fits_vram = hot_base_mb <= usable_vram_mb
    cold_fits_ram = cpu_total_mb <= max(avail_ram_mb, 1024.0)
    feasible = hot_fits_vram and cold_fits_ram

    notes = [
        f"MoE mechanics: total weights ({round(size_mb)} MB) exceed VRAM ({round(usable_vram_mb)} MB), "
        f"but only ~{round(active_ratio * 100, 1)}% of experts activate per token. "
        f"Attention + router + KV hot path needs ~{round(hot_base_mb)} MB VRAM.",
    ]
    if gpu_expert_layers > 0 and cpu_expert_layers > 0:
        notes.append(
            f"Optimal hybrid split: keep {gpu_expert_layers}/{blocks} expert layers in spare VRAM and offload "
            f"--n-cpu-moe {cpu_expert_layers} layers (~{round(cpu_total_mb)} MB) to system RAM."
        )
    elif cpu_expert_layers == blocks:
        notes.append(
            f"Full expert CPU offload (--n-cpu-moe {blocks} or moe-split / -fit on): keeps attention & KV on GPU "
            f"(~{round(hot_base_mb)} MB) and routed FFN experts (~{round(cpu_total_mb)} MB) in RAM."
        )
    if not hot_fits_vram:
        notes.append(
            f"Attention + KV hot path (~{round(hot_base_mb)} MB) exceeds usable VRAM ({round(usable_vram_mb)} MB); "
            f"quantize KV cache (q8_0/q4_0), reduce context, or reduce -ngl."
        )
    if not cold_fits_ram:
        notes.append(
            f"Offloaded experts (~{round(cpu_total_mb)} MB) may exceed available system RAM ({round(avail_ram_mb)} MB); "
            f"consider a smaller quant or freeing host RAM."
        )

    return {
        "is_moe": True,
        "feasible": feasible,
        "strategy": "moe_partial_cpu_experts" if gpu_expert_layers > 0 else "moe_full_cpu_experts",
        "experts": experts,
        "experts_used": experts_used,
        "active_expert_ratio": round(active_ratio, 4),
        "total_weights_mb": round(size_mb),
        "gpu_hot_path_mb": round(gpu_total_mb),
        "cpu_cold_experts_mb": round(cpu_total_mb),
        "gpu_expert_layers": gpu_expert_layers,
        "recommended_ncmoe": cpu_expert_layers,
        "notes": notes,
    }


# ----------------------------------------------------------------------------
# Documentation-Grounded Oracle (live --help + structured engine mechanics)
# ----------------------------------------------------------------------------

ENGINE_GUIDES: dict[str, dict[str, str]] = {
    "llama": {
        "moe": (
            "llama.cpp MoE tuning: keep `-ngl 99` so attention, norms, router, and KV cache stay on GPU. "
            "Use `--n-cpu-moe N` (newest builds) or `-ot '.ffn_.*_exps.=CPU'` to offload routed FFN experts to RAM. "
            "Set `-t` near physical cores (not hyperthreads) for CPU expert GEMV bandwidth; enable `-fa on`."
        ),
        "kv_cache": (
            "KV cache flags: `-ctk` (key cache type) and `-ctv` (value cache type). "
            "f16=2B/elem, q8_0=1.06B/elem (~2x savings, near-lossless), q4_0=0.56B/elem (~3.5x savings). "
            "Keys are more sensitive to quantization than values, so `q8_0 / q4_0` is the sweet spot for max context. "
            "Flash Attention (`-fa on`) is required for quantized V cache (`-ctv q4_0`/`q8_0`)."
        ),
        "speed": (
            "Speed tuning: full GPU offload (`-ngl 99`), `-fa on`, tune `-b` (2048-4096) and `-ub` (512-1024) "
            "for prompt prefill throughput, keep `--parallel 1` for single-user max tok/s, and attach a matching "
            "draft/MTP GGUF via `--model-draft` + `--spec-draft-n-max 8..16` when available "
            "(`--draft-max`/`--draft-min` were removed upstream; the panel only emits them on old builds)."
        ),
        "oom": (
            "OOM recovery order: (1) If MoE and full-GPU, switch to `moe-split` or increase `--n-cpu-moe`; "
            "(2) Enable `-fa on` and quantize KV cache to `-ctk q8_0 -ctv q4_0`; "
            "(3) Reduce `--parallel` to 1; (4) Halve `-c` context; (5) Reduce `-ngl` layer by layer."
        ),
        "device_lost": (
            "Vulkan device lost (`vk::DeviceLostError` / `ErrorDeviceLost` on `vk::Queue::submit`) means the driver "
            "reset the GPU mid-kernel — the engine process is dead and must be relaunched; there is no in-process recovery. "
            "Typical triggers on the iGPU: an oversized prefill dispatch (`-b`/`-ub`) or GPU memory pressure. "
            "Hardened relaunch: `-fa on` with quantized KV, `--parallel 1`, and small batches (`-b 1024 -ub 256`)."
        ),
    },
    "avalon": {
        "moe": (
            "Avalon is a llama.cpp fork tuned for Flash-Next; other models run as in llama.cpp. Default `-fit on` automatically keeps dense/attention/KV on GPU "
            "and places MoE experts in system RAM. Explicitly setting `ngl` switches to `-ngl N -fit off`; "
            "`n_cmoe` overrides `--n-cpu-moe` explicitly."
        ),
        "draft": (
            "Avalon speculative decoding uses `draft_n` (`--spec-draft-n-max`) and `ubd` (`--ubatch-draft` / microbatch). "
            "Setting `draft_n=0` disables drafting if acceptance rate is low or VRAM is tight."
        ),
        "oom": (
            "Avalon OOM recovery: clear manual `ngl` to re-enable `-fit on`, switch KV cache to `q8_0/q4_0`, "
            "reduce `ctx` or `batch`/`ubatch`, or set `mlock=False` if system RAM is constrained."
        ),
    },
    "strata": {
        "plan": (
            "Strata supports read-only `strata launch --plan --output json` to preview exact hardware placement, "
            "memory budget, and downloads before launching."
        ),
        "kv_cache": (
            "Strata `--kv` accepts `fp16`, `int8`, `k8v4` (8-bit keys + 4-bit values, ideal for 128k+ context), "
            "or `q4_0`. Context is passed as words like `8k`, `32k`, `64k`, `128k`, `256k`."
        ),
        "drafting": (
            "Strata supports `--mtp on|off` and `--drafting auto|mtp|dflash2|off`. "
            "Use `--tune quick|thorough` to invoke Strata's internal kernel tuner, or `--set key=value` for advanced overrides."
        ),
    },
    "maya": {
        "moe": (
            "Project Maya runs MoE models (hy4 / glm engines on ROCm) by keeping hot routed experts in VRAM "
            "and streaming remaining experts from system RAM (logged as 'X of Y routed experts in VRAM'). "
            "Configs are JSON files in ~/project-maya with `exe`, `args`, `ctx`, `reasoning_effort`, and `sampling`. Drafting is `--drafting auto|on|off|mtp|lookup` in `args`; `--mtp FILE` only names a separate drafter GGUF and must never appear without its file."
        ),
        "speed": (
            "Maya speed tuning: keep drafting on (`--drafting auto`), set `reasoning_effort` to `low` "
            "for snappy responses, and keep `ctx` moderate (32k-65k) so more routed experts stay resident in GPU VRAM."
        ),
        "ablation": (
            "Maya refusal ablation is NOT drafting. A config with a refusal-direction file loads it with "
            "`--ablate FILE --ablate-default off`; the per-config default for requests that leave `ablate` out is "
            "`ablate.default` in the JSON (the Maya page's Ablation switch, applied live without a restart). Each API "
            "request can send `ablate: true|false`. Context is `--max-context N` in `args` plus top-level `ctx`; "
            "Maya has no -ngl or --n-cpu-moe (it places experts itself; `--reserve-gb` leaves VRAM free)."
        ),
        "oom": (
            "Maya OOM recovery: `--drafting off` reclaims draft buffer VRAM, reduce `--ctx` / context length, "
            "and verify no other engine (llama.cpp / Avalon / Strata) is holding GPU VRAM. Never bind port 8080."
        ),
    },
}

ERROR_PATTERNS: list[dict[str, Any]] = [
    {
        "id": "vram_oom",
        "regex": re.compile(
            r"(out of memory|cudaMalloc failed|HIP out of memory|VK_ERROR_OUT_OF_DEVICE_MEMORY|"
            r"failed to allocate .* buffer|not enough VRAM|ggml_backend_.*_buffer_type_alloc_buffer: failed)",
            re.I,
        ),
        "severity": "error",
        "title": "GPU VRAM Out-of-Memory",
        "cause": "Model weights + KV cache + compute buffer exceeded available GPU VRAM.",
    },
    {
        "id": "kv_alloc_oom",
        "regex": re.compile(
            r"(failed to allocate KV|llama_kv_cache_init: failed|kv_self|context size .* too large|n_ctx .* exceeds)",
            re.I,
        ),
        "severity": "error",
        "title": "KV Cache Allocation Failure",
        "cause": "Requested context window (`-c` / `--context`) and KV cache precision exceeded available memory.",
    },
    {
        "id": "device_lost",
        "regex": re.compile(r"(vk::DeviceLostError|ErrorDeviceLost|VK_ERROR_DEVICE_LOST)", re.I),
        "severity": "error",
        "title": "GPU Device Lost (Vulkan Reset)",
        "cause": (
            "The Vulkan driver reset the device mid-submission (queue submit returned ErrorDeviceLost) and the "
            "engine process died — it cannot recover in place. Usually an oversized prefill dispatch or GPU "
            "memory pressure hung the device."
        ),
    },
    {
        "id": "unknown_flag",
        "regex": re.compile(
            r"(error: invalid argument|unknown argument|unrecognized option|invalid option|unexpected argument)[:\s]+([^\s\n]+)?",
            re.I,
        ),
        "severity": "error",
        "title": "Unsupported CLI Flag",
        "cause": "The installed engine binary rejected a CLI flag it does not advertise in `--help`.",
    },
    {
        "id": "fa_required_for_kv",
        "regex": re.compile(r"(flash.?attn.*required|cache_type_v.*flash|V cache quantization requires flash)", re.I),
        "severity": "error",
        "title": "Flash Attention Required for Quantized KV Cache",
        "cause": "Quantized V cache (`-ctv q4_0` / `q8_0`) requires Flash Attention (`-fa on`).",
    },
    {
        "id": "draft_mismatch",
        "regex": re.compile(r"(draft model.*vocab|incompatible draft|model-draft.*failed|speculative.*vocab)", re.I),
        "severity": "error",
        "title": "Draft / Speculative Model Mismatch",
        "cause": "The attached draft/MTP model tokenizer or architecture does not match the target model.",
    },
    {
        "id": "port_in_use",
        "regex": re.compile(r"(address already in use|bind.*failed|port \d+ .* in use)", re.I),
        "severity": "error",
        "title": "Port Already In Use",
        "cause": "Another server process is already bound to the target port.",
    },
    {
        "id": "engine_too_old",      # before model_missing: these logs end in "failed to load model" too
        "regex": re.compile(r"(unknown pre-tokenizer type|unknown model architecture|unknown projector type)[: ]*'?[\w.+-]*'?", re.I),
        "severity": "error",
        "title": "Engine Too Old for This Model",
        "cause": "This engine build does not know the model's architecture, tokenizer or image projector. The file itself is fine.",
    },
    {
        "id": "model_missing",
        "regex": re.compile(r"(failed to open GGUF|No such file or directory.*\.gguf|invalid magic|failed to load model)", re.I),
        "severity": "error",
        "title": "Model File Unreadable or Incomplete",
        "cause": "The GGUF file path is missing, partially downloaded, or corrupted.",
    },
]


class EngineDocOracle:
    """Reads live engine `--help` / doctor output and combines it with structured domain guides."""

    def __init__(self, host: Any):
        self.host = host
        self._cache: dict[str, tuple[float, str]] = {}
        self._ttl = 300.0

    def _run_help(self, key: str, cmd: list[str]) -> str:
        now = time.time()
        if key in self._cache and (now - self._cache[key][0]) < self._ttl:
            return self._cache[key][1]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            txt = (r.stdout or "") + "\n" + (r.stderr or "")
        except Exception as e:
            txt = f"(live help unavailable: {e})"
        self._cache[key] = (now, txt)
        return txt

    def live_help(self, engine: str) -> str:
        if engine == "llama":
            b = self.host.cfg.get("server_binary") or self.host.default_bin
            return self._run_help(f"llama:{b}", [b, "--help"]) if b and Path(b).exists() else ""
        if engine == "avalon":
            b = self.host.avalon_bin
            return self._run_help(f"avalon:{b}", [b, "--help"]) if b and Path(b).exists() else ""
        if engine == "strata":
            b = self.host.strata_bin()
            return self._run_help(f"strata:{b}", [b, "launch", "--help"]) if b else ""
        return ""

    def lookup(self, engine: str, query: str = "") -> dict[str, Any]:
        """Consult bundled guides + live `--help` lines matching `query`."""
        guides = ENGINE_GUIDES.get(engine, {})
        q = (query or "").strip().lower()
        matched_guides = {}
        for topic, text in guides.items():
            if not q or q in topic.lower() or any(w in text.lower() for w in q.split() if len(w) >= 3):
                matched_guides[topic] = text
        if not matched_guides:
            matched_guides = dict(guides)

        help_text = self.live_help(engine)
        help_matches: list[str] = []
        if help_text and q:
            tokens = [w for w in re.split(r"[\s,/]+", q) if len(w) >= 2]
            for line in help_text.splitlines():
                ll = line.lower()
                if any(t in ll for t in tokens):
                    help_matches.append(line.rstrip())
                if len(help_matches) >= 25:
                    break
        elif help_text:
            help_matches = [ln.rstrip() for ln in help_text.splitlines() if ln.strip().startswith("-")][:25]

        return {
            "engine": engine,
            "query": query,
            "guides": matched_guides,
            "live_help_matches": help_matches,
            "live_help_available": bool(help_text and not help_text.startswith("(live help unavailable")),
        }


# ----------------------------------------------------------------------------
# Objective scoring
# ----------------------------------------------------------------------------

def score_trial(goal: str, metrics: dict[str, Any], config: dict[str, Any]) -> float:
    """Compute a comparable scalar score for an empirical benchmark trial."""
    tok_s = float(metrics.get("tok_s") or 0.0)
    prompt_s = float(metrics.get("prompt_s") or 0.0)
    ttft_ms = float(metrics.get("ttft_ms") or 5000.0)
    vram_mb = float(metrics.get("vram_mb") or 0.0)
    ctx = _parse_ctx_int(config.get("ctx") or config.get("context") or 8192)
    parallel = int(config.get("parallel") or 1)

    if goal == "fastest":
        return tok_s * 10.0 + prompt_s * 0.25 - (ttft_ms / 1000.0)
    if goal == "low_latency":
        # Strongly reward fast TTFT and high prefill speed, plus solid generation
        return (5000.0 / max(20.0, ttft_ms)) * 20.0 + prompt_s * 0.5 + tok_s * 2.0
    if goal == "max_context":
        # Strongly reward verified context size, tie-break with speed
        return (ctx / 1024.0) * 15.0 + tok_s * 2.0
    if goal == "low_vram":
        # Reward low VRAM footprint while still requiring usable speed
        return tok_s * 4.0 - (vram_mb / 256.0)
    if goal == "multi_user":
        return (parallel * 40.0) + tok_s * 5.0 + prompt_s * 0.15
    # balanced
    return tok_s * 6.0 + prompt_s * 0.2 + (ctx / 4096.0) * 4.0 - (ttft_ms / 1500.0)


def _parse_ctx_int(val: Any) -> int:
    if val is None or val == "":
        return 8192
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val).strip().lower()
    m = re.match(r"^(\d+)\s*k$", s)
    if m:
        return int(m.group(1)) * 1024
    try:
        return int(s)
    except ValueError:
        return 8192


def _ctx_to_strata_word(ctx: int) -> str:
    k = max(4, round(ctx / 1024))
    # Snap to clean power-of-two / common Strata tiers
    for tier in (8, 16, 32, 64, 128, 256, 512):
        if k <= tier:
            return f"{tier}k"
    return "512k"


# ----------------------------------------------------------------------------
# Host adapter protocol (decouples OptimizerAgent from panel.py globals)
# ----------------------------------------------------------------------------

@dataclass
class HostContext:
    cfg: dict[str, Any]
    default_bin: str
    avalon_bin: str
    avalon_profiles: dict[str, Any]
    launch_profiles_path: Path
    vitals: Callable[..., dict[str, Any]]
    scan_models: Callable[[], dict[str, Any]]
    estimate_vram: Callable[..., dict[str, Any]]
    bin_caps: Callable[[str | None], dict[str, Any]]
    find_draft: Callable[[str], str]
    save_config: Callable[[], None]
    mgr: Any
    smgr: Any
    avalon_target: Callable[[], dict[str, Any]]
    strata_bin: Callable[[], str | None]
    strata_status: Callable[..., dict[str, Any]]
    strata_build_args: Callable[[Any, bool], list[str]]
    strata_run: Callable[..., Any]
    strata_launch_body_cls: Any
    strata_stop: Callable[[], dict[str, Any]]
    strata_log_path: Path
    chat_target: Callable[[], tuple[int, str] | None]
    benchmark_run: Callable[[str, int], dict[str, Any]]
    read_json: Callable[[Path, Any], Any]
    write_json: Callable[[Path, Any], None]
    # Phase 2 optional hooks (default None for backward compatibility)
    sync_agents_fn: Callable[[list[str], str], dict[str, Any]] | None = None
    coding_agents_list: Callable[[], list[str]] | None = None
    hf_search_fn: Callable[[str], list[dict[str, Any]]] | None = None
    hf_files_fn: Callable[[str], list[dict[str, Any]]] | None = None
    hf_pull_fn: Callable[[str, list[str], dict[str, int]], dict[str, Any]] | None = None
    downloads_fn: Callable[[], list[dict[str, Any]]] | None = None
    thermal_status_fn: Callable[[], dict[str, Any]] | None = None
    thermal_eval_fn: Callable[[], dict[str, Any]] | None = None
    strata_doctor_fn: Callable[[], dict[str, Any]] | None = None
    maya_mgr: Any = None
    keyhole_mgr: Any = None      # places the model itself: the agent sees and stops it, there is nothing to tune
    benchmarks_fn: Callable[[], list[dict[str, Any]]] | None = None
    setup_plan_fn: Callable[[str], dict[str, Any]] | None = None     # quickstart.plan
    engine_update_fn: Callable[[], bool] | None = None


# ----------------------------------------------------------------------------
# Comprehensive Clickable Action Menu & Templates (single source of truth)
# ----------------------------------------------------------------------------

AGENT_ACTION_TEMPLATES: list[dict[str, Any]] = [
    # ---- Start here ----
    {
        "id": "checkup",
        "category": "Start here",
        "label": "Check my setup",
        "description": "Looks at your computer, engine and model, and says in plain words what is fine and what to fix.",
        "instant": True,
        "fields": [],
        "prompt_template": "Check my setup",
    },
    {
        "id": "recommend_setup",
        "category": "Start here",
        "label": "What should I run?",
        "description": "Picks the best model and settings for this computer and what you want to do.",
        "instant": False,
        "fields": [
            {"name": "use", "label": "What is it for?", "type": "select", "default": "chat", "options": ["chat", "coding", "docs", "vision", "speed"]},
        ],
        "prompt_template": "What should I run for {use}?",
    },
    {
        "id": "last_tune_report",
        "category": "Start here",
        "label": "Explain the last auto-tune",
        "description": "Shows what was tested, what changed and how much it helped.",
        "instant": True,
        "fields": [],
        "prompt_template": "Explain the last auto-tune",
    },
    # ---- Quant & Download ----
    {
        "id": "hf_quant_empty_gpu",
        "category": "Models & downloads",
        "label": "Find a model to download",
        "description": "Searches Hugging Face and ranks the versions that fit this computer when nothing else is running.",
        "instant": False,
        "fields": [
            {"name": "query", "label": "Model name or HF repo", "type": "text", "required": True, "placeholder": "e.g. Qwen3-32B, DeepSeek-R1, unsloth/Qwen3-30B-A3B-GGUF"},
            {"name": "goal", "label": "Target goal", "type": "select", "default": "balanced", "options": ["balanced", "fastest", "max_context", "low_vram"]},
            {"name": "assume_empty_gpu", "label": "Assume empty GPU (ignore current VRAM use)", "type": "checkbox", "default": True},
            {"name": "auto_pull", "label": "Queue top matching quant immediately", "type": "checkbox", "default": False},
        ],
        "prompt_template": "Calculate best quant for {query} ({goal}, empty GPU={assume_empty_gpu})",
    },
    {
        "id": "hf_quant_free_vram",
        "category": "Models & downloads",
        "label": "Find a model that fits next to what is running",
        "description": "Same search, but only counts the graphics memory that is free right now.",
        "instant": False,
        "fields": [
            {"name": "query", "label": "Model name or HF repo", "type": "text", "required": True, "placeholder": "e.g. Llama-3.1-8B, Qwen2.5-Coder-14B"},
            {"name": "goal", "label": "Target goal", "type": "select", "default": "low_vram", "options": ["low_vram", "balanced", "fastest", "max_context"]},
            {"name": "assume_empty_gpu", "label": "Assume empty GPU", "type": "checkbox", "default": False},
            {"name": "auto_pull", "label": "Queue top matching quant immediately", "type": "checkbox", "default": False},
        ],
        "prompt_template": "Calculate best quant for {query} using currently free VRAM ({goal})",
    },
    {
        "id": "downloads_status",
        "category": "Models & downloads",
        "label": "Show downloads",
        "description": "Progress of model downloads.",
        "instant": True,
        "fields": [],
        "prompt_template": "Show active Hugging Face downloads",
    },
    # ---- Optimize & Tune ----
    {
        "id": "optimize_engine",
        "category": "Speed & settings",
        "label": "Recommend settings",
        "description": "Works out good settings for this computer without starting anything.",
        "instant": False,
        "fields": [
            {"name": "engine", "label": "Engine", "type": "select", "default": "llama", "options": ["llama", "avalon", "strata", "maya"]},
            {"name": "goal", "label": "Goal", "type": "select", "default": "balanced", "options": ["balanced", "fastest", "max_context", "low_vram", "low_latency", "multi_user"]},
            {"name": "model", "label": "Local model (optional)", "type": "model_select", "default": ""},
            {"name": "notes", "label": "Extra constraints (optional)", "type": "text", "placeholder": "e.g. ctx 32k, keep 2gb free"},
        ],
        "prompt_template": "Optimize {engine} for {goal}",
    },
    {
        "id": "start_autotune",
        "category": "Speed & settings",
        "label": "Auto-tune for me",
        "description": "Tests several settings for real, keeps the best and explains the result. Your current settings are saved first.",
        "instant": False,
        "fields": [
            {"name": "engine", "label": "Engine", "type": "select", "default": "llama", "options": ["llama", "avalon", "strata", "maya"]},
            {"name": "goal", "label": "Goal", "type": "select", "default": "fastest", "options": ["fastest", "balanced", "max_context", "low_vram", "low_latency", "multi_user"]},
            {"name": "model", "label": "Local model (optional)", "type": "model_select", "default": ""},
            {"name": "max_trials", "label": "Max trials", "type": "number", "default": 5, "min": 1, "max": 12},
        ],
        "prompt_template": "Start active auto-tune on {engine} for {goal} ({max_trials} trials)",
    },
    {
        "id": "stop_autotune",
        "category": "Speed & settings",
        "label": "Stop auto-tune",
        "description": "Stops a running auto-tune and puts your settings back.",
        "instant": False,
        "fields": [
            {"name": "rollback", "label": "Rollback to pre-tune checkpoint", "type": "checkbox", "default": False},
        ],
        "prompt_template": "Stop auto-tune (rollback={rollback})",
    },
    {
        "id": "route_workload",
        "category": "Speed & settings",
        "label": "Pick the best of my models for a task",
        "description": "Chooses among the models you already have for coding, images, reasoning, chat or long documents.",
        "instant": False,
        "fields": [
            {"name": "task", "label": "Workload", "type": "select", "default": "coding", "options": ["coding", "fast_chat", "vision", "reasoning", "long_doc"]},
            {"name": "apply", "label": "Apply & launch winner now", "type": "checkbox", "default": False},
            {"name": "sync_agents", "label": "Sync coding agents after launch", "type": "checkbox", "default": False},
        ],
        "prompt_template": "Route {task} workload to best engine",
    },
    {
        "id": "tune_speculation",
        "category": "Speed & settings",
        "label": "Test word-guessing helpers",
        "description": "Checks whether a small helper (draft) model makes replies faster, and keeps it only if it does.",
        "instant": False,
        "fields": [
            {"name": "model", "label": "Local model (optional)", "type": "model_select", "default": ""},
            {"name": "apply_best", "label": "Apply fastest configuration", "type": "checkbox", "default": True},
        ],
        "prompt_template": "Benchmark speculative decoding",
    },
    # ---- Engines & Benchmarks ----
    {
        "id": "system_status",
        "category": "Running engines",
        "label": "Show hardware and what is running",
        "description": "Graphics memory, normal memory, processor, and which engines are on.",
        "instant": True,
        "fields": [],
        "prompt_template": "Show hardware vitals and running engine status",
    },
    {
        "id": "run_benchmark",
        "category": "Running engines",
        "label": "Measure speed",
        "description": "Measures how fast the running model reads and writes.",
        "instant": False,
        "fields": [
            {"name": "prompt_key", "label": "Suite", "type": "select", "default": "short", "options": ["short", "standard", "code"]},
            {"name": "max_tokens", "label": "Max tokens", "type": "number", "default": 128, "min": 16, "max": 1024},
        ],
        "prompt_template": "Run {prompt_key} benchmark ({max_tokens} tokens)",
    },
    {
        "id": "stop_engine",
        "category": "Running engines",
        "label": "Stop one engine",
        "description": "Stops one engine and frees its graphics memory.",
        "instant": False,
        "fields": [
            {"name": "engine", "label": "Engine to stop", "type": "select", "default": "llama", "options": ["llama", "avalon", "keyhole", "strata", "maya"]},
        ],
        "prompt_template": "Stop {engine} engine",
    },
    {
        "id": "stop_all_engines",
        "category": "Running engines",
        "label": "Stop everything (free the graphics card)",
        "description": "Saves your settings, then stops every engine.",
        "instant": True,
        "fields": [],
        "prompt_template": "Stop all running engines and free GPU VRAM",
    },
    {
        "id": "strata_doctor",
        "category": "Running engines",
        "label": "Strata Doctor Check",
        "description": "Run Strata CLI health diagnostics.",
        "instant": True,
        "fields": [],
        "prompt_template": "Run Strata doctor diagnostics",
    },
    # ---- Diagnose & Safety ----
    {
        "id": "diagnose_engine",
        "category": "Problems & undo",
        "label": "What went wrong?",
        "description": "Reads the engine log, explains the last failure and suggests a fix.",
        "instant": False,
        "fields": [
            {"name": "engine", "label": "Engine", "type": "select", "default": "llama", "options": ["llama", "avalon", "strata", "maya"]},
        ],
        "prompt_template": "Diagnose last failure on {engine}",
    },
    {
        "id": "heal_engine",
        "category": "Problems & undo",
        "label": "Fix it and restart",
        "description": "Finds the cause of the last failure, applies the safe fix and starts the model again.",
        "instant": False,
        "fields": [
            {"name": "engine", "label": "Engine", "type": "select", "default": "llama", "options": ["llama", "avalon", "strata", "maya"]},
        ],
        "prompt_template": "Auto-heal {engine}",
    },
    {
        "id": "thermal_status",
        "category": "Problems & undo",
        "label": "Show temperatures",
        "description": "Graphics card temperature and what the thermal guard is doing.",
        "instant": True,
        "fields": [],
        "prompt_template": "Check thermal guard status",
    },
    {
        "id": "thermal_downshift",
        "category": "Problems & undo",
        "label": "Switch to cooler settings",
        "description": "Restarts the running model with lighter settings so the card cools down.",
        "instant": True,
        "fields": [],
        "prompt_template": "Downshift active engine to low-VRAM/cooler profile",
    },
    {
        "id": "checkpoints_list",
        "category": "Problems & undo",
        "label": "Undo: go back to earlier settings",
        "description": "Lists saved copies of your settings (checkpoints) with one-click restore.",
        "instant": True,
        "fields": [],
        "prompt_template": "Show checkpoints",
    },
    {
        "id": "checkpoint_create",
        "category": "Problems & undo",
        "label": "Save my current settings",
        "description": "Makes a checkpoint you can return to later.",
        "instant": False,
        "fields": [
            {"name": "engine", "label": "Engine", "type": "select", "default": "llama", "options": ["llama", "avalon", "strata", "maya"]},
            {"name": "label", "label": "Label (optional)", "type": "text", "placeholder": "e.g. Before quant swap"},
        ],
        "prompt_template": "Create checkpoint for {engine}",
    },
    # ---- Library & Coding Agents ----
    {
        "id": "list_models",
        "category": "Library & connected tools",
        "label": "List my models",
        "description": "The models on this computer with their sizes.",
        "instant": True,
        "fields": [],
        "prompt_template": "List local models and VRAM fit",
    },
    {
        "id": "presets_list",
        "category": "Library & connected tools",
        "label": "Show saved presets",
        "description": "Built-in and saved groups of settings with one-click apply.",
        "instant": True,
        "fields": [],
        "prompt_template": "Show saved optimization presets",
    },
    {
        "id": "sync_coding_agents",
        "category": "Library & connected tools",
        "label": "Connect my coding tools",
        "description": "Points Claude Code, Codex, Aider, Zed and others at the running model.",
        "instant": False,
        "fields": [
            {"name": "source", "label": "Engine source", "type": "select", "default": "auto", "options": ["auto", "llama", "avalon", "strata", "maya"]},
        ],
        "prompt_template": "Register active engine ({source}) in coding agents",
    },
    {
        "id": "agent_memory",
        "category": "Library & connected tools",
        "label": "What the agent has learned",
        "description": "Best results measured on this computer so far.",
        "instant": True,
        "fields": [],
        "prompt_template": "Show agent experience memory",
    },
]


# ----------------------------------------------------------------------------
# Main Hybrid Optimization Agent
# ----------------------------------------------------------------------------

# Launch settings a saved llama profile can hold beyond the ones the advisor tunes. apply_config
# forwards them so a fix or a "restart with 8k context" changes only what it says it changes.
_PASSTHROUGH_LAUNCH_KEYS = ("mlock", "no_mmap", "draft_min", "ot", "tensor_split", "tbatch", "keep", "knobs")

# Words that show up in agent requests and must never be read as part of a model name.
_MODEL_NAME_STOPWORDS = frozenset({
    "llama", "llama.cpp", "avalon", "strata", "maya", "model", "models", "gguf", "instruct",
    "optimize", "optimise", "restart", "relaunch", "reload", "launch", "context", "fastest",
    "balanced", "longest", "latency", "recommend", "settings", "config", "configure",
    "diagnose", "benchmark", "tokens", "please", "memory", "should", "would", "could",
})

_AFFIRM_RE = re.compile(
    r"^\s*(yes|yep|yeah|y|ok|okay|sure|confirm(ed)?|do it|go ahead|proceed|apply it|apply that|"
    r"launch it|launch that|run it|fix it|apply the fix|restart it|stop it|go)\b"
)
# Non-streaming completions return nothing until generation ends; a local 30B+ MoE with experts
# on the CPU needs well over 45 s for a full answer, which used to time out every time.
_LLM_READ_TIMEOUT_S = 150.0
_PRONOUN_RE = re.compile(r"\b(it|that|this|that one|this one|same one)\b")


class OptimizerAgent:
    """Unified 3-engine hybrid optimization agent."""

    def __init__(self, host: HostContext, store: AgentStore):
        self.host = host
        self.store = store
        self.docs = EngineDocOracle(host)
        self._tune_lock = threading.Lock()
        self._tune_session: dict[str, Any] | None = None
        self._tune_cancel = threading.Event()
        self._tune_thread: threading.Thread | None = None
        self._thermal_lockout = False
        self._thermal_lockout_reason = ""
        self._chat_history: list[dict[str, Any]] = []
        self._last_context: dict[str, Any] = {}
        self._last_llm_error: str = ""
        self._focus_model: str = ""          # llama model the conversation is about ("it")
        self._ui_ctx: dict[str, Any] = {}    # tab and selection the chat was sent from
        self._commentary_skip_noted: str = ""  # served model the "commentary skipped" footer named

    def clear_chat_history(self) -> dict[str, Any]:
        self._chat_history = []
        self._last_context = {}
        self._focus_model = ""
        return {"ok": True}

    # ------------------------------------------------------------ thermal lockout
    @property
    def thermal_lockout(self) -> bool:
        return self._thermal_lockout

    def set_thermal_lockout(self, active: bool, reason: str = "") -> None:
        self._thermal_lockout = bool(active)
        self._thermal_lockout_reason = reason if active else ""

    def clear_thermal_lockout(self) -> None:
        """Called by the thermal guard once it is back at level 0."""
        self.set_thermal_lockout(False)

    def _check_lockout(self) -> None:
        if self._thermal_lockout:
            raise ThermalLockoutError(
                "Thermal lockout active"
                + (f" ({self._thermal_lockout_reason})" if self._thermal_lockout_reason else "")
                + ": launches are refused until the thermal guard returns to normal"
            )

    # ------------------------------------------------------------ hardware & model helpers
    def _hardware_sig(self, vit: dict[str, Any]) -> str:
        g = vit.get("gpu") or {}
        m = vit.get("mem") or {}
        c = vit.get("cpu") or {}
        return f"gpu:{g.get('name', 'none')}:{g.get('total_mb', 0)}|ram:{m.get('total_gb', 0)}|cpu:{c.get('cores', 0)}"

    @staticmethod
    def _device_mb(vit: dict[str, Any]) -> tuple[float, float, str]:
        """(total, used, name) of the memory models run in. Without a GPU that is system RAM, sized
        like the fit estimator does, not a made-up 8 GB card."""
        g, m = vit.get("gpu") or {}, vit.get("mem") or {}
        if g.get("total_mb"):
            return float(g["total_mb"]), float(g.get("used_mb") or 0), str(g.get("name") or "GPU")
        return float(m.get("total_gb") or 16) * 1024 * 0.75, 0.0, "system memory (no GPU found)"

    def _blocks_of(self, cfg: dict[str, Any]) -> int:
        return int((self._find_model(str(cfg.get("model") or "")) or {}).get("blocks") or 0) if cfg.get("model") else 0

    def _find_model(self, model_path_or_name: str = "") -> dict[str, Any] | None:
        models = (self.host.scan_models() or {}).get("models") or []
        if not models:
            return None
        if not model_path_or_name:
            # Prefer currently running llama.cpp model, else first pinned, else first model
            srv = self.host.mgr.status()
            if srv.get("running") and srv.get("model"):
                for m in models:
                    if m.get("path") == srv.get("model"):
                        return m
            return next((m for m in models if m.get("pinned")), models[0])
        q = model_path_or_name.strip().lower()
        for m in models:
            if m.get("path", "").lower() == q or m.get("name", "").lower() == q:
                return m
        for m in models:
            if q in m.get("name", "").lower() or q in m.get("path", "").lower():
                return m
        return None

    def calibrated_estimate_vram(
        self,
        model_meta: dict[str, Any],
        *,
        ctx: int = 8192,
        ngl: int = 99,
        ctk: str = "f16",
        ctv: str = "f16",
        parallel: int = 1,
        preset: str = "auto",
        ncmoe: int = 0,
        vit: dict[str, Any] | None = None,
        engine: str = "llama",
        **extra: Any,
    ) -> dict[str, Any]:
        # extra: no_kv_offload / ubatch / reclaim_pids, forwarded only when set so hosts
        # with an older estimate_vram signature keep working.
        fwd = {k: v for k, v in extra.items() if v not in (None, False, (), [], 0)}
        est = dict(
            self.host.estimate_vram(
                model_meta,
                ctx=ctx,
                ngl=ngl,
                ctk=ctk,
                ctv=ctv,
                parallel=parallel,
                preset=preset,
                ncmoe=ncmoe,
                vit=vit,
                **fwd,
            )
        )
        cal = self.store.get_vram_calibration(
            model_meta.get("arch", "unknown"),
            bool(model_meta.get("moe")),
            engine=engine,
        )
        est["calibration"] = cal
        if cal.get("applied"):
            raw_vram = est.get("total_vram_mb", 0)
            adj_vram = round(raw_vram * cal["scale"])
            est["raw_vram_mb"] = raw_vram
            est["total_vram_mb"] = adj_vram
            est["vram_used_mb"] = adj_vram
            usable = max(1, est.get("usable_mb", 1))
            est["pct"] = min(999, round(100 * adj_vram / usable))
            ratio = adj_vram / usable
            if ratio <= 0.85:
                est["status"], est["badge"], est["label"] = "fit", "Comfortably fits", "Comfortably fits"
            elif ratio <= 1.0:
                est["status"], est["badge"], est["label"] = "tight", "Tight fit", "Tight fit"
            else:
                est["status"], est["badge"], est["label"] = "overflow", "Exceeds memory", "Exceeds memory"
        return est

    # ------------------------------------------------------------ checkpoints & rollback
    def capture_checkpoint(
        self, engine: str, label: str = "", reason: str = "",
        status_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Capture full restorable state across engines & configs before any mutation.

        status_override ({engine: status}) records statuses read earlier, e.g. by the
        killswitch before it stopped everything, so the checkpoint can still relaunch them."""
        ov = status_override or {}
        profiles = self.host.read_json(self.host.launch_profiles_path, {})
        maya_status = {}
        maya_configs_backup = {}
        if self.host.maya_mgr:
            try:
                maya_status = self.host.maya_mgr.status()
                for c in self.host.maya_mgr.discover_configs():
                    p = Path(c["path"])
                    if p.is_file():
                        maya_configs_backup[c["path"]] = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                pass
        snapshot = {
            "engine": engine,
            "llama_status": ov["llama"] if ov.get("llama") else self.host.mgr.status(),
            "avalon_status": ov["avalon"] if ov.get("avalon") else self.host.smgr.status(),
            "strata_status": ov["strata"] if ov.get("strata") else self.host.strata_status(refresh=False),
            "maya_status": ov["maya"] if ov.get("maya") else maya_status,
            "maya_configs": maya_configs_backup,
            "launch_profiles": copy.deepcopy(profiles),
            "avalon_tune": copy.deepcopy(self.host.cfg.get("avalon_tune") or {}),
            "strata_last": copy.deepcopy(self.host.cfg.get("strata_last") or {}),
            "strata_ctx": self.host.cfg.get("strata_ctx", 8192),
            "vram_reserve_mb": self.host.cfg.get("vram_reserve_mb", 512),
            "ctx": self.host.cfg.get("ctx", 8192),
        }
        return self.store.create_checkpoint(
            label=label or f"Auto-checkpoint ({engine})",
            engine=engine,
            snapshot=snapshot,
            reason=reason,
        )

    def restore_checkpoint(self, cp_id: str, relaunch: bool = False) -> dict[str, Any]:
        cp = self.store.get_checkpoint(cp_id)
        if not cp:
            raise ValueError(f"Checkpoint {cp_id} not found")
        snap = cp.get("snapshot") or {}
        if "launch_profiles" in snap:
            self.host.write_json(self.host.launch_profiles_path, snap["launch_profiles"])
        if "avalon_tune" in snap:
            self.host.cfg["avalon_tune"] = copy.deepcopy(snap["avalon_tune"])
        if "strata_last" in snap:
            self.host.cfg["strata_last"] = copy.deepcopy(snap["strata_last"])
        if "strata_ctx" in snap:
            self.host.cfg["strata_ctx"] = snap["strata_ctx"]
        if "vram_reserve_mb" in snap:
            self.host.cfg["vram_reserve_mb"] = snap["vram_reserve_mb"]
        if "ctx" in snap:
            self.host.cfg["ctx"] = snap["ctx"]
        for cpath, raw_txt in (snap.get("maya_configs") or {}).items():
            try:
                p = Path(cpath)
                if p.parent.is_dir():
                    p.write_text(raw_txt, encoding="utf-8")
            except OSError:
                pass
        self.host.save_config()

        relaunch_result = None
        if relaunch:
            eng = snap.get("engine") or cp.get("engine")
            if eng == "llama":
                st = snap.get("llama_status") or {}
                if st.get("running") and st.get("model"):
                    prof = (snap.get("launch_profiles") or {}).get(st["model"]) or {}
                    relaunch_result = self.host.mgr.start(
                        st["model"],
                        preset=st.get("preset") or prof.get("preset") or "auto",
                        ctx=int(prof.get("ctx") or st.get("ctx") or 8192),
                        ngl=int(prof.get("ngl") or 99),
                        threads=int(prof.get("threads") or 0),
                        fa=str(prof.get("fa") or "auto"),
                        ctk=str(prof.get("ctk") or "f16"),
                        ctv=str(prof.get("ctv") or "f16"),
                        parallel=int(prof.get("parallel") or 1),
                        batch=int(prof.get("batch") or 0),
                        ubatch=int(prof.get("ubatch") or 0),
                        ncmoe=int(prof.get("ncmoe") or 0),
                        extra_args=str(prof.get("extra_args") or ""),
                    )
                else:
                    self.host.mgr.stop()
            elif eng == "avalon":
                st = snap.get("avalon_status") or {}
                if st.get("running") and st.get("profile"):
                    tune = (snap.get("avalon_tune") or {}).get(st["profile"])
                    relaunch_result = self.host.smgr.start(st["profile"], tune)
                else:
                    self.host.smgr.stop()
            elif eng == "maya" and self.host.maya_mgr:
                st = snap.get("maya_status") or {}
                if st.get("running") and st.get("config_id"):
                    relaunch_result = self.host.maya_mgr.switch(st["config_id"])
                else:
                    self.host.maya_mgr.stop()
            elif eng == "strata":
                st = snap.get("strata_status") or {}
                if st.get("running"):
                    last = snap.get("strata_last") or {}
                    kw = {k: last[k] for k in ("preset", "model", "port") if last.get(k) not in (None, "")}
                    body = self.host.strata_launch_body_cls(**kw, plan=False, restart=True)
                    relaunch_result = self.host.strata_run(self.host.strata_build_args(body, False), timeout=300)
                    if not isinstance(relaunch_result, dict):
                        relaunch_result = {"ok": getattr(relaunch_result, "returncode", 1) == 0}
                else:
                    self.host.strata_stop()

        return {
            "ok": True,
            "restored_checkpoint": cp_id,
            "label": cp.get("label"),
            "engine": cp.get("engine"),
            "relaunch": relaunch_result,
        }

    # ------------------------------------------------------------ Dry-Run Advisor (all 3 engines)
    def advise(
        self,
        *,
        engine: str = "llama",
        goal: str = "balanced",
        model: str = "",
        profile: str = "flagship",
        constraints: dict[str, Any] | None = None,
        user_prompt: str = "",
        use_llm: bool = True,
    ) -> dict[str, Any]:
        engine = (engine or "llama").lower()
        if engine not in ENGINES:
            raise ValueError(f"Unsupported engine: {engine}")
        goal = (goal or "balanced").lower()
        if goal not in GOALS:
            goal = "balanced"
        constraints = dict(constraints or {})

        # Parse simple natural-language hints from user_prompt even without an LLM
        if user_prompt:
            goal, constraints = self._parse_prompt_constraints(user_prompt, goal, constraints)

        vit = self.host.vitals(refresh=False)
        if engine == "llama":
            rec = self._advise_llama(model=model, goal=goal, constraints=constraints, vit=vit)
        elif engine == "avalon":
            rec = self._advise_avalon(profile=profile, goal=goal, constraints=constraints, vit=vit)
        elif engine == "maya":
            rec = self._advise_maya(model=model, goal=goal, constraints=constraints, vit=vit)
        else:
            rec = self._advise_strata(model=model, goal=goal, constraints=constraints, vit=vit)

        # Attach historical best & failure warnings from persistent memory
        model_key = rec.get("model_key", "")
        past_best = self.store.get_best(engine, model_key, goal)
        recent_fails = self.store.get_recent_failures(engine, model_key, limit=5)
        rec["past_best"] = past_best
        rec["recent_failures"] = recent_fails
        if past_best:
            m = past_best.get("metrics") or {}
            rec["notes"].append(
                f"Persistent memory has a verified {goal} winner for this model "
                f"({m.get('tok_s', '?')} tok/s, {m.get('vram_mb', '?')} MB VRAM)."
            )

        # Optional LLM commentary / refinement (only if user gave a custom prompt or explicitly enabled)
        llm_note = None
        if use_llm and user_prompt:
            llm_note = self._llm_refine_advice(rec, user_prompt, vit)
        rec["llm_analysis"] = llm_note
        rec["hardware"] = vit
        rec["plain"] = plain.advice_summary(rec, self._blocks_of(rec.get("config") or {}))
        return rec

    def _parse_prompt_constraints(
        self, text: str, goal: str, constraints: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        t = text.lower()
        c = dict(constraints)
        if any(k in t for k in ("fastest", "max speed", "highest tok", "tok/s", "quickest")):
            goal = "fastest"
        elif any(k in t for k in ("ttft", "low latency", "prefill", "snappy")):
            goal = "low_latency"
        elif any(k in t for k in ("longest context", "max context", "max ctx", "long context", "huge context")):
            goal = "max_context"
        elif any(k in t for k in ("low vram", "quiet", "cool", "small footprint", "gaming")):
            goal = "low_vram"
        elif any(k in t for k in ("multi", "concurrent", "parallel", "team", "slots")):
            goal = "multi_user"

        m_ctx = re.search(r"(\d+)\s*k\s*(?:ctx|context|tokens?)?", t)
        if m_ctx and "min_ctx" not in c and "ctx" not in c:
            # "at least 64k" is a floor; "with 8k context" is the exact size the user asked for.
            pre = t[max(0, m_ctx.start() - 16):m_ctx.start()]
            if re.search(r"(at least|minimum|min\.?|>=)\s*$", pre):
                c["min_ctx"] = int(m_ctx.group(1)) * 1024
            else:
                c["ctx"] = int(m_ctx.group(1)) * 1024
        m_free = re.search(r"leave\s+(\d+(?:\.\d+)?)\s*gb", t)
        if m_free and "vram_headroom_mb" not in c:
            c["vram_headroom_mb"] = int(float(m_free.group(1)) * 1024)
        m_par = re.search(r"(\d+)\s*(?:parallel|slots|users)", t)
        if m_par and "parallel" not in c:
            c["parallel"] = max(1, min(8, int(m_par.group(1))))
        return goal, c

    def _advise_llama(
        self,
        *,
        model: str,
        goal: str,
        constraints: dict[str, Any],
        vit: dict[str, Any],
    ) -> dict[str, Any]:
        meta = self._find_model(model)
        if not meta:
            raise ValueError("No GGUF models found in configured model_dirs")

        caps = self.host.bin_caps(self.host.cfg.get("server_binary") or self.host.default_bin)
        cores = int((vit.get("cpu") or {}).get("cores") or os.cpu_count() or 8)
        phys_threads = max(4, min(16, cores // 2 if cores >= 12 else cores))
        blocks = int(meta.get("blocks") or 32)
        native_ctx = int(meta.get("ctx_len") or 32768)
        is_moe = bool(meta.get("moe"))
        is_vl = bool(meta.get("vl") and meta.get("mmproj"))

        # Baseline targets by goal
        if goal == "fastest":
            ctk, ctv = "q8_0", "q8_0"
            ctx = min(native_ctx, 16384)
            parallel, batch, ubatch = 1, 2048, 512
        elif goal == "low_latency":
            ctk, ctv = "q8_0", "q8_0"
            ctx = min(native_ctx, 16384)
            parallel, batch, ubatch = 1, 4096, 1024
        elif goal == "max_context":
            ctk, ctv = "q8_0", "q4_0"
            ctx = min(native_ctx, 131072)
            parallel, batch, ubatch = 1, 2048, 512
        elif goal == "low_vram":
            ctk, ctv = "q4_0", "q4_0"
            ctx = min(native_ctx, 8192)
            parallel, batch, ubatch = 1, 1024, 256
        elif goal == "multi_user":
            ctk, ctv = "q8_0", "q4_0"
            ctx = min(native_ctx, 32768)
            parallel, batch, ubatch = 4, 2048, 512
        else:  # balanced
            ctk, ctv = "q8_0", "q8_0"
            ctx = min(native_ctx, 32768 if (meta.get("size", 0) < 16 * 1024**3) else 16384)
            parallel, batch, ubatch = 1, 2048, 512

        if constraints.get("min_ctx"):
            ctx = max(ctx, min(native_ctx or 262144, int(constraints["min_ctx"])))
        if constraints.get("ctx"):
            ctx = min(native_ctx or 262144, int(constraints["ctx"]))
        if constraints.get("parallel"):
            parallel = max(1, min(8, int(constraints["parallel"])))

        # A process outside the panel already serving this very file is what this plan would
        # replace, so its VRAM is reclaimable for the plan (and the reply says so).
        replaced = self._external_servers_of(meta, vit)
        reclaim = tuple(p["pid"] for p in replaced)
        caps_ncmoe = bool(caps.get("n_cpu_moe") or caps.get("ncmoe"))
        base_preset = "vision" if is_vl else "dense-gpu"

        def est(**kw: Any) -> dict[str, Any]:
            args = dict(ctx=ctx, ngl=99, ctk=ctk, ctv=ctv, parallel=parallel, preset=base_preset,
                        vit=vit, engine="llama", reclaim_pids=reclaim, ubatch=ubatch)
            args.update(kw)
            return self.calibrated_estimate_vram(meta, **args)

        # Compute effective VRAM budget accounting for optional user headroom
        base_fit = est()
        extra_headroom = int(constraints.get("vram_headroom_mb") or 0)
        usable_vram = max(512, base_fit.get("usable_mb", 8192) - extra_headroom)
        if base_fit.get("vram_budget"):
            # Measured budget: never inflate it to a 512 MB floor the GPU does not have.
            usable_vram = max(0, base_fit.get("usable_mb", 0) - extra_headroom)
        avail_ram_mb = max(
            1024.0,
            (float((vit.get("mem") or {}).get("total_gb") or 32) - float((vit.get("mem") or {}).get("used_gb") or 8)) * 1024.0,
        )

        notes: list[str] = []
        budget_txt = base_fit.get("budget_breakdown")
        if budget_txt:
            notes.append("VRAM budget (measured): " + budget_txt
                         + (f", minus {extra_headroom} MB you asked to keep free" if extra_headroom else "") + ".")
        for p in replaced:
            notes.append(
                f"pid {p['pid']} ({p.get('name') or 'process'}) already serves this file outside the panel and holds "
                f"{p.get('used_mb', 0):,} MB; this plan is sized as a replacement for it. The panel does not manage that "
                f"process, so stop it yourself before applying, because launching next to it would not fit.")
        ngl = 99
        ncmoe = 0
        no_kv_offload = False
        preset = base_preset

        if is_moe:
            moe_info = self._plan_moe(meta, est, usable_vram, avail_ram_mb, blocks, caps_ncmoe, ctx, ctk, ctv)
            notes.extend(moe_info.get("notes") or [])
            ncmoe = int(moe_info.get("recommended_ncmoe") or 0)
            no_kv_offload = bool(moe_info.get("no_kv_offload"))
            if moe_info["strategy"] != "moe_full_gpu" and not caps_ncmoe:
                preset, ncmoe = "moe-split", 0      # -ot ".ffn_.*_exps.=CPU": all experts in RAM
            phys_threads = max(8, min(24, max(4, cores - 2))) if moe_info["strategy"] != "moe_full_gpu" else phys_threads
        else:
            moe_info = analyze_moe_mechanics(
                meta, usable_vram_mb=usable_vram, avail_ram_mb=avail_ram_mb,
                kv_vram_mb=float(base_fit.get("kv_vram_mb") or 0),
                compute_mb=float(base_fit.get("compute_vram_mb") or 400),
            )
            # Dense model fit adjustment
            fit_now = est(ngl=ngl, preset=preset)
            if fit_now["total_vram_mb"] > usable_vram:
                if (ctk, ctv) != ("q8_0", "q4_0"):
                    ctk, ctv = "q8_0", "q4_0"
                    notes.append("Switched KV cache to Q8_0/Q4_0 to fit inside VRAM budget.")
                fit_now = est(ngl=ngl, preset=preset, ctk=ctk, ctv=ctv)
            if fit_now["total_vram_mb"] > usable_vram and goal != "max_context" and not constraints.get("ctx"):
                while ctx > 4096 and est(ngl=ngl, preset=preset, ctk=ctk, ctv=ctv, ctx=ctx)["total_vram_mb"] > usable_vram:
                    ctx //= 2
                notes.append(f"Scaled context window to {ctx:,} tokens to preserve full GPU offload.")
            fit_now = est(ngl=ngl, preset=preset, ctk=ctk, ctv=ctv, ctx=ctx)
            if fit_now["total_vram_mb"] > usable_vram and blocks > 0:
                for cand in range(blocks, -1, -1):
                    if est(ngl=cand, preset=preset, ctk=ctk, ctv=ctv, ctx=ctx)["total_vram_mb"] <= usable_vram:
                        ngl = cand
                        break
                else:
                    ngl = 0
                notes.append(f"Partial GPU offload: {ngl}/{blocks} layers on GPU, rest in system RAM.")
            fit_now = est(ngl=ngl, preset=preset, ctk=ctk, ctv=ctv, ctx=ctx)
            notes.extend(self._dense_reasoning(meta, fit_now, ngl, blocks, ctx, ctk, ctv, goal, native_ctx, constraints))
            moe_info["gpu_hot_path_mb"] = fit_now["total_vram_mb"]
            moe_info["feasible"] = fit_now["total_vram_mb"] <= usable_vram or ngl < blocks
            moe_info["strategy"] = "dense_full_gpu" if ngl >= blocks else "dense_partial_offload"
            moe_info["notes"] = notes[-1:]

        # Respect binary capabilities (doc-grounded flag gating!)
        fa = "on" if caps.get("flash_attn", caps.get("fa_value", True)) else "auto"
        if not caps.get("kv_quant", caps.get("ctk", True)):
            ctk, ctv = "f16", "f16"
            notes.append("Binary --help does not advertise -ctk/-ctv; keeping f16 KV cache.")
        elif fa != "on" and ctv != "f16":
            ctv = "f16"
            notes.append("Disabled V cache quantization because Flash Attention is not advertised by this binary.")

        draft = ""
        draft_max = 16
        if goal in ("fastest", "low_latency", "balanced") and meta.get("path") and caps.get("draft", True):
            d = self.host.find_draft(meta["path"])
            if d:
                draft = d
                if re.search(r"mtp", Path(d).name, re.I):
                    # An MTP head predicts a few tokens ahead; drafting 16 made llama.cpp reject
                    # most of them (70 of 841 accepted, 3.9 vs 10.8 tok/s on a 35B-A3B).
                    draft_max = 3
                    notes.append(f"Auto-detected MTP head ({Path(d).name}): speculative decoding with "
                                 "--spec-type draft-mtp, drafting 3 tokens at a time.")
                else:
                    notes.append(f"Auto-detected draft model ({Path(d).name}) for speculative decoding.")

        final_fit = est(ctx=ctx, ngl=ngl, ctk=ctk, ctv=ctv, preset=preset, ncmoe=ncmoe,
                        no_kv_offload=no_kv_offload)

        cfg = {
            "model": meta["path"],
            "preset": preset,
            "ctx": ctx,
            "ngl": ngl,
            "threads": phys_threads,
            "fa": fa,
            "ctk": ctk,
            "ctv": ctv,
            "parallel": parallel,
            "batch": batch,
            "ubatch": ubatch,
            "ncmoe": ncmoe,
            "draft": draft,
            "draft_max": draft_max if draft else 0,
            "jinja": "on",
            "extra_args": "",
        }
        if vit.get("cpu_only"):
            cfg.update(preset="cpu-only", ngl=0, ncmoe=0, threads=max(2, cores // 2 if cores >= 8 else cores))
            no_kv_offload = False
            notes.append("llama.cpp finds no graphics card here, so the model runs on the processor.")
        if no_kv_offload:
            # launch_knobs emits --no-kv-offload only when this build's --help lists it.
            cfg["knobs"] = {"no_kv_offload": True}
        if draft:
            # llama.cpp offloads the whole draft by default; size it against what the plan left.
            try:
                draft_mb = round(Path(draft).stat().st_size / 1048576.0)
            except OSError:
                draft_mb = 0
            room = 0.85 * usable_vram - float(final_fit.get("total_vram_mb") or 0)
            if draft_mb and draft_mb + 128 <= room:
                final_fit = dict(final_fit)
                final_fit["total_vram_mb"] = int(final_fit["total_vram_mb"]) + draft_mb + 128
                final_fit["draft_vram_mb"] = draft_mb + 128
                notes.append(f"The draft (~{draft_mb:,} MB) fits on the GPU beside the plan.")
            elif draft_mb:
                cfg.setdefault("knobs", {})["gpu_layers_draft"] = "0"
                notes.append(f"The draft (~{draft_mb:,} MB) does not fit beside the plan "
                             f"({max(0, round(room)):,} MB left in the comfortable band), so it runs from system RAM "
                             "(-ngld 0); speculation still helps when the main model is the slower part.")

        return {
            "engine": "llama",
            "goal": goal,
            "model_key": meta.get("name") or Path(meta["path"]).name,
            "model_path": meta["path"],
            "config": cfg,
            "fit": final_fit,
            "moe": moe_info,
            "notes": notes,
            "docs_consulted": self.docs.lookup("llama", "moe" if is_moe else goal)["guides"],
        }

    def _external_servers_of(self, meta: dict[str, Any], vit: dict[str, Any]) -> list[dict[str, Any]]:
        """GPU processes the panel does not manage that serve this same model file."""
        procs = ((vit.get("gpu") or {}).get("procs")) or []
        if not procs:
            return []
        own = set()
        for mgr in (self.host.mgr, self.host.smgr):
            try:
                st = mgr.status() or {}
                if st.get("running") and st.get("pid"):
                    own.add(int(st["pid"]))
            except Exception:
                pass
        want = set()
        for p in [meta.get("path")] + [sh.get("path") for sh in (meta.get("shards") or [])]:
            if p:
                want.add(str(p))
                try:
                    want.add(str(Path(p).resolve()))
                except OSError:
                    pass
        out = []
        for pr in procs:
            mp = str(pr.get("model") or "")
            if not mp or pr.get("pid") in own or not pr.get("used_mb"):
                continue
            try:
                rp = str(Path(mp).resolve())
            except OSError:
                rp = mp
            if mp in want or rp in want:
                out.append(pr)
        return out

    def _plan_moe(
        self, meta: dict[str, Any], est: Callable[..., dict[str, Any]], usable: float, avail_ram_mb: float,
        blocks: int, caps_ncmoe: bool, ctx: int, ctk: str, ctv: str,
    ) -> dict[str, Any]:
        """Placement ladder for an MoE model, each rung sized by the estimator:
        1. everything on the GPU;
        2. routed experts of the first N layers in system RAM (--n-cpu-moe N), N as small as fits;
        3. as 2, plus the KV cache in system RAM (--no-kv-offload) when the attention weights fit
           but the KV cache does not fit beside them.
        Plans must first fit the comfortable band (85% of usable, the Models tab's "Comfortably
        fits"); only if none does is a tight plan (<=100%) accepted."""
        experts = int(meta.get("experts") or 0)
        experts_used = int(meta.get("experts_used") or 0)
        n = max(1, blocks)
        band = 0.85 * usable
        cache: dict[tuple[int, bool], dict[str, Any]] = {}

        def fit(ncm: int, nkvo: bool) -> dict[str, Any]:
            key = (ncm, nkvo)
            if key not in cache:
                cache[key] = est(ncmoe=ncm, no_kv_offload=nkvo)
            return cache[key]

        def smallest_ncmoe(nkvo: bool, limit: float) -> int | None:
            if fit(n, nkvo)["total_vram_mb"] > limit:
                return None
            if fit(0, nkvo)["total_vram_mb"] <= limit:
                return 0
            if not caps_ncmoe:
                return n      # no --n-cpu-moe: all experts move together (-ot exps=CPU)
            lo, hi = 1, n
            while lo < hi:
                mid = (lo + hi) // 2
                if fit(mid, nkvo)["total_vram_mb"] <= limit:
                    hi = mid
                else:
                    lo = mid + 1
            return lo

        choice = None
        for limit in (band, usable):
            for nkvo in (False, True):
                ncm = smallest_ncmoe(nkvo, limit)
                if ncm is not None:
                    choice = (ncm, nkvo)
                    break
            if choice:
                break
        feasible = choice is not None
        ncm, nkvo = choice if choice else (n, True)
        plan = fit(ncm, nkvo)
        hot_all_cpu = fit(n, nkvo)
        # The KV-on-GPU alternative to compare against keeps every expert in RAM, so the
        # comparison isolates the KV cache.
        kv_gpu_alt = fit(n, False)

        MB = 1048576.0
        src = plan.get("weights_source") or "file size"
        size_mb = float(meta.get("size") or 0) / MB
        per_layer = (hot_all_cpu.get("expert_staging_mb") or 0)
        notes: list[str] = []
        exp_mb = max(0.0, size_mb - float(fit(n, nkvo).get("weights_vram_mb") or 0))
        head = (f"MoE model, {experts_used or '?'} of {experts or '?'} experts active per token. "
                f"Weights {round(size_mb):,} MB in total; ")
        if src == "gguf tensor table":
            gpu_w = round(float(hot_all_cpu.get("weights_vram_mb") or 0))
            head += (f"from the GGUF tensor table, the GPU hot path (attention, norms, router, shared experts, "
                     f"output head) is {gpu_w:,} MB and routed experts plus input embeddings are "
                     f"{round(exp_mb):,} MB that can sit in system RAM.")
        else:
            head += "the tensor table was unreadable, so the hot path uses a file-size estimate (~24% of weights)."
        notes.append(head)

        def pct(t: float) -> int:
            return round(100 * t / max(1.0, usable))

        tot = plan["total_vram_mb"]
        if ncm == 0:
            notes.append(f"Everything fits on the GPU: about {tot:,} MB of {round(usable):,} MB usable ({pct(tot)}%), "
                         "so no experts are offloaded and generation runs at full GPU speed.")
        elif ncm >= n:
            notes.append(f"All routed experts stay in system RAM (--n-cpu-moe {n}, same as --cpu-moe); "
                         f"the CPU reads only the {experts_used or 'few'} active experts per token. "
                         f"Prompt batches stage one layer of experts on the GPU at a time (~{round(per_layer):,} MB).")
        else:
            rest = n - ncm
            notes.append(f"Experts of the first {ncm} of {n} layers stay in system RAM (--n-cpu-moe {ncm}); the "
                         f"experts of the last {rest} layer{'s' if rest != 1 else ''} use spare VRAM, which speeds up "
                         "generation over --cpu-moe.")
        kv_mb = plan.get("kv_total_mb") or 0
        if nkvo:
            alt = kv_gpu_alt["total_vram_mb"]
            why = ("over the budget" if alt > usable else
                   f"a tight fit ({pct(alt)}%) with no margin for compute buffers or other GPU users")
            notes.append(
                f"KV cache in system RAM (--no-kv-offload): {ctx:,} tokens of {ctk}/{ctv} KV is ~{kv_mb:,} MB. "
                f"Keeping it on the GPU would need ~{alt:,} MB of {round(usable):,} MB usable, {why}; with it in RAM "
                f"the attention weights fit at ~{tot:,} MB ({pct(tot)}%). Cost: attention reads the cache from system "
                f"RAM, so generation and prompt processing are slower, and the gap grows as the context fills. "
                f"A smaller context or q4_0 KV would let the cache move back to the GPU.")
        else:
            notes.append(f"KV cache on the GPU: {ctx:,} tokens of {ctk}/{ctv} KV is ~{kv_mb:,} MB.")
        notes.append(
            f"Estimated GPU footprint: weights {plan.get('weights_vram_mb', 0):,} MB + KV {plan.get('kv_vram_mb', 0):,} MB + "
            f"compute {plan.get('compute_vram_mb', 0):,} MB = {tot:,} MB of {round(usable):,} MB usable ({pct(tot)}%)."
            + ("" if feasible else " That is over budget."))
        cold_mb = max(0.0, float(plan.get("total_ram_mb") or 0))
        if cold_mb > max(avail_ram_mb, 1024.0):
            notes.append(f"Weights and KV kept in RAM (~{round(cold_mb):,} MB) exceed free system RAM "
                         f"({round(avail_ram_mb):,} MB); expect paging, or pick a smaller quant.")
        if not feasible:
            notes.append(f"Even with every expert and the KV cache in system RAM the GPU part needs ~{hot_all_cpu['total_vram_mb']:,} MB, "
                         f"more than the {round(usable):,} MB usable. Reduce context, pick a smaller quant, or free VRAM.")
        strategy = "moe_full_gpu" if ncm == 0 else ("moe_full_cpu_experts" if ncm >= n else "moe_partial_cpu_experts")
        return {
            "is_moe": True,
            "feasible": feasible,
            "strategy": strategy,
            "kv_placement": "system_ram" if nkvo else "gpu",
            "no_kv_offload": nkvo,
            "experts": experts,
            "experts_used": experts_used,
            "active_expert_ratio": round(experts_used / experts, 4) if experts and experts_used else None,
            "total_weights_mb": round(size_mb),
            "weights_source": src,
            "gpu_hot_path_mb": hot_all_cpu["total_vram_mb"],
            "plan_vram_mb": tot,
            "kv_on_gpu_alternative_mb": kv_gpu_alt["total_vram_mb"],
            "cpu_cold_experts_mb": round(exp_mb),
            "gpu_expert_layers": max(0, n - ncm),
            "recommended_ncmoe": ncm,
            "usable_vram_mb": round(usable),
            "notes": notes,
        }

    def _dense_reasoning(
        self, meta: dict[str, Any], fit: dict[str, Any], ngl: int, blocks: int, ctx: int, ctk: str, ctv: str,
        goal: str, native_ctx: int, constraints: dict[str, Any],
    ) -> list[str]:
        usable = max(1, int(fit.get("usable_mb") or 1))
        tot = int(fit.get("total_vram_mb") or 0)
        out = []
        if ngl >= blocks:
            out.append(f"Dense model: every weight is used for every token, so all {blocks} layers go on the GPU "
                       f"(-ngl 99); nothing is read from system RAM while generating.")
        out.append(f"GPU footprint: weights {fit.get('weights_vram_mb', 0):,} MB + KV {fit.get('kv_vram_mb', 0):,} MB "
                   f"({ctx:,} tokens, {ctk}/{ctv}) + compute {fit.get('compute_vram_mb', 0):,} MB = {tot:,} MB "
                   f"of {usable:,} MB usable ({round(100 * tot / usable)}%).")
        if constraints.get("ctx"):
            why = "the size you asked for"
        elif constraints.get("min_ctx"):
            why = "your minimum"
        else:
            why = f"the {goal.replace('_', ' ')} default"
        if native_ctx and ctx >= native_ctx:
            why += f", which is the {native_ctx:,} tokens the model was trained for"
        out.append(f"Context {ctx:,}: {why}.")
        return out

    def _advise_avalon(
        self,
        *,
        profile: str,
        goal: str,
        constraints: dict[str, Any],
        vit: dict[str, Any],
    ) -> dict[str, Any]:
        if profile not in self.host.avalon_profiles:
            profile = next(iter(self.host.avalon_profiles.keys()), "flagship")
        tgt = self.host.avalon_target() or {}
        cores = int((vit.get("cpu") or {}).get("cores") or os.cpu_count() or 8)
        threads = max(8, min(24, max(4, cores - 2)))

        tune: dict[str, Any] = {"fa": "on", "threads": threads}
        notes: list[str] = [
            "Avalon runs with `-fit on` by default (dense attention + KV on GPU, MoE experts in RAM)."
        ]

        if goal == "fastest":
            tune.update({"ctx": 32768, "batch": 2048, "ubatch": 512, "ctk": "q8_0", "ctv": "q8_0", "parallel": 1})
            if tgt.get("draft"):
                tune["draft_n"] = 12
                notes.append("Draft GGUF detected — enabling speculative decoding (`draft_n=12`) for peak tok/s.")
        elif goal == "low_latency":
            tune.update({"ctx": 16384, "batch": 4096, "ubatch": 1024, "ctk": "q8_0", "ctv": "q8_0", "parallel": 1})
            notes.append("Increased batch/ubatch (4096/1024) for faster prompt prefill and lower TTFT.")
        elif goal == "max_context":
            tune.update({"ctx": 131072, "batch": 2048, "ubatch": 512, "ctk": "q8_0", "ctv": "q4_0", "parallel": 1})
            notes.append("Using Q8_0/Q4_0 KV cache quantization to maximize stable context length on GPU.")
        elif goal == "low_vram":
            tune.update({"ctx": 16384, "batch": 1024, "ubatch": 256, "ctk": "q4_0", "ctv": "q4_0", "parallel": 1, "draft_n": 0})
            notes.append("Disabled drafting and compressed KV to Q4_0 to minimize VRAM footprint.")
        elif goal == "multi_user":
            tune.update({"ctx": 65536, "batch": 2048, "ubatch": 512, "ctk": "q8_0", "ctv": "q4_0", "parallel": 4})
            notes.append("Allocated 4 parallel slots with quantized KV cache.")
        else:  # balanced
            tune.update({"ctx": 65536, "batch": 2048, "ubatch": 512, "ctk": "q8_0", "ctv": "q8_0", "parallel": 1})

        if constraints.get("min_ctx"):
            tune["ctx"] = max(int(tune.get("ctx", 32768)), int(constraints["min_ctx"]))
        if constraints.get("ctx"):
            tune["ctx"] = int(constraints["ctx"])
        if tgt.get("ctx_len"):
            tune["ctx"] = min(tune["ctx"], int(tgt["ctx_len"]))
        if constraints.get("parallel"):
            tune["parallel"] = max(1, min(8, int(constraints["parallel"])))

        cmd_preview = ""
        try:
            cmd_preview = " ".join(self.host.smgr.build_args(profile, tune))
        except Exception as e:
            notes.append(f"CLI preview unavailable: {e}")

        model_key = tgt.get("base") or f"avalon:{profile}"
        return {
            "engine": "avalon",
            "goal": goal,
            "profile": profile,
            "model_key": model_key,
            "config": {"profile": profile, **tune},
            "cmd_preview": cmd_preview,
            "moe": {
                "is_moe": True,
                "feasible": True,
                "strategy": "avalon_auto_fit",
                "notes": ["Avalon `-fit on` keeps attention & KV on GPU and streams MoE experts from system RAM."],
            },
            "notes": notes,
            "docs_consulted": self.docs.lookup("avalon", "moe")["guides"],
        }

    def _advise_strata(
        self,
        *,
        model: str,
        goal: str,
        constraints: dict[str, Any],
        vit: dict[str, Any],
    ) -> dict[str, Any]:
        cfg: dict[str, Any] = {}
        last_strata = self.host.cfg.get("strata_last") or {}
        if model:
            if "/" in model or model.endswith(".gguf"):
                cfg["model_path"] = model
            else:
                cfg["model"] = model
        elif last_strata.get("preset"):
            cfg["preset"] = str(last_strata["preset"])
        elif last_strata.get("model"):
            cfg["model"] = str(last_strata["model"])

        notes: list[str] = []
        if goal == "fastest":
            cfg.update({"context": "32k", "kv": "int8", "parallel": 1, "drafting": "auto", "mtp": "on", "tune": "quick"})
            notes.append("Enabled Strata auto drafting + MTP + quick tuning with int8 KV cache for peak tok/s.")
        elif goal == "low_latency":
            cfg.update({"context": "32k", "kv": "int8", "parallel": 1, "drafting": "mtp", "mtp": "on"})
            notes.append("Single-slot int8 KV with MTP drafting for low TTFT.")
        elif goal == "max_context":
            cfg.update({"context": "128k", "kv": "k8v4", "parallel": 1, "drafting": "auto"})
            notes.append("Selected `k8v4` KV format (8-bit keys, 4-bit values) to maximize stable context window.")
        elif goal == "low_vram":
            cfg.update({"context": "16k", "kv": "q4_0", "parallel": 1, "drafting": "off", "mtp": "off"})
            notes.append("Compressed KV (`q4_0`) and disabled draft layers to minimize VRAM usage.")
        elif goal == "multi_user":
            cfg.update({"context": "64k", "kv": "k8v4", "parallel": 4})
            notes.append("Configured 4 parallel request slots with `k8v4` KV cache.")
        else:
            cfg.update({"context": "64k", "kv": "int8", "parallel": 1, "drafting": "auto"})
            notes.append("Balanced 64k context with int8 KV cache and automatic drafting.")

        if constraints.get("min_ctx"):
            cfg["context"] = _ctx_to_strata_word(int(constraints["min_ctx"]))
        if constraints.get("parallel"):
            cfg["parallel"] = max(1, min(8, int(constraints["parallel"])))

        # Read-only Strata plan preview if strata CLI is installed
        plan_preview = None
        cmd_preview = ""
        try:
            body = self.host.strata_launch_body_cls(**cfg, plan=True)
            args = self.host.strata_build_args(body, plan=True)
            cmd_preview = "strata " + " ".join(args)
            if self.host.strata_bin():
                r = self.host.strata_run(args, timeout=20)
                if isinstance(r, dict):
                    if r.get("ok") and r.get("json") is not None:
                        plan_preview = r["json"]
                        notes.append("Verified dry-run placement with `strata launch --plan --output json`.")
                    elif r.get("ok") and (r.get("stdout") or "").strip():
                        plan_preview = {"raw": str(r["stdout"])[:1000]}
                    elif r.get("error") or r.get("stderr"):
                        notes.append(f"Strata plan preview note: {str(r.get('error') or r.get('stderr'))[:240]}")
                elif getattr(r, "returncode", 1) == 0 and (getattr(r, "stdout", "") or "").strip():
                    try:
                        plan_preview = json.loads(r.stdout)
                        notes.append("Verified dry-run placement with `strata launch --plan --output json`.")
                    except Exception:
                        plan_preview = {"raw": r.stdout[:1000]}
        except Exception as e:
            notes.append(f"Strata plan preview skipped: {e}")

        model_key = model or (self.host.cfg.get("strata_last") or {}).get("model") or "strata:default"
        return {
            "engine": "strata",
            "goal": goal,
            "model_key": model_key,
            "config": cfg,
            "cmd_preview": cmd_preview,
            "plan_preview": plan_preview,
            "notes": notes,
            "docs_consulted": self.docs.lookup("strata", "kv_cache")["guides"],
        }

    def _advise_maya(
        self,
        *,
        model: str,
        goal: str,
        constraints: dict[str, Any],
        vit: dict[str, Any],
    ) -> dict[str, Any]:
        if not self.host.maya_mgr:
            raise ValueError("Project Maya manager is not configured")
        configs = self.host.maya_mgr.discover_configs() or []
        if not configs:
            raise ValueError("No Project Maya JSON configs found in maya_dir (~/project-maya)")

        chosen = None
        if model:
            ml = model.strip().lower()
            chosen = next(
                (c for c in configs if ml in (c.get("id", "").lower(), c.get("model_name", "").lower(), c.get("path", "").lower())),
                None,
            )
            if not chosen:
                chosen = next((c for c in configs if ml in c.get("id", "").lower() or ml in c.get("model_name", "").lower()), None)
        if not chosen:
            # Pick best available config for goal
            avail = [c for c in configs if c.get("available")] or configs
            if goal == "fastest":
                chosen = sorted(avail, key=lambda c: (bool(c.get("mtp")), -(c.get("dir_size_bytes") or 0)), reverse=True)[0]
            elif goal == "max_context":
                chosen = sorted(avail, key=lambda c: int(c.get("ctx") or 0), reverse=True)[0]
            else:
                chosen = avail[0]

        cur_ctx = int(chosen.get("ctx") or 32768)
        notes: list[str] = [
            f"Project Maya config `{chosen['id']}` ({chosen.get('engine', 'glm')}, {chosen.get('quant') or 'custom quant'}) "
            "uses MoE expert-in-VRAM streaming so models larger than GPU VRAM run cleanly."
        ]

        if goal == "fastest":
            ctx = min(cur_ctx, 32768)
            mtp = True
            reasoning = "low"
            notes.append("Kept speculative drafting on (`--drafting auto`) and set `reasoning_effort: low` with 32k ctx to keep more routed experts resident in VRAM.")
        elif goal == "low_latency":
            ctx = min(cur_ctx, 16384)
            mtp = True
            reasoning = "low"
            notes.append("Trimmed context to 16k with drafting on for minimal TTFT and maximum VRAM expert residency.")
        elif goal == "max_context":
            ctx = max(cur_ctx, 131072)
            mtp = False
            reasoning = chosen.get("reasoning_effort") or "medium"
            notes.append("Turned drafting off (`--drafting off`) to free draft VRAM for a deeper KV cache window (131k+).")
        elif goal == "low_vram":
            ctx = min(cur_ctx, 16384)
            mtp = False
            reasoning = "low"
            notes.append("Turned drafting off and reduced context to 16k to minimize GPU VRAM and thermals.")
        else:  # balanced / multi_user
            ctx = max(32768, min(cur_ctx, 65536))
            mtp = bool(chosen.get("mtp", True))
            reasoning = chosen.get("reasoning_effort") or "medium"
            if goal == "multi_user" and chosen.get("engine") == "hy4":
                notes.append("Note: Maya `hy4` serves 1 request at a time; prefer a `glm` Maya config or llama.cpp/Strata for multi-user concurrency.")

        if constraints.get("min_ctx"):
            ctx = max(ctx, int(constraints["min_ctx"]))

        cfg = {
            "config_id": chosen["id"],
            "config_path": chosen["path"],
            "model_name": chosen["model_name"],
            "engine_flavor": chosen.get("engine", "glm"),
            "ctx": ctx,
            "mtp": mtp,
            "reasoning_effort": reasoning,
        }

        usable_vram = max(512.0, float((vit.get("gpu") or {}).get("total_mb") or 20480) - float(self.host.cfg.get("vram_reserve_mb") or 512))
        avail_ram_mb = max(1024.0, (float((vit.get("mem") or {}).get("total_gb") or 64) - float((vit.get("mem") or {}).get("used_gb") or 10)) * 1024.0)
        moe_info = analyze_moe_mechanics(
            {"size": chosen.get("dir_size_bytes") or 0, "blocks": 48, "moe": True, "experts": 64, "experts_used": 8},
            usable_vram_mb=usable_vram,
            avail_ram_mb=avail_ram_mb,
            kv_vram_mb=1536.0 if ctx >= 65536 else 768.0,
        )

        return {
            "engine": "maya",
            "goal": goal,
            "model_key": chosen["model_name"],
            "config": cfg,
            "moe": moe_info,
            "notes": notes,
            "docs_consulted": self.docs.lookup("maya", "")["guides"],      # every Maya guide: they are short
        }

    def _patch_maya_json_config(self, cfg: dict[str, Any]) -> str:
        """Apply tuned ctx / --mtp / reasoning_effort fields to a Maya JSON config file safely."""
        if not self.host.maya_mgr:
            raise ValueError("Project Maya manager is not configured")
        ref = cfg.get("config_id") or cfg.get("config_path") or ""
        found = self.host.maya_mgr._find_config(ref)
        if not found:
            configs = self.host.maya_mgr.discover_configs() or []
            if not configs:
                raise ValueError("No Project Maya config found")
            found = self.host.maya_mgr._find_config(configs[0]["id"])
        cfg_path, raw, pub = found
        updated = copy.deepcopy(raw)

        # Update --mtp and --ctx / -c in args list if present, plus top-level ctx & reasoning_effort
        args = list(updated.get("args") or []) if isinstance(updated.get("args"), list) else []
        if "mtp" in cfg:
            # Maya drafting: `--drafting auto|on|off|mtp|...`; `--mtp FILE` names a separate drafter
            # GGUF and is never written without its file (a bare `--mtp` makes the engine exit).
            want_mtp = bool(cfg["mtp"]) and str(cfg["mtp"]).lower() != "off"
            args = [str(a) for a in args]
            mode_i = next((i for i, a in enumerate(args) if a == "--drafting" and i + 1 < len(args)), None)
            if mode_i is not None:
                cur = args[mode_i + 1].lower()
                if want_mtp and cur == "off":
                    args[mode_i + 1] = "auto"
                elif not want_mtp:
                    args[mode_i + 1] = "off"
            elif not want_mtp:
                args += ["--drafting", "off"]
            # a bare --mtp left by older builds of this tuner: drop it (its file, if any, stays paired)
            clean = []
            for i, a in enumerate(args):
                if a == "--mtp" and (i + 1 >= len(args) or args[i + 1].startswith("--")):
                    continue
                clean.append(a)
            args = clean
        if cfg.get("ctx"):
            ctx_val = int(cfg["ctx"])
            updated["ctx"] = ctx_val
            # Also update --ctx / -c / --context in args if present
            replaced = False
            for i, a in enumerate(args):
                if str(a) in ("--max-context", "--ctx", "-c", "--context") and i + 1 < len(args):
                    args[i + 1] = str(ctx_val)
                    replaced = True
                    break
            if not replaced and any(str(a).startswith("--ctx=") for a in args):
                args = [f"--ctx={ctx_val}" if str(a).startswith("--ctx=") else a for a in args]
            elif not replaced and any(str(a).startswith("--max-context=") for a in args):
                args = [f"--max-context={ctx_val}" if str(a).startswith("--max-context=") else a for a in args]
        if isinstance(updated.get("args"), list) or args:
            updated["args"] = args
        if cfg.get("reasoning_effort"):
            updated["reasoning_effort"] = str(cfg["reasoning_effort"])
        if isinstance(cfg.get("ablate"), bool):
            from inference_console.engines.maya import _maya_set_ablate_default
            updated = _maya_set_ablate_default(updated, cfg["ablate"])
        if isinstance(cfg.get("thinking_budget"), int) and not isinstance(cfg.get("thinking_budget"), bool):
            updated["thinking_budget"] = int(cfg["thinking_budget"])
            updated.setdefault("installer", {})["thinking_budget_set"] = True

        tmp = cfg_path.with_suffix(cfg_path.suffix + ".tmp")
        tmp.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        tmp.replace(cfg_path)
        return pub["id"]

    # ------------------------------------------------------------ Apply config (with auto-checkpoint)
    def apply_config(
        self,
        *,
        engine: str,
        config: dict[str, Any],
        launch: bool = True,
        save_preset_name: str = "",
        goal: str = "balanced",
        checkpoint_label: str = "",
    ) -> dict[str, Any]:
        engine = engine.lower()
        if launch:
            self._check_lockout()
        cp = self.capture_checkpoint(
            engine=engine,
            label=checkpoint_label or f"Before applying {engine} ({goal})",
            reason="apply_config",
        )
        result: dict[str, Any] = {"ok": True, "engine": engine, "checkpoint_id": cp["id"], "config": config}

        if engine == "llama":
            model_path = config.get("model")
            if not model_path:
                m = self._find_model("")
                if not m:
                    raise ValueError("No model specified and no local GGUF found")
                model_path = m["path"]
            # Save into launch_profiles.json
            profiles = self.host.read_json(self.host.launch_profiles_path, {})
            profiles[model_path] = {**{k: v for k, v in config.items() if k != "model"}, "updated_at": time.time()}
            self.host.write_json(self.host.launch_profiles_path, profiles)
            if launch:
                result["launch"] = self.host.mgr.start(
                    model_path,
                    preset=config.get("preset", "auto"),
                    ctx=int(config.get("ctx") or 8192),
                    ngl=int(config.get("ngl") if config.get("ngl") is not None else 99),
                    threads=int(config.get("threads") or 0),
                    fa=str(config.get("fa") or "auto"),
                    ctk=str(config.get("ctk") or "f16"),
                    ctv=str(config.get("ctv") or "f16"),
                    parallel=int(config.get("parallel") or 1),
                    batch=int(config.get("batch") or 0),
                    ubatch=int(config.get("ubatch") or 0),
                    ncmoe=int(config.get("ncmoe") or 0),
                    extra_args=str(config.get("extra_args") or ""),
                    draft=str(config.get("draft") or ""),
                    draft_max=int(config.get("draft_max") or 16),
                    jinja=str(config.get("jinja") or "auto"),
                    # A fix or relaunch built from a saved profile carries the user's other
                    # launch settings; dropping them here silently changed the argv.
                    **{k: config[k] for k in _PASSTHROUGH_LAUNCH_KEYS if config.get(k) not in (None, "", {})},
                )
        elif engine == "avalon":
            profile = config.get("profile") or "flagship"
            tune = {k: v for k, v in config.items() if k != "profile" and v is not None and v != ""}
            self.host.cfg.setdefault("avalon_tune", {})[profile] = tune
            self.host.save_config()
            if launch:
                result["launch"] = self.host.smgr.start(profile, tune)
        elif engine == "strata":
            if launch:
                body_kwargs = {k: v for k, v in config.items() if k != "plan"}
                body = self.host.strata_launch_body_cls(**body_kwargs, plan=False)
                args = self.host.strata_build_args(body, plan=False)
                r = self.host.strata_run(args, timeout=180)
                if isinstance(r, dict):
                    result["launch"] = r
                else:
                    result["launch"] = {
                        "ok": getattr(r, "returncode", 1) == 0,
                        "returncode": getattr(r, "returncode", 1),
                        "stdout": (getattr(r, "stdout", "") or "")[-2000:],
                        "stderr": (getattr(r, "stderr", "") or "")[-2000:],
                    }
        elif engine == "maya":
            cid = self._patch_maya_json_config(config)
            result["maya_config_id"] = cid
            if launch and self.host.maya_mgr:
                cur = self.host.maya_mgr.status()
                result["launch"] = self.host.maya_mgr.switch(cid) if cur.get("running") else self.host.maya_mgr.start(cid)
        else:
            raise ValueError(f"Unsupported engine: {engine}")

        if save_preset_name:
            result["preset"] = self.store.save_preset(
                name=save_preset_name,
                engine=engine,
                goal=goal,
                config=config,
                notes=f"Saved via apply_config ({goal})",
            )
        return result

    # ------------------------------------------------------------ Active Empirical Auto-Tune
    def tune_status(self) -> dict[str, Any]:
        with self._tune_lock:
            if not self._tune_session:
                return {"running": False, "session": None}
            sess = copy.deepcopy(self._tune_session)
        running = sess.get("state") == "running"
        sess["progress"] = plain.tune_progress(sess)
        if not running:
            sess["report"] = plain.tune_report(sess, self._blocks_of((sess.get("best") or {}).get("config") or {}))
        return {"running": running, "session": sess}

    def stop_tune(
        self, rollback: bool = False, relaunch: bool = True, join_timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Cancel a running tune/speculation session and wait for its worker.

        A cancelled worker always rolls back to its pre-tune checkpoint itself (in its
        finally block), so the rollback can never race with a trial relaunch. `rollback`
        additionally undoes a session that already finished (the applied winner).
        relaunch=False (thermal callers) restores configs without relaunching anything."""
        self._tune_cancel.set()
        cp_id = None
        running = False
        with self._tune_lock:
            sess = self._tune_session
            if sess:
                cp_id = sess.get("checkpoint_id")
                running = sess.get("state") == "running"
                if running:
                    sess["cancel_requested"] = True
                    if not relaunch:
                        sess["rollback_relaunch"] = False
        res: dict[str, Any] = {"ok": True, "cancel_requested": True}
        t = self._tune_thread
        if running and t is not None and t is not threading.current_thread() and t.is_alive():
            t.join(max(0.0, float(join_timeout)))
            if t.is_alive():
                res["pending"] = True
                res["detail"] = "Tune worker is still finishing its current step; it will roll back to the checkpoint itself."
                return res
        if running:
            with self._tune_lock:
                if self._tune_session is sess and sess is not None:
                    res["rollback"] = sess.get("restore")
                    res["state"] = sess.get("state")
        elif rollback and cp_id:
            res["rollback"] = self.restore_checkpoint(cp_id, relaunch=relaunch and not self._thermal_lockout)
        return res

    def _tune_rollback(self, cp_id: str | None, engine: str) -> dict[str, Any]:
        """Restore the pre-tune checkpoint, relaunching (and waiting for) the engine that was
        running at snapshot time, or stopping it if it was not. Never raises."""
        if not cp_id:
            return {"ok": False, "error": "no checkpoint recorded"}
        with self._tune_lock:
            sess_relaunch = (self._tune_session or {}).get("rollback_relaunch", True)
        relaunch = bool(sess_relaunch) and not self._thermal_lockout
        out: dict[str, Any] = {"checkpoint_id": cp_id, "relaunched": relaunch}
        try:
            r = self.restore_checkpoint(cp_id, relaunch=relaunch)
            out["ok"] = True
            launch_res = r.get("relaunch")
            if relaunch and isinstance(launch_res, dict):
                if launch_res.get("ok") is False:
                    out["ok"] = False
                    out["error"] = str(launch_res.get("error") or "relaunch failed")
                else:
                    ready, err = self._wait_for_engine_ready(engine, launch_res=launch_res, honor_cancel=False)
                    out["ready"] = ready
                    if not ready:
                        out["ok"] = False
                        out["error"] = err
        except Exception as e:
            out["ok"] = False
            out["error"] = str(e)
        self._tune_log(
            f"Restored pre-tune checkpoint {cp_id}"
            + (" and relaunched the previous engine." if relaunch else " (configs only, no relaunch).")
            if out.get("ok") else f"Checkpoint restore FAILED: {out.get('error')}"
        )
        return out

    def start_tune(
        self,
        *,
        engine: str = "llama",
        goal: str = "fastest",
        model: str = "",
        profile: str = "flagship",
        constraints: dict[str, Any] | None = None,
        user_prompt: str = "",
        max_trials: int = 5,
        max_seconds: int = 240,
        save_preset_name: str = "",
        sync_run: bool = False,
    ) -> dict[str, Any]:
        engine = (engine or "llama").lower()
        if engine not in ENGINES:
            raise ValueError(f"Unsupported engine: {engine}")
        goal = (goal or "balanced").lower()
        if goal not in GOALS:
            goal = "balanced"
        max_trials = max(1, min(12, int(max_trials or 5)))
        max_seconds = max(30, min(900, int(max_seconds or 240)))

        self._check_lockout()
        with self._tune_lock:
            if self._tune_session and self._tune_session.get("state") == "running":
                raise RuntimeError("An auto-tune session is already running")
            self._tune_cancel.clear()

            # Always create an automatic checkpoint BEFORE starting optimization!
            cp = self.capture_checkpoint(
                engine=engine,
                label=f"Pre-tune checkpoint ({engine} · {goal})",
                reason=f"auto_tune:{goal}",
            )
            advice = self.advise(
                engine=engine,
                goal=goal,
                model=model,
                profile=profile,
                constraints=constraints,
                user_prompt=user_prompt,
                use_llm=False,
            )
            candidates = self._with_current(
                engine, advice, self._build_candidates(engine, goal, advice, max_trials=max_trials), max_trials)
            session = {
                "id": f"tune-{uuid.uuid4().hex[:8]}",
                "state": "running",
                "engine": engine,
                "goal": goal,
                "model_key": advice.get("model_key", ""),
                "checkpoint_id": cp["id"],
                "started_ts": time.time(),
                "finished_ts": None,
                "max_trials": len(candidates),
                "max_seconds": max_seconds,
                "completed_trials": 0,
                "trials": [],
                "best": None,
                "log": [
                    f"Created safety checkpoint {cp['id']} before starting {engine} auto-tune ({goal}).",
                    f"Planned {len(candidates)} candidate configurations to evaluate empirically.",
                ],
                "save_preset_name": save_preset_name,
                "cancel_requested": False,
                "kind": "tune",
            }
            self._tune_session = session

        if sync_run:
            self._tune_thread = threading.current_thread()
            self._run_tune_worker(session["id"], engine, goal, advice, candidates, max_seconds, save_preset_name)
            return self.tune_status()

        t = threading.Thread(
            target=self._run_tune_worker,
            args=(session["id"], engine, goal, advice, candidates, max_seconds, save_preset_name),
            daemon=True,
        )
        self._tune_thread = t
        t.start()
        return self.tune_status()

    def _with_current(
        self, engine: str, advice: dict[str, Any], cands: list[dict[str, Any]], max_trials: int,
    ) -> list[dict[str, Any]]:
        """Measure what the user has now as well, so the report can say what tuning gained and a
        run never replaces good settings with worse ones."""
        if max_trials < 2 or engine not in ("llama", "avalon"):
            return cands
        target = advice.get("config") or {}
        try:
            if engine == "llama":
                saved = (self.host.read_json(self.host.launch_profiles_path, {}) or {}).get(target.get("model")) or {}
            else:
                saved = (self.host.cfg.get("avalon_tune") or {}).get(target.get("profile") or "flagship") or {}
        except Exception:
            saved = {}
        cur = {k: v for k, v in saved.items() if k not in ("updated_at", "deduced_from") and v is not None}
        if not cur or not (cur.get("ctx") or cur.get("ngl")):
            return cands
        cur.update({k: target[k] for k in ("model", "profile") if target.get(k)})
        same = lambda a, b: all(str(a.get(k) or "") == str(b.get(k) or "") for k in
                                ("preset", "ctx", "ngl", "ctk", "ctv", "batch", "ubatch", "parallel", "ncmoe", "draft", "draft_n", "threads"))
        cands = [c for c in cands if not same(c["config"], cur)]
        return [{"label": plain.CURRENT_LABEL, "config": cur}, *cands][:max_trials]

    def _build_candidates(
        self, engine: str, goal: str, advice: dict[str, Any], max_trials: int = 5
    ) -> list[dict[str, Any]]:
        base = copy.deepcopy(advice["config"])
        cands: list[dict[str, Any]] = [{"label": "advisor-baseline", "config": base}]

        if engine == "llama":
            if goal == "fastest":
                c2 = copy.deepcopy(base); c2["batch"] = 4096; c2["ubatch"] = 1024
                cands.append({"label": "larger-batch-4096", "config": c2})
                c3 = copy.deepcopy(base); c3["ctk"] = "f16"; c3["ctv"] = "f16"
                cands.append({"label": "f16-kv-cache", "config": c3})
                if base.get("draft"):
                    c4 = copy.deepcopy(base); c4["draft"] = ""; c4["draft_max"] = 0
                    cands.append({"label": "no-speculation-compare", "config": c4})
                if base.get("ncmoe", 0) > 2:
                    c5 = copy.deepcopy(base); c5["ncmoe"] = max(0, int(base["ncmoe"]) - 2)
                    cands.append({"label": "more-moe-on-gpu", "config": c5})
                blocks = int((self._find_model(base.get("model") or "") or {}).get("blocks") or 0)
                on_cpu = base.get("ncmoe") or base.get("preset") in ("moe-split", "cpu-only") or (blocks and int(base.get("ngl") or 0) < blocks)
                if on_cpu and int(base.get("threads") or 0) >= 8:
                    # memory bandwidth, not cores, usually limits layers left on the processor
                    c6 = copy.deepcopy(base); c6["threads"] = max(4, int(base["threads"]) // 2)
                    cands.append({"label": "fewer-threads", "config": c6})
            elif goal == "max_context":
                for mult_label, factor in (("ctx-1.5x", 1.5), ("ctx-2x", 2.0), ("ctx-q4-kv", 1.0)):
                    c = copy.deepcopy(base)
                    if mult_label == "ctx-q4-kv":
                        c["ctk"], c["ctv"] = "q4_0", "q4_0"
                        c["ctx"] = min(262144, int(base.get("ctx", 16384) * 2))
                    else:
                        c["ctx"] = min(262144, int((base.get("ctx", 16384) * factor) // 1024 * 1024))
                    cands.append({"label": mult_label, "config": c})
            elif goal == "low_latency":
                c2 = copy.deepcopy(base); c2["batch"] = 4096; c2["ubatch"] = 1024
                c3 = copy.deepcopy(base); c3["batch"] = 1024; c3["ubatch"] = 512
                cands.extend([{"label": "prefill-4096", "config": c2}, {"label": "tight-ubatch-512", "config": c3}])
            else:
                c2 = copy.deepcopy(base); c2["ctk"] = "q8_0"; c2["ctv"] = "q4_0"
                c3 = copy.deepcopy(base); c3["batch"] = 4096; c3["ubatch"] = 1024
                cands.extend([{"label": "k8v4-kv", "config": c2}, {"label": "batch-4096", "config": c3}])

        elif engine == "avalon":
            if goal == "fastest":
                c2 = copy.deepcopy(base); c2["batch"] = 4096; c2["ubatch"] = 1024
                c3 = copy.deepcopy(base); c3["draft_n"] = 16
                c4 = copy.deepcopy(base); c4["draft_n"] = 0
                cands.extend([
                    {"label": "batch-4096", "config": c2},
                    {"label": "draft-16", "config": c3},
                    {"label": "no-draft-compare", "config": c4},
                ])
            elif goal == "max_context":
                c2 = copy.deepcopy(base); c2["ctx"] = min(262144, int(base.get("ctx", 65536)) * 2); c2["ctk"] = "q4_0"; c2["ctv"] = "q4_0"
                cands.append({"label": "ctx-2x-q4kv", "config": c2})
            else:
                c2 = copy.deepcopy(base); c2["ctk"] = "q8_0"; c2["ctv"] = "q4_0"
                cands.append({"label": "k8v4-kv", "config": c2})

        elif engine == "strata":
            if goal == "fastest":
                c2 = copy.deepcopy(base); c2["drafting"] = "dflash2"
                c3 = copy.deepcopy(base); c3["drafting"] = "off"; c3["mtp"] = "off"
                cands.extend([{"label": "dflash2-draft", "config": c2}, {"label": "no-draft-compare", "config": c3}])
            elif goal == "max_context":
                c2 = copy.deepcopy(base); c2["context"] = "256k"; c2["kv"] = "q4_0"
                cands.append({"label": "256k-q4-kv", "config": c2})
            else:
                c2 = copy.deepcopy(base); c2["kv"] = "k8v4"
                cands.append({"label": "k8v4-kv", "config": c2})

        elif engine == "maya":
            if goal == "fastest":
                c2 = copy.deepcopy(base); c2["mtp"] = False
                c3 = copy.deepcopy(base); c3["mtp"] = True; c3["ctx"] = 16384; c3["reasoning_effort"] = "low"
                cands.extend([{"label": "no-mtp-compare", "config": c2}, {"label": "tight-16k-mtp", "config": c3}])
            elif goal == "max_context":
                c2 = copy.deepcopy(base); c2["ctx"] = min(262144, int(base.get("ctx") or 65536) * 2); c2["mtp"] = False
                cands.append({"label": "ctx-2x-no-mtp", "config": c2})
            else:
                c2 = copy.deepcopy(base); c2["mtp"] = not bool(base.get("mtp", True))
                cands.append({"label": "toggle-mtp", "config": c2})

        # Deduplicate identical configs
        seen: set[str] = set()
        uniq: list[dict[str, Any]] = []
        for c in cands:
            key = json.dumps(c["config"], sort_keys=True)
            if key not in seen:
                seen.add(key)
                uniq.append(c)
            if len(uniq) >= max_trials:
                break
        return uniq

    def _tune_log(self, msg: str) -> None:
        with self._tune_lock:
            if self._tune_session is not None:
                self._tune_session["log"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
                self._tune_session["log"] = self._tune_session["log"][-200:]

    # ------------------------------------------------------------ tune helpers
    def _bench(
        self, engine: str, prompt_key: str, max_tokens: int, *,
        runs: int = 3, warmup: bool = True, prefill_tokens: int = 0,
    ) -> dict[str, Any]:
        """Benchmark the engine under test (not whatever _chat_target() prefers).

        Extra kwargs are only passed when the host hook accepts them, so older hosts and
        test stubs with a (prompt_key, max_tokens) signature keep working."""
        fn = self.host.benchmark_run
        kw: dict[str, Any] = {"engine": engine, "runs": runs, "warmup": warmup}
        if prefill_tokens > 0:
            kw["prefill_tokens"] = int(prefill_tokens)
        try:
            params = inspect.signature(fn).parameters
            if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
                kw = {k: v for k, v in kw.items() if k in params}
        except (TypeError, ValueError):
            kw = {}
        return fn(prompt_key, max_tokens, **kw)

    def _gpu_used_mb(self) -> float | None:
        try:
            g = (self.host.vitals(refresh=True) or {}).get("gpu") or {}
            if g.get("stale") or g.get("used_mb") is None:
                return None
            return float(g["used_mb"])
        except Exception:
            return None

    def _engine_running(self, engine: str) -> bool:
        try:
            if engine == "llama":
                return bool((self.host.mgr.status() or {}).get("running"))
            if engine == "avalon":
                return bool((self.host.smgr.status() or {}).get("running"))
            if engine == "strata":
                return bool((self.host.strata_status(refresh=False) or {}).get("running"))
            if engine == "maya" and self.host.maya_mgr:
                return bool((self.host.maya_mgr.status() or {}).get("running"))
            if engine == "keyhole" and self.host.keyhole_mgr:
                return bool((self.host.keyhole_mgr.status() or {}).get("running"))
        except Exception:
            return False
        return False

    def _stop_engine_quiet(self, engine: str) -> None:
        try:
            if not self._engine_running(engine):
                return
            if engine == "llama":
                self.host.mgr.stop()
            elif engine == "avalon":
                self.host.smgr.stop()
            elif engine == "strata":
                self.host.strata_stop()
            elif engine == "maya" and self.host.maya_mgr:
                self.host.maya_mgr.stop()
        except Exception as e:
            self._tune_log(f"Pre-trial stop of {engine} failed: {e}")

    def _other_engines_running(self, engine: str) -> list[str]:
        return [e for e in (*ENGINES, "keyhole") if e != engine and self._engine_running(e)]

    def _run_tune_worker(
        self,
        session_id: str,
        engine: str,
        goal: str,
        advice: dict[str, Any],
        candidates: list[dict[str, Any]],
        max_seconds: int,
        save_preset_name: str,
    ) -> None:
        t0 = time.time()
        best_trial: dict[str, Any] | None = None
        outcome = "failed"
        model_key = advice.get("model_key", "")
        with self._tune_lock:
            sess0 = self._tune_session if (self._tune_session or {}).get("id") == session_id else None
            cp_id = (sess0 or {}).get("checkpoint_id")

        try:
            vit_start = self.host.vitals(refresh=True)
            hw_sig = self._hardware_sig(vit_start)
            meta = self._find_model(advice.get("model_path", "")) if engine == "llama" else None

            for idx, cand in enumerate(candidates):
                if self._tune_cancel.is_set() or self._thermal_lockout or (time.time() - t0) >= max_seconds:
                    self._tune_log("Stopping auto-tune loop (cancelled, thermal lockout or time budget reached).")
                    break

                label = cand["label"]
                cfg = cand["config"]
                self._tune_log(f"Trial {idx + 1}/{len(candidates)} ({label}): launching {engine}…")
                with self._tune_lock:
                    if self._tune_session and self._tune_session["id"] == session_id:
                        self._tune_session["current_label"] = label

                trial_rec: dict[str, Any] = {
                    "index": idx + 1,
                    "label": label,
                    "config": cfg,
                    "ok": False,
                    "score": -1.0,
                    "metrics": {},
                    "error": "",
                }

                try:
                    # Stop the previous trial first so the VRAM baseline excludes it; the
                    # trial's footprint is then (after ready + bench) - baseline.
                    self._stop_engine_quiet(engine)
                    vram_before = self._gpu_used_mb()
                    others = self._other_engines_running(engine)
                    launch_ok, err_msg = self._launch_for_trial(engine, cfg)
                    if not launch_ok:
                        diag = self.diagnose_failure(engine=engine, last_config=cfg, use_llm=False)
                        trial_rec["error"] = err_msg or diag.get("title") or "launch failed"
                        trial_rec["diagnosis"] = diag
                        self._tune_log(f"Trial {idx + 1} failed: {trial_rec['error']}")
                        self.store.record_trial(
                            engine=engine,
                            model_key=model_key,
                            goal=goal,
                            config=cfg,
                            ok=False,
                            error_signature=diag.get("pattern_id") or "launch_error",
                            hardware_sig=hw_sig,
                            notes=trial_rec["error"],
                        )
                    else:
                        prompt_key = "short" if goal == "low_latency" else "standard"
                        prefill_n = 0
                        if engine in ("llama", "avalon"):
                            # long-prompt prefill probe: the only signal that separates batch/ubatch candidates
                            prefill_n = max(512, min(3072, _parse_ctx_int(cfg.get("ctx") or 8192) // 2))
                        bench = self._bench(engine, prompt_key, 96, runs=3, warmup=True, prefill_tokens=prefill_n)
                        total_mb = float(bench.get("vram_mb", 0) or 0)
                        vram_delta = (
                            max(0.0, total_mb - vram_before) if (vram_before is not None and total_mb > 0) else None
                        )
                        prefill_long = float(bench.get("prefill_long_tps") or 0)
                        metrics = {
                            "tok_s": bench.get("tok_s", 0),
                            "prompt_s": prefill_long or bench.get("prompt_s", 0),
                            "prompt_s_short": bench.get("prompt_s", 0),
                            "ttft_ms": bench.get("ttft_ms", 0),
                            "vram_mb": round(vram_delta) if vram_delta is not None else total_mb,
                            "vram_total_mb": total_mb,
                            "vram_is_delta": vram_delta is not None,
                        }
                        if prefill_long:
                            metrics["prefill_long_tps"] = prefill_long
                        sc = score_trial(goal, metrics, cfg)
                        trial_rec["ok"] = True
                        trial_rec["metrics"] = metrics
                        trial_rec["score"] = round(sc, 2)
                        self._tune_log(
                            f"Trial {idx + 1} OK: {metrics['tok_s']} tok/s | "
                            f"prefill {metrics['prompt_s']} tok/s | TTFT {metrics['ttft_ms']} ms | "
                            f"VRAM {metrics['vram_mb']} MB{' (delta)' if vram_delta is not None else ' (total)'} "
                            f"(score {trial_rec['score']})"
                        )

                        # Real-world VRAM calibration sample: only from a clean delta measurement
                        # with no other engine sharing the GPU.
                        if engine == "llama" and meta and vram_delta is not None and vram_delta > 0:
                            others = sorted(set(others) | set(self._other_engines_running(engine)))
                            if others:
                                self._tune_log(f"Skipping VRAM calibration sample: {', '.join(others)} also running.")
                            else:
                                est_raw = self.host.estimate_vram(
                                    meta,
                                    ctx=int(cfg.get("ctx") or 8192),
                                    ngl=int(cfg.get("ngl") if cfg.get("ngl") is not None else 99),
                                    ctk=str(cfg.get("ctk") or "f16"),
                                    ctv=str(cfg.get("ctv") or "f16"),
                                    parallel=int(cfg.get("parallel") or 1),
                                    preset=str(cfg.get("preset") or "auto"),
                                    ncmoe=int(cfg.get("ncmoe") or 0),
                                )
                                self.store.record_vram_sample(
                                    arch=meta.get("arch", "unknown"),
                                    moe=bool(meta.get("moe")),
                                    engine="llama",
                                    estimated_mb=est_raw.get("total_vram_mb", 0),
                                    actual_mb=metrics["vram_mb"],
                                    model_key=model_key,
                                )

                        self.store.record_trial(
                            engine=engine,
                            model_key=model_key,
                            goal=goal,
                            config=cfg,
                            metrics=metrics,
                            score=sc,
                            ok=True,
                            arch=(meta or {}).get("arch", ""),
                            moe=bool((meta or {}).get("moe", engine == "avalon")),
                            hardware_sig=hw_sig,
                            notes=f"Auto-tune trial ({label})",
                        )

                        with self._tune_lock:
                            done = list((self._tune_session or {}).get("trials") or [])
                        best_trial = plain.pick_winner([*done, trial_rec])
                except Exception as e:
                    trial_rec["error"] = str(e)
                    self._tune_log(f"Trial {idx + 1} exception: {e}")

                with self._tune_lock:
                    if self._tune_session and self._tune_session["id"] == session_id:
                        self._tune_session["trials"].append(trial_rec)
                        self._tune_session["completed_trials"] = idx + 1
                        self._tune_session["best"] = best_trial

            # Finalize: apply the winner and verify it comes up; anything else rolls back.
            if best_trial and not self._tune_cancel.is_set() and not self._thermal_lockout:
                self._tune_log(f"Applying winning config ({best_trial['label']}, score {best_trial['score']}).")
                ok_w, err_w = self._launch_for_trial(engine, best_trial["config"])
                if ok_w:
                    if save_preset_name:
                        self.store.save_preset(
                            name=save_preset_name,
                            engine=engine,
                            goal=goal,
                            config=best_trial["config"],
                            notes=f"Auto-tune winner ({best_trial['label']})",
                            metrics=best_trial["metrics"],
                            model_key=model_key,
                        )
                    outcome = "done"
                else:
                    self._tune_log(f"Winning config failed to come up ({err_w}); rolling back to checkpoint.")
                    with self._tune_lock:
                        if self._tune_session and self._tune_session["id"] == session_id:
                            self._tune_session["winner_error"] = err_w
                    outcome = "failed"
            else:
                outcome = "cancelled" if (self._tune_cancel.is_set() or self._thermal_lockout) else "failed"
                self._tune_log("No successful trial (or cancelled) — restoring pre-tune checkpoint.")
        except Exception as e:
            outcome = "failed"
            self._tune_log(f"Auto-tune worker crashed: {e}")
        finally:
            restore_res = None
            if outcome != "done":
                restore_res = self._tune_rollback(cp_id, engine)
            with self._tune_lock:
                if self._tune_session and self._tune_session["id"] == session_id:
                    self._tune_session["state"] = outcome
                    self._tune_session["finished_ts"] = time.time()
                    if restore_res is not None:
                        self._tune_session["restore"] = restore_res

    def _wait_for_engine_ready(
        self,
        engine: str,
        launch_res: dict[str, Any] | None = None,
        timeout: float | None = None,
        poll_interval: float = 0.5,
        honor_cancel: bool = True,
    ) -> tuple[bool, str]:
        """Wait until a freshly launched engine passes its health check (or exits/times out).

        honor_cancel=False is used by the rollback path, which runs after a cancel. The default
        timeout follows the engine: Maya and Avalon load 100B-class MoE models whose expert tier
        is read into RAM, which takes several minutes on a busy box."""
        if timeout is None:
            timeout = ENGINE_READY_TIMEOUT_S.get(engine, 180.0)
        t0 = time.time()

        class _NeverSet:
            @staticmethod
            def is_set() -> bool:
                return False

        cancel = self._tune_cancel if honor_cancel else _NeverSet
        lr = launch_res if isinstance(launch_res, dict) else {}

        if engine == "llama":
            # Only poll when the manager exposes async readiness (real ServerManager returns 'ready')
            if "ready" not in lr:
                return True, ""
            if lr.get("ready"):
                return True, ""
            self._tune_log("Waiting for llama-server to finish loading model…")
            while (time.time() - t0) < timeout:
                if cancel.is_set():
                    return False, "cancelled while waiting for llama-server"
                st = self.host.mgr.status() or {}
                if st.get("ready"):
                    self._tune_log(f"llama-server ready in {round(time.time() - t0, 1)}s.")
                    return True, ""
                if not st.get("running"):
                    tail = self._engine_log_tail("llama", lines=20)
                    err_lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
                    last_err = err_lines[-1][:240] if err_lines else ""
                    return False, f"llama-server exited before becoming ready{f': {last_err}' if last_err else ''}"
                time.sleep(poll_interval)
            return False, f"llama-server did not become ready within {int(timeout)}s"

        if engine == "avalon":
            if "state" not in lr or lr.get("state") == "ready":
                return True, ""
            self._tune_log("Waiting for Avalon to become ready…")
            while (time.time() - t0) < timeout:
                if cancel.is_set():
                    return False, "cancelled while waiting for Avalon"
                st = self.host.smgr.status() or {}
                if st.get("state") == "ready":
                    self._tune_log(f"Avalon ready in {round(time.time() - t0, 1)}s.")
                    return True, ""
                if st.get("state") == "failed" or (not st.get("running") and (time.time() - t0) > 3.0):
                    return False, f"Avalon failed to become ready (state={st.get('state')})"
                time.sleep(poll_interval)
            return False, f"Avalon did not become ready within {int(timeout)}s"

        if engine == "strata":
            st0 = self.host.strata_status(refresh=True) or {}
            if "health" not in st0 or st0.get("health") == "ready":
                return True, ""
            self._tune_log("Waiting for Strata to become ready…")
            while (time.time() - t0) < timeout:
                if cancel.is_set():
                    return False, "cancelled while waiting for Strata"
                st = self.host.strata_status(refresh=True) or {}
                if st.get("health") == "ready":
                    self._tune_log(f"Strata ready in {round(time.time() - t0, 1)}s.")
                    return True, ""
                if not st.get("running") and (time.time() - t0) > 3.0:
                    return False, "Strata exited before becoming ready"
                time.sleep(poll_interval)
            return False, f"Strata did not become ready within {int(timeout)}s"

        if engine == "maya" and self.host.maya_mgr:
            if "state" not in lr or lr.get("state") == "ready":
                return True, ""
            self._tune_log("Waiting for Maya to become ready…")
            while (time.time() - t0) < timeout:
                if cancel.is_set():
                    return False, "cancelled while waiting for Maya"
                st = self.host.maya_mgr.status(refresh=True) or {}
                if st.get("state") == "ready":
                    self._tune_log(f"Maya ready in {round(time.time() - t0, 1)}s.")
                    return True, ""
                if not st.get("running") and (time.time() - t0) > 3.0:
                    tail = self._engine_log_tail("maya", lines=30)
                    errs = [ln.strip() for ln in tail.splitlines() if re.search(r"error|fail|exited", ln, re.I)]
                    return False, "Maya exited before becoming ready" + (f": {errs[-1][:240]}" if errs else f" (state={st.get('state')})")
                time.sleep(poll_interval)
            return False, f"Maya did not become ready within {int(timeout)}s"

        return True, ""

    def _launch_for_trial(self, engine: str, cfg: dict[str, Any]) -> tuple[bool, str]:
        if self._thermal_lockout:
            return False, "thermal lockout active: launch refused"
        try:
            if engine == "llama":
                res = self.host.mgr.start(
                    cfg["model"],
                    preset=cfg.get("preset", "auto"),
                    ctx=int(cfg.get("ctx") or 8192),
                    ngl=int(cfg.get("ngl") if cfg.get("ngl") is not None else 99),
                    threads=int(cfg.get("threads") or 0),
                    fa=str(cfg.get("fa") or "auto"),
                    ctk=str(cfg.get("ctk") or "f16"),
                    ctv=str(cfg.get("ctv") or "f16"),
                    parallel=int(cfg.get("parallel") or 1),
                    batch=int(cfg.get("batch") or 0),
                    ubatch=int(cfg.get("ubatch") or 0),
                    ncmoe=int(cfg.get("ncmoe") or 0),
                    extra_args=str(cfg.get("extra_args") or ""),
                    draft=str(cfg.get("draft") or ""),
                    draft_max=int(cfg.get("draft_max") or 16),
                    jinja=str(cfg.get("jinja") or "auto"),
                )
                if not isinstance(res, dict):
                    return True, ""
                if res.get("ok") is False:
                    return False, str(res.get("error") or "llama launch failed")
                if "running" in res and not res.get("running"):
                    tail = self._engine_log_tail("llama", lines=20)
                    err_lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
                    last_err = err_lines[-1][:240] if err_lines else ""
                    return False, f"llama-server exited immediately{f': {last_err}' if last_err else ''}"
                return self._wait_for_engine_ready("llama", launch_res=res)
            if engine == "avalon":
                profile = cfg.get("profile") or "flagship"
                tune = {k: v for k, v in cfg.items() if k != "profile"}
                res = self.host.smgr.start(profile, tune)
                if isinstance(res, dict) and res.get("ok") is False:
                    return False, str(res.get("error") or "avalon launch failed")
                return self._wait_for_engine_ready("avalon", launch_res=res if isinstance(res, dict) else {})
            if engine == "strata":
                body_kwargs = {k: v for k, v in cfg.items() if k != "plan"}
                body = self.host.strata_launch_body_cls(**body_kwargs, plan=False, restart=True)
                args = self.host.strata_build_args(body, plan=False)
                cmd_str = "strata " + " ".join(args)
                self._tune_log(f"Running: {cmd_str}")
                r = self.host.strata_run(args, timeout=300)
                if isinstance(r, dict):
                    if r.get("ok"):
                        j = r.get("json") if isinstance(r.get("json"), dict) else {}
                        if j:
                            st_last = dict(self.host.cfg.get("strata_last") or {})
                            for k in ("address", "port", "model", "profile", "preset"):
                                if j.get(k) not in (None, ""):
                                    st_last[k] = j[k]
                            if st_last:
                                self.host.cfg["strata_last"] = st_last
                        return self._wait_for_engine_ready("strata")
                    parts = [
                        str(r.get("error") or "").strip(),
                        str(r.get("stderr") or "").strip()[-300:],
                        str(r.get("stdout") or "").strip()[-300:],
                    ]
                    msg = " | ".join(p for p in parts if p) or f"exit rc={r.get('rc')} ({cmd_str})"
                    return False, msg[:500]
                if r.returncode != 0:
                    return False, (r.stderr or r.stdout or f"exit rc={r.returncode}")[-400:]
                return self._wait_for_engine_ready("strata")
            if engine == "maya" and self.host.maya_mgr:
                cid = self._patch_maya_json_config(cfg)
                cur = self.host.maya_mgr.status()
                res = self.host.maya_mgr.switch(cid) if cur.get("running") else self.host.maya_mgr.start(cid)
                if isinstance(res, dict) and res.get("ok") is False:
                    return False, str(res.get("error") or "maya launch failed")
                return self._wait_for_engine_ready("maya", launch_res=res if isinstance(res, dict) else {})
        except Exception as e:
            return False, str(e)
        return False, "unknown engine"

    # ------------------------------------------------------------ Crash & OOM Self-Healing
    def _engine_log_tail(self, engine: str, lines: int = 120) -> str:
        if engine == "llama":
            return "\n".join(list(getattr(self.host.mgr, "logbuf", []))[-lines:])
        if engine == "avalon":
            return "\n".join(list(getattr(self.host.smgr, "logbuf", []))[-lines:])
        if engine == "keyhole":
            return "\n".join(list(getattr(self.host.keyhole_mgr, "logbuf", []))[-lines:])
        if engine == "maya" and self.host.maya_mgr:
            try:
                t = self.host.maya_mgr.tail_log(max_lines=lines)
                return str(t.get("log") or "") if isinstance(t, dict) else str(t or "")
            except Exception:
                return ""
        if engine == "strata":
            try:
                if self.host.strata_log_path.exists():
                    return "\n".join(self.host.strata_log_path.read_text(errors="replace").splitlines()[-lines:])
            except Exception:
                pass
        return ""

    def _last_known_config(self, engine: str) -> dict[str, Any]:
        """Best-effort last launch config for an engine.

        A crashed engine has already cleared its runtime state (status() reports
        running=False and drops the model), so fall back to the persisted launch
        profile — most recently updated wins — before giving up with {}.
        """
        try:
            if engine == "llama":
                profiles = self.host.read_json(self.host.launch_profiles_path, {}) or {}
                if not isinstance(profiles, dict) or not profiles:
                    return {}
                model = str((self.host.mgr.status() or {}).get("model") or "")
                if model not in profiles:
                    model = max(profiles, key=lambda k: float((profiles[k] or {}).get("updated_at") or 0))
                prof = dict(profiles.get(model) or {})
                prof.setdefault("model", model)
                return prof
            if engine == "avalon":
                st = self.host.smgr.status() or {}
                profile = str(st.get("profile") or "flagship")
                prof = dict((self.host.cfg.get("avalon_tune") or {}).get(profile) or {})
                prof.setdefault("profile", profile)
                return prof
            if engine == "strata":
                return dict(self.host.cfg.get("strata_last") or {})
        except Exception:
            pass
        return {}

    def diagnose_failure(
        self,
        *,
        engine: str = "llama",
        log_text: str | None = None,
        last_config: dict[str, Any] | None = None,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        engine = (engine or "llama").lower()
        tail = log_text if log_text is not None else self._engine_log_tail(engine, 150)

        matched = None
        matched_line = ""
        for pat in ERROR_PATTERNS:
            m = pat["regex"].search(tail)
            if m:
                matched = pat
                matched_line = m.group(0)
                break

        cfg = copy.deepcopy(last_config if last_config is not None else self._last_known_config(engine))
        fix_config = copy.deepcopy(cfg)
        steps: list[str] = []
        pattern_id = matched["id"] if matched else "unknown"
        title = matched["title"] if matched else "No explicit crash signature found"
        cause = matched["cause"] if matched else "Inspect engine log tail or check binary/model health."

        # Build MoE-aware, doc-grounded remediation
        if pattern_id in ("vram_oom", "kv_alloc_oom"):
            if engine == "llama":
                meta = self._find_model(cfg.get("model", ""))
                is_moe = bool(meta and meta.get("moe"))
                if is_moe and cfg.get("preset") != "moe-split" and int(cfg.get("ncmoe") or 0) == 0:
                    fix_config["preset"] = "moe-split"
                    steps.append("Detected MoE model OOMing on full GPU — switching to `moe-split` so attention & KV stay on GPU while routed experts offload to RAM.")
                elif is_moe and int(cfg.get("ncmoe") or 0) > 0:
                    blocks = int((meta or {}).get("blocks") or 32)
                    fix_config["ncmoe"] = min(blocks, int(cfg["ncmoe"]) + max(2, blocks // 8))
                    steps.append(f"Increasing `--n-cpu-moe` to {fix_config['ncmoe']} to free GPU VRAM without dropping attention layers.")
                if fix_config.get("ctv") != "q4_0":
                    fix_config["fa"] = "on"
                    fix_config["ctk"] = "q8_0"
                    fix_config["ctv"] = "q4_0"
                    steps.append("Enabled Flash Attention (`-fa on`) + quantized KV cache (`-ctk q8_0 -ctv q4_0`).")
                if int(fix_config.get("parallel") or 1) > 1:
                    fix_config["parallel"] = 1
                    steps.append("Reduced `--parallel` to 1 slot.")
                if pattern_id == "kv_alloc_oom" or (not is_moe and int(fix_config.get("ctx") or 8192) > 4096):
                    fix_config["ctx"] = max(4096, int(fix_config.get("ctx") or 16384) // 2)
                    steps.append(f"Halved context window to {fix_config['ctx']:,} tokens.")
                elif not is_moe and int(fix_config.get("ngl") or 99) > 0:
                    blocks = int((meta or {}).get("blocks") or 32)
                    cur_ngl = min(blocks, int(fix_config.get("ngl") or blocks))
                    fix_config["ngl"] = max(0, cur_ngl - max(4, blocks // 6))
                    steps.append(f"Reduced GPU layer offload to `-ngl {fix_config['ngl']}`.")
            elif engine == "avalon":
                fix_config.pop("ngl", None)  # restore -fit on
                fix_config["ctk"] = "q8_0"
                fix_config["ctv"] = "q4_0"
                fix_config["fa"] = "on"
                fix_config["ctx"] = max(8192, int(fix_config.get("ctx") or 32768) // 2)
                steps.append("Restored Avalon `-fit on`, quantized KV to Q8_0/Q4_0, and halved context.")
            elif engine == "strata":
                fix_config["kv"] = "q4_0"
                fix_config["parallel"] = 1
                fix_config["context"] = "16k"
                steps.append("Switched Strata to `--kv q4_0 --parallel 1 --context 16k`.")
            elif engine == "maya":
                fix_config["mtp"] = False
                fix_config["ctx"] = max(8192, int(fix_config.get("ctx") or 32768) // 2)
                fix_config["reasoning_effort"] = "low"
                steps.append("Turned Maya drafting off (`--drafting off`) and halved context to free VRAM for routed experts.")

        elif pattern_id == "fa_required_for_kv":
            fix_config["fa"] = "on"
            steps.append("Enabled Flash Attention (`-fa on`) required by quantized V cache.")

        elif pattern_id == "device_lost":
            if engine == "llama":
                fix_config["fa"] = "on"
                fix_config["ctk"] = "q8_0"
                fix_config["ctv"] = "q4_0"
                fix_config["parallel"] = 1
                fix_config["ubatch"] = min(int(fix_config.get("ubatch") or 512), 256)
                fix_config["batch"] = min(int(fix_config.get("batch") or 2048), 1024)
                steps.append("Relaunching on a fresh device — a Vulkan device-lost kills the process; there is no in-process recovery.")
                steps.append("Enabled `-fa on` + quantized KV (`-ctk q8_0 -ctv q4_0`) and `--parallel 1` to cut GPU memory pressure.")
                steps.append(f"Clamped dispatch to `-b {fix_config['batch']} -ub {fix_config['ubatch']}` so each `vk::Queue::submit` stays small (oversized prefill dispatches hang the iGPU).")
            elif engine == "avalon":
                fix_config["ubatch"] = min(int(fix_config.get("ubatch") or 512), 256)
                fix_config["batch"] = min(int(fix_config.get("batch") or 2048), 1024)
                steps.append(f"Clamped Avalon dispatch to `batch={fix_config['batch']}` / `ubatch={fix_config['ubatch']}` and relaunched on a fresh device.")

        elif pattern_id == "draft_mismatch":
            if engine == "llama":
                fix_config["draft"] = ""
                fix_config["draft_max"] = 0
            elif engine == "avalon":
                fix_config["draft_n"] = 0
            elif engine == "strata":
                fix_config["drafting"] = "off"
                fix_config["mtp"] = "off"
            steps.append("Disabled speculative drafting due to draft/target vocabulary or architecture mismatch.")

        elif pattern_id == "unknown_flag":
            fix_config["extra_args"] = ""
            steps.append("Cleared custom extra flags and gated all arguments against live binary `--help`.")

        doc_ref = self.docs.lookup(engine, "oom" if "oom" in pattern_id else pattern_id)
        llm_diag = None
        if use_llm and (pattern_id == "unknown" or not steps):
            llm_diag = self._llm_diagnose_log(engine, tail, cfg, doc_ref)

        return {
            "engine": engine,
            "pattern_id": pattern_id,
            "title": title,
            "cause": cause,
            "matched_line": matched_line,
            "plain": self._plain_diagnosis(pattern_id, bool(steps)),
            "remediation_steps": steps,
            "fix_config": fix_config if steps else None,
            "fix_settings": plain.explain_config(fix_config, engine=engine, blocks=self._blocks_of(fix_config)) if steps else [],
            "docs_consulted": doc_ref["guides"],
            "llm_diagnosis": llm_diag,
            "log_tail": tail[-2500:],
        }

    @staticmethod
    def _plain_diagnosis(pattern_id: str, fixable: bool) -> dict[str, str]:
        what, todo = plain.ERRORS_PLAIN.get(
            pattern_id, ("No known problem in the log", "If a model will not start, try it again and then ask me once more"))
        return {"what": what, "todo": todo + (". I can apply a fix for you" if fixable else "")}

    def heal_failure(
        self,
        *,
        engine: str = "llama",
        last_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        diag = self.diagnose_failure(
            engine=engine,
            last_config=last_config if last_config is not None else self._last_known_config(engine),
            use_llm=False,
        )
        if not diag.get("fix_config"):
            return {"ok": False, "diagnosis": diag, "error": "No automated fix available for this failure"}
        applied = self.apply_config(
            engine=engine,
            config=diag["fix_config"],
            launch=True,
            goal="heal",
            checkpoint_label=f"Before self-heal ({engine}: {diag['pattern_id']})",
        )
        return {"ok": True, "diagnosis": diag, "applied": applied}

    # ------------------------------------------------------------ Optional LLM Provider Layer (Hermes-style presets + Custom + Model Polling)
    def _provider_api_style(self, provider_id: str, url: str) -> str:
        p = PROVIDER_PRESETS.get(provider_id or "")
        if p:
            return p["api"]
        if "anthropic.com" in (url or "").lower():
            return "anthropic"
        return "openai"

    def _custom_headers(self) -> dict[str, str]:
        raw = self.host.cfg.get("agent_llm_headers")
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items() if k and v is not None}
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return {str(k): str(v) for k, v in parsed.items() if k and v is not None}
            except Exception:
                pass
        return {}

    @staticmethod
    def _params_billions(label: str) -> float | None:
        """Parameter count in billions from a GGUF size label: "360M", "7B", "35B-a3B", "8x7B"."""
        lab = (label or "").strip()
        m = re.search(r"(?i)(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)\s*([BMK])\b", lab)
        scale = {"B": 1.0, "M": 1e-3, "K": 1e-6}
        if m:
            return float(m.group(1)) * float(m.group(2)) * scale[m.group(3).upper()]
        m = re.search(r"(?i)(\d+(?:\.\d+)?)\s*([BMK])\b", lab)
        return float(m.group(1)) * scale[m.group(2).upper()] if m else None

    def _served_model_too_small(self, port: int) -> dict[str, Any] | None:
        """{model, params_b, size_gb, reason} when the locally served model is below the
        commentary threshold (agent_llm_local_min_params_b, else agent_llm_local_min_file_gb
        when the GGUF has no size label). None when it is big enough or cannot be sized."""
        try:
            st = self.host.mgr.status() or {}
        except Exception:
            return None
        if not st.get("running") or not st.get("model") or (st.get("port") and int(st["port"]) != int(port)):
            return None
        meta = next((m for m in ((self.host.scan_models() or {}).get("models") or [])
                     if m.get("path") == st.get("model")), None)
        if not meta:
            return None
        min_b = float(self.host.cfg.get("agent_llm_local_min_params_b", 7) or 0)
        min_gb = float(self.host.cfg.get("agent_llm_local_min_file_gb", 4) or 0)
        params_b = self._params_billions(str(meta.get("params") or "")) \
            or self._params_billions(str(meta.get("name") or ""))
        size_gb = round(float(meta.get("size") or 0) / 1024**3, 2)
        name = meta.get("name") or Path(str(meta.get("path"))).stem
        if params_b is not None:
            if params_b >= min_b:
                return None
            reason = f"{params_b:g}B parameters, below the {min_b:g}B minimum set by agent_llm_local_min_params_b"
        else:
            if size_gb >= min_gb:
                return None
            reason = f"a {size_gb:g} GB file, below the {min_gb:g} GB minimum set by agent_llm_local_min_file_gb"
        return {"model": name, "path": meta.get("path"), "params_b": params_b, "size_gb": size_gb, "reason": reason}

    def _commentary_skipped_footer(self) -> str:
        """One plain footer per served model saying why there is no LLM commentary."""
        skip = (self.llm_status() or {}).get("local_skipped")
        if not skip or self._commentary_skip_noted == skip.get("path"):
            return ""
        self._commentary_skip_noted = str(skip.get("path") or "")
        return (f"_No LLM commentary: no provider is configured, and the model you are serving "
                f"(`{skip['model']}`, {skip['reason']}) is too small to give reliable advice, so it was not asked. "
                "To get commentary, set a Base URL and Model under **Agent → LLM Provider** (any OpenAI-compatible "
                "server, for example a bigger local llama-server), or pick **Active Local Engine Only** to use the "
                "served model anyway._")

    def llm_status(self) -> dict[str, Any]:
        provider = (self.host.cfg.get("agent_llm_provider") or "").strip() or "custom"
        preset = PROVIDER_PRESETS.get(provider) or PROVIDER_PRESETS["custom"]
        url = (self.host.cfg.get("agent_llm_url") or "").strip() or preset.get("url", "")
        model = (self.host.cfg.get("agent_llm_model") or "").strip()
        key = (self.host.cfg.get("agent_llm_key") or "").strip()
        fallback = bool(self.host.cfg.get("agent_llm_fallback_local", True))
        local = self.host.chat_target()
        if provider != "local_fallback" and url and model:
            return {
                "available": True,
                "mode": "external",
                "provider": provider,
                "provider_label": preset["label"],
                "api_style": self._provider_api_style(provider, url),
                "url": url,
                "model": model,
                "key_set": bool(key),
                "last_error": getattr(self, "_last_llm_error", "") or "",
            }
        if (fallback or provider == "local_fallback") and local:
            # The implicit fallback borrows whatever the user is serving. A small model writes
            # confident nonsense about launch flags, so it is skipped below a size threshold.
            # Choosing "Active Local Engine Only" as the provider is explicit and always honoured.
            small = None if provider == "local_fallback" else self._served_model_too_small(local[0])
            if small:
                return {
                    "available": False,
                    "mode": "deterministic_only",
                    "provider": provider,
                    "provider_label": preset["label"],
                    "url": url,
                    "model": model,
                    "key_set": bool(key),
                    "local_skipped": small,
                }
            return {
                "available": True,
                "mode": "local_fallback",
                "provider": "local_fallback",
                "provider_label": "Active Local Engine",
                "port": local[0],
                "model": "active-local-engine",
            }
        return {
            "available": False,
            "mode": "deterministic_only",
            "provider": provider,
            "provider_label": preset["label"],
            "url": url,
            "model": model,
            "key_set": bool(key),
        }

    def fetch_provider_models(
        self,
        *,
        provider: str | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        """Always-on model polling for any configured or custom provider (OpenAI-compat, Anthropic, Ollama, or local)."""
        prov = (provider if provider is not None else (self.host.cfg.get("agent_llm_provider") or "custom")).strip() or "custom"
        preset = PROVIDER_PRESETS.get(prov) or PROVIDER_PRESETS["custom"]
        base_url = (url if url is not None else (self.host.cfg.get("agent_llm_url") or "")).strip() or preset.get("url", "")
        key = (api_key if api_key is not None else (self.host.cfg.get("agent_llm_key") or "")).strip()
        if key in ("", "__keep__"):
            key = (self.host.cfg.get("agent_llm_key") or "").strip()

        if prov == "local_fallback" or (not base_url and self.host.chat_target()):
            tgt = self.host.chat_target()
            if not tgt:
                return {"ok": False, "provider": prov, "models": [], "error": "No active local engine running"}
            base_url = f"http://127.0.0.1:{tgt[0]}/v1"
            key = tgt[1] or ""

        if not base_url:
            return {"ok": False, "provider": prov, "models": [], "error": "Enter a Base URL to poll models"}

        api_style = self._provider_api_style(prov, base_url)
        clean_base = base_url.rstrip("/")
        if clean_base.endswith("/chat/completions"):
            clean_base = clean_base[: -len("/chat/completions")]
        elif clean_base.endswith("/messages"):
            clean_base = clean_base[: -len("/messages")]

        headers = self._custom_headers()
        if api_style == "anthropic":
            if key:
                headers["x-api-key"] = key
            headers.setdefault("anthropic-version", "2023-06-01")
        elif key:
            headers["Authorization"] = f"Bearer {key}"

        models: list[str] = []
        last_err = ""
        try:
            r = httpx.get(f"{clean_base}/models", headers=headers, timeout=httpx.Timeout(6.0, read=12.0))
            r.raise_for_status()
            data = r.json()
            raw_list = data.get("data") if isinstance(data, dict) else (data if isinstance(data, list) else [])
            if isinstance(data, dict) and not raw_list and isinstance(data.get("models"), list):
                raw_list = data["models"]
            for item in raw_list or []:
                if isinstance(item, str):
                    models.append(item)
                elif isinstance(item, dict):
                    mid = item.get("id") or item.get("name") or item.get("model")
                    if mid:
                        models.append(str(mid))
        except Exception as e:
            last_err = _net_error(e, clean_base)
            # Ollama native /api/tags fallback if /v1/models fails
            if prov == "ollama" or ":11434" in clean_base:
                try:
                    root = clean_base[:-3] if clean_base.endswith("/v1") else clean_base
                    r2 = httpx.get(f"{root}/api/tags", timeout=httpx.Timeout(4.0, read=8.0))
                    r2.raise_for_status()
                    for item in (r2.json().get("models") or []):
                        if isinstance(item, dict) and item.get("name"):
                            models.append(str(item["name"]))
                    last_err = ""
                except Exception as e2:
                    last_err = _net_error(e2, clean_base)

        uniq = sorted(set(models))
        return {
            "ok": bool(uniq) or not last_err,
            "provider": prov,
            "url": clean_base,
            "count": len(uniq),
            "models": uniq[:300],
            "error": last_err if not uniq else "",
        }

    def test_provider(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        st = self.llm_status()
        if not st.get("available"):
            return {"ok": False, "latency_ms": 0, "error": "No LLM provider configured (set Base URL + Model, or start a local engine)"}
        reply = self._llm_complete("Reply with the single word OK.", "Ping", max_tokens=16)
        ms = round((time.perf_counter() - t0) * 1000)
        if reply:
            return {"ok": True, "latency_ms": ms, "reply": reply[:120], "status": st}
        err = self._last_llm_error or "Provider request failed — check Base URL, API key, and model ID"
        return {"ok": False, "latency_ms": ms, "error": err, "status": st}

    def _llm_complete(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int = 500,
        history: list[dict[str, str]] | None = None,
    ) -> str | None:
        self._last_llm_error = ""
        st = self.llm_status()
        if not st["available"]:
            return None
        hist_msgs: list[dict[str, str]] = []
        for h in (history or []):
            role = h.get("role")
            content = (h.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                # Merge consecutive same-role turns so Anthropic/strict OpenAI endpoints never 400
                if hist_msgs and hist_msgs[-1]["role"] == role:
                    hist_msgs[-1]["content"] += "\n\n" + content
                else:
                    hist_msgs.append({"role": role, "content": content})
        if hist_msgs and hist_msgs[0]["role"] != "user":
            hist_msgs = hist_msgs[1:]
        if hist_msgs and hist_msgs[-1]["role"] == "user":
            # Avoid trailing user turn right before the new user_message
            hist_msgs.append({"role": "assistant", "content": "(acknowledged)"})

        if st["mode"] == "external":
            base = st["url"].rstrip("/")
            headers = {"Content-Type": "application/json", **self._custom_headers()}
            key = (self.host.cfg.get("agent_llm_key") or "").strip()
            api_style = st.get("api_style", "openai")
            if api_style == "anthropic":
                endpoint = base if base.endswith("/messages") else f"{base}/messages"
                if key:
                    headers["x-api-key"] = key
                headers.setdefault("anthropic-version", "2023-06-01")
                payload = {
                    "model": st["model"],
                    "system": system_prompt,
                    "messages": [*hist_msgs, {"role": "user", "content": user_message}],
                    "temperature": 0.2,
                    "max_tokens": max_tokens,
                }
            else:
                endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
                if key:
                    headers["Authorization"] = f"Bearer {key}"
                payload = {
                    "model": st["model"],
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        *hist_msgs,
                        {"role": "user", "content": user_message},
                    ],
                    "temperature": 0.2,
                    "max_tokens": max_tokens,
                }
        else:
            port, key = self.host.chat_target() or (None, "")
            if not port:
                return None
            endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            api_style = "openai"
            payload = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    *hist_msgs,
                    {"role": "user", "content": user_message},
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens,
            }
        try:
            r = httpx.post(endpoint, headers=headers, json=payload, timeout=httpx.Timeout(10.0, read=_LLM_READ_TIMEOUT_S))
            if r.status_code == 400 and api_style == "openai":
                body_low = (r.text or "").lower()
                if "max_completion_tokens" in body_low or "temperature" in body_low:
                    retry_payload = dict(payload)
                    if "max_completion_tokens" in body_low and "max_tokens" in retry_payload:
                        retry_payload["max_completion_tokens"] = retry_payload.pop("max_tokens")
                    if "temperature" in body_low:
                        retry_payload.pop("temperature", None)
                    r = httpx.post(endpoint, headers=headers, json=retry_payload, timeout=httpx.Timeout(10.0, read=_LLM_READ_TIMEOUT_S))
            if r.status_code >= 400:
                snippet = (r.text or "").strip().replace("\n", " ")[:220]
                self._last_llm_error = f"HTTP {r.status_code} from {endpoint}: {snippet or r.reason_phrase}"
                return None
            data = r.json()
            if api_style == "anthropic":
                blocks = data.get("content") or []
                txt = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text").strip()
                if not txt:
                    self._last_llm_error = "Provider returned an empty Anthropic content response"
                return txt or None
            msg = ((data.get("choices") or [{}])[0].get("message") or {})
            raw_content = msg.get("content")
            if isinstance(raw_content, list):
                txt = "".join(
                    (b.get("text", "") if isinstance(b, dict) else str(b)) for b in raw_content
                ).strip()
            else:
                txt = (raw_content or "").strip()
            if not txt:
                txt = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            if not txt:
                self._last_llm_error = "Provider returned an empty message content"
            return txt or None
        except Exception as e:
            self._last_llm_error = _net_error(e, endpoint)
            return None

    def _llm_refine_advice(self, rec: dict[str, Any], user_prompt: str, vit: dict[str, Any]) -> str | None:
        sys_p = (
            "You are the Inference Console Optimization Agent. Give concise, grounded advice for local LLM "
            "engines (llama.cpp, Avalon, Strata). Never claim an MoE model won't run just because total "
            "weights exceed VRAM — explain attention/KV on GPU vs routed experts in RAM. Only cite flags "
            "present in the provided docs/config, and only for the engine in the plan: llama.cpp flags such as "
            "-ngl or --n-cpu-moe do not exist in Maya, Avalon or Strata. In Maya, refusal ablation is a separate "
            "feature from speculative drafting (see the docs)."
        )
        ctx_blob = json.dumps(
            {
                "engine": rec.get("engine"),
                "goal": rec.get("goal"),
                "config": rec.get("config"),
                # Maya's moe numbers are a generic estimate in llama.cpp terms (expert layers, --n-cpu-moe), which
                # led the commentary to recommend llama.cpp flags for Maya; Maya places experts itself.
                "moe": None if rec.get("engine") == "maya" else rec.get("moe"),
                "fit": rec.get("fit"),
                "docs": rec.get("docs_consulted"),
                "hardware": vit,
            },
            indent=1,
        )
        return self._llm_complete(
            sys_p,
            f"User goal: {user_prompt}\n\nComputed plan:\n{ctx_blob}\n\nSummarize trade-offs and any tweaks in at most "
            "5 short bullet points (two lines each at most).",
            max_tokens=2560,
        )

    def _llm_diagnose_log(
        self, engine: str, tail: str, cfg: dict[str, Any], doc_ref: dict[str, Any]
    ) -> str | None:
        sys_p = (
            "You are a local inference engine debugger. Read the engine log tail and docs, identify the "
            "exact root cause, and propose the smallest verified flag fix. Do not invent flags."
        )
        return self._llm_complete(
            sys_p,
            f"Engine: {engine}\nConfig: {json.dumps(cfg)}\nDocs: {json.dumps(doc_ref.get('guides'))}\nLog tail:\n{tail[-2000:]}",
            max_tokens=1536,
        )

    # ------------------------------------------------------------ Conversational Agent Sidebar & Action Templates
    @staticmethod
    def _extract_hf_query(msg: str) -> str:
        """Extract a model name or HF org/repo from a natural-language quant/pull prompt."""
        raw = (msg or "").strip()
        if not raw:
            return ""
        # 1. Explicit Hugging Face org/repo token (excluding units like tok/s, gpu/cpu)
        bad_slashes = {"tok/s", "mb/s", "gb/s", "gpu/cpu", "cpu/gpu", "vram/ram", "ram/vram"}
        for m in re.finditer(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\b", raw):
            tok = m.group(1)
            if tok.lower() not in bad_slashes and not tok.startswith("http"):
                return tok

        # 2. Strip trailing hardware/assumption clauses
        cleaned = re.sub(
            r"\b(?:assuming|using|with|given|when|if|on my|for my|to fit|that fits|fits my|fits on)\b.*$",
            "",
            raw,
            flags=re.I,
        ).strip()
        cleaned = re.sub(
            r"\bfor\s+(?:fastest|balanced|max[\s_-]?context|max[\s_-]?ctx|low[\s_-]?vram|speed|coding|chat|reasoning)\b.*$",
            "",
            cleaned,
            flags=re.I,
        ).strip()

        # 3. Strip conversational filler words while preserving model identifiers
        stop = {
            "the", "a", "an", "model", "models", "quant", "quants", "quantization", "quantisation",
            "gguf", "ggufs", "correct", "best", "optimal", "right", "fitting", "fit", "fits",
            "calculate", "calc", "compute", "figure", "out", "find", "search", "recommend",
            "suggest", "pick", "choose", "pull", "download", "fetch", "get", "grab", "queue",
            "please", "can", "could", "would", "you", "me", "my", "gpu", "vram", "ram",
            "empty", "free", "idle", "unoccupied", "nothing", "else", "is", "are", "occupying",
            "and", "to", "for", "of", "on", "in", "that", "what", "which", "size", "weights",
            "from", "hugging", "face", "huggingface", "hf", "repo", "file", "files", "it",
        }
        tokens = re.findall(r"[A-Za-z0-9._+-]+", cleaned)
        kept = [t for t in tokens if t.lower() not in stop]
        return " ".join(kept).strip()

    def _active_engines_summary(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        try:
            st = self.host.mgr.status() or {}
            out.append({"engine": "llama", "running": bool(st.get("running")), "model": st.get("model") or "", "port": st.get("port")})
        except Exception:
            out.append({"engine": "llama", "running": False, "model": ""})
        try:
            av = self.host.smgr.status() or {}
            out.append({"engine": "avalon", "running": bool(av.get("running")), "model": av.get("profile") or "", "port": av.get("port")})
        except Exception:
            out.append({"engine": "avalon", "running": False, "model": ""})
        try:
            sr = self.host.strata_status(refresh=False) or {}
            out.append({"engine": "strata", "running": bool(sr.get("running")), "model": sr.get("model") or sr.get("preset") or "", "port": sr.get("port")})
        except Exception:
            out.append({"engine": "strata", "running": False, "model": ""})
        if self.host.maya_mgr:
            try:
                my = self.host.maya_mgr.status() or {}
                out.append({"engine": "maya", "running": bool(my.get("running")), "model": my.get("config_id") or "", "port": my.get("port")})
            except Exception:
                out.append({"engine": "maya", "running": False, "model": ""})
        if self.host.keyhole_mgr:
            try:
                k = self.host.keyhole_mgr.status() or {}
                out.append({"engine": "keyhole", "running": bool(k.get("running")), "model": k.get("model") or "", "port": k.get("port")})
            except Exception:
                out.append({"engine": "keyhole", "running": False, "model": ""})
        return out

    def environment(self) -> dict[str, Any]:
        """What the agent knows about this computer right now: one snapshot for the checkup, the
        Home page and the LLM prompt, so all three talk about the same facts."""
        h = self.host
        vit = h.vitals(refresh=False) or {}
        g, mem = vit.get("gpu") or {}, vit.get("mem") or {}
        disks = vit.get("disk") or {}
        temp = g.get("temp_edge") if g.get("temp_edge") is not None else g.get("temp")
        env: dict[str, Any] = {
            "machine": {
                "gpu_name": g.get("name") or "", "gpu_total_mb": g.get("total_mb") or 0, "gpu_used_mb": g.get("used_mb") or 0,
                "gpu_kind": "none" if not g.get("total_mb") else "unified" if g.get("unified") else "card",
                "ram_total_gb": mem.get("total_gb"), "ram_used_gb": mem.get("used_gb"),
                "cpu_threads": (vit.get("cpu") or {}).get("cores"), "temp_c": temp,
                "disk_free_gb": (disks.get("home") or disks.get("root") or {}).get("free_gb"),
            },
            "engine": {}, "running": [], "active": None, "models_count": 0, "last_exit": None,
            "thermal_lockout": self._thermal_lockout, "lan": h.cfg.get("model_server_host") == "0.0.0.0",
        }
        caps = h.bin_caps(h.cfg.get("server_binary") or h.default_bin) or {}
        env["engine"] = {"installed": bool(caps.get("exists")), "version": caps.get("version") or "",
                         "update": bool(h.engine_update_fn and h.engine_update_fn())}
        models = (h.scan_models() or {}).get("models") or []
        env["models_count"] = len(models)
        env["running"] = [e for e in self._active_engines_summary() if e.get("running")]
        benches: list[dict[str, Any]] = []
        if h.benchmarks_fn:
            try:
                benches = h.benchmarks_fn() or []
            except Exception:
                benches = []
        st = h.mgr.status() or {}
        if st.get("running") and st.get("model"):
            meta = self._find_model(str(st["model"])) or {}
            prof = (h.read_json(h.launch_profiles_path, {}) or {}).get(st["model"]) or {}
            blocks = int(meta.get("blocks") or 0)
            cfg = {**prof, "preset": st.get("preset") or prof.get("preset"), "ctx": st.get("ctx") or prof.get("ctx")}
            tok = next((b.get("tok_s") or b.get("gen_tps") for b in benches if b.get("model_path") == st["model"]), None)
            name = meta.get("name") or plain.model_label(st["model"])
            act = {"engine": "llama", "model": st["model"], "name": name, "ready": bool(st.get("ready", True)),
                   "ctx": cfg.get("ctx"), "tok_s": tok, "placement": plain.placement(cfg, blocks)[0],
                   "settings": plain.explain_config(cfg, blocks=blocks),
                   "tuned": any(b.get("engine") == "llama" and b.get("model_key") == name
                                for b in (self.store.memory_summary(limit=200).get("best") or []))}
            if meta:
                try:
                    room = lambda **kw: h.estimate_vram(meta, **{**dict(
                        ctx=int(cfg.get("ctx") or 8192), ngl=99, ctk=cfg.get("ctk") or "f16", ctv=cfg.get("ctv") or "f16",
                        parallel=int(cfg.get("parallel") or 1), preset="dense-gpu", ncmoe=0, vit=vit), **kw})
                    act["could_fit"] = room()["status"] == "fit"
                    if act["placement"].startswith("Fully"):
                        ctx, native = int(cfg.get("ctx") or 0), int(meta.get("ctx_len") or 0)
                        while ctx and ctx * 2 <= min(native, 131072) and room(ctx=ctx * 2)["status"] == "fit":
                            ctx *= 2
                        act["ctx_room"] = ctx
                except Exception:
                    pass                     # advice only: a failed estimate just drops the tip
            env["active"] = act
        elif env["running"] and env["running"][0]["engine"] == "avalon":
            av = h.smgr.status() or {}
            prof = str(av.get("profile") or "")
            cfg = {**((h.avalon_profiles.get(prof) or {}).get("defaults") or {}),
                   **{k: v for k, v in ((h.cfg.get("avalon_tune") or {}).get(prof) or {}).items() if v not in (None, "")}}
            tgt = h.avalon_target() or {}
            if cfg.get("ctx") and tgt.get("ctx_len"):
                cfg["ctx"] = min(int(cfg["ctx"]), int(tgt["ctx_len"]))
            if not tgt.get("draft"):
                cfg["draft_n"] = 0
            env["active"] = {"engine": "avalon", "model": av.get("model_path") or "", "name": av.get("model") or "Avalon",
                             "ready": av.get("state", "ready") == "ready", "settings": plain.explain_config(cfg, engine="avalon"),
                             "tok_s": next((b.get("tok_s") for b in benches if b.get("source") == "avalon"), None)}
        elif env["running"] and env["running"][0]["engine"] == "keyhole":
            k = h.keyhole_mgr.status() or {}
            env["active"] = {"engine": "keyhole", "model": k.get("model_path") or "", "name": k.get("model") or "Keyhole", "ready": k.get("state") == "ready",
                             "settings": plain.explain_config({"ctx": k.get("ctx"), "draft": k.get("draft")}, engine="keyhole"),
                             "tok_s": next((b.get("tok_s") for b in benches if b.get("source") == "keyhole"), None)}
        elif env["running"]:
            e = env["running"][0]
            env["active"] = {"engine": e["engine"], "model": e.get("model") or "", "name": e.get("model") or e["engine"], "ready": True,
                             "tok_s": next((b.get("tok_s") for b in benches if b.get("source") == e["engine"]), None)}
        le = st.get("last_exit") or {}
        if le and le.get("rc") not in (0, None, -2, -15):
            tail = "\n".join(str(x) for x in le.get("tail") or [])
            env["last_exit"] = {"name": plain.model_label(le.get("model") or "") or "The last model",
                                "pattern_id": next((e["id"] for e in ERROR_PATTERNS if e["regex"].search(tail)), "")}
        return env

    def _setup_reply(self, use: str) -> tuple[str, list[dict[str, Any]]]:
        """What to run on this computer, from the same plan the Home page shows."""
        home = {"label": "Open quick setup", "type": "open_tab", "tab": "home"}
        if not self.host.setup_plan_fn:
            return "Open the Home page: it picks a model for this computer and sets it up.", [home]
        pl = self.host.setup_plan_fn(use)
        pick = pl.get("pick")
        head = f"**Your computer:** {pl['machine']['sentence']}."
        if not pick:
            return f"{head}\n\n{pl.get('note') or 'I could not find a model that fits this computer.'}", [home]
        lines = [head, f"**For {pl['use_label'].lower()} I would run {pick['name']}.** {pick['why']}"]
        lines.append(f"- {pick['fit_text']}\n- " + ("You already have it" if pick.get("local") else f"Download: {pick['size_gb']:.1f} GB"))
        if pick.get("path"):
            self._focus_model = pick["path"]       # "start it" then means this one
        alts = [a["name"] for a in pl.get("alternatives") or []]
        if alts:
            lines.append("Other good choices: " + ", ".join(alts[:3]) + ".")
        lines.append("Quick setup installs what is missing, downloads the model, tunes it and starts it. Nothing happens until you press the button there.")
        return "\n\n".join(lines), [home]

    _SETUP_RE = re.compile(
        r"\bset (me|it all|this|everything) up\b|\bget(ting)? (me )?started\b|\bwhere do i (start|begin)\b|\bfirst time\b|"
        r"\b(what|which)\b.*\b(run|use|download|install|pick|choose|handle)\b.*\b(pc|computer|machine|mac|laptop|gpu|hardware|card)\b|"
        r"\bwhat can (my|this)( \w+)? (pc|computer|machine|mac|laptop|gpu|hardware|card) (run|handle|do)\b|"
        r"\bbest (local )?(model|setup|ai)s? for (my|this)\b.*\b(pc|computer|machine|mac|laptop|gpu|hardware|card|setup)\b")
    # About models in general, not this computer: a connected LLM can weigh the ones already here.
    _PICK_RE = re.compile(r"\b(what|which)( \w+){0,3} (should i|can i|do i)\b.*\b(run|use|download|install|pick|choose)\b")
    _CHECK_RE = re.compile(
        r"\bcheck ?up\b|\bcheck my (setup|system|computer|pc|machine|config(uration)?)\b|\bhealth check\b|"
        r"\bis (everything|my setup|it all) (ok(ay)?|fine|working|good|right)\b|\banything wrong\b|"
        r"\b(why|so) .{0,30}\bslow\b|\b(it|this|model|chat|replies?|answers?)( is| are|'s)? (so |too |very |really )?(slow|sluggish|laggy)\b|"
        r"\bmake (it|this) (go |run )?(faster|quicker)\b|\bspeed (it|this) up\b")

    def _beginner_reply(self, msg: str, engine: str, model: str) -> dict[str, Any] | None:
        """Questions people ask before they know any of the terms. Answered from facts about this
        computer, with or without an LLM."""
        low = msg.lower()
        if (self._SETUP_RE.search(low) or (self._PICK_RE.search(low) and not self.llm_status().get("available"))) \
                and not self._models_named_in(msg):
            use = next((u for u, ks in (("coding", ("cod", "program")), ("docs", ("document", "long", "book", "pdf")),
                                        ("vision", ("image", "photo", "picture", "vision", "screenshot")), ("speed", ("fast", "quick")))
                        if any(k in low for k in ks)), "chat")
            return self.execute_action("recommend_setup", {"use": use}, engine=engine, model=model)
        if self._CHECK_RE.search(low):
            return self.execute_action("checkup", {}, engine=engine, model=model)
        if re.search(r"\b(what (happened|did you (do|change|find))|explain|result)\b.*\b(tune|tuning|auto-?tune)\b", low):
            return self.execute_action("last_tune_report", {}, engine=engine, model=model)
        if re.match(r"^\s*(what('s| is| are| does)|explain|define|meaning of)\b", low) and len(low.split()) <= 9 \
                and not re.search(r"\b(my|running|loaded|best|status|this|you|your)\b", low):
            d = plain.define(low)
            if d:
                return {"reply": d, "actions": []}
        return None

    def _format_hf_recommendations(
        self,
        rec_data: dict[str, Any],
        *,
        auto_pull: bool = False,
    ) -> tuple[str, list[dict[str, Any]]]:
        hb = rec_data.get("hardware_budget") or {}
        recs = rec_data.get("recommendations") or []
        gpu_name = hb.get("gpu_name") or "GPU"
        total_mb = hb.get("gpu_total_mb") or 0
        used_mb = hb.get("gpu_used_mb") or 0
        res_mb = hb.get("vram_reserve_mb") or 512
        usable_mb = hb.get("usable_vram_mb") or 0
        ram_mb = hb.get("avail_ram_mb") or 0
        empty_gpu = hb.get("assume_empty_gpu", True)

        mode_note = (
            f"assuming empty GPU (ignoring {used_mb} MB currently used)"
            if empty_gpu
            else f"using currently free VRAM only ({used_mb} MB currently used)"
        )
        header = (
            f"**HF Quant Calculator ({rec_data.get('goal', 'balanced')})** for `{rec_data.get('query', '')}`\n"
            f"Budget: {gpu_name} · {total_mb} MB total − {res_mb} MB reserve = **{usable_mb} MB usable VRAM** "
            f"({mode_note}) · {round(ram_mb / 1024.0, 1)} GB free RAM"
        )
        actions: list[dict[str, Any]] = []
        if not recs:
            msg = (
                header
                + "\n\nNo fitting GGUF quants were found for that query within your VRAM+RAM budget. "
                "Try a broader model name (e.g. `Qwen3-32B`, `unsloth/Qwen3-30B-A3B-GGUF`) or switch goal to `low_vram`."
            )
            actions.append({"label": "Open Quant Calculator", "type": "open_template", "action_id": "hf_quant_empty_gpu"})
            return msg, actions

        lines = []
        for idx, r in enumerate(recs[:5], 1):
            ram_part = f" + {r['ram_est_mb']} MB RAM experts" if r.get("ram_est_mb") else ""
            extras = []
            if r.get("mmproj"):
                extras.append("+mmproj")
            if r.get("draft"):
                extras.append("+draft")
            extra_str = (" " + " ".join(extras)) if extras else ""
            lines.append(
                f"{idx}. `{r['repo']}` · **{r['quant']}** ({r['size_gb']} GB) — {r['fit_label']} "
                f"(~{r['gpu_est_mb']} MB GPU{ram_part}){extra_str}"
            )

        body = header + "\n\n" + "\n".join(lines)

        if auto_pull and self.host.hf_pull_fn:
            top = recs[0]
            try:
                pulled = self.host.hf_pull_fn(top["repo"], top["pull_files"], top.get("pull_sizes") or {})
                started = (pulled or {}).get("started") or top["pull_files"]
                body += f"\n\nQueued download for **{top['repo']} ({top['quant']})**: {len(started)} file(s)."
                actions.append({"label": "View Downloads", "type": "open_tab", "tab": "models"})
            except Exception as e:
                body += f"\n\nAuto-pull failed: {e}"
                actions.append({
                    "label": f"Retry Pull #{1}: {top['quant']} ({top['size_gb']} GB)",
                    "type": "hf_pull",
                    "repo": top["repo"],
                    "files": top["pull_files"],
                    "sizes": top.get("pull_sizes") or {},
                })
        else:
            for idx, r in enumerate(recs[:3], 1):
                actions.append({
                    "label": f"Queue Pull #{idx}: {r['quant']} ({r['size_gb']} GB)",
                    "type": "hf_pull",
                    "repo": r["repo"],
                    "files": r["pull_files"],
                    "sizes": r.get("pull_sizes") or {},
                })

        if empty_gpu and used_mb > 1024:
            actions.append({"label": "Stop All Engines (Free GPU)", "type": "killswitch"})
        self._last_context = {
            "kind": "hf_quant",
            "query": rec_data.get("query") or "",
            "goal": rec_data.get("goal") or "balanced",
            "assume_empty_gpu": bool(empty_gpu),
            "hardware_budget": hb,
            "recommendations": recs[:10],
            "last_actions": actions,
            "last_reply": body,
        }
        return body, actions

    def execute_action(
        self,
        action_id: str,
        params: dict[str, Any] | None = None,
        engine: str = "llama",
        model: str = "",
    ) -> dict[str, Any]:
        """Deterministically execute a structured action template from the Agent Chat Action Menu."""
        p = dict(params or {})
        eng = (p.get("engine") or engine or "llama").strip().lower()
        mod = (p.get("model") or model or "").strip()
        actions: list[dict[str, Any]] = []
        reply = ""

        if action_id == "checkup":
            env = self.environment()
            found = plain.checkup(env)
            reply = plain.checkup_text(env, found)
            actions.extend(f["action"] for f in found if f.get("action"))

        elif action_id == "recommend_setup":
            reply, actions = self._setup_reply(str(p.get("use") or "chat"))

        elif action_id == "last_tune_report":
            sess = self.tune_status().get("session")
            if not sess:
                reply = "I have not tuned anything since the panel started. Auto-tune tests a few settings, keeps the best and explains the result."
                actions.append({"label": "Auto-tune for me", "type": "open_template", "action_id": "start_autotune"})
            elif sess.get("report"):
                reply = plain.report_text(sess["report"])
                if sess["report"].get("undo_checkpoint"):
                    actions.append({"label": "Undo", "type": "restore_checkpoint", "checkpoint_id": sess["report"]["undo_checkpoint"], "engine": sess.get("engine")})
            else:
                reply = sess.get("progress") or "Auto-tune is running."

        elif action_id in ("hf_quant_empty_gpu", "hf_quant_free_vram"):
            query = str(p.get("query") or "").strip()
            goal = str(p.get("goal") or ("low_vram" if action_id == "hf_quant_free_vram" else "balanced"))
            default_empty = action_id == "hf_quant_empty_gpu"
            assume_empty = bool(p.get("assume_empty_gpu", default_empty))
            auto_pull = bool(p.get("auto_pull", False))
            if not query:
                vit = self.host.vitals(refresh=False)
                gpu = vit.get("gpu") or {}
                total_mb = round(self._device_mb(vit)[0])
                res_mb = round(float(self.host.cfg.get("vram_reserve_mb") or 512))
                usable = max(512, total_mb - res_mb)
                reply = (
                    f"Specify a model name or Hugging Face repo to calculate the best quant.\n"
                    f"Assuming an empty GPU ({gpu.get('name') or 'GPU'}), you have **{usable} MB usable VRAM** "
                    f"({total_mb} MB total − {res_mb} MB reserve)."
                )
                actions.append({"label": "Open Quant Calculator", "type": "open_template", "action_id": action_id})
            else:
                try:
                    rec_data = self.recommend_hf(query=query, goal=goal, assume_empty_gpu=assume_empty)
                    reply, actions = self._format_hf_recommendations(rec_data, auto_pull=auto_pull)
                except Exception as e:
                    reply = f"HF quant calculation failed for `{query}`: {e}"

        elif action_id == "downloads_status":
            if self.host.downloads_fn:
                dls = self.host.downloads_fn() or []
                if not dls:
                    reply = "No active or recent Hugging Face downloads."
                else:
                    lines = []
                    for d in dls[:8]:
                        pct = f" ({round(100 * d['done'] / d['total'])}%)" if d.get("total") else ""
                        lines.append(f"- `{d.get('file') or d.get('id')}` — **{d.get('status')}**{pct}")
                    reply = "**Hugging Face Downloads**\n" + "\n".join(lines)
                actions.append({"label": "Open Downloads Tab", "type": "open_tab", "tab": "hf"})
            else:
                reply = "Download status is not available in this panel."

        elif action_id == "optimize_engine":
            goal = str(p.get("goal") or "balanced")
            notes = str(p.get("notes") or "")
            goal, constraints = self._parse_prompt_constraints(notes, goal, {})
            try:
                rec = self.advise(engine=eng, goal=goal, model=mod, constraints=constraints, user_prompt=notes, use_llm=True)
                reply = plain.advice_text(rec, self._blocks_of(rec.get("config") or {}))
                if rec.get("notes"):
                    reply += "\n\n**Technical details**\n" + "\n".join(f"- {n}" for n in rec["notes"][:6])
                if rec.get("llm_analysis"):
                    reply += "\n\n" + rec["llm_analysis"]
                actions.append({"label": f"Apply & Launch ({eng})", "type": "apply", "engine": eng, "goal": rec["goal"], "config": rec["config"]})
                actions.append({"label": f"Start Auto-Tune ({rec['goal']})", "type": "start_tune", "engine": eng, "goal": rec["goal"], "model": rec.get("model_path") or mod})
            except Exception as e:
                reply = f"Could not optimize {eng}: {e}"

        elif action_id == "start_autotune":
            goal = str(p.get("goal") or "fastest")
            max_trials = int(p.get("max_trials") or 5)
            try:
                st = self.start_tune(engine=eng, goal=goal, model=mod, max_trials=max_trials)
                sess = st.get("session") or {}
                gname, gwhat = plain.GOALS_PLAIN.get(sess.get("goal") or goal, (goal, ""))
                reply = (
                    f"**Auto-tune started** for `{sess.get('model_key') or eng}`. Goal: {gname.lower()} ({gwhat}).\n"
                    f"I will test {sess.get('max_trials') or max_trials} options, keep the best one and tell you what changed. "
                    f"The model restarts for each option, so it can't be used meanwhile. "
                    f"Your current settings are saved (checkpoint `{sess.get('checkpoint_id', '')}`)."
                )
                actions.append({"label": "Watch progress", "type": "open_tab", "tab": "agent"})
                actions.append({"label": "Stop and put my settings back", "type": "stop_tune", "rollback": True})
            except Exception as e:
                reply = f"Could not start auto-tune on {eng}: {e}"

        elif action_id == "stop_autotune":
            rb = bool(p.get("rollback", False))
            st = self.stop_tune(rollback=rb)
            back = st.get("rollback") or {}
            reply = ("Stopping. The current test has to finish first, then your settings are put back." if st.get("pending")
                     else "Stopped, and your earlier settings are back." if back.get("ok")
                     else f"Stopped, but putting your settings back failed: {back.get('error')}" if back.get("error")
                     else "No auto-tune is running.")

        elif action_id == "route_workload":
            task = str(p.get("task") or "coding")
            do_apply = bool(p.get("apply", False))
            do_sync = bool(p.get("sync_agents", False))
            try:
                r = self.route_workload(task=task, apply=do_apply, sync_agents=do_sync)
                w, adv = r["selected"], r["advice"]
                alts = ", ".join(f"`{a['model_key']}`" for a in r.get("alternatives") or [])
                reply = (
                    f"**Best of your models for {r['task'].replace('_', ' ')}:** `{w['model_key']}` on {w['engine']}\n"
                    + "\n".join(f"- {x}" for x in w.get("reasons") or [])
                    + (f"\n- Runners-up: {alts}" if alts else "") + "\n\n"
                    + (f"It is starting now (checkpoint `{r['applied'].get('checkpoint_id', '')}`)." if r.get("applied") else "Nothing has changed yet.")
                )
                if not do_apply and adv.get("config"):
                    actions.append({"label": "Start this model", "type": "apply", "engine": w["engine"], "goal": r["goal"], "config": adv["config"]})
                actions.append({"label": "Register in Coding Agents", "type": "sync_agents", "source": "auto"})
            except Exception as e:
                reply = f"Workload routing failed: {e}"

        elif action_id == "tune_speculation":
            apply_best = bool(p.get("apply_best", True))
            try:
                r = self.tune_speculation(model=mod, apply_best=apply_best)
                trials = r.get("trials") or []
                lines = [
                    f"- {t['label']}: {t['tok_s']} tok/s ({'+' if t.get('speedup_pct', 0) >= 0 else ''}{t.get('speedup_pct', 0)}%)"
                    if t.get("ok") else f"- {t['label']}: failed ({t.get('error', '')})"
                    for t in trials
                ]
                reply = f"**Speculative Decoding Tuner**\n{r.get('verdict', '')}\n" + "\n".join(lines)
            except Exception as e:
                reply = f"Speculative decoding tuner failed: {e}"

        elif action_id == "system_status":
            vit = self.host.vitals(refresh=False)
            gpu = vit.get("gpu") or {}
            mem = vit.get("mem") or {}
            cpu = vit.get("cpu") or {}
            engines = self._active_engines_summary()
            eng_lines = [
                f"- **{e['engine']}**: {'RUNNING' if e['running'] else 'stopped'}"
                + (f" (`{e['model']}` on :{e['port']})" if e["running"] and e.get("port") else (f" (`{e['model']}`)" if e["running"] and e.get("model") else ""))
                for e in engines
            ]
            total_mb = round(float(gpu.get("total_mb") or 0))
            used_mb = round(float(gpu.get("used_mb") or 0))
            free_mb = max(0, total_mb - used_mb)
            reply = (
                f"**Hardware & Engine Status**\n"
                f"- GPU: {gpu.get('name') or 'Unknown'} · {used_mb} / {total_mb} MB VRAM ({free_mb} MB free) · {gpu.get('temp', '?')}°C · {gpu.get('util', '?')}% util\n"
                f"- RAM: {round(float(mem.get('used_gb') or 0), 1)} / {round(float(mem.get('total_gb') or 0), 1)} GB\n"
                f"- CPU: {cpu.get('cores', '?')} cores · {cpu.get('percent', '?')}%\n\n"
                f"**Engines**\n" + "\n".join(eng_lines)
            )
            running = [e for e in engines if e["running"]]
            for e in running:
                actions.append({"label": f"Stop {e['engine']}", "type": "stop_engine", "engine": e["engine"]})
            if running:
                actions.append({"label": "Run Short Benchmark", "type": "benchmark", "prompt_key": "short", "max_tokens": 128})
                actions.append({"label": "Register in Coding Agents", "type": "sync_agents", "source": "auto"})
            actions.append({"label": "Calculate Best Quant (Empty GPU)", "type": "open_template", "action_id": "hf_quant_empty_gpu"})

        elif action_id == "run_benchmark":
            pk = str(p.get("prompt_key") or "short")
            mt = int(p.get("max_tokens") or 128)
            try:
                res = self.host.benchmark_run(pk, mt)
                gen = res.get("gen_tps") or res.get("tok_s") or res.get("tokens_per_second") or 0
                pp = res.get("prompt_tps") or res.get("prefill_tps") or 0
                reply = f"**Benchmark complete (`{pk}`, {mt} tok)**\n- Generation: **{round(float(gen), 2)} tok/s**" + (f"\n- Prefill: **{round(float(pp), 2)} tok/s**" if pp else "")
                actions.append({"label": "Open llama.cpp Tab (benchmarks)", "type": "open_tab", "tab": "server"})
            except Exception as e:
                reply = f"Benchmark failed (make sure an engine is running first): {e}"

        elif action_id == "stop_engine":
            try:
                if eng == "llama":
                    self.host.mgr.stop()
                elif eng == "avalon":
                    self.host.smgr.stop()
                elif eng == "strata":
                    self.host.strata_stop()
                elif eng == "maya" and self.host.maya_mgr:
                    self.host.maya_mgr.stop()
                elif eng == "keyhole" and self.host.keyhole_mgr:
                    self.host.keyhole_mgr.stop()
                else:
                    raise ValueError(f"Unknown or unavailable engine: {eng}")
                reply = f"Stopped **{eng}** engine."
            except Exception as e:
                reply = f"Failed to stop {eng}: {e}"

        elif action_id == "stop_all_engines":
            res = self.emergency_killswitch(lockout=False)   # user action, not a thermal event
            stopped = res.get("stopped") or []
            reply = (
                f"**Stopped all running engines** ({', '.join(stopped) if stopped else 'none were running'}).\n"
                f"Safety checkpoint `{res.get('checkpoint_id', '')}` saved. GPU VRAM is now free."
            )
            if res.get("checkpoint_id"):
                actions.append({"label": f"Restore checkpoint ({res['checkpoint_id']})", "type": "restore_checkpoint", "checkpoint_id": res["checkpoint_id"]})
            actions.append({"label": "Calculate Best Quant (Empty GPU)", "type": "open_template", "action_id": "hf_quant_empty_gpu"})

        elif action_id == "strata_doctor":
            if self.host.strata_doctor_fn:
                try:
                    d = self.host.strata_doctor_fn() or {}
                    out = d.get("output") or d.get("detail") or json.dumps(d)
                    reply = f"**Strata Doctor**\n{str(out)[:1400]}"
                except Exception as e:
                    reply = f"Strata doctor failed: {e}"
            else:
                reply = "Strata doctor is not available in this panel."

        elif action_id == "diagnose_engine":
            diag = self.diagnose_failure(engine=eng, last_config=self._last_known_config(eng), use_llm=True)
            pd = diag["plain"]
            reply = f"**{pd['what']}.** {pd['todo']}.\n\nTechnical: {diag['title']} ({eng}). {diag['cause']}"
            ml = str(diag.get("matched_line") or "").replace("\n", " ").strip()[:200]
            if ml:
                reply += f"\n\n`{ml}`"
            if diag.get("remediation_steps"):
                reply += "\n\nProposed fix:\n" + "\n".join(f"- {s}" for s in diag["remediation_steps"])
                actions.append({"label": f"Fix & Relaunch ({eng})", "type": "apply", "engine": eng, "config": diag["fix_config"]})
            if diag.get("llm_diagnosis"):
                reply += "\n\n" + diag["llm_diagnosis"]

        elif action_id == "heal_engine":
            res = self.heal_failure(engine=eng, last_config=self._last_known_config(eng))
            diag = res.get("diagnosis") or {}
            reply = f"**Auto-Heal ({eng})**: {diag.get('title', 'Completed')}\n"
            if res.get("ok"):
                fixed = (res.get("applied") or {}).get("config") or {}
                what = f" `{Path(str(fixed['model'])).stem}`" if fixed.get("model") else ""
                reply += (f"Relaunched{what} with this fix (checkpoint `{(res.get('applied') or {}).get('checkpoint_id', '')}` "
                          "holds the previous settings):\n" + "\n".join(f"- {s}" for s in diag.get("remediation_steps") or []))
            else:
                reply += res.get("error") or diag.get("cause") or "No automatic fix was required."

        elif action_id == "thermal_status":
            if self.host.thermal_status_fn:
                st = self.host.thermal_status_fn() or {}
                reply = (
                    f"**Thermal Guard**: `{st.get('state', 'unknown')}` · enabled={st.get('enabled', False)} · "
                    f"auto_act={st.get('auto_act', False)} · eff_temp={st.get('eff_temp_c', '?')}°C"
                )
            else:
                vit = self.host.vitals(refresh=False)
                gpu = vit.get("gpu") or {}
                reply = f"**GPU Thermals**: {gpu.get('temp', '?')}°C · {gpu.get('util', '?')}% util"
            actions.append({"label": "Evaluate Thermals Now", "type": "thermal_evaluate"})
            actions.append({"label": "Downshift Active Engine", "type": "downshift"})
            actions.append({"label": "Emergency Stop All", "type": "killswitch"})

        elif action_id == "thermal_downshift":
            res = self.downshift_active_engine()
            reply = f"**Thermal Downshift**: {res.get('detail', 'Done')}"

        elif action_id == "checkpoints_list":
            cps = self.store.list_checkpoints(limit=6)
            if not cps:
                reply = "No checkpoints saved yet. One is created automatically before Apply or Auto-Tune."
            else:
                lines = [f"- `{c['id']}` · {c['label']} ({c['engine']})" for c in cps]
                reply = "**Recent Checkpoints**\n" + "\n".join(lines)
                for c in cps[:2]:
                    actions.append({"label": f"Restore {c['id']} ({c['engine']})", "type": "restore_checkpoint", "checkpoint_id": c["id"]})
            actions.append({"label": f"Create Checkpoint ({eng})", "type": "create_checkpoint", "engine": eng})

        elif action_id == "checkpoint_create":
            lbl = str(p.get("label") or f"Chat checkpoint ({eng})")
            cp = self.capture_checkpoint(engine=eng, label=lbl, reason="manual_chat")
            reply = f"Created checkpoint `{cp['id']}` for **{eng}**: {cp['label']}."
            actions.append({"label": f"Restore {cp['id']}", "type": "restore_checkpoint", "checkpoint_id": cp["id"]})

        elif action_id == "list_models":
            scan = self.host.scan_models() or {}
            models = scan.get("models") or []
            if not models:
                reply = "No local GGUF models found. Use **Calculate & Pull Best Quant** to download one from Hugging Face."
                actions.append({"label": "Calculate & Pull Best Quant", "type": "open_template", "action_id": "hf_quant_empty_gpu"})
            else:
                lines = []
                for m in models[:12]:
                    sz = round(float(m.get("size") or 0) / (1024**3), 2)
                    tag = "MoE" if m.get("moe") else "Dense"
                    lines.append(f"- `{m.get('name')}` · {m.get('quant') or '?'} · {sz} GB · {tag}")
                reply = f"**Local Models ({len(models)} total)**\n" + "\n".join(lines)
                top_m = models[0]
                actions.append({"label": f"Optimize {top_m.get('name', 'top model')[:24]}", "type": "send_chat", "message": f"Optimize llama.cpp for {top_m.get('name', '')}"})
                actions.append({"label": "Open Models Tab", "type": "open_tab", "tab": "models"})

        elif action_id == "presets_list":
            presets = self.store.list_presets()
            if not presets:
                reply = "No optimization presets saved."
            else:
                lines = [f"- **{pr['name']}** ({pr['engine']} · {pr['goal']})" for pr in presets[:10]]
                reply = "**Optimization Presets**\n" + "\n".join(lines)
                for pr in presets[:3]:
                    actions.append({"label": f"Apply {pr['name'][:22]}", "type": "apply", "engine": pr["engine"], "goal": pr["goal"], "config": pr["config"]})

        elif action_id == "sync_coding_agents":
            src = str(p.get("source") or "auto")
            if self.host.sync_agents_fn and self.host.coding_agents_list:
                ags = self.host.coding_agents_list()
                try:
                    res = self.host.sync_agents_fn(ags, src)
                    ok_cnt = sum(1 for v in (res.get("results") or {}).values() if isinstance(v, dict) and v.get("ok"))
                    reply = f"**Synced {ok_cnt}/{len(ags)} coding agents** (source: `{src}`)."
                except Exception as e:
                    reply = f"Coding-agent sync failed (is an engine running?): {e}"
            else:
                reply = "Coding-agent sync is not available in this panel."

        elif action_id == "agent_memory":
            mem = self.store.memory_summary(limit=8)
            best = mem.get("best") or []
            if not best:
                reply = "No benchmarked experience records saved yet. Run Active Auto-Tune to populate memory."
            else:
                lines = [f"- `{b.get('model_key')}` ({b.get('engine')} · {b.get('goal')}): **{b.get('tok_s', 0)} tok/s**" for b in best[:6]]
                reply = f"**Agent Experience Memory ({mem.get('total_records', 0)} records)**\n" + "\n".join(lines)

        else:
            reply = f"Unknown action template `{action_id}`."

        # Persist structured context for immediate follow-up messages (both deterministic & LLM)
        if action_id not in ("hf_quant_empty_gpu", "hf_quant_free_vram") or not self._last_context.get("recommendations"):
            ctx_update: dict[str, Any] = {
                "kind": action_id,
                "action_id": action_id,
                "engine": eng,
                "model": mod,
                "params": p,
                "last_actions": actions,
                "last_reply": reply,
            }
            if action_id == "system_status":
                ctx_update["engines"] = self._active_engines_summary()
            self._last_context = ctx_update
        else:
            self._last_context["action_id"] = action_id
            self._last_context["last_actions"] = actions
            self._last_context["last_reply"] = reply

        return {"reply": reply, "actions": actions, "action_id": action_id, "llm": self.llm_status()}

    def _build_llm_history(self, limit: int = 8) -> list[dict[str, str]]:
        """Convert recent sidebar turns (including action menu executions) into multi-turn LLM messages."""
        msgs: list[dict[str, str]] = []
        for entry in self._chat_history[-limit:]:
            u = (entry.get("user") or "").strip()
            a = (entry.get("reply") or "").strip()
            if u:
                msgs.append({"role": "user", "content": u[:1200]})
            if a:
                msgs.append({"role": "assistant", "content": a[:2400]})
        return msgs

    def _llm_chat_with_context(self, msg: str) -> str | None:
        """Call the configured LLM with full multi-turn conversation history + live hardware/app context."""
        vit = self.host.vitals(refresh=False)
        mem = self.store.memory_summary(limit=5)
        engines_st = self._active_engines_summary()
        try:
            env = self.environment()
            checks = {"computer": plain.machine_sentence(env["machine"]), "running_model": env["active"],
                      "findings": [{k: f[k] for k in ("level", "title", "detail")} for f in plain.checkup(env)]}
        except Exception:
            checks = {}
        local_models = [
            {
                "name": m.get("name"),
                "quant": m.get("quant"),
                "size_gb": round(float(m.get("size") or 0) / (1024**3), 2),
                "moe": bool(m.get("moe")),
            }
            for m in ((self.host.scan_models() or {}).get("models") or [])[:10]
        ]
        caps_summary = [f"{a['id']}: {a['label']}" for a in AGENT_ACTION_TEMPLATES]
        last_ctx_summary: dict[str, Any] = {}
        if self._last_context:
            last_ctx_summary = {
                k: v for k, v in self._last_context.items()
                if k not in ("last_reply", "last_actions")
            }
            if "recommendations" in last_ctx_summary:
                last_ctx_summary["recommendations"] = [
                    {
                        "rank": i + 1,
                        "repo": r.get("repo"),
                        "quant": r.get("quant"),
                        "size_gb": r.get("size_gb"),
                        "fit_label": r.get("fit_label"),
                        "gpu_est_mb": r.get("gpu_est_mb"),
                        "kv_headroom_mb": r.get("kv_headroom_mb"),
                        "ram_est_mb": r.get("ram_est_mb"),
                        "pull_files": r.get("pull_files"),
                    }
                    for i, r in enumerate((last_ctx_summary.get("recommendations") or [])[:6])
                ]
        system_prompt = (
            "You cannot change, apply or queue settings yourself: never describe a change as pending, applied or "
            "dropped. Only the app's own proposal (shown with its button) is pending, and the user changes it by "
            "stating a new value. "
            "You are the Inference Console Agent assistant in an ongoing multi-turn conversation. "
            "ALWAYS use the prior conversation history and the structured last_action_context below to understand "
            "follow-up references like '#1', '#2', 'for each', 'that one', 'it', 'why', 'what context window', etc. "
            "You support every app workflow: calculating and pulling Hugging Face GGUF quants (empty GPU or free VRAM), "
            "optimizing/auto-tuning llama.cpp, Avalon, Strata, and Maya, diagnosing crashes, benchmarking, "
            "workload routing, speculative decoding, thermal guard, checkpoints, and coding-agent sync. "
            "Be concise, technical, and grounded in the live state. You cannot run actions yourself: never "
            "say you started, stopped or changed anything. To make a change, tell the user what to type "
            "(for example 'restart it with 16k context', 'optimize <model> for fastest', 'stop llama') "
            "or which button to use; those requests are confirmed before anything runs. "
            "The reader may be new to local AI: answer in the first sentence, in everyday words, explain a technical "
            "term the first time you use it, and end with the one next step that matters most. The checkup below is "
            "measured on this computer: prefer it over general knowledge.\n\n"
            f"Checkup: {json.dumps(checks)}\n"
            f"UI context: {json.dumps({**self._ui_ctx, 'model_under_discussion': self._focus_model})}\n"
            f"Live Hardware: {json.dumps(vit)}\n"
            f"Engines: {json.dumps(engines_st)}\n"
            f"Local models: {json.dumps(local_models)}\n"
            f"Last action context: {json.dumps(last_ctx_summary)}\n"
            f"Available app actions: {json.dumps(caps_summary)}\n"
            f"Memory summary: {json.dumps(mem['best'][:3])}"
        )
        return self._llm_complete(
            system_prompt,
            msg,
            max_tokens=2048,
            history=self._build_llm_history(limit=8),
        )

    def _try_contextual_followup(self, msg: str, engine: str, model: str) -> dict[str, Any] | None:
        """Resolve follow-ups that refer directly to the immediately preceding action or reply."""
        if not self._chat_history and not self._last_context:
            return None
        low = msg.lower().strip()
        ctx = self._last_context or {}

        # A. Follow-up on previous HF Quant recommendations
        recs = ctx.get("recommendations") or []
        if ctx.get("kind") == "hf_quant" and recs:
            # A1. Direct pull/download selection ("pull #1", "download the second one", "pull Q4_K_M", "pull it", "yes")
            pull_verb = bool(re.search(r"\b(pull|download|queue|grab|fetch|get|yes|do it|go ahead)\b", low))
            idx_match = re.search(r"(?:#\s*(\d+)|\b(?:option|choice|number|no\.?)\s*(\d+)\b|\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)\b)", low)
            quant_match = re.search(r"\b(IQ\d_[A-Z]+|Q\d_K_[SML]|Q\d_K|Q\d_0|Q\d_1|F16|BF16)\b", msg, re.I)
            pronoun_ref = bool(re.search(r"\b(it|that|that one|top one|best one|recommended one|yes|do it|go ahead)\b", low))
            # Guard against analytical questions like "why did you pull #1" or "will #1 fit?"
            is_question = low.endswith("?") or bool(re.match(r"^(why|how|what|which|will|would|could|should|is|are|can you explain|explain|compare)\b", low))

            if pull_verb and not is_question and (idx_match or quant_match or pronoun_ref):
                chosen = None
                if idx_match:
                    ord_map = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}
                    raw_i = idx_match.group(1) or idx_match.group(2)
                    i_val = int(raw_i) if raw_i else ord_map.get((idx_match.group(3) or "").lower(), 1)
                    if 1 <= i_val <= len(recs):
                        chosen = recs[i_val - 1]
                elif quant_match:
                    ql = quant_match.group(1).upper()
                    chosen = next((r for r in recs if (r.get("quant") or "").upper() == ql), None)
                else:
                    chosen = recs[0]

                if chosen:
                    if self.host.hf_pull_fn:
                        try:
                            pulled = self.host.hf_pull_fn(chosen["repo"], chosen["pull_files"], chosen.get("pull_sizes") or {})
                            started = (pulled or {}).get("started") or chosen["pull_files"]
                            return {
                                "reply": (
                                    f"Queued download for **{chosen['repo']} · {chosen['quant']}** "
                                    f"({chosen['size_gb']} GB, {len(started)} file(s))."
                                ),
                                "actions": [{"label": "View Downloads", "type": "open_tab", "tab": "models"}],
                            }
                        except Exception as e:
                            return {
                                "reply": f"Failed to queue pull for `{chosen['repo']}` ({chosen['quant']}): {e}",
                                "actions": [{
                                    "label": f"Retry Pull: {chosen['quant']} ({chosen['size_gb']} GB)",
                                    "type": "hf_pull",
                                    "repo": chosen["repo"],
                                    "files": chosen["pull_files"],
                                    "sizes": chosen.get("pull_sizes") or {},
                                }],
                            }
                    return {
                        "reply": f"Ready to pull **{chosen['repo']} · {chosen['quant']}** ({chosen['size_gb']} GB). Click below to queue the download.",
                        "actions": [{
                            "label": f"Queue Pull: {chosen['quant']} ({chosen['size_gb']} GB)",
                            "type": "hf_pull",
                            "repo": chosen["repo"],
                            "files": chosen["pull_files"],
                            "sizes": chosen.get("pull_sizes") or {},
                        }],
                    }

            # A2. Recalculate previous HF query with updated goal or VRAM assumption
            recalc_goal_kws = ("max context", "max ctx", "longest context", "fastest", "low vram", "balanced", "free vram", "currently free", "empty gpu", "unoccupied")
            if ctx.get("query") and any(k in low for k in recalc_goal_kws) and not is_question:
                new_goal, _ = self._parse_prompt_constraints(msg, ctx.get("goal") or "balanced", {})
                new_empty = ctx.get("assume_empty_gpu", True)
                if any(k in low for k in ("free vram", "currently free", "remaining vram", "alongside")):
                    new_empty = False
                elif any(k in low for k in ("empty gpu", "unoccupied", "nothing else")):
                    new_empty = True
                try:
                    rec_data = self.recommend_hf(query=ctx["query"], goal=new_goal, assume_empty_gpu=new_empty)
                    body, hf_acts = self._format_hf_recommendations(rec_data, auto_pull=False)
                    return {"reply": body, "actions": hf_acts}
                except Exception as e:
                    return {"reply": f"Could not recalculate quants for `{ctx['query']}`: {e}", "actions": []}

        # B. "yes" / "do it" / "fix it" carries out what the previous turn proposed (apply, stop).
        #    A yes that also changes something ("yes, but 16k context") is a new request instead.
        pending = next((a for a in (ctx.get("last_actions") or [])
                        if a.get("type") in ("apply", "stop_engine", "stop_all", "maya_ablate", "maya_think", "maya_live")), None)
        if pending and _AFFIRM_RE.search(low) and not low.endswith("?") \
                and self._explicit_ctx(msg) is None and _thinking_budget_in(msg) is None \
                and not re.search(r"\b(but|instead|except|just|only|already)\b", low):
            try:
                return self._run_pending(pending)
            except Exception as e:
                return {"reply": f"That did not work: {e}", "actions": []}

        if pending and re.match(r"^\s*(no|nope|cancel|don'?t|do not|never ?mind|leave it|keep it|not now)\b", low):
            self._last_context = {"kind": "declined", "last_actions": [], "last_reply": ""}
            return {"reply": "Okay, I left everything as it is.", "actions": []}

        # C. "stop it" without a pending proposal: confirm first, and ask which when several run
        if re.search(r"\b(stop it|unload it|kill it|shut it down)\b", low) and not low.endswith("?"):
            return self._propose_stop(None)

        # D. Analytical / conversational follow-up question -> route to multi-turn LLM with full history!
        # Prevents broad keywords like "context", "recommend", "quant", "error" inside a follow-up question
        # from hijacking the turn and running a fresh unrelated deterministic command.
        is_explicit_new_cmd = (
            any(k in low for k in ("what is running", "what's running", "show status", "list models", "show checkpoints", "show presets"))
            or (
                any(k in low for k in ("quant", "pull", "download", "gguf"))
                and bool(self._extract_hf_query(msg))
                and self._extract_hf_query(msg).lower() != (ctx.get("query") or "").lower()
            )
        )
        followup_question = (
            not is_explicit_new_cmd
            and (
                low.endswith("?")
                or bool(re.match(r"^(what|which|why|how|where|when|would|could|should|will|can|is|are|do|does|tell me|explain|compare|elaborate|estimate)\b", low))
                or bool(re.search(r"\b(for each|each one|each of|of them|for them|of these|for these|that one|those|the first|the second|the third|#1|#2|#3|instead|difference between|above|previous|versus|vs\.?)\b", low))
            )
        )
        if followup_question and self._chat_history:
            llm_reply = self._llm_chat_with_context(msg)
            if llm_reply:
                self._note_focus_from_text(msg if self._models_named_in(msg) else llm_reply)
                # Keep previous turn's actionable buttons handy if relevant
                carry_acts = [a for a in (ctx.get("last_actions") or [])
                              if a.get("type") in ("hf_pull", "apply", "killswitch", "maya_ablate", "maya_think", "maya_live")][:3]
                if ctx.get("pending_summary") and carry_acts:
                    llm_reply += (f"\n\n_Still waiting, unchanged by this answer: {ctx['pending_summary']}. "
                                  "**yes** applies exactly that; to change it, say the new value._")
                return {"reply": llm_reply, "actions": carry_acts}
            # If an external LLM is configured but errored, surface the error clearly rather than misrouting
            st = self.llm_status()
            if st.get("available"):
                lbl = st.get("provider_label") or st.get("provider") or "provider"
                mod = st.get("model") or ""
                err = self._last_llm_error or "empty response"
                return {
                    "reply": f"Configured LLM ({lbl}{f' · `{mod}`' if mod else ''}) failed on follow-up: {err}",
                    "actions": [],
                }
            # Deterministic fallback when user asks about context window for the previous HF quant list
            if ctx.get("kind") == "hf_quant" and recs and any(k in low for k in ("context", "ctx", "kv", "headroom")):
                lines = []
                for idx, r in enumerate(recs[:5], 1):
                    kv_mb = r.get("kv_headroom_mb", 0)
                    # Rough rule of thumb for typical GQA 8-32B models at q8_0 KV (~0.06-0.12 MB/tok)
                    est_k_q8 = max(2, int(kv_mb / 90.0))
                    lines.append(f"{idx}. **{r['quant']}** ({r['size_gb']} GB): ~**{kv_mb} MB** VRAM left for KV cache (~{est_k_q8}k tokens est. at q8_0 KV)")
                carry_acts = [a for a in (ctx.get("last_actions") or []) if a.get("type") == "hf_pull"][:3]
                return {
                    "reply": f"**Estimated KV-Cache Headroom** for `{ctx.get('query', '')}`:\n" + "\n".join(lines),
                    "actions": carry_acts,
                }
        return None

    # ------------------------------------------------------------ chat targeting & confirmations
    def _models_named_in(self, text: str) -> list[dict[str, Any]]:
        """Local models the text names, earliest mention first. A full name wins outright;
        otherwise distinctive tokens (with a digit, or 6+ letters) are matched inside names."""
        models = (self.host.scan_models() or {}).get("models") or []
        low = (text or "").lower()
        if not low or not models:
            return []
        exact = [m for m in models if (m.get("name") or "").lower() and (
            (m.get("name") or "").lower() in low or (m.get("path") or "").lower() in low)]
        if exact:
            return [max(exact, key=lambda m: len(m.get("name") or ""))]
        hits: dict[str, tuple[int, dict[str, Any]]] = {}
        for tm in re.finditer(r"[a-z0-9][a-z0-9._-]{3,}", low):
            tok = tm.group(0).strip("._-")
            if tok in _MODEL_NAME_STOPWORDS or not (any(ch.isdigit() for ch in tok) or len(tok) >= 6):
                continue
            if re.fullmatch(r"[\d.]+k?", tok) or re.fullmatch(r"i?q\d[a-z0-9_]*|b?f16|f32", tok):
                continue   # sizes ("4096", "16k") and quant tags ("q4_k_m") are not names
            for m in models:
                name = (m.get("name") or "").lower()
                if tok in name and m.get("path") not in hits:
                    hits[m["path"]] = (tm.start(), m)
        return [m for _, m in sorted(hits.values(), key=lambda x: x[0])]

    def _resolve_chat_model(self, msg: str, model: str, engine: str) -> tuple[str, list[dict[str, Any]]]:
        """Which llama model a chat turn is about: one named in the message, else the model the
        conversation is about when the user says "it"/"that", else the UI selection.
        Returns (model, ambiguous_candidates)."""
        if engine != "llama":
            return model, []
        named = self._models_named_in(msg)
        if len(named) == 1:
            return named[0]["path"], []
        if len(named) > 1:
            return "", named
        if _PRONOUN_RE.search(msg.lower()) and self._focus_model:
            return self._focus_model, []
        return model, []

    def _note_focus_from_text(self, text: str) -> None:
        named = self._models_named_in(text)
        if named:
            self._focus_model = named[0]["path"]

    @staticmethod
    def _explicit_ctx(msg: str) -> int | None:
        low = msg.lower()
        # the number that belongs to the context, not to another setting in the same sentence
        # ("max context 65k, thinking budget 8k")
        m = re.search(r"\b(?:ctx|context|window)\b(?:\s+(?:size|window|length))?\s*(?:to|of|=|at|:)?\s*(\d[\d,]*)\s*(k\b)?", low) \
            or re.search(r"(\d[\d,]*)\s*(k\b)?\s*(?:tokens?\s+(?:of\s+)?)?(?:ctx|context)\b", low)
        if not m:
            m = re.search(r"(\d+)\s*(k)\b", low) if re.search(r"\b(ctx|context|window)\b", low) \
                and not re.search(r"\b(think|budget|reason)", low) else None
        if not m:
            return None
        n = int(m.group(1).replace(",", ""))
        if m.group(2):
            return _k_tokens(n)
        return n if n >= 256 else None

    @staticmethod
    def _cfg_summary(cfg: dict[str, Any]) -> str:
        parts = [f"context {int(cfg.get('ctx') or 0):,}"]
        if cfg.get("ngl") is not None:
            parts.append(f"-ngl {cfg.get('ngl')}")
        if int(cfg.get("ncmoe") or 0):
            parts.append(f"--n-cpu-moe {cfg.get('ncmoe')}")
        elif cfg.get("preset") == "moe-split":
            parts.append("experts in RAM (-ot exps=CPU)")
        if (cfg.get("knobs") or {}).get("no_kv_offload"):
            parts.append("--no-kv-offload")
        if str((cfg.get("knobs") or {}).get("gpu_layers_draft", "")) == "0":
            parts.append("-ngld 0")
        if cfg.get("threads"):
            parts.append(f"{cfg.get('threads')} threads")
        if cfg.get("ctk") or cfg.get("ctv"):
            parts.append(f"KV {cfg.get('ctk') or 'f16'}/{cfg.get('ctv') or 'f16'}")
        if cfg.get("fa"):
            parts.append(f"flash-attn {cfg.get('fa')}")
        if cfg.get("batch"):
            parts.append(f"batch {cfg.get('batch')}/{cfg.get('ubatch') or '-'}")
        if int(cfg.get("parallel") or 1) > 1:
            parts.append(f"{cfg.get('parallel')} slots")
        if cfg.get("draft"):
            parts.append(f"draft {Path(str(cfg['draft'])).name}")
        return " · ".join(parts)

    def _llm_label(self) -> str:
        st = self.llm_status()
        if st.get("mode") == "external":
            return f"{st.get('provider_label') or st.get('provider')} · {st.get('model')}"
        if st.get("mode") == "local_fallback":
            try:
                mst = self.host.mgr.status() or {}
            except Exception:
                mst = {}
            if mst.get("running") and mst.get("model"):
                return f"the model you are serving locally (`{Path(str(mst['model'])).stem}`)"
            return "the model you are serving locally"
        return "LLM"

    def _remember_proposal(self, kind: str, engine: str, model: str, actions: list[dict[str, Any]], reply: str) -> None:
        self._last_context = {"kind": kind, "engine": engine, "model": model,
                              "last_actions": list(actions), "last_reply": reply}

    def _propose_relaunch_ctx(self, model: str, ctx: int) -> dict[str, Any]:
        """Restart (or launch) one llama model with a new context size and nothing else changed.
        Nothing runs until the user confirms."""
        st = self.host.mgr.status() or {}
        running_model = str(st.get("model") or "") if st.get("running") else ""
        meta = self._find_model(model or running_model)
        if not meta:
            return {"reply": "I could not find that model in your model folders. Which one do you mean?", "actions": []}
        path = meta["path"]
        profiles = self.host.read_json(self.host.launch_profiles_path, {}) or {}
        base = dict(profiles.get(path) or {})
        if not base and running_model == path:
            base = {"preset": st.get("preset") or "auto", "ctx": st.get("ctx")}
        source = "its saved launch settings"
        if not base:
            rec = self._advise_llama(model=path, goal="balanced", constraints={}, vit=self.host.vitals(refresh=False))
            base = {k: v for k, v in rec["config"].items() if k != "model"}
            source = "a balanced recommendation (no saved settings for it yet)"
        base.pop("updated_at", None)
        native = int(meta.get("ctx_len") or 0)
        new_ctx = min(int(ctx), native) if native else int(ctx)
        old_ctx = base.get("ctx")
        cfg = {**base, "model": path, "ctx": new_ctx}
        name = meta.get("name") or Path(path).stem
        restarting = running_model == path
        verb = "Restart" if restarting else "Launch"
        lines = [f"{verb} `{name}` with context {new_ctx:,}"
                 + (f" (now {int(old_ctx):,})" if old_ctx and restarting else
                    (f" (saved: {int(old_ctx):,})" if old_ctx and source.startswith("its saved") else ""))
                 + f". Everything else stays as in {source}:",
                 f"- {self._cfg_summary(cfg)}"]
        if native and int(ctx) > native:
            lines.append(f"- {name} was trained for {native:,} tokens, so I capped the request at that.")
        if running_model and not restarting:
            lines.append(f"- This replaces the running `{Path(running_model).stem}`.")
        lines.append("Reply **yes** or use the button to go ahead. Nothing has changed yet.")
        reply = "\n".join(lines)
        actions = [{"label": f"{verb} with {new_ctx // 1024}k context", "type": "apply", "engine": "llama",
                    "goal": "custom", "config": cfg}]
        self._focus_model = path
        self._remember_proposal("relaunch_ctx", "llama", path, actions, reply)
        return {"reply": reply, "actions": actions}

    def _maya_intent(self, msg: str) -> dict[str, Any] | None:
        """A direct Maya settings request: ablation on/off and/or a context change ("more context", "64k")."""
        low = msg.lower()
        ab = None
        if re.search(r"ablat|refusal|uncensor", low):
            off = re.search(r"\b(off|disable|disabled|turn off|switch off|remove|without|no)\b[^.]{0,25}(ablat|refusal|uncensor)"
                            r"|(ablat\w*|refusal\w*|uncensor\w*)[^.]{0,20}\b(off|disabled?)\b", low)
            ab = not off
        think = _thinking_budget_in(msg)
        ctx = self._explicit_ctx(msg)
        more = ctx is None and bool(re.search(
            r"\b(more|bigger|larger|longer|increase|double|raise|extend)\b[^.]{0,20}\b(context|ctx)\b"
            r"|\b(context|ctx)\b[^.]{0,15}\b(up|bigger|larger|longer)\b", low))
        less = ctx is None and not more and bool(re.search(
            r"\b(less|smaller|shorter|reduce|lower|decrease|halve|shrink)\b[^.]{0,20}\b(context|ctx)\b", low))
        if ab is None and ctx is None and not more and not less and think is None:
            return None
        return {"ablate": ab, "ctx": ctx, "more": more, "less": less, "think": think}

    def _maya_followup_intent(self, msg: str) -> dict[str, Any] | None:
        """Edits to the Maya change proposed last turn: "just the thinking budget", "it's already at 65,536",
        "leave the context", "65,536 instead". Returns the revised intent, or None when this is not such an edit."""
        ctx = self._last_context or {}
        prev = ctx.get("maya_intent")
        if ctx.get("kind") != "maya_change" or not isinstance(prev, dict):
            return None
        low = msg.lower()
        new = self._maya_intent(msg)
        out = dict(prev)
        changed = False
        if new:                                       # a value stated now replaces the proposed one
            for k in ("ablate", "think"):
                if new.get(k) is not None:
                    out[k] = new[k]
                    changed = True
            if new.get("ctx") or new.get("more") or new.get("less"):
                out.update(ctx=new.get("ctx"), more=new.get("more"), less=new.get("less"))
                changed = True
        only = re.search(r"\b(just|only)\b[^.]{0,30}\b(think\w*|budget|ablat\w*|refusal|context|ctx)", low)
        if only:
            keep = {"think": "think" in only.group(2) or "budget" in only.group(2),
                    "ablate": "ablat" in only.group(2) or "refusal" in only.group(2),
                    "ctx": "context" in only.group(2) or "ctx" in only.group(2)}
            if not keep["think"]:
                out["think"] = None
            if not keep["ablate"]:
                out["ablate"] = None
            if not keep["ctx"]:
                out.update(ctx=None, more=False, less=False)
            changed = True
        if re.search(r"\b(already|leave|keep|skip|drop|don'?t change|not change|no change)\b[^.]{0,30}\b(context|ctx)\b"
                     r"|\b(context|ctx)\b[^.]{0,30}\b(already|as is|alone|unchanged)\b|\balready at\b", low) and not new:
            out.update(ctx=None, more=False, less=False)
            changed = True
        return out if changed else None

    def _propose_maya_change(self, intent: dict[str, Any], model: str = "") -> dict[str, Any]:
        """Turn a Maya settings request into a concrete proposal. Ablation alone applies live without a restart;
        a context change rewrites the config and restarts Maya. Nothing runs until the user confirms."""
        mgr = self.host.maya_mgr
        if not mgr:
            return {"reply": "Project Maya is not set up on this machine.", "actions": []}
        st = mgr.status(refresh=True) or {}
        configs = [c for c in (mgr.discover_configs() or []) if c.get("available", True)]
        if not configs:
            return {"reply": "I found no Maya configs with a built engine.", "actions": []}
        pick = None
        if st.get("running"):
            pick = next((c for c in configs if c["id"] == st.get("config_id") or c["path"] == st.get("config_path")), None)
        if pick is None and model:
            ml = model.lower()
            pick = next((c for c in configs if ml in (c["id"] + " " + c["model_name"]).lower()), None)
        pick = pick or configs[0]
        running = bool(st.get("running") and (st.get("config_id") == pick["id"] or st.get("config_path") == pick["path"]))
        name = f"`{pick['model_name']}` ({pick['id']})"
        lines, notes = [], []
        cfg: dict[str, Any] = {"config_id": pick["id"]}

        cur_ctx = int(pick.get("ctx") or 0)
        new_ctx = intent.get("ctx")
        if intent.get("more"):
            new_ctx = min(262144, max(8192, cur_ctx * 2))
        elif intent.get("less"):
            new_ctx = max(4096, cur_ctx // 2)
        if new_ctx and new_ctx != cur_ctx:
            cfg["ctx"] = int(new_ctx)
            lines.append(f"- Context: {cur_ctx:,} → **{int(new_ctx):,}** tokens. This rewrites `--max-context` and "
                         + ("restarts Maya, which takes a few minutes for a model this size." if running
                            else "applies when Maya starts."))
            if new_ctx > cur_ctx:
                notes.append("A longer context needs more KV cache in VRAM, so fewer hot experts stay on the GPU and "
                             "decoding can get slower. Maya sizes this itself (`--kv auto`); if it fails to start, "
                             "go back to the old value.")
        elif new_ctx:
            lines.append(f"- Context is already {cur_ctx:,} tokens.")

        abl = pick.get("ablate") or {}
        want = intent.get("ablate")
        cur_ab = bool((st.get("ablate") or {}).get("default")) if running and st.get("ablate") else bool(abl.get("default"))
        ab_change = False
        if want is not None:
            if want and not abl.get("available"):
                lines.append("- Refusal ablation: this config has no refusal-direction file, so it cannot be turned on.")
            elif want == cur_ab:
                lines.append(f"- Refusal ablation is already **{'on' if want else 'off'}**.")
            else:
                ab_change = True
                lines.append(f"- Refusal ablation: {'off → **on**' if want else 'on → **off**'} as the default for "
                             "requests (each request can still send `ablate: true|false`)"
                             + (". Applies right away, no restart." if running and "ctx" not in cfg else "."))
        think = intent.get("think")
        cur_think = pick.get("thinking_budget")
        think_change = False
        if think is not None:
            if cur_think is not None and int(cur_think) == int(think):
                lines.append(f"- Thinking budget is already **{'no limit' if not think else f'{int(think):,} tokens'}**.")
            else:
                think_change = True
                was = "not set (the model's default)" if cur_think is None else ("no limit" if not cur_think else f"{int(cur_think):,}")
                lines.append(f"- Thinking budget: {was} → **{'no limit' if not think else f'{int(think):,} tokens'}**"
                             + (", then the model answers" if think else "")
                             + (". Applies to the next request, no restart." if running and "ctx" not in cfg else "."))
        acts: list[dict[str, Any]] = []
        live = []
        if think_change:
            live.append({"type": "maya_think", "config": pick["id"], "budget": int(think)})
        if ab_change:
            live.append({"type": "maya_ablate", "config": pick["id"], "on": bool(want)})
        what = " and ".join(("thinking budget " + (f"{int(think):,}" if think else "off")) if a["type"] == "maya_think"
                            else f"ablation {'on' if want else 'off'}" for a in live)
        if "ctx" in cfg:
            if think_change:
                cfg["thinking_budget"] = int(think)
            if ab_change:
                cfg["ablate"] = bool(want)
            acts.append({"label": "Apply & restart Maya" if running else "Save & start Maya", "type": "apply",
                         "engine": "maya", "goal": "balanced", "config": cfg})
            if live and running:          # the part that needs no restart, on its own
                acts.append({"label": f"Only {what} (no restart)", "type": "maya_live", "steps": live})
        elif live:
            acts.append({"label": f"Set {what}", "type": "maya_live", "steps": live})
        if not lines:
            lines.append("- Nothing to change.")
        reply = f"**Maya · {name}**" + (" (running)" if running else "") + "\n" + "\n".join(lines)
        if notes:
            reply += "\n\n" + " ".join(notes)
        reply += ("\n\nNothing has changed yet: reply **yes** or use the button." if acts else "")
        self._remember_proposal("maya_change", "maya", pick["id"], acts, reply)
        self._last_context["maya_intent"] = dict(intent)
        self._last_context["pending_summary"] = "; ".join(ln.lstrip("- ").split(". ")[0] for ln in lines)
        return {"reply": reply, "actions": acts}

    def _propose_stop(self, engine: str | None) -> dict[str, Any]:
        """Stopping drops a loaded model, so free-text stop requests are confirmed first."""
        running = [e for e in self._active_engines_summary() if e.get("running")]
        if not running:
            return {"reply": "Nothing is running, so there is nothing to stop.", "actions": []}
        if engine is None and len(running) > 1:
            names = ", ".join(f"**{e['engine']}**" for e in running)
            acts = [{"label": f"Stop {e['engine']}", "type": "stop_engine", "engine": e["engine"]} for e in running]
            acts.append({"label": "Stop all engines", "type": "stop_all"})
            reply = f"Several engines are running ({names}). Which one should I stop?"
            self._remember_proposal("stop_choice", "", "", [], reply)
            return {"reply": reply, "actions": acts}
        if engine == "all":
            names = ", ".join(f"**{e['engine']}**" + (f" (`{Path(str(e['model'])).stem}`)" if e.get("model") else "") for e in running)
            reply = (f"This will stop every running engine: {names}. A checkpoint is saved first so you can "
                     "restore them. Reply **yes** or use the button to go ahead.")
            acts = [{"label": "Stop all engines", "type": "stop_all"}]
            self._remember_proposal("stop_all", "", "", acts, reply)
            return {"reply": reply, "actions": acts}
        target = next((e for e in running if e["engine"] == (engine or running[0]["engine"])), None)
        if not target:
            return {"reply": f"**{engine}** is not running.", "actions": []}
        what = f"`{Path(str(target['model'])).stem}`" if target.get("model") else "its model"
        where = f" on :{target['port']}" if target.get("port") else ""
        reply = f"Stop **{target['engine']}**? It unloads {what}{where}. Reply **yes** or use the button to go ahead."
        acts = [{"label": f"Stop {target['engine']}", "type": "stop_engine", "engine": target["engine"]}]
        self._remember_proposal("stop_engine", target["engine"], str(target.get("model") or ""), acts, reply)
        return {"reply": reply, "actions": acts}

    def _run_pending(self, act: dict[str, Any]) -> dict[str, Any]:
        """Carry out the action the previous turn proposed, after the user said yes."""
        typ = act.get("type")
        if typ == "apply":
            applied = self.apply_config(engine=act["engine"], config=act["config"], launch=True,
                                        goal=act.get("goal") or "balanced")
            cfg = act.get("config") or {}
            what = f" `{Path(str(cfg['model'])).stem}`" if cfg.get("model") else ""
            summary = self._cfg_summary(cfg) + (f", ablation {'on' if cfg['ablate'] else 'off'}" if isinstance(cfg.get("ablate"), bool) else "") \
                + (f", thinking budget {cfg['thinking_budget']:,}" if isinstance(cfg.get("thinking_budget"), int) else "")
            reply = (f"Applied & launched **{act['engine']}**{what} with {summary}. "
                     f"Safety checkpoint `{applied.get('checkpoint_id', '')}` holds the previous settings.")
            acts = [{"label": f"Restore checkpoint ({applied.get('checkpoint_id', '')})", "type": "restore_checkpoint",
                     "checkpoint_id": applied.get("checkpoint_id", "")}] if applied.get("checkpoint_id") else []
        elif typ in ("maya_ablate", "maya_think", "maya_live"):
            done = []
            for st in (act.get("steps") or [act]):
                if st["type"] == "maya_ablate":
                    out = self.host.maya_mgr.set_ablate(st["config"], bool(st.get("on")))
                    done.append(f"refusal ablation **{'on' if st.get('on') else 'off'}** ({out.get('note')})")
                else:
                    out = self.host.maya_mgr.set_think_budget(st["config"], int(st.get("budget") or 0))
                    b = int(st.get("budget") or 0)
                    done.append(f"thinking budget **{f'{b:,} tokens' if b else 'no limit'}** ({out.get('note')})")
            reply = f"Maya `{act.get('config') or (act.get('steps') or [{}])[0].get('config')}`: " + ", ".join(done) + "."
            acts = []
        elif typ == "stop_engine":
            res = self.execute_action("stop_engine", {"engine": act["engine"]}, engine=act["engine"])
            reply, acts = res["reply"], res["actions"]
        elif typ in ("stop_all", "killswitch"):
            res = self.execute_action("stop_all_engines", {}, engine="llama")
            reply, acts = res["reply"], res["actions"]
        else:
            return {"reply": "There is nothing waiting for a yes.", "actions": []}
        self._last_context = {"kind": f"done_{typ}", "last_actions": [], "last_reply": reply}
        return {"reply": reply, "actions": acts}

    def chat(
        self,
        message: str = "",
        engine: str = "llama",
        model: str = "",
        action_id: str = "",
        params: dict[str, Any] | None = None,
        tab: str = "",
    ) -> dict[str, Any]:
        self._ui_ctx = {"tab": tab or "", "engine": engine, "selected_model": model or ""}
        if action_id:
            res = self.execute_action(action_id=action_id, params=params, engine=engine, model=model)
            entry = {"ts": time.time(), "user": message or f"[{action_id}]", "reply": res["reply"], "actions": res["actions"]}
            self._chat_history.append(entry)
            self._chat_history = self._chat_history[-40:]
            return res

        msg = (message or "").strip()
        if not msg:
            return {
                "reply": "Ask me what to run, why something is slow or what went wrong, or pick something from **Actions**.",
                "actions": [{"label": "Check my setup", "type": "send_chat", "message": "Check my setup"}],
                "llm": self.llm_status(),
            }

        low = msg.lower()
        actions: list[dict[str, Any]] = []
        reply_parts: list[str] = []

        # Detect engine override in message
        for eng_kw, eng_id in (("llama.cpp", "llama"), ("llama", "llama"), ("avalon", "avalon"), ("strata", "strata"), ("maya", "maya")):
            if eng_kw in low:
                engine = eng_id
                break
        else:
            if re.search(r"ablat|refusal direction", low):      # only Maya has refusal ablation
                engine = "maya"
            elif (self._last_context or {}).get("kind") == "maya_change" and self._maya_intent(msg):
                engine = "maya"                                 # still talking about the Maya change
            elif _thinking_budget_in(msg) is not None and self.host.maya_mgr \
                    and (self.host.maya_mgr.status() or {}).get("running"):
                engine = "maya"

        # 0-. Edits to the Maya change proposed last turn ("just the thinking budget", "already at 65,536")
        mfi = self._maya_followup_intent(msg)
        if mfi is not None:
            res = self._propose_maya_change(mfi, model)
            self._chat_history.append({"ts": time.time(), "user": msg, "reply": res["reply"], "actions": res["actions"]})
            self._chat_history = self._chat_history[-40:]
            return {"reply": res["reply"], "actions": res["actions"], "llm": self.llm_status()}

        def _done(reply: str, acts: list[dict[str, Any]]) -> dict[str, Any]:
            self._chat_history.append({"ts": time.time(), "user": msg, "reply": reply, "actions": acts})
            self._chat_history = self._chat_history[-40:]
            return {"reply": reply, "actions": acts, "llm": self.llm_status()}

        # 0a. Beginner questions: what to run, is it healthy, why is it slow, what does X mean
        easy = self._beginner_reply(msg, engine, model)
        if easy is not None:
            return _done(easy["reply"], easy["actions"])

        # 0. Contextual follow-ups to the previous action menu item or chat turn
        followup = self._try_contextual_followup(msg, engine, model)
        if followup is not None:
            reply = followup.get("reply") or ""
            acts = followup.get("actions") or []
            entry = {"ts": time.time(), "user": msg, "reply": reply, "actions": acts}
            self._chat_history.append(entry)
            self._chat_history = self._chat_history[-40:]
            return {"reply": reply, "actions": acts, "llm": self.llm_status()}

        # 0b. Which model this turn is about: named in the message, "it" = the model we were
        #     discussing, else the model selected in the UI. Ask when a name matches several.
        model_intent = bool(re.search(r"\b(optimi[sz]e|tune|advise|recommend|restart|relaunch|reload|launch|start|run)\b", low)) \
            or self._explicit_ctx(msg) is not None
        target_model, ambiguous = self._resolve_chat_model(msg, model, engine)
        if ambiguous and model_intent:
            names = [m.get("name") or Path(m["path"]).stem for m in ambiguous[:5]]
            return _done(
                "That matches more than one local model: " + ", ".join(f"`{n}`" for n in names) + ". Which one do you mean?",
                [{"label": n[:40], "type": "send_chat", "message": f"{msg} ({n})"} for n in names],
            )
        if target_model:
            model = target_model
            if engine == "llama":
                self._focus_model = (self._find_model(model) or {}).get("path") or self._focus_model

        # 0c. "restart it with 8k context": same model and settings, only the context changes
        req_ctx = self._explicit_ctx(msg)
        if engine == "llama" and req_ctx and not re.search(r"\b(at least|minimum)\b", low) \
                and re.search(r"\b(restart|relaunch|reload|reboot|start|launch|run|switch|change|set|use)\b", low):
            res = self._propose_relaunch_ctx(model, req_ctx)
            return _done(res["reply"], res["actions"])

        # 0c'. Maya settings in plain words ("give maya more context and turn on ablation")
        if engine == "maya":
            mi = self._maya_intent(msg)
            if mi is not None and not low.endswith("?"):
                res = self._propose_maya_change(mi, model)
                return _done(res["reply"], res["actions"])

        llm_failed_note = ""
        # 0d. With an LLM available, a plain question goes to it instead of being hijacked by a
        #     keyword ("my models", "status") into a canned list that does not answer it.
        action_kws = ("quant", "pull", "download", "hugging face", "huggingface", "hf ", "gguf", "diagnose",
                      "crash", "oom", "error", "fail", "fix", "heal", "checkpoint", "rollback", "revert",
                      "undo", "stop", "unload", "killswitch", "free gpu", "route ", "workload", "speculat",
                      "draft model", "benchmark", "speed test", "sync coding", "register", "optimi", "tune",
                      "recommend", "thermal", "downshift")
        explicit_cmd = any(k in low for k in ("what is running", "what's running", "show status", "list models",
                                              "show checkpoints", "show presets"))
        question_like = low.endswith("?") or bool(re.match(
            r"^(why|which|how|what|should|could|would|is|are|does|do|can|explain|compare)\b", low))
        if question_like and not explicit_cmd and not any(k in low for k in action_kws) \
                and self.llm_status().get("available"):
            llm_reply = self._llm_chat_with_context(msg)
            if llm_reply:
                self._note_focus_from_text(msg if self._models_named_in(msg) else llm_reply)
                self._last_context = {"kind": "llm_answer", "last_actions": [], "last_reply": llm_reply}
                return _done(llm_reply, [])
            llm_failed_note = (f"_{self._llm_label()} did not answer ({(self._last_llm_error or 'empty reply')[:160]}), "
                               "so this is the closest rules-based answer:_")

        # 1. Hugging Face Quant Calculation & Pull intent (checked BEFORE generic 'recommend' -> advise!)
        hf_quant_kws = ("quant", "quantiz", "pull", "download", "hugging face", "huggingface", "hf ", "gguf")
        is_download_status = any(k in low for k in ("download status", "active download", "show download", "check download"))
        if is_download_status:
            res = self.execute_action("downloads_status", {}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])
        elif any(k in low for k in hf_quant_kws):
            goal, _ = self._parse_prompt_constraints(msg, "balanced", {})
            free_only_kws = ("currently free", "free vram only", "remaining vram", "alongside", "with current")
            assume_empty = not any(k in low for k in free_only_kws)
            query = self._extract_hf_query(msg)
            if not query:
                vit = self.host.vitals(refresh=False)
                gpu = vit.get("gpu") or {}
                mem = vit.get("mem") or {}
                total_mb = round(self._device_mb(vit)[0])
                used_mb = round(float(gpu.get("used_mb") or 0))
                res_mb = round(float(self.host.cfg.get("vram_reserve_mb") or 512))
                usable_mb = max(512, total_mb - res_mb) if assume_empty else max(512, total_mb - used_mb - res_mb)
                free_ram_gb = round(max(1.0, float(mem.get("total_gb") or 32) - float(mem.get("used_gb") or 8)), 1)
                mode_label = "assuming nothing else is occupying the GPU" if assume_empty else "using currently free VRAM only"
                reply_parts.append(
                    f"**Ready to calculate & pull the best quant ({mode_label})**\n"
                    f"- GPU: {gpu.get('name') or 'GPU'} · **{usable_mb} MB usable VRAM** "
                    f"({total_mb} MB total − {res_mb} MB reserve"
                    + (f"; ignoring {used_mb} MB currently used" if assume_empty else f" − {used_mb} MB used")
                    + f") · {free_ram_gb} GB free RAM\n\n"
                    "Which model or Hugging Face repo would you like me to calculate for? "
                    "Type a model name (e.g. *\"Calculate and pull best quant for Qwen3-32B\"*) or click **Open Quant Calculator** below."
                )
                actions.append({"label": "Open Quant Calculator", "type": "open_template", "action_id": "hf_quant_empty_gpu" if assume_empty else "hf_quant_free_vram"})
                actions.append({"label": "Try Qwen3-32B", "type": "send_chat", "message": "Calculate and pull best quant for Qwen3-32B assuming empty GPU"})
                actions.append({"label": "Try Qwen3-30B-A3B", "type": "send_chat", "message": "Calculate and pull best quant for Qwen3-30B-A3B assuming empty GPU"})
            else:
                try:
                    rec_data = self.recommend_hf(query=query, goal=goal, assume_empty_gpu=assume_empty)
                    body, hf_acts = self._format_hf_recommendations(rec_data, auto_pull=False)
                    reply_parts.append(body)
                    actions.extend(hf_acts)
                except Exception as e:
                    reply_parts.append(f"Could not calculate HF quants for `{query}`: {e}")

        # 2. Diagnose / Heal
        elif any(k in low for k in ("diagnose", "crash", "oom", "error", "failed", "why did it fail", "fix", "heal")):
            if "auto-heal" in low or "auto heal" in low or low.startswith("heal"):
                res = self.execute_action("heal_engine", {"engine": engine}, engine=engine, model=model)
                reply_parts.append(res["reply"])
                actions.extend(res["actions"])
            else:
                diag = self.diagnose_failure(engine=engine, use_llm=True)
                fix_model = str((diag.get("fix_config") or {}).get("model") or "")
                about = f" · `{Path(fix_model).stem}`" if fix_model else ""
                pd = diag["plain"]
                reply_parts.append(f"**{pd['what']}.** {pd['todo']}.\n\nTechnical: {diag['title']} ({engine}{about}). {diag['cause']}")
                if diag["remediation_steps"]:
                    reply_parts.append("Proposed fix (reply **yes** or use the button to relaunch with it):\n"
                                       + "\n".join(f"- {s}" for s in diag["remediation_steps"]))
                    actions.append({
                        "label": f"Fix & Relaunch ({engine})",
                        "type": "apply",
                        "engine": engine,
                        "config": diag["fix_config"],
                    })
                if diag.get("llm_diagnosis"):
                    reply_parts.append(f"_Commentary from {self._llm_label()}:_\n" + diag["llm_diagnosis"])
                # keep the proposal so "fix it" / "yes" applies it instead of diagnosing again
                self._remember_proposal("diagnose", engine, fix_model, actions, "\n\n".join(reply_parts))

        # 3. Checkpoints
        elif any(k in low for k in ("checkpoint", "rollback", "revert", "undo")):
            res = self.execute_action("checkpoints_list", {"engine": engine}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])

        # 4. Stop / Unload / Free GPU
        elif any(k in low for k in ("stop all", "killswitch", "free gpu", "clear vram", "unload all")):
            res = self._propose_stop("all")
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])
        elif re.search(r"\b(stop it|unload it|kill it|shut it down)\b", low) and not low.endswith("?"):
            res = self._propose_stop(None)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])
        elif re.search(r"\b(stop|unload)\s+(llama|avalon|strata|maya)\b", low):
            res = self._propose_stop(engine)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])

        # 5. Workload Router
        elif any(k in low for k in ("route ", "workload", "best model for coding", "best model for vision", "best model for reasoning", "best model for chat")):
            task = "coding"
            for t in ("vision", "reasoning", "long_context", "chat", "coding"):
                if t.replace("_", " ") in low or t in low:
                    task = t
                    break
            res = self.execute_action("route_workload", {"task": task, "apply": False, "sync_agents": False}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])

        # 6. Speculative Decoding
        elif any(k in low for k in ("speculat", "draft model")):
            res = self.execute_action("tune_speculation", {"model": model, "apply_best": True}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])

        # 7. Benchmark
        elif any(k in low for k in ("benchmark", "speed test", "tok/s test")):
            pk = "code" if "code" in low else ("standard" if "standard" in low else "short")
            res = self.execute_action("run_benchmark", {"prompt_key": pk, "max_tokens": 128}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])

        # 8. Coding-Agent Sync
        elif any(k in low for k in ("sync coding", "register coding", "coding agent", "register in", "opencode", "claude-code", "codex", "aider")):
            res = self.execute_action("sync_coding_agents", {"source": "auto"}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])

        # 9. Thermal Guard
        elif any(k in low for k in ("thermal", "overheat", "downshift", "gpu temp")):
            act = "thermal_downshift" if "downshift" in low else "thermal_status"
            res = self.execute_action(act, {}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])

        # 10. Local Models / Presets / Memory / Status
        elif any(k in low for k in ("list models", "local models", "installed models", "my models")):
            res = self.execute_action("list_models", {}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])
        elif any(k in low for k in ("presets", "saved preset")):
            res = self.execute_action("presets_list", {}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])
        elif any(k in low for k in ("memory", "past trials", "history")):
            res = self.execute_action("agent_memory", {}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])
        elif any(k in low for k in ("status", "vitals", "what is running", "what's running", "gpu usage", "vram usage")):
            res = self.execute_action("system_status", {}, engine=engine, model=model)
            reply_parts.append(res["reply"])
            actions.extend(res["actions"])

        # 11. Optimize / Advise / Auto-Tune
        elif any(k in low for k in ("optimi", "config", "tune", "fastest", "longest", "context", "max ctx", "low vram", "moe", "recommend")):
            goal, constraints = self._parse_prompt_constraints(msg, "balanced", {})
            try:
                rec = self.advise(engine=engine, goal=goal, model=model, constraints=constraints, user_prompt=msg, use_llm=True)
                body = plain.advice_text(rec, self._blocks_of(rec.get("config") or {}))
                if rec.get("notes"):
                    body += "\n\n**Technical details**\n" + "\n".join(f"- {n}" for n in rec["notes"][:10])
                if engine == "llama" and (rec.get("moe") or {}).get("feasible") is False:
                    body += "\n- **This does not fit the current VRAM budget**, even with the offloads above."

                if engine == "llama" and rec.get("config"):
                    fit = rec.get("fit") or {}
                    body += f"\n- Proposed launch: {self._cfg_summary(rec['config'])}"
                    if fit.get("total_vram_mb"):
                        body += f" (about {fit['total_vram_mb']:,} MB VRAM of {fit.get('usable_mb', 0):,} MB usable)"
                    body += "\n\nNothing has changed yet: reply **yes** or use **Apply & Launch** to start it."
                reply_parts.append(body)
                if rec.get("llm_analysis"):
                    reply_parts.append(f"_Commentary from {self._llm_label()}:_\n" + rec["llm_analysis"])
                elif self.llm_status().get("available") and self._last_llm_error:
                    reply_parts.append(f"_LLM commentary unavailable ({self._last_llm_error[:160]}); the plan above is from the rules engine._")
                else:
                    footer = self._commentary_skipped_footer()
                    if footer:
                        reply_parts.append(footer)
                actions.append({
                    "label": f"Apply & Launch ({engine})",
                    "type": "apply",
                    "engine": engine,
                    "goal": rec["goal"],
                    "config": rec["config"],
                })
                actions.append({
                    "label": f"Start Active Auto-Tune ({rec['goal']})",
                    "type": "start_tune",
                    "engine": engine,
                    "goal": rec["goal"],
                    "model": rec.get("model_path") or model,
                })
                self._last_context = {
                    "kind": "optimize_engine",
                    "engine": engine,
                    "goal": rec["goal"],
                    "model": rec.get("model_path") or model,
                    "last_actions": list(actions),
                    "last_reply": reply_parts[-1],
                }
            except Exception as e:
                reply_parts.append(f"Could not compute advice for {engine}: {e}")

        # 12. General LLM fallback with full multi-turn history + live app context
        else:
            llm_reply = self._llm_chat_with_context(msg)
            if llm_reply:
                self._note_focus_from_text(msg if self._models_named_in(msg) else llm_reply)
                reply_parts.append(llm_reply)
            else:
                st = self.llm_status()
                if st.get("available"):
                    lbl = st.get("provider_label") or st.get("provider") or "provider"
                    mod = st.get("model") or ""
                    err = self._last_llm_error or "empty response"
                    reply_parts.append(
                        f"Configured LLM ({lbl}{f' · `{mod}`' if mod else ''}) failed: {err}\n"
                        "Check **Agent → LLM Provider** (Base URL, API key, Model ID) and click **Test**."
                    )
                else:
                    footer = self._commentary_skipped_footer()
                    if footer:
                        reply_parts.append(footer)
                    reply_parts.append(
                        "I did not understand that. Without a connected AI model I only know set phrases. Try one of these:\n"
                        "- *What should I run on this computer?*\n"
                        "- *Check my setup*\n"
                        "- *Make it faster*\n"
                        "- *What went wrong?*\n"
                        "- *What is context?*\n\n"
                        "Everything I can do is under **Actions** above. Load a model of 7B or larger, or add a provider in **Optimizer → Agent brain**, and I can answer free-form questions too."
                    )
                    actions.append({"label": "Check my setup", "type": "send_chat", "message": "Check my setup"})
                    actions.append({"label": "What should I run?", "type": "send_chat", "message": "What should I run on this computer?"})

        if llm_failed_note:
            reply_parts.insert(0, llm_failed_note)
        reply = "\n\n".join(p for p in reply_parts if p)
        entry = {"ts": time.time(), "user": msg, "reply": reply, "actions": actions}
        self._chat_history.append(entry)
        self._chat_history = self._chat_history[-40:]
        return {"reply": reply, "actions": actions, "llm": self.llm_status()}

    # ------------------------------------------------------------ Phase 2: Thermal Guard callbacks
    def downshift_active_engine(self) -> dict[str, Any]:
        """Create a checkpoint and downshift the currently running engine to a cooler/low_vram config."""
        tune_stop = None
        if self.tune_status().get("running"):
            # A tune would keep relaunching hot trial configs; cancel it and restore configs
            # without relaunching, then downshift whatever is running.
            tune_stop = self.stop_tune(rollback=False, relaunch=False, join_timeout=20.0)
        res = self._downshift_running_engine()
        if tune_stop is not None:
            res["tune_cancelled"] = tune_stop
        return res

    def _downshift_running_engine(self) -> dict[str, Any]:
        srv = self.host.mgr.status()
        if srv.get("running") and srv.get("model"):
            rec = self.advise(engine="llama", goal="low_vram", model=srv["model"], use_llm=False)
            applied = self.apply_config(
                engine="llama",
                config=rec["config"],
                launch=True,
                goal="low_vram",
                checkpoint_label="Before thermal/VRAM downshift (llama)",
            )
            return {"ok": True, "engine": "llama", "detail": "Downshifted llama.cpp to low_vram profile", "applied": applied}

        av = self.host.smgr.status()
        if av.get("running"):
            prof = av.get("profile") or "flagship"
            rec = self.advise(engine="avalon", goal="low_vram", profile=prof, use_llm=False)
            applied = self.apply_config(
                engine="avalon",
                config=rec["config"],
                launch=True,
                goal="low_vram",
                checkpoint_label="Before thermal/VRAM downshift (avalon)",
            )
            return {"ok": True, "engine": "avalon", "detail": "Downshifted Avalon to low_vram profile", "applied": applied}

        st = self.host.strata_status(refresh=False)
        if st.get("running"):
            rec = self.advise(engine="strata", goal="low_vram", use_llm=False)
            applied = self.apply_config(
                engine="strata",
                config=rec["config"],
                launch=True,
                goal="low_vram",
                checkpoint_label="Before thermal/VRAM downshift (strata)",
            )
            return {"ok": True, "engine": "strata", "detail": "Downshifted Strata to low_vram profile", "applied": applied}

        if self.host.maya_mgr and self.host.maya_mgr.status().get("running"):
            ms = self.host.maya_mgr.status()
            rec = self.advise(engine="maya", goal="low_vram", model=ms.get("config_id") or "", use_llm=False)
            applied = self.apply_config(
                engine="maya",
                config=rec["config"],
                launch=True,
                goal="low_vram",
                checkpoint_label="Before thermal/VRAM downshift (maya)",
            )
            return {"ok": True, "engine": "maya", "detail": "Downshifted Maya to low_vram profile", "applied": applied}

        return {"ok": True, "engine": "none", "detail": "No active inference engine running to downshift"}

    def emergency_killswitch(self, lockout: bool = True) -> dict[str, Any]:
        """Stop all active inference engines, then checkpoint what was running.

        Order matters: engines are stopped first (each in its own try, so one failure can't
        skip the rest), the checkpoint comes afterwards. A thermal lockout is set so no tune,
        apply or eval relaunches onto the hot GPU until the guard is back at level 0."""
        if lockout:
            self.set_thermal_lockout(True, "thermal killswitch")
        errors: dict[str, str] = {}
        stopped: list[str] = []
        pre: dict[str, Any] = {}
        tune_stop = None
        try:
            # signal only: don't block the emergency stop on a worker mid-benchmark
            if self.tune_status().get("running"):
                tune_stop = self.stop_tune(rollback=False, relaunch=False, join_timeout=0.0)
        except Exception as e:
            errors["tune"] = str(e)

        engines: list[tuple[str, Callable[[], Any], Callable[[], Any]]] = [
            ("llama", lambda: self.host.mgr.status(), lambda: self.host.mgr.stop()),
            ("avalon", lambda: self.host.smgr.status(), lambda: self.host.smgr.stop()),
            ("strata", lambda: self.host.strata_status(refresh=False), lambda: self.host.strata_stop()),
        ]
        if self.host.maya_mgr:
            engines.append(("maya", lambda: self.host.maya_mgr.status(), lambda: self.host.maya_mgr.stop()))
        if self.host.keyhole_mgr:
            engines.append(("keyhole", lambda: self.host.keyhole_mgr.status(), lambda: self.host.keyhole_mgr.stop()))
        for name, status_fn, stop_fn in engines:
            try:
                st = status_fn() or {}
            except Exception as e:
                st = None   # unknown: stop anyway, it is an emergency
                errors[f"{name}_status"] = str(e)
            if st is not None:
                pre[name] = st
                if not st.get("running"):
                    continue
            try:
                stop_fn()
                stopped.append(name)
            except Exception as e:
                errors[name] = str(e)

        cp_id = None
        try:
            cp = self.capture_checkpoint(
                engine=stopped[0] if stopped else "llama",
                label="Pre-killswitch emergency checkpoint",
                reason="thermal_killswitch",
                status_override=pre,
            )
            cp_id = cp["id"]
        except Exception as e:
            errors["checkpoint"] = str(e)
        out: dict[str, Any] = {
            "ok": not any(k in errors for k in ("llama", "avalon", "strata", "maya")),
            "checkpoint_id": cp_id,
            "stopped": stopped,
            "errors": errors,
            "thermal_lockout": self._thermal_lockout,
        }
        if tune_stop is not None:
            out["tune_cancelled"] = tune_stop
        return out

    # ------------------------------------------------------------ Phase 2: Workload-Aware Router & Coding-Agent Sync
    def route_workload(
        self,
        *,
        task: str = "coding",
        apply: bool = False,
        sync_agents: bool = False,
        agents: list[str] | None = None,
    ) -> dict[str, Any]:
        """Select the best local (model, engine, config) for a workload, using persistent memory + MoE-aware scoring."""
        task = (task or "coding").lower()
        task = {"chat": "fast_chat", "long_context": "long_doc", "docs": "long_doc", "speed": "fast_chat"}.get(task, task)
        task_to_goal = {
            "coding": "balanced",
            "long_doc": "max_context",
            "fast_chat": "low_latency",
            "vision": "balanced",
            "reasoning": "balanced",
        }
        goal = task_to_goal.get(task, "balanced")
        vit = self.host.vitals(refresh=False)
        models = (self.host.scan_models() or {}).get("models") or []

        # 1. Check persistent memory for a verified task winner first
        mem_winner = self.store.get_task_best(task)
        candidates: list[dict[str, Any]] = []

        usable_vram = max(
            512.0,
            self._device_mb(vit)[0] - float(self.host.cfg.get("vram_reserve_mb") or 512),
        )
        avail_ram_mb = max(
            1024.0,
            (float((vit.get("mem") or {}).get("total_gb") or 32) - float((vit.get("mem") or {}).get("used_gb") or 8)) * 1024.0,
        )

        for m in models:
            moe_info = analyze_moe_mechanics(m, usable_vram_mb=usable_vram, avail_ram_mb=avail_ram_mb, kv_vram_mb=1024)
            if not moe_info["feasible"]:
                continue
            name_l = (m.get("name") or "").lower()
            size_gb = (m.get("size") or 0) / (1024**3)
            ctx_len = int(m.get("ctx_len") or 8192)
            is_vl = bool(m.get("vl") and m.get("mmproj"))
            is_moe = bool(m.get("moe"))

            score = 0.0
            reasons: list[str] = []

            if task == "vision":
                if not is_vl:
                    continue
                score += 60.0
                reasons.append("Vision-capable model with mmproj detected")
            elif task == "coding":
                if any(k in name_l for k in ("coder", "code", "qwen", "deepseek", "devstral", "codestral")):
                    score += 35.0
                    reasons.append("Coding-strong model family")
                if ctx_len >= 32768:
                    score += 20.0
                    reasons.append(f"Large native context ({ctx_len:,})")
                if moe_info["strategy"] in ("dense_full_gpu", "moe_full_gpu"):
                    score += 18.0
                    reasons.append("Full GPU speed")
                elif is_moe:
                    score += 14.0
                    reasons.append("MoE hybrid split keeps attention+KV on GPU")
            elif task == "long_doc":
                score += min(60.0, (ctx_len / 2048.0))
                reasons.append(f"Native context {ctx_len:,} tokens")
                if is_moe:
                    score += 10.0
            elif task == "fast_chat":
                if moe_info["strategy"] in ("dense_full_gpu", "moe_full_gpu"):
                    score += 40.0
                    reasons.append("Fits fully in VRAM for instant responses")
                score += max(0.0, 25.0 - size_gb)
                if m.get("path") and self.host.find_draft(m["path"]):
                    score += 15.0
                    reasons.append("Draft/MTP model available for speculative decoding")
            else:  # reasoning
                if any(k in name_l for k in ("r1", "think", "reason", "qwq", "qwen3", "flash-next")):
                    score += 30.0
                    reasons.append("Reasoning-optimized family")
                score += min(30.0, size_gb * 0.8)

            # Bonus if persistent memory has a verified winner for this model
            if mem_winner and mem_winner.get("model_key") == m.get("name"):
                score += 25.0
                reasons.append(f"Persistent memory verified winner for `{task}`")

            candidates.append({
                "engine": "llama",
                "model": m,
                "model_key": m.get("name") or Path(m["path"]).name,
                "score": round(score, 2),
                "reasons": reasons,
                "moe": moe_info,
            })

        # Also consider Avalon Flash-Next for reasoning / coding / long_doc if available
        av_tgt = self.host.avalon_target() or {}
        if task in ("reasoning", "coding", "long_doc") and av_tgt.get("model") and Path(self.host.avalon_bin).exists() \
                and re.search(r"flash[-_.]?next", f"{av_tgt.get('base')} {av_tgt['model']}", re.I):
            av_score = 48.0 + (20.0 if task in ("reasoning", "long_doc") else 10.0)
            if mem_winner and mem_winner.get("engine") == "avalon":
                av_score += 25.0
            candidates.append({
                "engine": "avalon",
                "profile": "flagship",
                "model_key": av_tgt.get("base") or "avalon:flagship",
                "score": round(av_score, 2),
                "reasons": ["Avalon Flash-Next MoE pack available with `-fit on` GPU/RAM split"],
            })

        # Also consider Project Maya configs for coding / long_doc / reasoning / fast_chat
        if self.host.maya_mgr and task in ("reasoning", "coding", "long_doc", "fast_chat"):
            try:
                for mc in self.host.maya_mgr.discover_configs():
                    if not mc.get("available"):
                        continue
                    ms = 44.0
                    mreasons = [f"Project Maya ({mc.get('engine', 'glm')}, {mc.get('quant') or 'MoE'}) available"]
                    if task in ("reasoning", "coding"):
                        ms += 14.0
                    if task == "long_doc" and int(mc.get("ctx") or 0) >= 65536:
                        ms += 20.0
                        mreasons.append(f"Context {int(mc['ctx']):,}")
                    if mc.get("mtp") and task in ("fast_chat", "coding"):
                        ms += 8.0
                        mreasons.append("MTP drafting enabled")
                    if mem_winner and mem_winner.get("engine") == "maya" and mem_winner.get("model_key") == mc.get("model_name"):
                        ms += 25.0
                    candidates.append({
                        "engine": "maya",
                        "maya_config": mc,
                        "model_key": mc.get("model_name") or mc["id"],
                        "score": round(ms, 2),
                        "reasons": mreasons,
                    })
            except Exception:
                pass

        if not candidates:
            raise ValueError(f"No feasible local model found for workload '{task}'")

        candidates.sort(key=lambda x: x["score"], reverse=True)
        winner = candidates[0]

        if winner["engine"] == "llama":
            advice = self.advise(
                engine="llama",
                goal=goal,
                model=winner["model"]["path"],
                constraints={"min_ctx": 32768} if task in ("coding", "long_doc") else None,
                use_llm=False,
            )
        elif winner["engine"] == "maya":
            advice = self.advise(
                engine="maya",
                goal=goal,
                model=winner["maya_config"]["id"],
                constraints={"min_ctx": 32768} if task in ("coding", "long_doc") else None,
                use_llm=False,
            )
        else:
            advice = self.advise(engine="avalon", goal=goal, profile=winner.get("profile", "flagship"), use_llm=False)

        out: dict[str, Any] = {
            "task": task,
            "goal": goal,
            "selected": {
                "engine": winner["engine"],
                "model_key": winner["model_key"],
                "score": winner["score"],
                "reasons": winner["reasons"],
            },
            "alternatives": [
                {"engine": c["engine"], "model_key": c["model_key"], "score": c["score"], "reasons": c["reasons"]}
                for c in candidates[1:4]
            ],
            "advice": advice,
            "applied": None,
            "synced_agents": None,
        }

        if apply:
            out["applied"] = self.apply_config(
                engine=winner["engine"],
                config=advice["config"],
                launch=True,
                goal=goal,
                checkpoint_label=f"Before workload route ({task} -> {winner['model_key']})",
            )
            self.store.record_trial(
                engine=winner["engine"],
                model_key=winner["model_key"],
                goal=goal,
                task=task,
                config=advice["config"],
                score=winner["score"],
                ok=True,
                notes=f"Routed for workload `{task}`",
            )
            if sync_agents and self.host.sync_agents_fn:
                target_agents = agents or (self.host.coding_agents_list() if self.host.coding_agents_list else [])
                if target_agents:
                    src = "panel" if winner["engine"] == "llama" else winner["engine"]
                    out["synced_agents"] = self.host.sync_agents_fn(target_agents, src)

        return out

    # ------------------------------------------------------------ Phase 2: Speculative Decoding Auto-Pairing
    def _spec_prepare(self, model: str) -> dict[str, Any]:
        """Validate, claim the shared tune session slot and checkpoint before any relaunch."""
        self._check_lockout()
        meta = self._find_model(model)
        if not meta:
            raise ValueError("No target GGUF model found for speculative decoding tuner")
        with self._tune_lock:
            if self._tune_session and self._tune_session.get("state") == "running":
                raise RuntimeError("An auto-tune session is already running")
            self._tune_cancel.clear()
            cp = self.capture_checkpoint(
                engine="llama",
                label=f"Pre-speculation tune ({meta.get('name', 'model')})",
                reason="tune_speculation",
            )
            self._tune_session = {
                "id": f"spec-{uuid.uuid4().hex[:8]}",
                "kind": "speculation",
                "state": "running",
                "engine": "llama",
                "goal": "fastest",
                "model_key": meta.get("name") or Path(meta["path"]).name,
                "checkpoint_id": cp["id"],
                "started_ts": time.time(),
                "finished_ts": None,
                "max_trials": 0,
                "completed_trials": 0,
                "trials": [],
                "best": None,
                "log": [f"Created safety checkpoint {cp['id']} before speculative decoding tune."],
                "cancel_requested": False,
                "result": None,
            }
            sess_id = self._tune_session["id"]
        return {"meta": meta, "cp": cp, "session_id": sess_id}

    def start_speculation(
        self,
        *,
        model: str = "",
        draft_candidates: list[str] | None = None,
        apply_best: bool = True,
    ) -> dict[str, Any]:
        """Background variant of tune_speculation: returns at once, progress and the final
        result (session.result) are polled via tune_status(); cancel via stop_tune()."""
        prep = self._spec_prepare(model)

        def _job() -> None:
            try:
                self._spec_run(prep, draft_candidates=draft_candidates, apply_best=apply_best)
            except Exception as e:  # recorded in the session by _spec_run's finally
                self._tune_log(f"Speculation tune ended with error: {e}")

        t = threading.Thread(target=_job, daemon=True)
        self._tune_thread = t
        t.start()
        return self.tune_status()

    def tune_speculation(
        self,
        *,
        model: str = "",
        draft_candidates: list[str] | None = None,
        apply_best: bool = True,
    ) -> dict[str, Any]:
        """Benchmark baseline (no draft) vs candidate draft/MTP models; disable speculation if net tok/s drops."""
        prep = self._spec_prepare(model)
        self._tune_thread = threading.current_thread()
        return self._spec_run(prep, draft_candidates=draft_candidates, apply_best=apply_best)

    def _spec_run(
        self,
        prep: dict[str, Any],
        *,
        draft_candidates: list[str] | None = None,
        apply_best: bool = True,
    ) -> dict[str, Any]:
        meta, cp, session_id = prep["meta"], prep["cp"], prep["session_id"]
        outcome = "failed"
        result: dict[str, Any] | None = None
        error = ""

        def _set_session(**kv: Any) -> None:
            with self._tune_lock:
                if self._tune_session and self._tune_session.get("id") == session_id:
                    self._tune_session.update(kv)

        def _check_cancel() -> None:
            if self._tune_cancel.is_set() or self._thermal_lockout:
                raise _TuneCancelled("speculation tune cancelled")

        try:
            base_advice = self.advise(engine="llama", goal="fastest", model=meta["path"], use_llm=False)
            base_cfg = copy.deepcopy(base_advice["config"])
            base_cfg["draft"] = ""
            base_cfg["draft_max"] = 0

            # Discover draft candidates: explicit -> find_draft() beside weights -> smaller same-arch models
            discovered: list[str] = []
            if draft_candidates:
                discovered.extend([d for d in draft_candidates if d])
            else:
                side = self.host.find_draft(meta["path"])
                if side:
                    discovered.append(side)
                all_models = (self.host.scan_models() or {}).get("models") or []
                target_arch = (meta.get("arch") or "").lower()
                target_size = int(meta.get("size") or 0)
                for m in all_models:
                    if m.get("path") == meta.get("path"):
                        continue
                    if target_arch and (m.get("arch") or "").lower() == target_arch and int(m.get("size") or 0) <= target_size * 0.25:
                        discovered.append(m["path"])

            # Deduplicate
            uniq_drafts: list[str] = []
            for d in discovered:
                if d not in uniq_drafts:
                    uniq_drafts.append(d)
            _set_session(max_trials=1 + 2 * len(uniq_drafts[:3]))

            trials: list[dict[str, Any]] = []

            # 1. Baseline (speculation OFF)
            _check_cancel()
            self._tune_log("Speculation trial: baseline (no draft)…")
            ok_b, err_b = self._launch_for_trial("llama", base_cfg)
            if not ok_b:
                raise RuntimeError(f"Baseline launch without draft failed: {err_b}")
            b_bench = self._bench("llama", "standard", 96, runs=3, warmup=True)
            base_tps = float(b_bench.get("tok_s") or 0.0)
            best = {
                "label": "no-draft (baseline)",
                "draft": "",
                "draft_max": 0,
                "config": base_cfg,
                "tok_s": base_tps,
                "ttft_ms": b_bench.get("ttft_ms", 0),
                "speedup_pct": 0.0,
                "ok": True,
            }
            trials.append(best)
            _set_session(trials=list(trials), completed_trials=len(trials), best=best)

            # 2. Evaluate each draft candidate with draft_max in (8, 16)
            for dp in uniq_drafts[:3]:
                for dmax in (8, 16):
                    _check_cancel()
                    cand_cfg = copy.deepcopy(base_cfg)
                    cand_cfg["draft"] = dp
                    cand_cfg["draft_max"] = dmax
                    self._tune_log(f"Speculation trial: {Path(dp).name} (max={dmax})…")
                    ok_c, err_c = self._launch_for_trial("llama", cand_cfg)
                    if not ok_c:
                        trials.append({
                            "label": f"{Path(dp).name} (max={dmax})",
                            "draft": dp,
                            "draft_max": dmax,
                            "ok": False,
                            "error": err_c,
                        })
                        _set_session(trials=list(trials), completed_trials=len(trials))
                        continue
                    c_bench = self._bench("llama", "standard", 96, runs=3, warmup=True)
                    c_tps = float(c_bench.get("tok_s") or 0.0)
                    speedup = round(((c_tps - base_tps) / max(0.1, base_tps)) * 100.0, 1)
                    rec = {
                        "label": f"{Path(dp).name} (max={dmax})",
                        "draft": dp,
                        "draft_max": dmax,
                        "config": cand_cfg,
                        "tok_s": c_tps,
                        "ttft_ms": c_bench.get("ttft_ms", 0),
                        "speedup_pct": speedup,
                        "ok": True,
                    }
                    trials.append(rec)
                    if c_tps > best["tok_s"] * 1.02:  # require >=2% real speedup over baseline/previous
                        best = rec
                    _set_session(trials=list(trials), completed_trials=len(trials), best=best)

            speculation_enabled = bool(best.get("draft"))
            verdict = (
                f"Enabled speculative decoding with {Path(best['draft']).name} (--spec-draft-n-max {best['draft_max']}): "
                f"+{best['speedup_pct']}% net speedup ({base_tps} -> {best['tok_s']} tok/s)."
                if speculation_enabled
                else f"Kept speculative decoding OFF (baseline {base_tps} tok/s beat all draft candidates)."
            )

            if apply_best:
                _check_cancel()
                ok_w, err_w = self._launch_for_trial("llama", best["config"])
                if not ok_w:
                    raise RuntimeError(f"Applying the winning configuration failed: {err_w}")
                self.store.record_trial(
                    engine="llama",
                    model_key=meta.get("name") or Path(meta["path"]).name,
                    goal="fastest",
                    config=best["config"],
                    metrics={"tok_s": best["tok_s"], "ttft_ms": best["ttft_ms"]},
                    score=score_trial("fastest", {"tok_s": best["tok_s"], "ttft_ms": best["ttft_ms"]}, best["config"]),
                    ok=True,
                    notes=verdict,
                )

            outcome = "done"
            result = {
                "ok": True,
                "checkpoint_id": cp["id"],
                "model": meta.get("name"),
                "drafts_tested": len(uniq_drafts[:3]),
                "speculation_enabled": speculation_enabled,
                "verdict": verdict,
                "winner": best,
                "trials": trials,
            }
            return result
        except _TuneCancelled as e:
            outcome = "cancelled"
            error = str(e)
            raise RuntimeError(error) from None
        except Exception as e:
            outcome = "failed"
            error = str(e)
            self._tune_log(f"Speculation tune failed: {e}")
            raise
        finally:
            restore_res = None
            # Roll back on failure/cancel, and also when the caller did not want the winner
            # applied (otherwise the last trial config would be left running).
            if outcome != "done" or not apply_best:
                restore_res = self._tune_rollback(cp["id"], "llama")
            if result is not None:
                result["restore"] = restore_res
            _set_session(
                state=outcome,
                finished_ts=time.time(),
                restore=restore_res,
                result=result,
                error=error,
            )

    # ------------------------------------------------------------ Phase 2: Hardware-Aware HF Model/Quant Recommender
    def recommend_hf(
        self,
        *,
        query: str,
        goal: str = "balanced",
        max_repos: int = 4,
        assume_empty_gpu: bool = True,
    ) -> dict[str, Any]:
        """Search Hugging Face GGUF repos and rank best-fitting quants using MoE-aware VRAM+RAM fit math.

        When assume_empty_gpu=True (default), calculates usable VRAM from total GPU VRAM minus
        vram_reserve_mb, ignoring currently occupied VRAM (for planning a dedicated run).
        When assume_empty_gpu=False, subtracts currently used GPU VRAM so the quant fits alongside
        existing GPU workloads.
        """
        if not self.host.hf_search_fn or not self.host.hf_files_fn:
            raise RuntimeError("Hugging Face search is not available in this panel")
        vit = self.host.vitals(refresh=False)
        gpu = vit.get("gpu") or {}
        mem = vit.get("mem") or {}
        total_mb, used_mb, _ = self._device_mb(vit)
        reserve_mb = float(self.host.cfg.get("vram_reserve_mb") or 512)
        if assume_empty_gpu:
            usable_vram = max(512.0, total_mb - reserve_mb)
        else:
            usable_vram = max(512.0, total_mb - used_mb - reserve_mb)
        avail_ram_mb = max(
            1024.0,
            (float(mem.get("total_gb") or 32) - float(mem.get("used_gb") or 8)) * 1024.0,
        )

        q = query.strip()
        direct_repo = "/" in q and " " not in q
        if "gguf" not in q.lower():
            q_search = f"{q} GGUF"
        else:
            q_search = q

        repos: list[dict[str, Any]] = []
        if direct_repo:
            repos.append({"id": q, "downloads": 0})
        try:
            searched = self.host.hf_search_fn(q_search) or []
            seen = {r.get("id") for r in repos}
            for r in searched:
                if r.get("id") not in seen:
                    repos.append(r)
                    seen.add(r.get("id"))
        except Exception:
            if not direct_repo:
                raise
        moe_name_re = re.compile(r"(moe|mixtral|a\d+b|deepseek|qwen3.*next|flash.?next|\d+x\d+b)", re.I)
        quant_quality = {
            "Q8_0": 95, "Q6_K": 90, "Q5_K_M": 85, "Q5_K_S": 82,
            "Q4_K_M": 78, "IQ4_NL": 77, "IQ4_XS": 75, "Q4_K_S": 74, "Q4_0": 70,
            "Q3_K_M": 62, "IQ3_M": 60, "IQ3_XS": 56, "Q3_K_S": 54,
            "Q2_K": 42, "IQ2_XS": 38, "IQ2_XXS": 34,
        }

        recommendations: list[dict[str, Any]] = []
        for repo in repos[:max_repos]:
            rid = repo.get("id") or ""
            if not rid:
                continue
            try:
                files = self.host.hf_files_fn(rid) or []
            except Exception:
                continue
            if not files:
                continue

            size_by_path = {f["path"]: int(f.get("size") or 0) for f in files if f.get("path")}
            mmprojs = [f["path"] for f in files if "mmproj" in f["path"].lower()]
            drafts = [f["path"] for f in files if any(k in f["path"].lower() for k in ("mtp", "draft"))]
            weights = [
                f for f in files
                if "mmproj" not in f["path"].lower()
                and not any(k in f["path"].lower() for k in ("mtp", "draft"))
            ]

            # Group multi-shard GGUFs (e.g. -00001-of-00003.gguf)
            grouped: dict[str, dict[str, Any]] = {}
            for wf in weights:
                base = re.sub(r"-\d{5}-of-\d{5}\.gguf$", ".gguf", wf["path"], flags=re.I)
                g = grouped.setdefault(base, {"base": base, "files": [], "size": 0})
                g["files"].append(wf["path"])
                g["size"] += int(wf.get("size") or 0)

            repo_is_moe = bool(moe_name_re.search(rid))
            for g in grouped.values():
                size_mb = g["size"] / 1048576.0
                if size_mb < 50:
                    continue
                is_moe = repo_is_moe or bool(moe_name_re.search(g["base"]))
                kv_budget_mb = 2048.0 if goal == "max_context" else 1024.0
                moe_info = analyze_moe_mechanics(
                    {"size": g["size"], "blocks": 32, "moe": is_moe, "experts": 64 if is_moe else 0, "experts_used": 8 if is_moe else 0},
                    usable_vram_mb=usable_vram,
                    avail_ram_mb=avail_ram_mb,
                    kv_vram_mb=kv_budget_mb,
                )
                if not moe_info["feasible"]:
                    continue

                # Extract quant label
                q_match = re.search(r"(IQ\d_[A-Z]+|Q\d_K_[SML]|Q\d_K|Q\d_0|Q\d_1|F16|BF16)", g["base"], re.I)
                q_label = q_match.group(1).upper() if q_match else "GGUF"
                qual = quant_quality.get(q_label, 65)

                full_gpu = moe_info["strategy"] in ("dense_full_gpu", "moe_full_gpu")
                fit_label = "Full GPU VRAM" if full_gpu else ("MoE Hybrid (GPU+RAM)" if is_moe else "Partial Offload")

                score = float(qual)
                if goal == "fastest":
                    score += 40.0 if full_gpu else -15.0
                elif goal == "max_context":
                    headroom = usable_vram - moe_info["gpu_hot_path_mb"]
                    score += min(35.0, max(0.0, headroom / 256.0))
                elif goal == "low_vram":
                    score += max(0.0, 30.0 - (moe_info["gpu_hot_path_mb"] / 512.0))
                else:  # balanced
                    score += 20.0 if full_gpu else (12.0 if is_moe else -10.0)

                pull_files = list(g["files"])
                if mmprojs:
                    pull_files.append(mmprojs[0])
                if drafts and goal in ("fastest", "balanced"):
                    pull_files.append(drafts[0])
                pull_sizes = {p: size_by_path.get(p, 0) for p in pull_files}

                kv_headroom_mb = max(0, round(usable_vram - max(0.0, moe_info["gpu_hot_path_mb"] - kv_budget_mb)))
                recommendations.append({
                    "repo": rid,
                    "downloads": repo.get("downloads", 0),
                    "quant": q_label,
                    "base_file": g["base"],
                    "size_gb": round(g["size"] / (1024**3), 2),
                    "is_moe": is_moe,
                    "fit_label": fit_label,
                    "gpu_est_mb": moe_info["gpu_hot_path_mb"],
                    "kv_headroom_mb": kv_headroom_mb,
                    "ram_est_mb": moe_info["cpu_cold_experts_mb"],
                    "mmproj": mmprojs[0] if mmprojs else "",
                    "draft": drafts[0] if drafts else "",
                    "pull_files": pull_files,
                    "pull_sizes": pull_sizes,
                    "score": round(score, 1),
                    "notes": moe_info["notes"][:2],
                })

        recommendations.sort(key=lambda x: x["score"], reverse=True)
        return {
            "query": query,
            "goal": goal,
            "hardware_budget": {
                "gpu_name": gpu.get("name") or "GPU",
                "gpu_total_mb": round(total_mb),
                "gpu_used_mb": round(used_mb),
                "vram_reserve_mb": round(reserve_mb),
                "usable_vram_mb": round(usable_vram),
                "avail_ram_mb": round(avail_ram_mb),
                "assume_empty_gpu": bool(assume_empty_gpu),
            },
            "recommendations": recommendations[:10],
        }
