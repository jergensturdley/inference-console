# Optimization agent and launch tuning

A hybrid agent (`optimizer_agent.py`) that tunes any of the four engines. What it
says goes through `agent_plain.py`, so results come as a verdict, what each setting
means and what to do next, with flags and numbers under **Technical details**.

- **Checkup** (`GET /api/agent/checkup`, Home, or "check my setup" in the chat): one
  snapshot of the hardware, engine, running model, last crash, disk and network
  exposure, turned into findings with a button each. The chat's LLM gets the same
  facts.
- **Beginner questions** ("what should I run on this computer?", "why is it slow?",
  "what is context?") are answered from that snapshot, with or without an LLM.
- **Auto-tune report**: every run ends in the same report, whatever happened: what
  you get, what changed and why, what was tested, what to do next, and Undo. Your
  current settings are tested first, and stay unless something beats them by 3%.
- **Just recommend settings**: instant config recommendations from baked-in MoE
  mechanics (attention/router/KV on GPU vs routed experts in RAM, never
  dismisses a model just because its file size exceeds VRAM), documentation
  grounding (`--help`, `strata doctor`, bundled guides), and detected
  hardware. Zero restarts.
- **Auto-tune for me**: bounded launch, benchmark, iterate loop that searches
  for the best config per goal: `fastest`, `low_latency`, `max_context`,
  `balanced`, `low_vram`, `multi_user`.
- **Checkpoints and rollback**: every optimization snapshots the prior config;
  a dud config is one click to restore. Crash/OOM self-healing included.
- **Persistent memory** (`agent_memory.py`): what worked best per
  (model, engine, goal) is remembered across restarts, along with reusable
  presets (built-ins included) and real-world VRAM calibration.
- **Error diagnosis**: paste a launch failure and get a grounded diagnosis
  of the offending flag.
- **LLM layer (optional)**: provider presets for OpenAI, Anthropic,
  OpenRouter, Gemini, DeepSeek, xAI, Groq, Together, Fireworks, Mistral,
  Moonshot, Z.ai, Nous, Ollama, LM Studio, vLLM, or any custom
  OpenAI-compatible endpoint, with always-on model polling and a connection
  test. Falls back to the currently running local engine when no cloud
  provider is set.
- **Speculation tuning**: picks `--model-draft` / draft-length flags when a
  draft or MTP GGUF sits beside the model, and can recommend HF draft models.
- **Chat with the agent**: it acts on the selected model and asks when the
  target is ambiguous, confirms before any stop or relaunch, and takes sizes
  such as "8k context" literally. Free-form questions go to the LLM layer
  (150 s timeout for slow local models); replies render as Markdown.
- **Measured VRAM budget** (`vram_budget.py`): fit checks use real usage
  (`nvidia-smi --query-compute-apps` on NVIDIA, sysfs/fdinfo on AMD) and count
  only the panel's own engines as reclaimable, so a GPU shared with another
  process is not overcommitted. The agent and the Models fit badges use the
  same number. MoE models are sized from the GGUF tensor table
  (`gguf_tensors.py`), with a `--no-kv-offload` rung when KV does not fit. Models with
  sliding-window attention (Gemma, gpt-oss) are charged the window, not the full
  context, on the layers that use it. Apple, Intel and integrated GPUs are sized from
  `llama-server --list-devices`.
- **Commentary gate**: when the LLM layer falls back to the local engine,
  models below `agent_llm_local_min_params_b` (7) or
  `agent_llm_local_min_file_gb` (4) give no launch commentary, since small
  models make up advice.
- **Thermal guard** (`thermal_guard.py`): graduated escalation, alert-only or
  auto-acting. Level 1 ramps fans and trims the GPU power cap, Level 2
  checkpoints and downshifts to a cooler profile, Level 3 is an emergency
  killswitch, with hysteresis to restore hardware state once cooled, plus
  external VRAM-pressure alerts when another app shares the GPU.

## Launch tuning

The launch dialog exposes per-model knobs with a live VRAM recalculation and a
CLI preview:

- Context, offload (`-ngl`), threads, flash attention, KV quant (`-ctk`/`-ctv`),
  `--parallel`, batches, `--n-cpu-moe`, `--mlock`, `--no-mmap`, free-form extra flags
- Speculative decoding: `--model-draft` with `--draft-max`/`--draft-min`;
  MTP/draft GGUFs sitting beside the model are auto-detected (MTP heads use
  `draft-mtp` with 3 draft tokens, counted in the VRAM budget)
- `-ot` tensor overrides, `--tensor-split`, `--threads-batch`, `--keep`, `--jinja`
- **What matters most?** fills in the form with the agent's recommendation for any of its
  goals. A model with no saved settings starts from the balanced one, also when you press
  **Load** in the library.

An **Advanced** group adds the rest of the server knobs: reasoning budget,
chat template and template file (with a preview), server tools, cache reuse,
prompt cache RAM, context checkpoints, unified KV, slot save path, idle sleep,
fit margin and fit ctx, `--swa-full`, `--no-kv-offload`, `--no-webui`. The
dialog, and the running server, export the config as a bash script, systemd
unit, `docker run` line or `--models-preset` INI section. Knobs and `--rpc`
are kept on relaunch, and every launch path (llama.cpp, Avalon, Keyhole, Maya, Strata)
is refused during a thermal lockout.

Every flag is gated on what the binary advertises in `--help`, so older
builds never receive flags they'd reject.

## Last-good configs, A/B and notifications

- **Last-good** (`lastgood.py`): a benchmark that succeeds on a healthy engine
  records the launch as last-good for (engine, model, build), one click to
  relaunch.
- **A/B compare**: two configs (profile, last-good entry, checkpoint or the
  current launch) benchmarked on the same server, median and range per metric
  with a within-noise marker; the original launch is restored afterwards.
- **Regression check**: when the llama-server build changes and
  `lastgood.auto_regress_check` is on, the panel offers (never runs on its
  own) a re-bench of recent last-good configs and flags drops over 10%.
- **HF fit ranking** (`hf_rank.py`): Hugging Face quants are labeled fits in
  VRAM, hybrid (experts in RAM) or too big, with a pick per goal.
- **Notifications** (`notify.py`): Telegram, ntfy or a webhook, configured
  under `notify`, for downloads, tune and eval results, thermal levels,
  engine crashes and regressions.
