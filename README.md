# Inference Console

One web app for running local models. It manages four inference engines,
**llama.cpp**, **Strata**, **Avalon**, and **Project Maya**, plus a GGUF
library, a config-optimization agent, live telemetry, downloads, and chat, all
from a single FastAPI app at `http://127.0.0.1:8817`.

Requires Python 3.10+ (the code uses PEP 604 union types at runtime).

## Quick start

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
./venv/bin/python panel.py            # then open http://127.0.0.1:8817
```

Login uses the host account's password: a `sudo -S` check on Linux, PAM
`chkpasswd` on macOS (Touch ID setups make `sudo -S` hang). When a session expires, the page
returns to the sign-in screen instead of quietly freezing on stale data. For
always-on operation, install the systemd user unit in `deploy/` and run
`systemctl --user enable --now inference-console.service` (manages the panel at
`:8817` and one llama.cpp child on ports 8830-8839).

The panel binds `bind_host` from `config.json` (default `0.0.0.0`, so phones and
other LAN machines can reach it, over plain HTTP). Set it to `127.0.0.1` for
local-only access. Sign-in is limited to 5 attempts per IP and 8 failed attempts
overall per 5 minutes, one sudo check at a time, which keeps the panel below PAM
faillock's usual `deny=10`. State-changing `/api/*` calls must carry `X-IC: 1` or
an `Origin` matching the panel's own host:port; anything else gets a 403.

> Formerly `lfm-panel`. Config and data migrate automatically from the old
> paths on first run; `LFM_PANEL_PORT` still works as a fallback for
> `INFER_CONSOLE_PORT`.

## Engines

Each engine gets its own tab with status, launch controls, presets, and logs.
Every stopped tab has a one-click way to start: Strata starts its last-used
preset, Avalon and Maya start the selected profile or config, and the
llama.cpp tab links into the model library. Whichever engine is serving
becomes the chat backend and the coding-agent registry target automatically.
Engines are GPU-exclusive: starting one is refused while another holds VRAM,
so there is never a silent OOM.

- **llama.cpp**: launches and supervises a `llama-server` child. Presets for
  dense GPU, MoE CPU/GPU split, vision, and iGPU (Vulkan `--device` resolved
  via `--list-devices`, with a fit guard against free VRAM).
- **Strata**: wraps the `strata launch` CLI. A Start button launches the
  last-used preset with the settings it saved, in one click. The launch form
  (preset, family, quant, context, KV format, parallel, vision, MTP,
  drafting, GPU, access mode) pre-fills from that preset; empty fields keep
  Strata's own defaults. The read-only plan runs before any launch, and the
  confirm says whether the model files are already local or a download is
  coming, so nothing implies a download that is not. Preset save/delete,
  `doctor --live`, `update --check`, masked API key. A failed
  `--list-presets` run shows its error in the presets card instead of
  pretending no presets exist.
- **Avalon**: profiles (`flagship`, `prefast`, `compact`) with fit-aware
  launches (`-fit on` places dense + KV on the GPU, MoE experts in system
  memory; no hardcoded full offload), per-profile config optimizer with
  device/offload/`--n-cpu-moe`/FA/threads switches and recommendation hints,
  auto-target: newest complete Flash-Next pack enters the tab on its own
  (selectable from a dropdown, pinnable via `avalon_model`), one-click saved
  launch snapshots, LAN/API-key access, GPU-conflict guard against the other
  engines.
- **Project Maya**: serves GLM and HY4 models from a local Maya checkout
  (default `~/project-maya`) using its HIP/ROCm build (`maya-rocm`). JSON
  model configs are discovered automatically (port, quant, context, MTP, dir
  size, key state shown per config), started through the bundled `maya.py`
  launcher in its venv, one config at a time, with fast Switch between
  configs, log-parsed telemetry (prefill/generation tok/s, VRAM, routed
  experts), masked API key forwarding, and register-in-coding-agents support.
  Paths are configurable via `maya_dir` / `maya_rocm_path`.

## Requests tab and proxy

A second listener (`proxy.py`) gives clients one stable OpenAI-compatible base
URL, `http://127.0.0.1:8800/v1`, whichever engine is serving. It forwards
`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`,
`/v1/models` and Anthropic `/v1/messages`, adds the engine's API key server
side, routes by the request's `model` field (router mode and remote engines
included), and queues requests while an engine is still loading. The Requests
tab shows the queue and an inspector with TTFT, prefill/decode tok/s, cached
tokens and draft acceptance per request; bodies are captured only when
`capture_bodies` is on, and only in memory.

Settings live under `proxy` in `config.json`: `enabled` (default on), `port`
(8800), `bind` (empty = `127.0.0.1`), `require_key`, `queue_timeout_s`,
`capture_bodies`. To reach it from the LAN or tailnet, set `bind` to `0.0.0.0`
**and** a `require_key`: without one, anyone who can reach the port can use
your models, and the Requests tab warns about it.

## Remote engines

The Remote tab (`remote_engines.py`) watches `llama-server` instances on other
hosts (health, props, slots, metrics), with optional SSH unit control. Healthy
hosts become chat targets, benchmark targets and proxy backends. Hosts live
under `remote_engines.hosts` in `config.json` (base URL, API key, priority,
enabled). A host with an `rpc_endpoint` (a ggml `rpc-server`, `host:port`)
adds an experimental `--rpc` option to the llama.cpp launch dialog; it is off
unless ticked per launch, and usually slower than local over a LAN.

## Image generation

The Images tab (`image_gen.py`) runs image generation on ComfyUI servers and on
A1111-style servers (AUTOMATIC1111, Forge, SD.Next), local or on the
LAN/tailnet. Every workflow becomes a plain form: prompts, input images, seed,
size, steps and batch up front, the options a workflow author exposed next,
and models, sampler and every other widget behind expanders. Generate queues
1-8 runs (fresh or incrementing seeds; seeds that share a value, such as both
passes of a hires fix, stay linked). Results stream in with a progress bar and
a live latent preview, and outputs are proxied through the panel so the
browser never talks to the image server directly. Cancel drops pending jobs
and interrupts the running one, Free VRAM unloads models (ComfyUI `/free`,
A1111 `unload-checkpoint`), and Open in ComfyUI / Open web UI links to the
server's own editor for anything the form cannot do. A result that is one flat
colour is flagged (usually a NaN/precision failure in the model).

**ComfyUI.** The workflow picker lists the workflows saved in ComfyUI, the ones
imported into the panel, and ComfyUI's official image templates. Templates are
checked in the background against the server's installed models and nodes:
ready ones are listed, ones that only need a different precision of a model
you have (for example `krea2_turbo_fp8_scaled` when `krea2_turbo_bf16` is
installed) are listed with that model pre-selected, and the rest appear behind
"Show templates that need downloads" with download links for what is missing.

Saved UI-format workflows are converted to API prompts with the server's
`/object_info`: subgraphs are flattened (node ids become
`<instance>:<inner>`, as in ComfyUI's own export; values set on the subgraph
node apply, inputs the author exposed become the form, everything else inside
lands in an "Inside subgraphs" expander), and V3 dynamic combos, muted and
bypassed nodes, reroutes, primitive nodes and widgets converted to inputs are
handled. Custom-node graphs the converter cannot map can be exported from
ComfyUI with Workflow > Export (API) and imported as-is. Live progress uses
ComfyUI's websocket and needs the `websockets` package (in requirements.txt);
without it the tab falls back to elapsed time.

**A1111 / Forge / SD.Next.** Start the server with `--api`. These servers have
no workflows, so the tab offers a built-in text-to-image form (prompt,
negative, size, steps, CFG, sampler, scheduler, seed, batch, checkpoint,
optional hires pass) over `/sdapi/v1/txt2img`, with a panel-side queue (the
server runs one job at a time) and progress/previews from
`/sdapi/v1/progress`. Optional `--api-auth` credentials are stored with the
host. Images are saved under `~/.local/share/inference-console/image_outputs/`
(newest 400 per host).

Servers live under `image_gen.hosts` in `config.json`; imported ComfyUI
workflows under `~/.local/share/inference-console/image_workflows/`.

## Router mode

The llama.cpp tab has a router mode card (`router_mode.py`): `llama-server`
runs without `-m`, reads a generated `--models-preset` INI built from your
saved launch profiles, and loads and unloads models on demand. Chat, bench,
eval and the proxy route by model name. Settings under `router`: `enabled`,
`models_max` (1), `memory_margin_mb` (`auto` = fit estimator headroom),
`autoload`, `stop_timeout`. Needs a build whose `--help` lists
`--models-preset`.

## Optimization agent

A hybrid agent (`optimizer_agent.py`) that tunes any of the four engines:

- **Dry-run advisor**: instant config recommendations from baked-in MoE
  mechanics (attention/router/KV on GPU vs routed experts in RAM, never
  dismisses a model just because its file size exceeds VRAM), documentation
  grounding (`--help`, `strata doctor`, bundled guides), and detected
  hardware. Zero restarts.
- **Active auto-tune**: bounded launch, benchmark, iterate loop that searches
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
  (`gguf_tensors.py`), with a `--no-kv-offload` rung when KV does not fit.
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
- One-click optimizer with `balanced` / `speed` / `max_ctx` / `low_vram` targets
  (`speed` enables speculation when a draft file exists)

An **Advanced** group adds the rest of the server knobs: reasoning budget,
chat template and template file (with a preview), server tools, cache reuse,
prompt cache RAM, context checkpoints, unified KV, slot save path, idle sleep,
fit margin and fit ctx, `--swa-full`, `--no-kv-offload`, `--no-webui`. The
dialog, and the running server, export the config as a bash script, systemd
unit, `docker run` line or `--models-preset` INI section. Knobs and `--rpc`
are kept on relaunch, and every launch path (llama.cpp, Avalon, Maya, Strata)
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

## Model library

- GGUF scan with metadata: arch, quant, params, ctx_len, blocks, experts,
  imatrix, mmproj
- Multi-shard packs group into one collapsible entry (sizes summed; deleting a
  pack removes all shards)
- VRAM/RAM fit meter on every card before you launch
- Pinning and recents
- Hugging Face downloads: resumable `.part` transfers, pause/resume, disk
  space guard

## Day to day

- **Workbench UI**: left-rail workbench with a top command bar and command
  palette (**⌘K / Ctrl+K**), tabbed engine views with per-tab state. Keys
  **1-9** open tabs in sidebar order, **0** opens Settings
- **Telemetry**: live tok/s (generation & prefill), KV-cache fill, active
  parallel slots, idle auto-unload watchdog
- **Benchmarks**: one-click `standard` / `code` / `short` suites with saved
  history for comparison (throughput, not correctness)
- **Private coding eval**: real tasks from your own repos, graded by each task's
  own test command, scored per model next to the benchmarks
- **Chat**: sampling controls, edit & regenerate, Markdown/JSON export,
  backed by whichever engine is up
- **Coding-agent registry**: writes the running model into omp, pi, opencode,
  codex, aider, zed, continue, claude-code, hermes, and kimi configs, with
  API-key forwarding for engines that use one
- **Setup**: Settings installs the latest official llama.cpp release for the
  current platform (Metal / Vulkan / cpu / cuda), the Strata CLI, or builds
  Avalon from source, each behind an explicit confirm, with a streamed log
- **Panel restart**: Settings > Panel process, or the command palette, re-execs
  the panel in place. Same PID, engines keep serving, and the tab reconnects
  itself

## Private coding eval

Throughput says nothing about whether a model can actually fix code. The eval tab
runs real tasks taken from your own repositories: the checkout holds the tests that
describe a fix, the production hunks are reversed, and the task's verifier command is
the grade. The active model gets the failing output, reads files, emits edits, and is
re-run until it passes or runs out of turns. Tests are read-only; a write to a test
path or outside the repo is refused.

Manifests live at `~/.local/share/inference-console/evals/tasks.json` (override with
`eval_tasks`). `evals/README.md` has the record shape, `evals/tasks.example.json` is a
template, and `eval_max_turns` / `eval_verifier_timeout` control the loop. Each task
needs its own toolchain on the box; a missing one fails that task's setup step.

## Layout

```
panel.py                          entry point: loads the package, wires the app, compatibility facade
inference_console/config.py       paths, ports, default config, config load/save, atomic JSON writes
inference_console/procs.py        pid identity and reaping, engine lock, engine logs, LAN address
inference_console/library.py      llama-server capabilities, GGUF metadata, model scan, VRAM fit
inference_console/hardware.py     vitals (GPU, CPU, memory) and the shared GPU-busy check
inference_console/auth.py         sessions, login limiter, sudo/PAM check, CSRF guard, auth gate
inference_console/pages.py        login and index pages, /static assets
inference_console/routing.py      RouteTable: route decorators replayed on the app in order
inference_console/engines/        llama.py (ServerManager, MGR), avalon.py (SMGR), maya.py (MAYA),
                                  strata.py (Strata CLI), targets.py (which engine serves chat)
inference_console/routes/         API routes per area: llama, avalon, strata, maya, models, hf,
                                  chats, bench, eval, agent, coding_agents, system (settings, setup)
web/index.html, web/login.html    page shells ({{asset:NAME}} links to web/static)
web/static/                       app.css, app.js, login.css, login.js
optimizer_agent.py                hybrid engine-config optimization agent
agent_memory.py                   agent presets, checkpoints, persistent memory
thermal_guard.py                  graduated GPU thermal & VRAM guard
proxy.py                          stable /v1 proxy and request inspector
remote_engines.py                 remote llama-server hosts and --rpc
image_gen.py                      Images tab: hosts, ComfyUI workflows, subgraphs, templates
image_progress.py                 ComfyUI websocket progress and latent previews
image_a1111.py                    A1111 / Forge / SD.Next backend for the Images tab
router_mode.py                    llama.cpp router mode (--models-preset)
launch_knobs.py                   advanced launch knobs, slots, config export
lastgood.py                       last-good configs, A/B, regression check
hf_rank.py                        HF quant ranking by VRAM fit
notify.py                         Telegram / ntfy / webhook notifications
vram_budget.py                    measured per-process VRAM budget
gguf_tensors.py                   GGUF tensor table and MoE weight split
pam_check.py                      macOS PAM password check
deploy/inference-console.service  systemd user unit
tests/test_panel_metrics.py       stubbed unit tests
tests/test_panel_agents.py        coding-agent config writers
tests/test_panel_restart.py       panel restart, argv rebuild, session mirror
tests/test_panel_maya.py          Maya discovery, start/stop, telemetry parsing
tests/test_optimizer_agent.py     advisor, auto-tune, memory, provider presets
tests/test_eval_bench.py          eval registry, break/verify, edit protocol, guards
tests/test_panel_eval_api.py      eval HTTP surface incl. the threaded run
tests/test_web_assets.py          web/ assets: node --check, /static serving, cache headers
tests/test_package_facade.py      panel.py facade: one namespace, patch forwarding, flat routes
~/.config/inference-console/      config.json
~/.local/share/inference-console/ runtime state (logs, benchmarks, chats, agent/, evals/, sessions.json)
```

panel.py reads `web/` and imports `inference_console/` from its own directory, not the
working directory, so a deploy must copy the whole tree (`git archive` or `git clone`), not
panel.py alone. `python panel.py` stays the way to run it.

panel.py imports the package modules in the original file order and re-exports every
module global, so `panel.X` still works for tests and for lastgood.py, hf_rank.py and
proxy.py, which read the panel module at call time. Setting `panel.X` (monkeypatch) also
rebinds X in every package module holding the same object, so the code keeps the
single-namespace behaviour it was written for. tests/test_package_facade.py pins this.

## Tests

```bash
python3 -m pytest tests/
```

Host probes (nvidia-smi, /proc, llama-server health, Strata CLI) are stubbed,
so the suite runs on any machine, GPU or not.
