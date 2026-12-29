# Engines

**Engines › Overview** lists every engine on the machine in one table (see
[GPU memory and work modes](gpu-and-modes.md#engines-overview)). Each engine
also has its own page under **Engines** with status, launch controls, presets,
and logs.
Every stopped tab has a one-click way to start: Strata starts its last-used
preset, Avalon and Maya start the selected profile or config, and the
llama.cpp tab links into the model library. Whichever engine is serving
becomes the chat backend and the coding-agent registry target automatically.
Engines are GPU-exclusive: starting one is refused while another holds VRAM,
so there is never a silent OOM.

## Load a model in the engine that runs it

The Models page checks every GGUF against Strata, Avalon, Keyhole and Maya and puts the
launch on its row: **Load in Strata**, **Load in Avalon**, **Load in Keyhole** or
**Load in Maya**.
For a model llama.cpp can load too, Avalon's button is in the row's **⋯** menu.
A model the configured llama.cpp build does not know is marked, and the engine
that can run it takes the place of Load. **Any engine** in the toolbar filters
by engine, and the command palette has the same launches.

- **Strata** uses the file where it is (`--model-path`). Its read-only plan decides
  whether the button is offered: a refused model says **Strata can't run this**,
  and clicking that shows Strata's own reason. The answer is kept for an hour or
  until the file changes; Rescan asks again. The plan runs once more before a
  launch, so a download is asked about. If another program holds port 8080, the
  launch takes the next free port up to 8085. Chat and benchmarks ask Strata for
  its API key when they need it, and so does the proxy, as long as it has a key of
  its own or only this machine can reach it. The key is not stored. The agent and
  synced agent configs only get one you set in Settings.
- **Avalon** is a llama.cpp fork, so it is offered for every GGUF whose architecture
  its build knows. The panel selects the model and starts it: Flash-Next with the
  profile chosen on the Avalon page, anything else with `everyday`. If the load
  fails, the previous model is selected again (it is not restarted). A build that
  is too old for a model's tokenizer says so instead of offering it, and one that
  is too old for its image file loads the model as text only.
- **Keyhole** is offered for Qwen4 35B files. Its own `inspect` reads the file's header
  and has the last word, and it also says which draft file fits.
- **Maya** starts the config that uses the model. If there is none, **Set up for
  Maya** runs Maya's own `--setup` on your files as a background job, without a
  model download. Follow or cancel it under **Settings > Engine setup**; when
  it ends you get a Load button. This covers GLM-5.3 GGUFs, Qwen4 MoE GGUFs,
  files Maya published (`...-Maya-XS`) and GLM or MiniMax EXL3 folders.

**Also in Strata and Maya**, below the library, lists what those engines have
outside the model directories, plus `.strata` files and EXL3 folders found in
them. If another engine or ComfyUI holds the GPU, the launch offers to release
it and retries. Matching reads file headers, names and configs
(`engines/match.py`); the engine always has the last word.

## The engines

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
- **Avalon**: profiles (`flagship`, `prefast`, `compact` for Flash-Next, `everyday`
  for any other model; never more context than the model supports, and a
  micro-batch of at most 1,024 for models other than Flash-Next, which run out of
  GPU memory on long prompts with more) with fit-aware
  launches (`-fit on` places dense + KV on the GPU, MoE experts in system
  memory; no hardcoded full offload), per-profile config optimizer with
  device/offload/`--n-cpu-moe`/FA/threads switches and recommendation hints,
  auto-target: newest complete Flash-Next pack enters the tab on its own (the
  dropdown has every model Avalon can load, pinnable via `avalon_model`), one-click saved
  launch snapshots, LAN/API-key access, GPU-conflict guard against the other
  engines. While a model loads, the page shows how much of its file has been read
  and for how long. A server that has stopped answering is shown as such.
- **Keyhole** ([iTroy0/Keyhole](https://github.com/iTroy0/Keyhole)): runs Qwen4 35B and its
  fine-tunes through Vulkan, and decides by itself what goes on the card, so there is
  nothing to tune: pick a model and a conversation length. **Settings > Engine setup**
  installs it into `~/keyhole` (Linux, x86-64): the release and the draft model this panel
  was tested with, checked by SHA-256. A newer `Keyhole-<version>` folder unpacked there by
  hand is used instead. It listens on 127.0.0.1:8087 only; other computers reach it through
  the [proxy](proxy.md). It answers one request at a time, and the panel starts it text only.
  Measured on an RX 7900 XT (20 GB) with the same 31 GB Qwen4 35B file and 131,072 tokens of
  context:

  | | Writes | Reads a long prompt |
  |---|---:|---:|
  | Keyhole, with the draft model | 268 to 355 tok/s | about 1,970 tok/s |
  | Keyhole, without it | 170 tok/s | not measured |
  | Avalon, without a draft | 117 tok/s | about 3,700 tok/s |

  So quick setup recommends Keyhole for these models, except for long documents.
- **Project Maya**: serves GLM and HY4 models from a local Maya checkout
  (default `~/project-maya`) using its HIP/ROCm build (`maya-rocm`). JSON
  model configs are discovered automatically (port, quant, context, MTP, dir
  size, key state shown per config), started through the bundled `maya.py`
  launcher in its venv, one config at a time, with fast Switch between
  configs, log-parsed telemetry (prefill/generation tok/s, VRAM, routed
  experts), masked API key forwarding, and register-in-coding-agents support.
  Paths are configurable via `maya_dir` / `maya_rocm_path`.

## Servers started outside the panel

A `llama-server` the panel did not launch is picked up and shown on the
llama.cpp tab with live telemetry when it is the configured build on any port,
another build on a llama port (`port_base` or `llama_port`), or another build
on any port that a systemd service runs on a GPU (for example a model's own
unit). CPU-only helpers and shell-started processes on other ports are left
alone. The idle watchdog never stops an outside server, and Stop goes through
`systemctl --user stop` when a unit owns it.

**Launch config deduction.** The panel reads the server's argv, its
`LLAMA_ARG_*` environment and `/props`, and maps them onto a launch profile:
preset, context, GPU layers, threads, flash attention, KV types, batches,
parallel slots, MoE offload, `-ot`, tensor split, draft model and knobs.
Flags with no form field (samplers, `--chat-template-kwargs`, `--device`)
travel in extra args unchanged; a custom `--alias` is kept, and a text-only
server whose model has an mmproj beside it gets `--no-mmproj`. Host, port and
`--metrics` are left to the panel, and the API key is never copied. A model
with no saved profile gets the deduced one automatically; **Launch config…** on
the server card shows each value with the flag it came from, the differences
from the saved profile, and saves it on request.

## Router mode

The llama.cpp tab has a router mode card (`router_mode.py`): `llama-server`
runs without `-m`, reads a generated `--models-preset` INI built from your
saved launch profiles, and loads and unloads models on demand. Chat, bench,
eval and the proxy route by model name. Settings under `router`: `enabled`,
`models_max` (1), `memory_margin_mb` (`auto` = fit estimator headroom),
`autoload`, `stop_timeout`. Needs a build whose `--help` lists
`--models-preset`.

## Remote engines

**Engines › Remote** (`remote_engines.py`) watches `llama-server` instances on other
hosts (health, props, slots, metrics), with optional SSH unit control. Healthy
hosts become chat targets, benchmark targets and proxy backends. Hosts live
under `remote_engines.hosts` in `config.json` (base URL, API key, priority,
enabled). A host with an `rpc_endpoint` (a ggml `rpc-server`, `host:port`)
adds an experimental `--rpc` option to the llama.cpp launch dialog; it is off
unless ticked per launch, and usually slower than local over a LAN.
