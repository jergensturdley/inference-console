# GPU memory, work modes and swap-to-fit

Three features keep the GPU in a known state without leaving the panel. They sit
in the top bar, so they work from any page.

## VRAM stack

The memory pill in the top bar shows the main GPU's usage. Click it or press
**V** to see who holds memory on every GPU: the panel's engines (llama.cpp,
Avalon, Keyhole, Maya, Strata), ComfyUI, and every other process.

![VRAM stack popover over the model library](img/vram.png)

**Release** stops an engine or restarts ComfyUI (on ROCm only an exit frees its
memory). **Release all** does every holder the panel manages on that GPU. Other
processes are listed but never touched. ComfyUI is never stopped with renders
queued: it restarts once its queue is empty.

Attribution (`vram_stack.py`):

- **NVIDIA**: `nvidia-smi --query-compute-apps`, per GPU.
- **AMD**: `/proc/<pid>/fdinfo` (`drm-memory-vram`, per DRM client) and KFD's
  `/sys/class/kfd/kfd/proc/<pid>/vram_*`, whichever is larger per process.
  Neither counts memory ROCm keeps cached after a process frees it. When one
  compute process is on a GPU, that remainder is credited to it and labelled as
  cache; otherwise it shows as "Not attributed". Processes of other users are
  not readable and land there too.

API: `GET /api/vram`, `POST /api/vram/evict {target}`,
`POST /api/vram/reclaim {gpu?}`, `GET /api/vram/fit?need_mb=`.

## Work modes

A mode is a saved state for some of this machine's inference services. The
mode pill (**M**) lists your modes and marks the one that matches what is
running.

![Work modes popover](img/modes.png)

The editor lists what the panel found in `~/.config/systemd/user`: units
running `llama-server`, Strata, Avalon or ComfyUI, plus the panel's own
engines. Each service is **Leave as is**, **Run** or **Stop**; ComfyUI also
takes a GPU, which moves it with a systemd drop-in. Services a mode does not
mention are never touched. CPU-only units are folded away in the editor.

Switching shows the plan first, then runs it in the background:

1. stops (engines first, ComfyUI last, after its queue empties)
2. ComfyUI GPU moves
3. starts, each waiting until the server answers (`/health`, `/system_stats`)

A thermal lockout blocks starts but not stops. A start that fails or keeps
restarting ends the switch with the last log line and offers **Restore
previous state**, which puts the touched services back as they were.
**Stop after this step** cancels between steps.

Modes live under `work_modes` in `config.json`. API: `GET`/`PUT /api/modes`,
`GET /api/modes/{id}/plan`, `POST /api/modes/{id}/apply`,
`POST /api/modes/restore`, `POST /api/modes/cancel`,
`POST /api/modes/unit {unit, action}`.

## Swap-to-fit

Every model in the library shows whether it fits on the GPU right now, using the
fit estimate (weights, KV cache, compute buffer) against the live VRAM stack:

- **Fits now**: free memory is enough. A running llama.cpp model counts as
  free, since loading replaces it.
- **Needs +N GB · releases X**: it fits once the listed holders are released,
  largest first and only as many as needed. **Load** asks once, releases them,
  then loads. A busy ComfyUI restarts after its queue and the load waits for
  you to retry.
- **Too big**: it does not fit even with everything the panel manages
  released. **Load** asks before trying; Tune & Launch can lower the context or
  offload experts.

The badges follow the VRAM stack every few seconds without reloading the list.
iGPU presets are not judged against the discrete GPU.

## Engines overview

**Engines › Overview** is one table of every engine on the machine: the panel's
engines, the inference units the mode editor found, and remote hosts, with
model, endpoint, state, Start/Stop and a link to the engine's page. Stopped
services fold into one row.

![Engines overview](img/engines.png)

## Command line (`ic`)

`scripts/ic` does the same from a terminal, with no tokens spent on an agent and
no browser. It needs only Python 3; copy or link it anywhere on your `PATH`.

1. In the panel, **Settings › Command line**: name a token (the machine it is
   for) and press **New token**. Copy the `ic setup …` line it shows once.
2. Run that line on the machine. It checks the token and saves the address and
   token to `~/.config/inference-console/ic.json` (0600).

```text
$ ic
server  no llama.cpp model loaded
mode    Image gen
gpu     Radeon RX 7900 XTX  12.1 GB / 24.0 GB  41°C  (ComfyUI 11.8 GB)

$ ic mode rp --plan
Switching to RP chat would:
  · Move comfyui to Radeon 780M (integrated)
  · Start llama-rpbizkit

$ ic mode rp
Switching to RP chat:
  ✓ Move comfyui to Radeon 780M (integrated)  9s
  ✓ Start llama-rpbizkit  10s
✓ RP chat ready
```

| Command | What it does |
| --- | --- |
| `ic` | server, work mode, GPU memory and temperature |
| `ic modes` / `ic mode NAME [--plan]` | list modes / switch (name or prefix), printing each step |
| `ic restore`, `ic cancel` | undo a failed switch / stop one after its current step |
| `ic vram` | who holds each GPU's memory |
| `ic free [WHAT\|all]` | release one holder or everything the panel manages |
| `ic models [FILTER]` | models with their fit right now |
| `ic load MODEL` | release what is in the way (asks first), load, wait until ready |
| `ic stop` | stop the panel's llama.cpp server |
| `ic unit start\|stop UNIT` | start or stop one inference systemd unit |

`-y` answers prompts (required when stdin is not a terminal), `--no-wait`
returns once a switch or load has started, `--json` prints the API response.
`IC_URL` and `IC_TOKEN` override the saved setup. The exit status is 0 on
success, 1 on failure, and 2 when `ic load` is waiting for ComfyUI's queue.

**What a token can do.** A token opens only these endpoints: reading the VRAM
stack, modes, models, status, vitals and the thermal guard; releasing VRAM;
switching, restoring and cancelling modes; starting or stopping an inference
unit; starting and stopping llama.cpp. Settings, files, chats, deleting
models, editing modes and managing tokens all stay behind the browser sign-in.
Tokens are stored as SHA-256 hashes in `api_tokens.json` (0600) under the
panel's data directory; revoke one in Settings and it stops working at once.
