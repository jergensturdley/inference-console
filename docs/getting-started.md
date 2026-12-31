# Getting started

Requires Python 3.10+ (the code uses PEP 604 union types at runtime).

## The short way

```bash
./start.sh
```

It creates `venv/`, installs the requirements the first time (and again when they
change), and starts the panel. Open http://127.0.0.1:8817, sign in with this
computer's password, and Home takes it from there.

## Quick setup (Home)

**Home** (key **H**, and the first page of a new install) shows this computer in
plain words, a checkup, and one recommended model for what you want to do: chat,
coding, long documents, images or speed. The button runs these steps and shows
each one:

1. install the engine if it is missing: llama.cpp (CUDA build with its runtime for NVIDIA,
   Metal on a Mac, Vulkan otherwise; if the CUDA build does not see the card, the
   Vulkan build replaces it)
2. download the model from Hugging Face (**Stop** pauses it, **Try again** resumes)
3. work out the settings with the agent's advisor
4. start it; after a crash it applies the agent's fix and tries again, twice at most
5. ask it a short question and measure the speed
6. optionally auto-tune

Where Avalon is built, an **Engine** choice appears for every model both engines
can run. Avalon is the recommendation for Qwen3.8 Flash-Next, which it is tuned for;
other models run in it as in llama.cpp, so there llama.cpp stays first. With at least
16 GB of graphics memory and 16 GB of normal memory, Avalon's own 90 GB build of
Flash-Next is offered as a download, never as the default. Starting one of the two
engines stops the other; Strata and Maya have to be stopped by hand.

Where [Keyhole](engines.md#the-engines) is installed (one click in **Settings > Engine setup**), it is
the recommendation for Qwen4 35B models on a computer with 16 GB of graphics memory and 32 GB of normal
memory, except for long documents and images, and for Muse Glimmer 1.5 models that fit on the graphics card,
except for images. It sets itself up, so the fine-tuning step is skipped. The first start of Muse Glimmer
downloads its 1.9 GB draft model if it is missing.

Models already on disk are preferred over downloads unless a download would be
clearly better. The suggestions come from a short list in `quickstart.py`: ungated
GGUF repositories whose architecture official llama.cpp releases support, sized
with the same memory estimate as the rest of the panel. Any other model is in
**Models › Downloads**.

API: `GET /api/quickstart?use=chat`, `POST /api/quickstart/start {use, pick, engine,
tune, confirm: true}`, `GET /api/quickstart/job`, `POST /api/quickstart/cancel`,
`GET /api/agent/checkup`.

## Install by hand

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
./venv/bin/python panel.py            # then open http://127.0.0.1:8817
```

For always-on operation, install the systemd user unit in `deploy/` and run
`systemctl --user enable --now inference-console.service` (manages the panel at
`:8817` and one llama.cpp child on ports 8830-8839).

Deploys must copy the whole tree (`git archive` or `git clone`), not `panel.py`
alone: it reads `web/` and imports `inference_console/` from its own directory.

## Sign-in

Login uses the host account's password: a `sudo -S` check on Linux, PAM
`chkpasswd` on macOS (Touch ID setups make `sudo -S` hang). When a session
expires, the page returns to the sign-in screen instead of quietly freezing on
stale data.

Sign-in is limited to 5 attempts per IP and 8 failed attempts overall per 5
minutes, one sudo check at a time, which keeps the panel below PAM faillock's
usual `deny=10`. State-changing `/api/*` calls must carry `X-IC: 1` or an
`Origin` matching the panel's own host:port; anything else gets a 403.

## Network access

The panel binds `bind_host` from `config.json` (default `0.0.0.0`, so phones and
other LAN machines can reach it, over plain HTTP). Set it to `127.0.0.1` for
local-only access.

## Files

- Config: `~/.config/inference-console/config.json`
- Runtime state: `~/.local/share/inference-console/` (logs, benchmarks, chats,
  launch profiles, image prompts, agent memory, evals, sessions)

> Formerly `lfm-panel`. Config and data migrate automatically from the old
> paths on first run; `LFM_PANEL_PORT` still works as a fallback for
> `INFER_CONSOLE_PORT`.
