# Inference Console

[![Release](https://img.shields.io/github/v/release/jergensturdley/inference-console)](https://github.com/jergensturdley/inference-console/releases/latest)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A local AI workbench in one web app.** Launch and tune local models, watch
them run, chat with them, and generate images, from a browser on any device on
your network.

![llama.cpp page with a running model, its launch command and live telemetry](docs/img/server.png)

## New to local AI?

Start the panel and open **Home**. It looks at your computer, picks a model that
fits it, and with one click installs the engine, downloads the model, works out
the settings, starts it and checks that it answers. Nothing is downloaded before
you press the button, and the button says how much it will be. Every setting has
a **?** that explains it in one sentence.

## What it does

- **Keeps the GPU in a known state.** A top-bar VRAM stack shows who holds
  memory and releases what the panel manages in one click. Work modes switch
  sets of services (chat model, ComfyUI on a given GPU, coding model) in one
  step, waiting for queued renders and rolling back on failure. The same from
  a terminal: `ic mode coding`, `ic free comfyui`, `ic load qwen3`.
- **Runs your engines.** llama.cpp, Strata, Avalon, Keyhole and Project Maya, each with
  presets, logs and live tok/s, KV and slot telemetry. Servers started outside
  the panel (a systemd unit, another build) are detected and their launch
  config is read back into a profile.
- **Fits models to your hardware.** A GGUF library with a live fit verdict on
  every model (fits now, fits after releasing ComfyUI, too big), measured VRAM
  budgets, Hugging Face downloads ranked by fit, and
  an optimization agent that tunes for speed, long conversations or low memory use,
  tests the settings for real and explains the result in plain words.
- **One endpoint for every client.** A stable OpenAI and Anthropic compatible
  proxy at `:8800/v1` that follows whichever engine is up, with a request
  inspector, router mode for on-demand model swapping, and remote
  `llama-server` hosts.
- **Generates images.** ComfyUI and A1111/Forge servers as plain forms: live
  previews, reference images, and a prompt bank with wildcards, quick insert and
  prompt recall from any render.
- **Covers the rest.** Chat, benchmarks, a private coding eval on your own
  repos, coding-agent config registration, thermal guard and notifications.

| Model library | VRAM stack |
| --- | --- |
| ![Model library with live fit verdicts](docs/img/models.png) | ![VRAM stack popover](docs/img/vram.png) |
| **Engines and work modes** | **Prompt bank** |
| ![Engines overview](docs/img/engines.png) | ![Images tab prompt bank](docs/img/prompt-bank.png) |

## Quick start

Download the [latest release](https://github.com/jergensturdley/inference-console/releases/latest)
or clone the repo, then:

```bash
./start.sh        # sets itself up the first time, then open http://127.0.0.1:8817
```

Sign in with the host account's password. Python 3.10+. For always-on use,
install the systemd user unit in `deploy/`.

## Documentation

| | |
| --- | --- |
| [Getting started](docs/getting-started.md) | quick setup, install, sign-in, network access, files |
| [GPU memory and work modes](docs/gpu-and-modes.md) | VRAM stack, work modes, swap-to-fit, engines overview, the `ic` CLI |
| [Engines](docs/engines.md) | llama.cpp, Strata, Avalon, Keyhole, Maya, outside servers, router mode, remote hosts |
| [Proxy and requests](docs/proxy.md) | the `/v1` endpoint, queueing, request inspector |
| [Image generation](docs/images.md) | ComfyUI, A1111/Forge, reference images, prompt bank |
| [Optimizer and launch tuning](docs/optimizer.md) | agent, launch knobs, last-good configs, A/B, notifications |
| [Library and tools](docs/library-and-tools.md) | model library, chat, benchmarks, coding eval, setup |
| [Architecture and tests](docs/architecture.md) | code layout, the `panel.py` facade, test suite |

## Tests

```bash
python3 -m pytest tests/
```

Host probes are stubbed, so the suite runs on any machine, GPU or not.

## License

MIT. See [LICENSE](LICENSE).
