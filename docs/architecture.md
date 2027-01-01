# Architecture and tests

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
inference_console/engines/        llama.py (ServerManager, MGR), avalon.py (SMGR), keyhole.py (KMGR), maya.py (MAYA),
                                  strata.py (Strata CLI), match.py (which engine runs which model), targets.py (which engine serves chat)
inference_console/routes/         API routes per area: llama, avalon, keyhole, strata, maya, models, hf,
                                  chats, bench, eval, agent, coding_agents, system (settings, setup), updates
web/index.html, web/login.html    page shells ({{asset:NAME}} links to web/static)
web/static/                       app.css, app.js, login.css, login.js
optimizer_agent.py                hybrid engine-config optimization agent
agent_plain.py                    the agent's plain-language layer: tune report, checkup, glossary
agent_memory.py                   agent presets, checkpoints, persistent memory
quickstart.py                     Home: model suggestions for this computer, one-click setup job
start.sh                          creates venv/, installs requirements, starts the panel
thermal_guard.py                  graduated GPU thermal & VRAM guard
proxy.py                          stable /v1 proxy and request inspector
remote_engines.py                 remote llama-server hosts and --rpc
image_gen.py                      Images tab: hosts, ComfyUI workflows, subgraphs, templates
prompt_bank.py                    Images prompt bank: prompts, wildcards, recent log
launch_deduce.py                  launch profile from an outside server's argv, env and /props
image_progress.py                 ComfyUI websocket progress and latent previews
image_a1111.py                    A1111 / Forge / SD.Next backend for the Images tab
router_mode.py                    llama.cpp router mode (--models-preset)
launch_knobs.py                   advanced launch knobs, slots, config export
lastgood.py                       last-good configs, A/B, regression check
hf_rank.py                        HF quant ranking by VRAM fit
notify.py                         Telegram / ntfy / webhook notifications
vram_budget.py                    measured per-process VRAM budget
vram_stack.py                     who holds each GPU's memory, release, swap-to-fit verdict
modes.py                          work modes: inference unit discovery, planned transitions
scripts/ic                        command-line client (ops token, standard library only)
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
tests/test_quickstart.py          device detection, model choice per machine, the setup job
tests/test_agent_plain.py         tune report, checkup, beginner questions
tests/test_plain_ui.py            every setting has a help text, no action was lost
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

## Demo server and screenshots

`scripts/demo_server.py` runs the panel on mock data (temp HOME, a fake model
library, fake GPU vitals and telemetry, the test suite's ComfyUI double), so UI
work and screenshots never show a real machine. `scripts/docs_screenshots.py`
regenerates `docs/img/` from it.

```bash
python scripts/demo_server.py            # http://127.0.0.1:8899/demo-login
python scripts/demo_server.py --fresh    # a new install, to walk through quick setup
python scripts/docs_screenshots.py
```

## Tests

```bash
python3 -m pytest tests/
```

Host probes (nvidia-smi, /proc, llama-server health, Strata CLI) are stubbed,
so the suite runs on any machine, GPU or not.

## Releases

`.github/workflows/release.yml` runs the tests on every pull request and every push to
`master`. When they pass on `master`, it publishes a release with a zip and notes listing
the commits. Nobody edits a version number: `scripts/next_version.sh` works it
out from the commits since the last tag.

| Commits since the last release | Next version |
| --- | --- |
| any `feat!:` / `fix!:` or a `BREAKING CHANGE:` line | 2.0.0 |
| any `feat:` | 1.1.0 |
| only `docs:`, `test:`, `ci:`, `chore:`, `style:`, `refactor:` | no release |
| anything else | 1.0.1 |
