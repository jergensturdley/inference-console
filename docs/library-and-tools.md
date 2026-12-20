# Model library and everyday tools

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
