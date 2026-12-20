# Image generation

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

## Reference images, saving and deleting

Image inputs take a file, a paste, a drag and drop, a URL (fetched by the panel,
size-capped and checked to be an image) or one of your recent renders. Every
result can be saved under a new name, reused as a reference, or deleted
(the file itself only when ComfyUI runs on the same host as the panel).

## Free VRAM

Free VRAM reports how much it actually released. ComfyUI on ROCm can hold
memory outside PyTorch until its process exits, so when more than 2 GiB stays
in use and ComfyUI runs as a local systemd user unit, the panel offers to
restart it (refused while jobs are queued unless forced).

## Prompt bank

**Prompt bank** in the workflow header, the 📚 button under any prompt box, or
Ctrl/Cmd+K inside one opens a panel-side library
(`~/.local/share/inference-console/image_prompts.json`):

- **Prompts** with name, negative, tags, notes, star, use count and an
  optional thumbnail from a render. Search every field, filter by tags, sort by
  starred/recent, most used, newest or name, list or card view, hover preview.
- **Insert**: click replaces the prompt (and fills the negative), Shift+click
  appends. Keys: arrows, Enter, `/` search, `n` new, `e` edit, `s` star.
- **Wildcards**: `__name__` picks a random line from a saved list and
  `{a|b|c}` a random option, fresh for every run, so 4 runs give 4
  variations. A starter set (lighting, camera, mood, palette, weather) is one
  click away.
- **Quick insert**: type `/name` in a prompt box for saved prompts or
  `__na` for wildcards; Enter or Tab inserts.
- **Recent**: the last 100 prompts generated with, as written (wildcards
  intact), to star a good one later.
- **Recall**: 📝 on any render restores its prompt from ComfyUI's history;
  ★ saves it to the bank with the image as thumbnail.
- **Bulk** star, tag, untag and delete; JSON **import** merges (duplicates kept
  once with tags combined, nothing deleted) and **export** writes the same shape.
