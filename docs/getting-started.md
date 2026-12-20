# Getting started

Requires Python 3.10+ (the code uses PEP 604 union types at runtime).

## Install and run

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
