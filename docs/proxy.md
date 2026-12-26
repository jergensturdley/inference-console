# Proxy

A second listener (`proxy.py`) gives clients one stable OpenAI-compatible base
URL, `http://127.0.0.1:8800/v1`, whichever engine is serving. It forwards
`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`,
`/v1/models` and Anthropic `/v1/messages`, adds the engine's API key server
side, routes by the request's `model` field (router mode and remote engines
included), and queues requests while an engine is still loading. The Requests
tab shows the queue and an inspector with TTFT, prefill/decode tok/s, cached
tokens and draft acceptance per request; bodies are captured only when
`capture_bodies` is on, and only in memory.

![Proxy page with client setups](img/proxy.png)

**Connect a client** on the Proxy page has copyable setups for Claude Code,
Codex, Aider and any OpenAI-compatible client, filled in with this proxy's URLs.
**Write agent configs…** opens the coding-agent registry, which writes them
into each tool's own config file.

Settings live under `proxy` in `config.json`: `enabled` (default on), `port`
(8800), `bind` (empty = `127.0.0.1`), `require_key`, `queue_timeout_s`,
`capture_bodies`. To reach it from the LAN or tailnet, set `bind` to `0.0.0.0`
**and** a `require_key`: without one, anyone who can reach the port can use
your models, and the Proxy page warns about it.

**Strata's key.** Strata makes its own API key. The proxy asks for
it and adds it, so clients need only the proxy's key, and picks up a changed one after
a relaunch. It does this only while strangers are kept out: with a `require_key`, or
bound to this machine. A key saved in **Settings › Strata API key** wins.

**A 401 says who refused.** "The proxy refused this request" (`invalid_api_key`)
means the client's key is wrong or missing. "Strata refused this request, not the
proxy" (`engine_auth_error`) means the client's key was fine and the engine behind
the proxy wants another one.
