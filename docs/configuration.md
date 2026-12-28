# Configuration reference

woollama is file-driven. Config lives in `$WOOLLAMA_CONFIG_DIR` (default
`$XDG_CONFIG_HOME/woollama`, i.e. `~/.config/woollama`). All three files are
optional — woollama falls back to bundled defaults for `mcp.json` and
`recipes.toml`, and to its built-in provider list when there's no
`inferencers.toml`.

| File | Purpose | Fallback |
|---|---|---|
| `mcp.json` | MCP servers to discover (tools/prompts/resources) | bundled default (hello + textops examples) |
| `recipes.toml` | Named recipes (system prompt + tools + inferencer) | bundled default |
| `inferencers.toml` | OpenAI-compatible inference backends | built-in providers only |

A fourth file, [`clients.toml`](#clientstoml), is for a router that other machines or apps use: it gives
each of them its own key.

`${VAR}` references are expanded from the environment in `mcp.json` and
`inferencers.toml` (e.g. `base_url = "${VLLM_URL}/v1"`).

`${VAR:-default}` supplies a fallback when the variable is unset **or empty** (POSIX `:-`
semantics). Use it to say a missing variable is intended:

```json
"args": ["${WOOLLAMA_EXAMPLES_DIR:-/nonexistent}/mcp-hello/server.py"]
```

The default runs to the first `}`, so it cannot itself contain one.

**A bare `${VAR}` that is not set is a hard load error.** woollama refuses the file, naming every
offending variable. This is safe to do only because `:-` exists: without a way to say "absent is
intended", refusing would break configurations that legitimately depend on an optional value —
including woollama's own bundled default.

A variable that is **set but empty** is not missing. `FOO=` is an explicit operator choice, and
treating it as an error would make being deliberate indistinguishable from a typo'd name.

The check runs on the **parsed** structure, so a `${VAR}` that appears only in documentation is
prose rather than configuration and never fails a load: `_`-prefixed keys (in JSON *and* TOML) and
TOML comments are skipped. MCP **server names** are not — `_disabled` is a server that loads, not
a comment.

It applies to `mcp.json` and `inferencers.toml`, in both implementations. `woollamad check-config`
reports it and exits non-zero, so a reload can be gated on it.

Anything security-relevant that survives the check is validated by its **consumer**, where the
consequence is known: an `Authorization` header expanding to a bare `Bearer ` invalidates that
server (see below), because there an empty value is unambiguously a missing credential.

Two things are **warned** about rather than refused, because refusing them would be wrong:

- a value inside a server's **`env` block** that resolves to empty — including via `${VAR:-}`.
  That is the one position woollama cannot check on the consumer's behalf: the consumer is a child
  process, and an empty `API_KEY=` may mean "auth disabled", "anonymous mode", or "this child will
  talk to a remote service unauthenticated". Many servers treat an empty string as absent and
  proceed.
- a **malformed** reference. `${VAR:-default}` does not nest, so `${DIR:-${HOME}/fb}` emits a
  literal `${HOME` rather than expanding it.

## `mcp.json`

Shape matches Claude Code's `mcpServers` block:

```json
{
  "mcpServers": {
    "git": {
      "command": "uvx",
      "args": ["mcp-server-git"],
      "env": { "GIT_AUTHOR_NAME": "woollama" }
    }
  }
}
```

A server is **either** a stdio subprocess (`command`) **or** a Streamable-HTTP
endpoint (`url`). Setting both is an error, as is setting neither.

| Field | Required | Description |
|---|---|---|
| `command` | one of | Executable to launch the server (stdio MCP). |
| `args` | — | Argument list (default `[]`). Stdio only. |
| `env` | — | Extra environment for the server process (default `{}`). Stdio only. |
| `url` | one of | Streamable-HTTP MCP endpoint, e.g. another woollamad's `/mcp`. |
| `headers` | — | Headers sent with every request to `url` (default `{}`). HTTP only. |

woollama starts one long-lived connection per server and aggregates their tools
(namespaced `<server>.<tool>`).

#### The `url` form — consuming a remote MCP server

Across a network, use `https` — the credential is on the wire on every request:

```json
{
  "mcpServers": {
    "shelf": {
      "url": "https://mcp.example.lan/mcp",
      "headers": { "Authorization": "Bearer ${SHELF_TOKEN}" }
    }
  }
}
```

Same host, over loopback, plain `http` is fine — nothing leaves the machine. This
is the common shape when a tools-only instance publishes to `127.0.0.1` only and
still requires its token, so the bind address isn't load-bearing for auth:

```json
{
  "mcpServers": {
    "suite": {
      "url": "http://127.0.0.1:9200/mcp",
      "headers": { "Authorization": "Bearer ${WOOLLAMA_TOKEN}" }
    }
  }
}
```

> If the *consuming* router runs in a container, `127.0.0.1` is that container's
> own network namespace, not the host's loopback. Use host networking, or address
> the host explicitly — a loopback URL that works from a shell will fail from
> inside a container, and the connection-refused error looks identical to the
> downstream being down.

Because woollama also *serves* Streamable HTTP at `/mcp`, the `url` form is how
one woollamad consumes another — an inference-holding instance reaching a
tools-only instance's namespace without either spawning the other's servers.

> **What this is verified against.**
>
> *In CI:* `woollama-server/tests/federation_auth.rs` runs two real `woollamad`
> processes — a tools-only leaf requiring a bearer on every request (loopback
> included), and a consumer reaching it over the `url` form with the credential
> from `${WOOLLAMA_TOKEN}`. It asserts the leaf's tools federate through the
> enforced credential, and that a consumer holding the *wrong* credential
> federates nothing, stays running, and says so.
>
> *End to end, with real tools:* two `woollamad` 0.13.0 processes, the downstream
> fronting DuckDB-backed MCP servers as stdio children and the consumer reaching
> it over `url`. Eleven tools federated, and a real `tools/call` through
> consumer → HTTP → downstream → stdio → server → DuckDB → a ZIM archive → back.
> Longest federated wire name was 42 characters against the 64-char limit, so the
> hash fallback does not fire at one level of federation with realistic names.
>
> **Still not covered:** a LAN hop, a reverse proxy, TLS, or a containerised
> consumer. Those remain a materially different failure surface — in particular,
> a consumer *inside* a container resolves `127.0.0.1` to its own namespace.

**Credentials go in `headers` as `${VAR}`, never inline.** There is no separate
secrets mechanism: `${VAR}` expansion already applies to `mcp.json`, the same
shape as `api_key_env` for inferencers.

Header values are validated at load. An empty value, or a bare `Authorization`
scheme with nothing after it, makes **that server** invalid: it is logged and
skipped, and the rest of `mcp.json` loads normally. This is deliberate: `${VAR}`
expansion resolves an **unset** variable to the empty string, so
`"Bearer ${SHELF_TOKEN}"` with `SHELF_TOKEN` unset would otherwise produce the
literal header `Bearer ` — a well-formed request carrying no credential, which a
permissive downstream accepts while everything reports healthy.

The same per-server scoping applies to every other invalid entry (setting both
`command` and `url`, setting neither, a non-string `env`/`headers` value): the
bad server is skipped with a warning naming it, never taking its siblings with
it. Only `mcp.json` being unparseable JSON — where nothing is recoverable —
leaves woollama with no servers at all.

### Downstream reconnect and introspection

A downstream that is unreachable at startup is retried on a per-server exponential backoff
(1s doubling to a ceiling), so a peer that comes up later is picked up without restarting
woollama. A server whose *transport* could not be built — an unusable header, say — is reported
`failed` and **not** retried: that is a config fault, and retrying it would only produce noise
until someone edits the file. With retry disabled (`WOOLLAMA_MCP_RETRY_MAX_SECS=0`) an
unreachable server is likewise reported `failed`, not `retrying` — nothing will try again, and
saying otherwise would defeat the point of distinguishing the two.

> **Reconnect covers "down at startup, comes up later" — not the reverse.** A downstream that
> dies *after* connecting is not currently re-detected: its health stays `connected` and
> `GET /v1/tools` keeps reporting its last known tool count until woollama restarts. Dispatches
> through it fail in the meantime.

| Env var | Default | Meaning |
|---|---|---|
| `WOOLLAMA_MCP_RETRY_MAX_SECS` | `60` | Backoff ceiling for downstream reconnect. `0` disables retry entirely. |
| `WOOLLAMA_MCP_MAX_NESTING` | `2` | Federation levels a re-exported tool may carry. `0` disables the cap. |

Refresh is **background-only** — a request never triggers a downstream fetch. That is
deliberate: if it did, then in a federated topology one router's `tools/list` would fetch from
the next, whose `tools/list` would fetch back, recursing at request time. Serving from a cached
snapshot is what keeps that impossible.

`WOOLLAMA_MCP_MAX_NESTING` exists because reconnect makes unbounded growth reachable. Tool names
gain one namespace level per federation hop, so in a mutual topology (A consumes B, B consumes A)
each refresh ingests a roster that already carries the previous round's nesting — one level per
tick, forever. The cap bounds it; capped tools are logged with a count rather than silently
dropped.

**`GET /v1/tools`** reports what the router actually has:

```json
{
  "tools": ["shelf.search"],
  "data":  [{"name": "mcp__shelf__search", "server": "shelf", "tool": "search"}],
  "servers": [
    {"name": "shelf", "transport": "http", "health": "connected", "tools": 1},
    {"name": "git", "transport": "stdio", "health": "retrying", "tools": 0,
     "attempts": 4, "last_error": "No such file or directory (os error 2)"}
  ]
}
```

A downstream that is **down appears here with its reason**, rather than being omitted — absence
and not-yet-connected are indistinguishable from outside, and a router showing neither would look
healthy with its tools quietly gone. Each tool names its originating server, which is how to read
a federated namespace without driving an MCP handshake by hand.

> **Check your config before a reload.** Because a bad entry is skipped rather
> than fatal, the only trace at runtime is a line in the boot log. Run
> `woollamad check-config` to make that actionable — it validates `mcp.json`,
> `recipes.toml` and `inferencers.toml`, reports which servers are usable and
> which were skipped and why, and **exits non-zero if anything is wrong**. It
> connects to nothing and binds nothing, so it is safe to run against a live
> deployment's config dir, and it is the thing to gate a `systemctl reload` (or
> a CI job) on.
>
> ```console
> $ woollamad check-config
> error: mcp.json: server 'bad' header 'Authorization' is the bare auth scheme
>        'Bearer' with no credential — an unset ${VAR} expands to nothing
> mcp.json: 1 server(s) usable (good), 1 skipped
> recipes.toml: 4 recipe(s)
> inferencers.toml: OK
> 1 problem(s) found
> ```

woollama also warns when a server sends `headers` to a plain `http://` URL that
isn't loopback, since that puts the credential on the network in cleartext on
every request.

`env` has no meaning for a `url` server (there is no child process), and the
child-env scrub below likewise applies only to the stdio form. A `url` server
also cannot be handed to **claude-code delegation**: a recipe whose tools
reference one is rejected with a 400 naming the server, rather than having the
child `claude` process connect to the downstream directly, outside woollama's
allow-list boundary.

> **The `url` form is `woollamad`-only.** The Python reference server (the
> differential-test oracle) requires `command` and will fail to load a config
> containing a `url` server. If you share one config dir between the two, keep
> `url` entries out of it.

> **Interpreter & `PATH`.** `command` is resolved against woollama's *own*
> environment when the server is spawned. A bare name (`python`, `uvx`, `node` —
> including in the `conversationStore` examples below) picks whatever is first on
> `PATH` at spawn time, which need not be the interpreter that has the server's
> dependencies when woollama runs **outside its virtualenv** (launched by an
> absolute path, or as a `systemd` unit with a minimal `PATH`). Pin `command` to an
> absolute interpreter (e.g. your venv's `python`) if startup is sensitive to
> which environment launched it.

> **On a downstream server that fails to start, the two implementations
> differ.** `woollamad` (the canonical router) logs a warning and skips it, so
> the router comes up in a known-degraded state with that server's tools absent.
> The Python reference server aborts startup instead. Don't design around either
> behaviour without checking which one you're running.

### Selecting a conversation store

An **external** conversation store makes non-claude models stateful (issue #2) —
it owns the transcript bytes while woollama stays a client. Select one with the
top-level `conversationStore` key (a sibling of `mcpServers`). woollama ships two
reference stores and the seam is transport-agnostic, so the key takes two typed
forms:

**MCP store** — a server in `mcpServers` exposing `create_thread` / `get_thread` /
`append_turn` / `delete_thread` (reference: `examples/mcp-convstore`):

```json
{
  "conversationStore": { "type": "mcp", "server": "convstore" },
  "mcpServers": {
    "convstore": {
      "command": "python",
      "args": ["${WOOLLAMA_EXAMPLES_DIR}/mcp-convstore/server.py"]
    }
  }
}
```

A bare string is shorthand for the MCP form: `"conversationStore": "convstore"`
≡ `{ "type": "mcp", "server": "convstore" }`.

**HTTP store** — a REST endpoint with `PUT`/`GET`/`PATCH`/`DELETE /threads/{id}`
(reference: `examples/rest-convstore`, file-backed so transcripts persist):

```json
{
  "conversationStore": { "type": "http", "url": "http://127.0.0.1:9000" }
}
```

| Field | Required | Description |
|---|---|---|
| `conversationStore` | — | The store to use. A string (= MCP server name), `{type:"mcp", server}`, or `{type:"http", url}`. Omitted (the default) ⇒ non-claude models are stateless. An `mcp` server not present in `mcpServers` is warned and ignored. |

Once set, **every** non-claude model (`ollama/*`, cloud providers, and
`woollama/<recipe>`) becomes stateful on `/v1/responses` + `/v1/conversations`.
See the [Conversations design](conversations-api-design.md) §10 for the contract.

### Fabric backend

The top-level `fabric` key (a sibling of `mcpServers`) puts a
[fabric](https://github.com/danielmiessler/fabric) deployment **behind woollama**:
its pattern library appears on `/w1/patterns`, and fabric's REST API is
transparently proxied at `/fabric/*`. woollama either spawns + supervises
`fabric --serve` (managed) or routes to an externally-run one (`url`).

```jsonc
{
  "fabric": {
    "managed": true,                            // spawn + supervise `fabric --serve`
    "default_model": "ollama/qwen3:14b-iq4xs"   // fabric patterns have no bound model;
                                                //   this is the fallback (and what makes
                                                //   them woollama/<name> in /v1/models)
  }
}
// or route to an externally-run fabric:
{ "fabric": { "url": "http://127.0.0.1:8999" } }
```

| Field | Required | Description |
|---|---|---|
| `managed` | — | `true` ⇒ woollama spawns + supervises `fabric --serve` (loopback). Reuse + graceful-kill: the address is persisted, so a restart reuses the live fabric; killed only on clean shutdown. |
| `url` | — | Route to an externally-run fabric at this base URL instead of spawning. Takes precedence over `managed`. |
| `command` | — | The fabric binary (default `"fabric"`, resolved on `PATH`). Used for managed `--serve` **and** for the one-shot `fabric -a` CLI on the [vision path](patterns.md#vision-image-input-for-fabric-patterns). |
| `address` | — | Fixed `host:port` to bind in managed mode (default: a persisted free loopback port). |
| `default_model` | — | Fallback `<provider>/<model>` for fabric patterns when a run omits `model`. Required for a fabric pattern to be addressable as `woollama/<name>` via `/v1/chat/completions` (which has no per-call model slot). |

> **Why here and not `inferencers.toml`?** fabric is not OpenAI-compatible, and the
> engine's `inferencers.toml` loader requires every entry to have a `base_url` —
> a fabric entry there would break config load. The fabric backend is a
> server-layer plugin, not an engine inferencer.

> **Vision needs a vision-capable model.** Image input (`image_url`) on a fabric
> pattern is dispatched via `fabric -a` (see [patterns.md](patterns.md#vision-image-input-for-fabric-patterns)).
> Pass a vision `model` (e.g. `ollama/llama3.2-vision`) on the request; a text-only
> `default_model` won't see the image.

**Resilience.** The fabric pattern list is cached and kept fresh two ways: it is
**re-sourced on a TTL** as requests arrive (fabric hot-reloads its pattern dir, so
patterns added/removed at runtime show up — eventually; the triggering call still
sees the prior list), and it is re-sourced after any respawn. In **managed** mode a
dead or hung fabric is **respawned on the same address and the request retried
once** (single-flight, so concurrent requests don't race spawns); in `url` mode
woollama re-probes but never respawns (the process isn't woollama's to own). The
TTL defaults to 60s; override with the env var `WOOLLAMA_FABRIC_REFRESH_SECS`
(`0` = refresh on every read).

Omitted (the default) ⇒ no fabric backend. See [Pattern templating](patterns.md)
for the `/w1/` + `/fabric/` surfaces, and [Extending woollama](extending.md) to
add your own backend.

## `recipes.toml`

A recipe binds a system prompt + an allow-listed tool set + an inferencer into a
single `woollama/<name>` model.

```toml
[recipes.streamer]
inferencer = "ollama/qwen3:14b-iq4xs"   # <provider>/<model> — who runs inference
system = "You are concise."             # system prompt
tools = ["hello.count_to"]              # allow-list of <server>.<tool> (may be [])

[recipes.cc-counter]
inferencer = "claude-code/haiku"        # a claude-code recipe WITH tools delegates
system = "Use the count_to tool."
tools = ["hello.count_to"]
```

| Field | Required | Description |
|---|---|---|
| `inferencer` | ✅ | `<provider>/<model>` that runs the recipe's inference. |
| `system` | ✅ | System prompt (whitespace-trimmed). |
| `tools` | ✅ | Allow-list of `<server>.<tool>` names; `[]` for a tool-less recipe. **Enforced as a security boundary** — a recipe can't call a tool outside this list (in the in-loop path *and* in claude-code delegation). |

> **Recipes are also `/w1/` patterns.** A `system` prompt may contain `{{var}}`
> tokens that the [pattern surface](patterns.md) substitutes per call (and that
> MCP clients see as prompt arguments). Plain recipes simply have no `{{var}}`.

#### `[recipes.<name>.variables.<var>]` — variable metadata (optional)

Annotate a recipe's `{{var}}` tokens with a default, an allowed-value list, and a
description. Each field is optional, and the whole overlay is optional — a recipe
with no `[variables]` table behaves exactly as before (bare names).

```toml
[recipes.streamer]
inferencer = "ollama/qwen3:14b-iq4xs"
system = "Write a {{tone}} summary in {{language}}."

[recipes.streamer.variables.tone]
default = "neutral"                      # used when the caller omits {{tone}}
choices = ["neutral", "terse", "wry"]    # surfaced for UIs; NOT enforced
description = "Writing tone"
# {{language}} needs no annotation — it stays a name-only variable.
```

| Field | Required | Description |
|---|---|---|
| `default` | — | Value substituted when the caller doesn't supply this variable on `render`/`run`. A caller-supplied value always wins; a variable with no default is left verbatim. |
| `choices` | — | The allowed values, surfaced in `/w1/patterns` discovery (e.g. for a UI picker). **Advisory only** — not server-enforced, so a caller may still pass a value outside the list. |
| `description` | — | Human-readable docs; shown in `/w1/patterns` and carried across to the MCP prompt argument. |

The overlay is keyed by variable name; the `{{var}}` tokens in `system` stay
authoritative for *which* variables exist and their order. An entry whose name
isn't actually in `system` is simply unused. Metadata applies to **native recipes
only** — fabric-library patterns carry none. See the
[`GET /w1/patterns`](patterns.md#get-w1patterns--discovery) shape for how it surfaces.

### `[patterns]` — a fabric-style pattern directory (optional)

Discover patterns from a directory of `<name>/system.md` files (e.g. fabric's
pattern library on disk), with no fabric process — woollama reads the files and
renders/runs them natively. Opt-in via a `[patterns]` block in `recipes.toml`:

```toml
[patterns]
dir = "~/.config/fabric/patterns"          # each <name>/system.md becomes a pattern
default_inferencer = "ollama/qwen3:14b-iq4xs"  # model for these patterns
```

| Field | Required | Description |
|---|---|---|
| `dir` | ✅ | Directory scanned for `<name>/system.md` files. `~` is expanded. A missing dir is ignored (no patterns). |
| `default_inferencer` | — | `<provider>/<model>` the discovered patterns run on. |

A `recipes.toml` recipe **wins** over a scanned pattern of the same name. For a
*live* fabric instance (the full library + fabric's own assembly) instead of a
file scan, use the [fabric backend](#fabric-backend) below.

## `inferencers.toml`

OpenAI-compatible backends. **Merged field-by-field over the built-ins** (`ollama`,
`anthropic`, `openai`, `groq`, `together`, `openrouter`) — a same-named entry
overlays only the keys it sets, so you can extend a built-in (e.g. add `models`
to `anthropic`) without restating its `base_url`. A *new* provider must supply
`base_url`. Pass-through covers chat (`/v1/chat/completions`), images
(`/v1/images/generations`), and embeddings (`/v1/embeddings`) — all forwarded to
the inferencer's own OpenAI-compatible endpoints under `base_url`.

```toml
# New self-hosted provider (no auth)
[inferencers.vllm]
base_url = "${VLLM_URL}/v1"
extra_body = { temperature = 0.5 }

# Surface specific cloud models in GET /v1/models (issue #3) — no base_url needed
# (extends the built-in anthropic)
[inferencers.anthropic]
models = ["claude-opus-4-8", "claude-haiku-4-5"]

# Live-discover a provider's catalog, filtered so it doesn't flood the picker
[inferencers.openrouter]
discover = true
model_patterns = ["anthropic/*", "openai/gpt-4*"]
```

| Field | Required | Description |
|---|---|---|
| `base_url` | ✅ for a new provider | OpenAI-compatible base, **without** `/chat/completions`. |
| `anthropic_base_url` | — | Native Anthropic Messages base, **without** `/messages`, for `POST /v1/messages` pass-through (e.g. `anthropic_base_url = "http://<device-ip>/v1"` on a Tiiny device, where `POST /v1/messages` answers `401` without a key while `POST /anthropic/v1/messages` is `404`). Supports `${VAR}` expansion. Inferencers without it (other than built-in `anthropic`, which uses `x-api-key` at `<base_url>/messages`) are refused with `400` (`invalid_request_error`) rather than translated. |
| `api_key_env` | — | **Name** of the env var holding the bearer key (not the key itself). Omit for no-auth (local). |
| `extra_body` | — | Fields merged into each **orchestration** request (e.g. `temperature`, ollama's `options`). **Not applied to pass-through** — a `<provider>/<model>` request is relayed as the client sent it. Set the field client-side for pass-through; it forwards faithfully. |
| `models` | — | Static model ids to list in `GET /v1/models` as `<provider>/<id>` (no key needed to *list*). |
| `discover` | — | If `true`, live-query the provider's own `/v1/models` and list those too (needs the key). `ollama` defaults to `true`. |
| `model_patterns` | — | fnmatch globs that filter `discover` results (e.g. `["claude-*"]`); empty = list all discovered. |

Models are still **routable by raw id** (`anthropic/claude-opus-4-8`) whether or
not they're listed — `models`/`discover` only control *discoverability* in
`GET /v1/models` (what a list-backed picker can offer).

### An address for each inferencer (`/<name>/v1`)

Every inferencer that is **written in this file** has its own address, with the backend's own model
ids. Set a client's base URL to it, and type the model as the backend names it:

```bash
curl http://127.0.0.1:<port>/device/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "vendor/chat-1", "messages": [{"role": "user", "content": "Hi"}]}'
```

| Address | What it does |
|---|---|
| `POST /<name>/v1/chat/completions` | As `/v1/chat/completions` with `<name>/<model>` |
| `POST /<name>/v1/messages` | As `/v1/messages`; needs `anthropic_base_url` |
| `POST /<name>/v1/embeddings`, `/images/generations` | As the same paths under `/v1` |
| `GET /<name>/v1/models` | What this inferencer can serve. For a device: what it has **installed**, with `kind` and `loaded` |
| `GET /<name>/v1/status` | For a device: `reachable`, `loaded`, `loading`, and how many requests are `running` and `waiting`. It answers within a second and never loads a model. If the device refuses the question, `error` says why. For other inferencers: only `reachable` |

- An address is a second name, not a second way in. A request there and a request at `/v1` share one
  queue, so `parallel` holds over both.
- `default` and the aliases in `virtual` work for a chat.
- `<name>/<model>` is accepted too, and `<name>/` is removed. An id that the backend lists with that
  start, such as `openrouter/auto` in a block `openrouter`, is kept. For a block with no `models` and no
  `discover`, woollama cannot know: write `openrouter/openrouter/auto`.
- `/v1` and `<name>/<model>` keep working. `/v1/responses` and recipes have no such address.
- A built-in provider has an address only if it has a block in this file.
- A block may not be called `v1`, `w1`, `mcp`, `tiiny` or `woollama`, and not `fabric` when a fabric
  backend is configured. `woollamad` then refuses to start, and `check-config` says why.

The list of installed models is read from the device and kept for a minute. If the device does not
answer, `/<name>/v1/models` shows the last list with the header `x-woollama-stale: 1`. A device block
**without** a `models` list also shows its installed models in `GET /v1/models`.

#### Errors that say what to do next

These errors carry a stable `error.code`. On `/v1/messages` they have the Anthropic form, which has no
`code`.

| HTTP | `code` | Meaning |
|---|---|---|
| 404 | `unknown_device` | No inferencer in this file has that name. The message lists the names |
| 404 | `unknown_path` | The address exists, the path does not |
| 400 | `model_missing` | The request names no model |
| 404 | `model_not_installed` | The device does not have it. The message names another device that does |
| 400 | `model_wrong_kind` | The model does something else, for example embeddings |
| 400 | `model_blocked` | The operator blocks it. The message has the reason |
| 503 | `device_busy` | The queue is full or the wait was too long. `Retry-After` is set |
| 503 | `model_loading` | The load took longer than `load_timeout` and goes on. `Retry-After: 30` |
| 502 | `device_unreachable` | Nothing answered. For an inferencer that is no device, the message has the cause |
| 502 | `device_error` | The device answered with a failure, or woollama has no key to ask it with |

A model is refused as not installed only with a list that woollama read after the request came in. With no list, or a model whose kind the device does not
give, the request goes to the device.

#### Blocking a model

```toml
[inferencers.device]
blocked = { "vendor/bad-1" = "wrong output in the test of 2026-01-02" }
```

Each key is one exact model id: no pattern, and the case matters. Each value is the reason, and the
caller sees it. A blocked model is refused at every path, recipes included, and `default` never picks
it. This is a guard against mistakes, not access control.

### Model pooling / device-aware inferencers (optional)

An inferencer that declares `management_url` becomes **device-aware**: woollama
loads models on it on demand instead of failing with a not-loaded error, resolves
stable **virtual model names**, and serializes/queues requests around the
backend's real concurrency limit — returning `503` + `Retry-After` under
backpressure instead of hanging. Fully additive: an inferencer with no
`management_url` behaves exactly as the stateless pass-through above.

```toml
[inferencers.device]
base_url = "http://127.0.0.1:8800/v1"
management_url = "http://127.0.0.1:8800"   # enables pooling for this inferencer
parallel = 1                                # concurrent requests the backend serves per model
pool_max = 2                                # max concurrently-loaded models before eviction
queue_max = 8                               # requests queued per model before 503
queue_timeout = 30                          # seconds a queued request waits before 503
load_timeout = 120                          # seconds to wait for a model to load before 503

[inferencers.device.virtual]
default = "big-model-7b"     # device/default -> whatever's currently loaded, else this
coder = "code-model-14b"     # device/coder -> code-model-14b
```

| Field | Required | Description |
|---|---|---|
| `management_url` | — | Base URL of the backend's model-management API (`GET/POST /api/v1/models/{running,start,stop}`). Its presence is what turns on pooling for this inferencer. |
| `parallel` | — | How many requests **woollama** sends the device concurrently (default `1`). It sizes both the per-model queue semaphore and one device-wide semaphore, so it caps the device's total across all models and all routes sharing the `management_url`, not each model. |
| `pool_max` | — | Max models kept loaded at once. When a new model is needed at capacity, the LRU **idle** model is evicted to fit (never a model that's in-flight or has a queued request). If every loaded model is busy, the request **waits** for one to free up rather than being refused — see *Queueing across a model swap* below. Unset ⇒ no cap and no auto-eviction. |
| `queue_max` | — | Max requests queued per model (not per device) before woollama returns `503` + `Retry-After` instead of enqueuing more. Unset ⇒ no queue-depth limit (only `queue_timeout` bounds the wait). |
| `queue_timeout` | — | Seconds a request waits for its turn before woollama gives up and returns `503` + `Retry-After` (default `30`). Bounds the waits around a load: a place in a model's queue, and — since v0.15 — a **model swap** on a full device. The load itself is bounded by `load_timeout`. |
| `load_timeout` | — | Seconds woollama waits for a model to report running after it asks the backend to start it (default `120`). Past that, the request fails with `503` (`model_loading`) and the load goes on. Raise it for large models on a slow device. A value that is not a number of seconds above `0` and at most `86400` stops the config from loading. Routes sharing a `management_url` use the **largest** value among them, and a route that omits the key counts as `120`. The Ollama management protocol has no readiness poll: `load_timeout` is the longest it waits for the `/api/generate` call that loads the model (default `120`; before, a fixed 30 s). |
| `virtual` | — | Table of alias → real model id. The reserved key `default` resolves `<provider>/default` against the backend's **current residency, read from the backend itself** at request time, falling back to this table entry if nothing is loaded. Other keys are ordinary aliases (`<provider>/<alias>` → the real id). |
| `note` | — | A short text the Tiiny web page (`/tiiny/`) shows on the device's card, for example a known fault. Display only. Not inherited from a built-in. |
| `license` | — | The Slurm license that guards the device (for example `tiiny-dev`). The Tiiny web page (`/tiiny/`) shows `held`, `free` or `unknown` for it, read from `slurm-licenses.json` in the config dir (see [Slurm license file](#slurm-licenses-json)). It never shows a job id or name, and never runs a Slurm tool. A stale, missing or malformed file, or a license the file does not list, is `unknown`; the page never guesses. Not inherited from a built-in. |

#### Model capabilities — what `default` is allowed to pick

`<provider>/default` is never asked in the abstract; it is asked **at an endpoint**. A device can
hold an embedding model, a reranker and a chat model at once, and only one of them can serve
`/v1/chat/completions`. woollama drops residents it *positively knows* cannot serve the endpoint.

**Discovered, where the backend says so.** The `device` protocol's running response carries a
sibling `instances.running[]` array with a `capabilities` list per model, in the same payload
woollama already fetches — so this costs no extra call and needs no configuration. A resident the
backend labels `embedding` or `rerank` is not a candidate for a chat request.

**Declared, for backends that publish nothing:**

```toml
[inferencers.device.capabilities]
embedding = ["*Embedding*"]
rerank    = ["*Reranker*"]
```

Each key is a capability; each value is a list of glob patterns over model ids. **Declare what a
model *is*, not what may chat.** A positive allow-list ("these models can chat") looks safer but
requires naming every model that might ever legitimately serve the endpoint — on a shared device
that means predicting what other consumers will load, and a model nobody predicted gets refused.
That failure has been observed in production. Declaring exclusions survives models you did not
foresee, because a new chat model matches none of them and stays eligible.

Declared capability is also enforced **before dispatch** and surfaced in `GET /v1/models`:

- A request naming a model declared for a different capability is refused with `400`, naming what
  the model *is*, rather than being sent to the backend. Some backends answer an unsupported
  request by failing in a way that takes the whole model service down until it is reloaded, so a
  refusal woollama can make cheaply is worth more than the backend's own answer.
- `GET /v1/models` carries a `capabilities` array on entries that have declarations. Entries
  without one are simply undeclared — **absent never means "cannot"**.

Only *declared* capability is used for those two, not discovered: discovery describes what is
currently **resident**, while both of these concern model ids that may not be loaded at all.

Precedence: **config beats discovery beats unknown**, and *unknown always means eligible*. So a
backend that publishes nothing and has no declarations behaves exactly as it did before, and an
operator correcting a backend has the last word.

**The kind of an installed model** is used as well. A device lists a `type` for each installed model
(`Text Generation`, `Text Embedding`, ...). A request for a model of a clearly wrong kind is refused, and
`default` picks only a model whose kind can chat. Declarations here win over the kind.

#### Knowing which model will actually answer

`GET /v1/models` is a catalogue: it lists what an inferencer declares plus whatever discovery
found. For a **management-capable** inferencer it also reports what is *resident right now*, so a
caller can tell "this model exists" from "this model will answer" without sending a request that
may `503` after a thirty-second load:

```json
{"id": "device/Qwen3-30B-Instruct", "object": "model", "owned_by": "device", "loaded": true}
{"id": "device/Qwen3-Coder-30B",    "object": "model", "owned_by": "device", "loaded": false}
{"id": "device/GLM-4.7-Flash",      "object": "model", "owned_by": "device",
 "loaded": true, "undeclared": true}
```

- **`loaded`** answers *"is this model in memory"* — which is **necessary but not sufficient** for
  *"will this call succeed"*. Do not build a pre-flight check on it alone. On real hardware the two
  differ in at least three ways: a resident model may not be **servable on the endpoint you called**
  (an embedding model on the chat path — see capabilities above), may **crash on certain inputs**,
  and may be **evicted by another consumer** between your check and your call. Treat it as "worth
  trying" rather than "will work".

  There is also a window where `loaded` is **affirmatively wrong** rather than merely incomplete:
  after an instance crash a backend may keep reporting the model as running — measured at 2–5
  seconds on one device, with a stale in-flight count alongside it — so `loaded: true` can describe
  a model that is already gone. That window is exactly when someone is most likely to be reading
  this field and drawing conclusions from it.
- `loaded` appears only for inferencers that declare a `management_url`. An inferencer with no pool
  cannot know, and **absent never means "no"**.
- A model that is resident but **not** in the inferencer's `models` list is still routable as
  `<provider>/<id>`, and it is the one that will answer — so it is listed, flagged `undeclared`
  because the operator did not promise it.
- If the residency read itself fails, `loaded` is omitted rather than reported as `false`: not
  seeing is not the same as not loaded.

The read shares the same coalescing window `<provider>/default` uses, so listing models does not
add a backend round trip per request.

#### Recovering from a model that disappears

A backend can drop a model woollama believes it is running — an instance crash, an eviction by
another consumer. On an upstream `5xx`, woollama re-checks what the backend is actually running and
stops believing in anything that has gone; the next request loads it again, and the drop is logged
naming the model.

This asks the backend rather than interpreting its error. Whether a particular message means
"unloaded" is vendor wording; whether a model is running is a question the backend can answer.

Recovery happens on the **next** request — the one that hit the failure still fails.

#### woollama is not the device's only consumer

Pool state is a **cache of the backend's state, not a ledger of it**. The vendor's own UI may load
models; any caller needing endpoints woollama does not serve (images, embeddings, ASR) has to
drive the backend directly, and that traffic changes residency. Exclusivity is therefore not
achievable even in principle, and two things follow:

- **`<provider>/default` reads through to the backend.** It asks what is actually running rather
  than trusting woollama's own bookkeeping, which would be empty after a restart and stale after
  anyone else's load. Concrete: without this, `default` returns *"no model is loaded"* while the
  backend is running one, or falls through to the `virtual.default` entry and evicts a perfectly
  good resident model to load it. Concrete model ids and ordinary aliases need no such round trip.
- **`parallel` bounds what woollama sends, not what the backend receives.** Another consumer can
  drive it concurrently regardless. Treat it as self-restraint, not a guarantee.

| Env var | Default | Meaning |
|---|---|---|
| `WOOLLAMA_POOL_RESIDENCY_TTL_MS` | `1000` | Coalescing window for residency reads — a burst of `default` requests shares one query. `0` reads every time. This is a *coalescing* window, not a staleness budget: it bounds request amplification, and does not license trusting the cached view for longer. |

**Inferencers sharing a `management_url` share one pool and one gate.** Two routes onto the same
device are two views of one truth, so keeping them separate meant neither saw the other's loads —
alternating between them swapped the model on *every* call — and it enforced `parallel` once per
route, **doubling** the concurrency the device actually saw. The shared gate takes the most
restrictive limit configured across them, except `queue_timeout` and `load_timeout`, where the most
forgiving value wins (a shorter wait causes spurious `503`s or `502`s on a slow device without
protecting it).

The gate covers `/v1/chat/completions`, `/v1/embeddings` and `/v1/images/generations` across
models, so with `parallel = 1` a long chat makes an embedding wait, and after `queue_timeout` that
embedding gets a `503` with `Retry-After`. A model load does not take the gate, so it can overlap a
request in flight.

#### Queueing across a model swap

On a capacity-bound device, serving model B can mean evicting model A. woollama used to answer
such a request with an immediate `503`: A was busy, so nothing was evictable, so B was treated as
unservable. But B is not unservable — it is servable after work that is already draining, and
making the caller run a retry loop over a resource woollama is already sequencing pushes a
cold-load-length decision onto every client.

A request for a non-resident model now **waits for the swap**, bounded by `queue_timeout`:

- A busy model is still never evicted. That protection is unchanged.
- While a swap is pending, arriving requests for the *resident* model queue behind it, so it can
  drain and become evictable. Without this, steady traffic for the resident model would keep it
  permanently busy and the waiter would time out anyway — a slow failure instead of a fast one.
  Only new work is held back; woollama never *chooses* to evict a model that is serving.

> **woollama not choosing to evict is not the same as nothing being interrupted**, and with
> `pool_max` unset woollama does not choose at all. It never evicts, so it simply issues the load
> and the *device* makes room however it wants. On hardware where two models cannot coexist —
> measured on an NPU where both occupy 55% — that means the device tears down an instance
> woollama never asked it to stop, and a request already dispatched to that instance dies with
> it. Measured: **one holder request lost per swap**, consistently the one issued as the swap
> began. A logging proxy in front of the device recorded **zero `stop` calls** across a full
> contention run, which is the proof: the in-flight protection did not fail, it never applied.
>
> This is not a consequence of swap queueing — it is what `pool_max` being unset means on a
> capacity-bound device. "No cap and no auto-eviction" reads as benign and is not: it hands
> eviction to the device, where none of woollama's protections reach. Tracked in #47.
>
> **With `pool_max` set, none of this happens.** The same measurement with `pool_max = 1` lost
> nothing: the holder request that previously died was queued through the swap and the swap back
> and served after 61.8s. The protections work when woollama is the party doing the evicting.

Each swap serves at least the request that caused it, so two consumers competing for one slot
alternate rather than thrash — confirmed on hardware, with no wedge, stall, or starvation.

**What a swap costs, measured** on an NPU device with two 30B-class models that cannot coexist:

| | measured |
|---|---|
| cold load, each model | 24.8s / 28.6s |
| swap under contention (the second consumer) | 32.7s |
| swap-back for the original holder | 60.3s |

Budget for the swap-back figure, not the cold-load one: under alternation a consumer waits for the
swap away *and* the swap back.

> **These waits were observed to exceed `queue_timeout` and still succeed** — 32.8s against a
> `queue_timeout` of 5. So `queue_timeout` is *not* what bounds a swap on that configuration, and
> what does is not yet established. Size it for the queue and cold-load waits it does govern
> (below); do not assume it caps a swap.

> **`queue_timeout` must exceed your backend's COLD-LOAD time, and the default may not.**
> The first request for a model that isn't resident waits for the backend to load it, and that
> is backend- and model-dependent — measured at **33s** for a 30B model on one NPU device, where
> the 30s default would have returned `503` on first use. The failure looks exactly like
> pooling being broken: the request that should have triggered the load is the one that times
> out, so the model never becomes warm and every retry repeats the wait. Measure a cold load on
> your own hardware and set `queue_timeout` comfortably above it.

Pooling applies to `/v1/chat/completions` (in both `woollama` and `woollamad`);
the `/v1/responses` path is not pooled yet. Raw real model ids remain routable
alongside virtual names — `virtual` only adds aliases, it doesn't restrict.

### Device-management protocols (`management_protocol`)

`management_url` turns pooling on; **`management_protocol` decides how woollama
talks to that backend.** Model-management APIs are bespoke per vendor — the
device's `/api/v1/models/{running,start,stop}` looks nothing like Ollama's
`/api/ps` + `keep_alive` — so the backend is pluggable, unlike the inference
surface, which has converged on OpenAI-compatible and needs only a `base_url`.

```toml
[inferencers.device]
management_url      = "${DEVICE_URL}:8800"
management_protocol = "device"   # optional — see resolution order below
```

Two presets are built in:

| name | how it lists / loads / unloads |
|---|---|
| `device` | `GET {base}/api/v1/models/running`, `POST {base}/api/v1/models/{id}/{start,stop}` |
| `ollama` | `GET {base}/api/ps`; load/unload via `POST {base}/api/generate` with `keep_alive` (`0` unloads) |

**Resolution order**, at startup, once per `management_url` — *not* once per
inferencer (see below):

1. built-in presets (`device`, `ollama`);
2. config-defined `[management_protocols.<name>]` blocks;
3. an unknown name is a clear config error — that device gets no pool, and other
   devices are unaffected;
4. **back-compat:** `management_url` with no `management_protocol` ⇒ `device`,
   so existing configs are unchanged.

A config-defined block may not shadow a built-in name; doing so is warned about
and ignored.

**A malformed block stops the daemon.** A `[management_protocols.*]` table that
cannot be parsed — no `kind`, a `kind` that isn't `"rest"` or `"ollama"`, a
`kind = "rest"` with no `endpoints`, a `running` endpoint with no `path` — is a
config error you must fix, so `woollamad` refuses to start and says which block
and which field. `check-config` reports the same thing, so you can gate a reload
on it. This is deliberate: degrading instead would start the router with pooling
silently off for every device naming a protocol, and pooling is what enforces
`parallel` — the setting that keeps a device from being wedged by concurrent
loads. An unknown protocol *name* is different, and stays a warning (above).

> **The unit of resolution is the device, not the route.** Inferencers sharing a
> `management_url` share one pool and one gate (see above), and therefore one
> protocol — resolved from whichever of them is declared **first**. Two
> consequences worth knowing before you rely on either:
>
> - A second inferencer's `management_protocol` is **ignored**, with a warning.
>   Declaring `device` on one route and `ollama` on another route to the same
>   device does not give you two backends; it gives you the first one twice.
> - An unknown protocol name disables pooling for **every** inferencer sharing
>   that `management_url`, not just the one that named it. Other devices keep
>   working; other routes onto the *same* device do not.

#### Defining your own (`[management_protocols.<name>]`)

`kind` is **required** (`"rest"` or `"ollama"`). For `kind = "rest"`, one nested
table per operation — `running`, `start`, `stop`:

```toml
[management_protocols.mybox]
kind = "rest"
  [management_protocols.mybox.endpoints.running]
  url  = "{base}/api/v1/models/running"
  path = "running"                 # dotted path to the array of loaded ids
  # id_field = "id"                # pluck a field from each element; omit ⇒ elements are strings
  [management_protocols.mybox.endpoints.start]
  url  = "{base}/api/v1/models/{id}/start"
  [management_protocols.mybox.endpoints.stop]
  url  = "{base}/api/v1/models/{id}/stop"
```

`{base}` is that inferencer's `management_url`; `{id}` is the model id. `${VAR}`
env-expansion applies as everywhere else in this file.

| field | required | notes |
|---|---|---|
| `url` | ✅ | `{base}` / `{id}` substituted. |
| `method` | — | default `GET` for `running`, `POST` for `start`/`stop`. |
| `body` | — | raw string, sent verbatim after substitution. Omit ⇒ no body. |
| `headers` | — | merged **over** the default `Authorization: Bearer <api_key_env>`; a header here wins. Matching is case-insensitive, so `authorization` replaces the default rather than duplicating it. |
| `path` | ✅ (`running`) | dotted path to the loaded-id array. |
| `id_field` | — | `running` only. |

If a `body` is set and no `Content-Type` is given, `application/json` is
assumed. With no `api_key_env` on the inferencer, no Bearer is sent.

A body-shaped backend, and one with non-Bearer auth:

```toml
[management_protocols.lmstudio]
kind = "rest"
  [management_protocols.lmstudio.endpoints.running]
  url = "{base}/api/v0/models"
  path = "data"
  id_field = "id"
  [management_protocols.lmstudio.endpoints.start]
  url     = "{base}/api/v0/models/load"
  body    = '{"model": "{id}"}'
  headers = { "Content-Type" = "application/json" }
  [management_protocols.lmstudio.endpoints.stop]
  url  = "{base}/api/v0/models/unload"
  body = '{"model": "{id}"}'

[management_protocols.vendorbox]
kind = "rest"
  [management_protocols.vendorbox.endpoints.running]
  url     = "{base}/models"
  path    = "loaded"
  headers = { "X-API-Key" = "${VENDOR_KEY}" }

[management_protocols.local-ollama]
kind = "ollama"
# keep_alive = "30m"    # optional; passed on load, unload always uses 0
```

> **A gateway may not expose every protocol's paths.** Reaching a backend
> through a reverse proxy can make one protocol work and another silently 404,
> because the two use different path prefixes. Measured on a Tiiny device, whose
> nginx proxies `/v1/*` and `/api/v1/*` from port 80 but **not** the bare
> `/api/...` paths:
>
> | path | direct to the backend port | via the port-80 gateway |
> |---|---|---|
> | `/api/v1/models/*` — used by `device` | 200 | **200** |
> | `/api/ps`, `/api/generate` — used by `ollama` | 200 | **404** |
>
> So a `management_url` pointing at the gateway can drive `device` and cannot
> drive `ollama`, while one pointing at the backend port drives both. If pooling
> reports nothing loaded on a backend you know has models, check that the
> protocol's paths actually survive whatever sits in front of it.

See also: [Pattern templating](patterns.md) · [Extending woollama](extending.md) ·
[Environment variables](environment.md) · [Security model](security.md).

## `clients.toml`

One key for each caller, and what that key may use. Without this file nothing changes:
`WOOLLAMA_TOKEN` and the rule for local callers decide, as before.

```toml
[clients.laptop]
kind   = "host"                    # host, app or user: only a label
sha256 = "<64 hex characters>"     # the hash of the key, never the key
allow  = ["device-a"]              # the inferencers it may use

[clients.web-app]
kind   = "app"
sha256 = "<64 hex characters>"
allow  = ["device-a", "device-b"]
max_requests = 2                   # optional: how many may run or wait at the same time
```

**To make a key:** `woollamad new-key laptop`. The key goes to stdout, and its block for this file goes
to stderr. woollama keeps neither. A caller sends `Authorization: Bearer <key>`.

| Setting | Meaning |
|---|---|
| `allow` | Blocks of `inferencers.toml`, built-in providers, `claude-code` or `claude-agent`. The key gets no other model, on no path. For a key without `full`, lists and errors do not name the others |
| `full = true` | Also the paths that run tools or show what other callers stored. See the next table |
| `page = true` | Only the read-only device page. Needs `allow = []` |
| `max_requests` | The next `POST` above it gets `429` with the code `key_busy`. A stream counts until its last byte |

| A key with | Reaches |
|---|---|
| `allow` | `/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/v1/embeddings`, `/v1/images/generations`, `/<name>/v1/...` |
| `page = true` | `GET /tiiny/...` |
| `full = true` | Every path. `allow` still limits the inferencers, recipes included |

Every path that is not in the table is closed to a key without `full`, also one that a later version
adds. The answer is `403` with the code `needs_full`. An inferencer that `allow` does not name gives
`403` with `not_allowed`.

Four things to know about `full`:

- Pattern backends (fabric) and downstream MCP tools do not count as inferencers. A `full` key can use
  them all.
- All `full` keys see the same stored conversations.
- The device page and some errors show the names of all inferencers to a `full` key.
- Give it to a person, not to a machine or an app.

**While `woollamad` runs,** it looks at the file every 2 seconds, and reads a change when the file has been the
same for half a second. A new key works, and a removed key stops, without a restart. A request that already runs is not cut. The log says which file is in force:

```text
woollamad: clients.toml loaded sha256=<hash of the file> keys=2
woollamad: clients.toml NOT loaded, the old keys stay in force: <reason>
```

- **To stop a key, remove its block, then look for the first line.** If the file has a mistake, the
  second line comes and the key still works.
- An empty file and a deleted file are mistakes too: the old keys stay in force. To go back to no keys at
  all, delete the file and restart.
- To put back an old version of the file can bring a stopped key back.
- At start, a file with a mistake stops `woollamad`. `woollamad check-config` tells you before.

- `allow` may name a block that is new in `inferencers.toml`. The key loads at once; the new block itself
  needs a restart.

Write the file in one step (write a new file, then rename it), so that `woollamad` never sees a half.

With this file, every TCP request needs a key, from the same machine too, and `woollamad` may listen on
a network address. `WOOLLAMA_TOKEN` keeps working beside it, if it is set, and opens everything. The
Unix socket needs no key.

The access log (the line for each request on stderr) shows the client as `key=<name>`, and `key=shared` for `WOOLLAMA_TOKEN`.

### `slurm-licenses.json`

Read by the Tiiny web page for the `license` badge. A timer on the Slurm host writes it into the config dir (the folder the router already reads; for a container, the mounted folder). The router has no Slurm tools of its own. The writer replaces the file atomically (temp file, then rename), mode 0644:

```json
{"written_at": 1766250000, "licenses": {"tiiny-dev": {"total": 1, "used": 1}}}
```

- `written_at`: Unix seconds. The file is stale when it is older than 120 s.
- `licenses`: one entry per license from `scontrol show lic`. No job ids or names: the page is readable by the whole LAN.
- Badge: `used >= total` is `held`; `used < total` is `free`. A stale, missing, unreadable or malformed file, or a license that is not listed, is `unknown`.
