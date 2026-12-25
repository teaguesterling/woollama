//! Recipe + MCP-server config loading — ported from Python `woollama.config`.
//!
//! A user file in `config_dir()` is used if present, else the bundled default
//! (embedded from this crate's own `defaults/` so the crate is self-contained for a
//! crates.io publish). Those vendored copies are kept byte-identical to the Python
//! package's `src/woollama/defaults/` by `tests/defaults_sync.rs`. `${VAR}` in mcp.json
//! is expanded from the environment at load time.

use std::collections::HashMap;

use serde_json::Value;
use woollama_engine as engine;

const DEFAULT_RECIPES: &str = include_str!("../defaults/recipes.toml");
const DEFAULT_MCP: &str = include_str!("../defaults/mcp.json");

/// Where a recipe came from — surfaced in `GET /w1/patterns` as `"recipe"` (hand-authored
/// in recipes.toml) or `"fabric"` (auto-discovered from a `[patterns]` directory scan).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PatternSource {
    Recipe,
    Fabric,
}

impl PatternSource {
    pub fn as_str(self) -> &'static str {
        match self {
            PatternSource::Recipe => "recipe",
            PatternSource::Fabric => "fabric",
        }
    }
}

/// A composed recipe: a system prompt + an inferencer + an allow-list of namespaced
/// `<server>.<tool>` names (+ optional per-recipe inference params).
///
/// Recipes double as woollama's `/w1/` **patterns**: `system` may carry `{{var}}` tokens
/// that [`Recipe::render`] substitutes immediately before dispatch (the one templating
/// primitive — `woollama-engine` stays parity-locked and never sees a `{{var}}`).
#[derive(Clone)]
pub struct Recipe {
    pub inferencer: String,
    pub system: String,
    pub tools: Vec<String>,
    pub params: Option<Value>,
    pub source: PatternSource,
    /// Optional per-variable metadata, keyed by variable name, from
    /// `[recipes.<name>.variables.<var>]` in recipes.toml. A **server-layer overlay** only:
    /// it enriches `/w1/patterns` discovery (defaults/choices/description) and supplies
    /// `default`s at render time, but is never sent to the parity-locked engine
    /// (`to_value` ignores it). [`scan_vars`] stays authoritative for *which* `{{var}}`s
    /// exist and their order; an entry whose name isn't in `system` is simply unused.
    /// Native recipes only — fabric patterns carry no metadata (always empty).
    pub variables: HashMap<String, VarMeta>,
}

/// Author-supplied metadata for one `{{var}}` of a native recipe. Every field is optional;
/// absent fields are omitted from the `/w1/patterns` JSON (no `null` noise).
#[derive(Clone, Default)]
pub struct VarMeta {
    /// Value to substitute when the caller doesn't supply this variable. Caller-supplied
    /// always wins; a variable with no default and no caller value is left verbatim.
    pub default: Option<Value>,
    /// The allowed values, surfaced for discovery (so a UI can render a picker). **Not**
    /// server-enforced — a caller may still pass a value outside this list.
    pub choices: Option<Vec<Value>>,
    /// Human-readable description of the variable.
    pub description: Option<String>,
}

impl Recipe {
    /// The engine's recipe shape (what `build_setup` reads).
    pub fn to_value(&self) -> Value {
        let mut v = serde_json::json!({
            "inferencer": self.inferencer, "system": self.system, "tools": self.tools,
        });
        if let Some(p) = &self.params {
            v["params"] = p.clone();
        }
        v
    }

    /// Render a pattern for one call: clone the recipe, substitute each `{{k}}` in `system`
    /// with its value, and (if given) override the bound `inferencer` with `model_override`.
    ///
    /// Substitution is a **dumb string replace** — byte-for-byte fabric's
    /// `sysp.replace("{{"+k+"}}", str(v))` (`cosmic-fabric/src/core.py:359`). No template
    /// engine: a new dep would diverge from fabric's exact output. A non-string value uses
    /// its JSON rendering; unsupplied `{{x}}` tokens are left verbatim. This is a pure
    /// server-layer transform applied before the existing orchestration path runs.
    pub fn render(&self, variables: &serde_json::Map<String, Value>, model_override: Option<&str>) -> Recipe {
        Recipe {
            inferencer: model_override.map(String::from).unwrap_or_else(|| self.inferencer.clone()),
            system: render_system(&self.system, variables),
            tools: self.tools.clone(),
            params: self.params.clone(),
            source: self.source,
            variables: self.variables.clone(),
        }
    }

    /// Merge author-configured `default`s into the caller's variables for a native recipe:
    /// any variable with a configured default that the caller did **not** supply gets the
    /// default. Caller-supplied always wins; a variable with no default stays absent (and is
    /// left verbatim by [`render_system`]). The one place defaults are applied — both
    /// `/w1/patterns/{name}/render` and `/run` route through it so they can't diverge.
    pub fn apply_defaults(&self, variables: &serde_json::Map<String, Value>) -> serde_json::Map<String, Value> {
        let mut merged = variables.clone();
        for (name, meta) in &self.variables {
            if let Some(def) = &meta.default {
                merged.entry(name.clone()).or_insert_with(|| def.clone());
            }
        }
        merged
    }
}

/// Substitute `{{k}}` → value in a system prompt (the shared primitive behind
/// [`Recipe::render`] and the fabric-sourced render path, which has only a raw system string,
/// not a `Recipe`). Dumb string replace — byte-for-byte fabric's `sysp.replace`. A non-string
/// value uses its JSON rendering; unsupplied tokens stay verbatim.
pub fn render_system(system: &str, variables: &serde_json::Map<String, Value>) -> String {
    let mut out = system.to_string();
    for (k, v) in variables {
        let rep = match v {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        out = out.replace(&format!("{{{{{k}}}}}"), &rep);
    }
    out
}

/// The variable names a pattern exposes — every distinct `{{name}}` token scanned from a
/// system prompt, in first-seen order. A name is accepted only if it is non-empty and made
/// of identifier chars (`[A-Za-z0-9_.-]`), so prose like `{{ not a var }}` is ignored.
/// This is authoritative for *which* variables a pattern exposes and their order; native
/// recipes may additionally carry a [`Recipe::variables`] metadata overlay (defaults/
/// choices/description), keyed by these names. fabric patterns carry no overlay, so names
/// are all `/w1/patterns` surfaces for them.
pub fn scan_vars(system: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes = system.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'{' && bytes[i + 1] == b'{' {
            if let Some(end) = system[i + 2..].find("}}") {
                let name = system[i + 2..i + 2 + end].trim();
                let ok = !name.is_empty()
                    && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
                if ok && !out.iter().any(|n| n == name) {
                    out.push(name.to_string());
                }
                i += 2 + end + 2;
                continue;
            }
        }
        i += 1;
    }
    out
}

impl McpServerSpec {
    /// Which transport this server uses, for operator-facing status.
    pub fn transport_name(&self) -> &'static str {
        match self {
            McpServerSpec::Stdio(_) => "stdio",
            McpServerSpec::Http(_) => "http",
        }
    }
}

/// A parsed `mcp.json`: the usable servers, the per-server errors (entries that were skipped —
/// a bad entry never costs its siblings), and operator warnings that don't invalidate an entry.
pub type McpConfigLoad = (HashMap<String, McpServerSpec>, Vec<String>, Vec<String>);

/// A downstream MCP server. Matches Claude Code's mcp.json shape, extended with a `url` form
/// (issue #19) for a Streamable-HTTP endpoint instead of a spawned subprocess.
#[derive(Clone, Debug)]
pub enum McpServerSpec {
    Stdio(StdioSpec),
    Http(HttpSpec),
}

/// A downstream MCP server reached over Streamable HTTP at `url` (issue #19) — the form that lets
/// one woollamad consume another's `/mcp` surface. No child process, so the stdio env scrub has
/// no meaning here; credentials ride `headers` via the existing `${VAR}` expansion.
#[derive(Clone)]
pub struct HttpSpec {
    pub url: String,
    pub headers: HashMap<String, String>,
}

/// Hand-written so header VALUES never reach a log line, a panic message, or a `{:?}`.
/// They carry bearer tokens; the names are enough to debug a misconfiguration. The URL keeps only
/// its scheme+authority+path — a query string can itself carry a credential (`?token=…`).
impl std::fmt::Debug for HttpSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut names: Vec<&str> = self.headers.keys().map(String::as_str).collect();
        names.sort_unstable();
        let url = self.url.split(['?', '#']).next().unwrap_or("");
        f.debug_struct("HttpSpec").field("url", &url).field("headers", &names).finish()
    }
}

/// A downstream MCP server spawned as a child process, speaking MCP over stdio.
#[derive(Clone)]
pub struct StdioSpec {
    pub command: String,
    pub args: Vec<String>,
    /// Extra environment for the spawned server, merged OVER the scrubbed base env
    /// (`mcp_registry::merged_env`) — explicit entries win, but nothing arrives by
    /// inheritance. Restores parity with the Python reference, which parses this key
    /// (`config.py:136`) and hands it to `StdioServerParameters.env` (`manager.py:89`)
    /// rather than argv, where a secret would show up in `ps`.
    pub env: HashMap<String, String>,
}

/// Hand-written for the same reason as [`HttpSpec`]'s: `env` is a documented, deliberate home for
/// a provider key (see `mcp_registry::merged_env` and the test that pins it), so a derived
/// `Debug` would print secrets into any `{:?}`, log line, or panic message. Names only.
impl std::fmt::Debug for StdioSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut names: Vec<&str> = self.env.keys().map(String::as_str).collect();
        names.sort_unstable();
        f.debug_struct("StdioSpec")
            .field("command", &self.command)
            .field("args", &self.args)
            .field("env", &names)
            .finish()
    }
}

fn read_user_or_default(filename: &str, default: &str) -> String {
    let path = engine::config_dir().join(filename);
    std::fs::read_to_string(&path).unwrap_or_else(|_| default.to_string())
}

/// Resolve `WOOLLAMA_EXAMPLES_DIR` so the bundled-default `mcp.json`'s
/// `${WOOLLAMA_EXAMPLES_DIR}/mcp-*/server.py` references expand to a real path. We set the
/// process env (not just return a value) so the existing `engine::expand_env` picks it up —
/// the same approach as Python `config._expand_env`. Precedence:
///   1. an explicit `WOOLLAMA_EXAMPLES_DIR` (operator / config override) ALWAYS wins;
///   2. examples shipped ALONGSIDE the binary (`<exe-dir>/examples`) — the default for a
///      packaged install (the dir is 116K, so it ships with the binary);
///   3. the source checkout's `examples/` (`<crate>/../examples`) — dev runs, `cargo run`,
///      and the integration suite spawning `target/<profile>/woollama-server`.
///
/// If none exist it stays unset, so the bundled example servers are cleanly SKIPPED rather
/// than spawned from a bogus empty path (the bug the live oracle surfaced). Idempotent —
/// resolves to a deterministic value, safe to call once per `build_state`.
pub fn ensure_examples_dir() {
    // A candidate counts only if it actually holds the example servers — guards against
    // matching a bare `examples/` dir that means something else (notably cargo's reserved
    // `target/<profile>/examples`, where `cargo build --example` artifacts land).
    let is_examples = |p: &std::path::Path| p.join("mcp-hello").join("server.py").is_file();

    if std::env::var("WOOLLAMA_EXAMPLES_DIR").map(|v| !v.is_empty()).unwrap_or(false) {
        return; // (1) explicit override wins
    }
    // (2) shipped alongside the binary
    if let Ok(exe) = std::env::current_exe() {
        if let Some(cand) = exe.parent().map(|d| d.join("examples")) {
            if is_examples(&cand) {
                std::env::set_var("WOOLLAMA_EXAMPLES_DIR", cand);
                return;
            }
        }
    }
    // (3) source checkout (dev / cargo run / integration suite)
    let repo_examples = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().map(|p| p.join("examples"));
    if let Some(cand) = repo_examples {
        if is_examples(&cand) {
            std::env::set_var("WOOLLAMA_EXAMPLES_DIR", cand);
        }
    }
}

pub fn load_recipes() -> Result<HashMap<String, Recipe>, String> {
    let text = read_user_or_default("recipes.toml", DEFAULT_RECIPES);
    let v: Value = toml::from_str(&text).map_err(|e| format!("recipes.toml parse error: {e}"))?;
    let mut out = HashMap::new();
    if let Some(recipes) = v.get("recipes").and_then(Value::as_object) {
        for (name, r) in recipes {
            out.insert(
                name.clone(),
                Recipe {
                    inferencer: r.get("inferencer").and_then(Value::as_str).unwrap_or("").to_string(),
                    system: r.get("system").and_then(Value::as_str).unwrap_or("").to_string(),
                    tools: r
                        .get("tools")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(|t| t.as_str().map(String::from)).collect())
                        .unwrap_or_default(),
                    params: r.get("params").filter(|p| !p.is_null()).cloned(),
                    source: PatternSource::Recipe,
                    variables: parse_var_meta(r.get("variables")),
                },
            );
        }
    }
    Ok(out)
}

/// Parse a `[recipes.<name>.variables]` table (var-name → `{default, choices, description}`)
/// into the [`Recipe::variables`] overlay. Anything that isn't a table, or a var entry that
/// isn't a table, yields an empty map / skipped entry — a malformed overlay degrades to
/// name-only discovery rather than failing the whole recipe load.
fn parse_var_meta(v: Option<&Value>) -> HashMap<String, VarMeta> {
    let mut out = HashMap::new();
    if let Some(table) = v.and_then(Value::as_object) {
        for (name, meta) in table {
            let Some(meta) = meta.as_object() else { continue };
            out.insert(
                name.clone(),
                VarMeta {
                    default: meta.get("default").filter(|d| !d.is_null()).cloned(),
                    choices: meta.get("choices").and_then(Value::as_array).cloned(),
                    description: meta.get("description").and_then(Value::as_str).map(String::from),
                },
            );
        }
    }
    out
}

/// Expand a leading `~` / `~/` in a config path against `$HOME`. (`${VAR}` is handled
/// elsewhere by `engine::expand_env`; this only covers the home shorthand.)
fn expand_tilde(p: &str) -> std::path::PathBuf {
    if p == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return std::path::PathBuf::from(home);
        }
    } else if let Some(rest) = p.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return std::path::Path::new(&home).join(rest);
        }
    }
    std::path::PathBuf::from(p)
}

/// Discover fabric-style patterns from the optional `[patterns]` block in recipes.toml:
/// ```toml
/// [patterns]
/// dir = "~/.config/fabric/patterns"
/// default_inferencer = "ollama/qwen3:14b-iq4xs"
/// ```
/// For each `<dir>/<name>/system.md`, build a `Recipe { system: <file>, inferencer:
/// default_inferencer, tools: [], source: Fabric }`. This is **read-only file parsing** —
/// no `fabric --serve` dependency. Opt-in: with no `[patterns]` block (the bundled default)
/// this returns empty. A missing/unreadable `dir` degrades to empty rather than erroring.
/// `recipes.toml` wins on a name collision — the caller merges with `or_insert`.
pub fn load_patterns() -> Result<HashMap<String, Recipe>, String> {
    let text = read_user_or_default("recipes.toml", DEFAULT_RECIPES);
    let v: Value = toml::from_str(&text).map_err(|e| format!("recipes.toml parse error: {e}"))?;
    let Some(p) = v.get("patterns").and_then(Value::as_object) else {
        return Ok(HashMap::new());
    };
    let dir_raw = p.get("dir").and_then(Value::as_str).unwrap_or("");
    if dir_raw.is_empty() {
        return Ok(HashMap::new());
    }
    let default_inferencer = p.get("default_inferencer").and_then(Value::as_str).unwrap_or("").to_string();
    let dir = expand_tilde(dir_raw);
    let mut out = HashMap::new();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Ok(out); // missing dir → no patterns (not fatal)
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Ok(system) = std::fs::read_to_string(path.join("system.md")) else {
            continue;
        };
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        out.insert(
            name.to_string(),
            Recipe {
                inferencer: default_inferencer.clone(),
                system,
                tools: Vec::new(),
                params: None,
                source: PatternSource::Fabric,
                variables: HashMap::new(),
            },
        );
    }
    Ok(out)
}

/// The external conversation store (issue #2), from the top-level `conversationStore`
/// key in mcp.json. None ⇒ non-claude models stay stateless.
pub enum ConvStoreConfig {
    Mcp { server: String },
    Http { url: String },
}

pub fn load_conversation_store() -> Result<Option<ConvStoreConfig>, String> {
    let raw = read_user_or_default("mcp.json", DEFAULT_MCP);
    reject_missing_vars(&raw)?;
    let text = engine::expand_env(&raw);
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("mcp.json parse error: {e}"))?;
    match v.get("conversationStore") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(ConvStoreConfig::Mcp { server: s.clone() })),
        Some(Value::Object(o)) => match o.get("type").and_then(Value::as_str) {
            Some("mcp") => {
                let server = o
                    .get("server")
                    .and_then(Value::as_str)
                    .ok_or("conversationStore type 'mcp' needs a string 'server'")?
                    .to_string();
                Ok(Some(ConvStoreConfig::Mcp { server }))
            }
            Some("http") => {
                let url = o
                    .get("url")
                    .and_then(Value::as_str)
                    .ok_or("conversationStore type 'http' needs a string 'url'")?
                    .to_string();
                Ok(Some(ConvStoreConfig::Http { url }))
            }
            other => Err(format!("unknown conversationStore type {other:?} (expected 'mcp' or 'http')")),
        },
        Some(_) => Err("'conversationStore' must be a string or an object with a 'type'".to_string()),
    }
}

/// The managed/routed fabric backend (Part 2), from the top-level `fabric` key in mcp.json.
/// `None` ⇒ no fabric backend (the default). Lives in mcp.json (a server-owned config file,
/// like `conversationStore`) — NOT `[inferencers.*]`: fabric is not OpenAI-compatible, and the
/// engine's `inferencers.toml` loader requires every entry to have a `base_url` (it would
/// error on a fabric entry), plus the engine is parity-locked.
pub struct FabricConfig {
    /// woollama spawns + supervises `fabric --serve` (loopback) when true and no `url` is set.
    pub managed: bool,
    /// Route to an externally-run fabric at this base URL instead of spawning one.
    pub url: Option<String>,
    /// The fabric binary to spawn in managed mode (default `"fabric"`; resolved against PATH).
    pub command: String,
    /// Optional fixed `host:port` to bind in managed mode (default: a persisted free loopback port).
    pub address: Option<String>,
    /// Optional fallback inferencer (e.g. `"ollama/qwen3"`) for fabric patterns when a run
    /// omits `model` — fabric patterns have no bound inferencer. Required for a fabric pattern
    /// to be runnable as `woollama/<name>` via `/v1/chat/completions` (which has no model slot
    /// of its own). When unset, such patterns aren't advertised in `/v1/models`.
    pub default_model: Option<String>,
}

pub fn load_fabric_config() -> Result<Option<FabricConfig>, String> {
    let raw = read_user_or_default("mcp.json", DEFAULT_MCP);
    reject_missing_vars(&raw)?;
    let text = engine::expand_env(&raw);
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("mcp.json parse error: {e}"))?;
    match v.get("fabric") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(o)) => Ok(Some(FabricConfig {
            managed: o.get("managed").and_then(Value::as_bool).unwrap_or(false),
            url: o.get("url").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string),
            command: o.get("command").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("fabric").to_string(),
            address: o.get("address").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string),
            default_model: o.get("default_model").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string),
        })),
        Some(_) => Err("'fabric' must be an object (e.g. {\"managed\": true} or {\"url\": \"...\"})".to_string()),
    }
}

/// Auth schemes whose bare form (scheme, no credential) means an unset `${VAR}` ate the secret.
/// Lowercase; compared case-insensitively per RFC 7235.
const BARE_AUTH_SCHEMES: &[&str] = &["bearer", "basic", "digest", "token"];

/// Reject a header value that carries no credential.
///
/// `engine::expand_env` resolves an unset `${VAR}` to the empty string
/// (`woollama-engine`'s `expand_env`), so `"Bearer ${SHELF_TOKEN}"` with `SHELF_TOKEN` unset
/// becomes the literal `"Bearer "` — a well-formed request carrying no credential. Against a
/// downstream that requires auth you get a 401 and notice; against a permissive one, or one whose
/// auth is enforced by a proxy that isn't deployed yet, you connect unauthenticated and everything
/// reports healthy. Fail closed here rather than in `expand_env`, which is parity-locked and also
/// feeds `inferencers.toml`.
///
/// NEVER include `value` in the returned message — these carry bearer tokens.
fn validate_header_value(server: &str, name: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!(
            "mcp.json: server '{server}' header '{name}' is empty — an unset ${{VAR}} expands to \
             nothing, so this would send no credential"
        ));
    }
    // Gated on the header NAME: a lone `basic` or `token` is a plausible real value for an
    // unrelated header (`X-Cache-Mode: basic`), and rejecting it would be both wrong and
    // misleadingly worded.
    let is_auth = name.eq_ignore_ascii_case("authorization") || name.eq_ignore_ascii_case("proxy-authorization");
    let mut parts = value.split_whitespace();
    let scheme = parts.next().unwrap_or_default();
    if is_auth && parts.next().is_none() && BARE_AUTH_SCHEMES.contains(&scheme.to_ascii_lowercase().as_str()) {
        return Err(format!(
            "mcp.json: server '{server}' header '{name}' is the bare auth scheme '{scheme}' with no \
             credential — an unset ${{VAR}} expands to nothing"
        ));
    }
    Ok(())
}

/// Refuse a config referencing variables that do not exist. Checked BEFORE expansion, because
/// afterwards a missing variable is an empty string — indistinguishable from an intentionally
/// empty one, which is precisely what `${VAR:-default}` exists to let an author say.
fn reject_missing_vars(raw: &str) -> Result<(), String> {
    reject_missing_vars_with(raw, |name| std::env::var(name).ok())
}

fn reject_missing_vars_with(raw: &str, lookup: impl Fn(&str) -> Option<String>) -> Result<(), String> {
    // Via the structural walker, which skips `_`-prefixed documentation keys. A raw-text scan
    // reads the bundled default's own `_doc2` — which EXPLAINS `${VAR}` in prose — and made
    // woollamad refuse to load its own config. Only values the loader consumes can be wrong.
    let mut missing: Vec<String> = Vec::new();
    for r in referenced_vars(raw) {
        // A malformed reference is not a missing variable, and telling someone to export
        // `${${HOME}` is advice they cannot follow. Report what is actually wrong.
        if r.var.is_malformed() {
            return Err(format!(
                "mcp.json: `${{{}}}` looks malformed — `${{VAR:-default}}` does not nest, so a \
                 `${{...}}` inside a reference is not expanded. Check this reference.",
                r.var.name
            ));
        }
        if r.var.fallback.is_none()
            && lookup(&r.var.name).is_none()
            && !missing.contains(&r.var.name)
        {
            missing.push(r.var.name.clone());
        }
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(engine::missing_vars_error("mcp.json", &missing))
    }
}

/// `load_mcp_servers`, but returning the per-server diagnostics it would otherwise log and
/// discard. For `woollamad check-config`, which exists because those diagnostics are otherwise
/// visible only in the boot log: a *connection* failure may self-heal on the next request, but a
/// malformed entry stays malformed until a human edits the file, and the only evidence it was
/// ever configured is a startup line nobody re-reads.
pub fn diagnose_mcp_servers() -> Result<McpConfigLoad, String> {
    let raw = read_user_or_default("mcp.json", DEFAULT_MCP);
    reject_missing_vars(&raw)?;
    let (specs, errors, mut warnings) = parse_mcp_servers(&engine::expand_env(&raw))?;
    // Unset-variable lines first WITHIN the warnings, since they usually explain the rest. (They
    // still print after errors — both consumers drain errors first — so this orders warnings
    // relative to each other, nothing more.)
    let mut all = unset_var_warnings(&raw);
    all.append(&mut warnings);
    Ok((specs, errors, all))
}

/// What an inferencer's models can do, declared per capability as glob patterns over model ids.
///
/// Read SERVER-SIDE rather than added to `engine::Inferencer`: that struct is parity-locked and
/// shared with the `woollama-core` wheel, and `docs/extending.md` prescribes a server-side loader
/// for anything the engine does not need. The engine ignores keys it does not know, so this rides
/// in `inferencers.toml` beside the entry it describes without the engine seeing it.
///
/// ```toml
/// [inferencers.device.capabilities]
/// embedding = ["*Embedding*"]
/// rerank    = ["*Reranker*"]
/// ```
pub type CapabilityMap = std::collections::BTreeMap<String, Vec<String>>;

/// Can `model` serve `capability`? `None` means **unknown**, which callers must treat as
/// eligible.
///
/// The rule is *exclude only what is positively known incompatible*, and that direction is
/// load-bearing rather than stylistic. A positive allow-list ("these models can chat") looks
/// safer, but it requires naming every model that might ever legitimately serve the capability —
/// on a shared device that means predicting what other consumers will load, and a model nobody
/// predicted gets refused. That failure mode was observed in production: a peer session loaded a
/// chat model nobody had listed, and every route that had an allow-list-shaped config broke.
///
/// Declaring what a model *is* (`embedding = ["*Embedding*"]`) survives models you did not
/// predict, because a new chat model matches none of the exclusions and stays eligible.
pub fn serves(caps: &CapabilityMap, model: &str, capability: &str) -> Option<bool> {
    let matches = |patterns: &Vec<String>| patterns.iter().any(|p| crate::fnmatch(p, model));
    if caps.get(capability).map(matches).unwrap_or(false) {
        return Some(true);
    }
    // Positively something ELSE, and not the thing asked for ⇒ known incompatible.
    let known_other = caps.iter().any(|(name, patterns)| name != capability && matches(patterns));
    if known_other {
        return Some(false);
    }
    None
}

fn read_inferencers_toml_doc() -> Result<Option<toml::Value>, String> {
    let path = engine::config_dir().join("inferencers.toml");
    let Ok(text) = std::fs::read_to_string(&path) else { return Ok(None) };
    let missing = engine::missing_vars_in_toml(&text);
    if !missing.is_empty() {
        return Err(engine::missing_vars_error("inferencers.toml", &missing));
    }
    let expanded = engine::expand_env(&text);
    let doc: toml::Value = toml::from_str(&expanded).map_err(|e| format!("inferencers.toml parse error: {e}"))?;
    Ok(Some(doc))
}

/// Per-inferencer `[inferencers.<name>.capabilities]` tables from `inferencers.toml`.
/// Missing file, missing section, or a malformed entry ⇒ that inferencer simply has no
/// declarations, which means "unknown" everywhere and therefore no behaviour change.
pub fn load_capabilities() -> Result<HashMap<String, CapabilityMap>, String> {
    let Some(doc) = read_inferencers_toml_doc()? else { return Ok(HashMap::new()) };
    parse_capabilities_doc(&doc)
}

#[cfg(test)]
fn parse_capabilities(text: &str) -> Result<HashMap<String, CapabilityMap>, String> {
    let doc: toml::Value = toml::from_str(text).map_err(|e| format!("inferencers.toml parse error: {e}"))?;
    parse_capabilities_doc(&doc)
}

fn parse_capabilities_doc(doc: &toml::Value) -> Result<HashMap<String, CapabilityMap>, String> {
    let mut out = HashMap::new();
    let Some(infs) = doc.get("inferencers").and_then(toml::Value::as_table) else { return Ok(out) };
    for (name, spec) in infs {
        let Some(caps) = spec.get("capabilities").and_then(toml::Value::as_table) else { continue };
        let mut map = CapabilityMap::new();
        for (cap, pats) in caps {
            let Some(arr) = pats.as_array() else {
                return Err(format!(
                    "inferencers.toml: [inferencers.{name}.capabilities] '{cap}' must be an array of \
                     glob patterns"
                ));
            };
            map.insert(cap.clone(), arr.iter().filter_map(|v| v.as_str().map(String::from)).collect());
        }
        if !map.is_empty() {
            out.insert(name.clone(), map);
        }
    }
    Ok(out)
}

/// Models the operator refuses, per inferencer: exact model id -> the reason, which the caller sees.
/// `blocked = { "vendor/model" = "why" }`. A reason is required: a refusal without one sends the
/// caller to read this file.
pub type Blocked = std::collections::BTreeMap<String, String>;

pub fn load_blocked() -> Result<HashMap<String, Blocked>, String> {
    let Some(doc) = read_inferencers_toml_doc()? else { return Ok(HashMap::new()) };
    parse_blocked(&doc)
}

fn parse_blocked(doc: &toml::Value) -> Result<HashMap<String, Blocked>, String> {
    let mut out = HashMap::new();
    let Some(infs) = doc.get("inferencers").and_then(toml::Value::as_table) else { return Ok(out) };
    for (name, spec) in infs {
        let Some(v) = spec.get("blocked") else { continue };
        let bad = || format!("inferencers.toml: [inferencers.{name}] 'blocked' must be {{ \"model\" = \"reason\" }}, with a reason for each model");
        let mut map = Blocked::new();
        for (model, why) in v.as_table().ok_or_else(bad)? {
            let why = why.as_str().map(str::trim).filter(|w| !w.is_empty()).ok_or_else(bad)?;
            map.insert(model.clone(), why.to_string());
        }
        out.insert(name.clone(), map);
    }
    Ok(out)
}

/// First path segments that woollama's own surface uses, and `woollama`, the recipe namespace.
pub const RESERVED_NAMES: &[&str] = &["v1", "w1", "mcp", "tiiny", "woollama"];

/// The names written under `[inferencers]`, sorted. Each one gets the address `/<name>/v1`, so a name
/// that woollama uses itself is an error.
pub fn load_blocks() -> Result<Vec<String>, String> {
    let Some(doc) = read_inferencers_toml_doc()? else { return Ok(Vec::new()) };
    parse_blocks(&doc, matches!(load_fabric_config(), Ok(Some(_))))
}

fn parse_blocks(doc: &toml::Value, fabric: bool) -> Result<Vec<String>, String> {
    let Some(infs) = doc.get("inferencers").and_then(toml::Value::as_table) else { return Ok(Vec::new()) };
    let mut names: Vec<String> = infs.keys().cloned().collect();
    names.sort();
    match names.iter().find(|n| RESERVED_NAMES.contains(&n.as_str()) || (fabric && n.as_str() == "fabric")) {
        Some(n) => Err(format!("inferencers.toml: [inferencers.{n}] uses a name that woollama needs itself; pick another name")),
        None => Ok(names),
    }
}

/// Per-inferencer `anthropic_base_url` entries from `inferencers.toml`.
///
/// An inferencer that sets `anthropic_base_url` speaks the Anthropic Messages API natively at
/// `<anthropic_base_url>/messages`. Inferencers without it (other than built-in `anthropic`)
/// do not speak `/v1/messages` and are refused with a 4xx rather than translated.
pub fn load_anthropic_base_urls() -> Result<HashMap<String, String>, String> {
    let Some(doc) = read_inferencers_toml_doc()? else { return Ok(HashMap::new()) };
    let mut out = HashMap::new();
    let Some(infs) = doc.get("inferencers").and_then(toml::Value::as_table) else { return Ok(out) };
    for (name, spec) in infs {
        let Some(val) = spec.get("anthropic_base_url") else { continue };
        let Some(s) = val.as_str() else {
            return Err(format!("inferencers.toml: [inferencers.{name}] 'anthropic_base_url' must be a string"));
        };
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            out.insert(name.clone(), trimmed.to_string());
        }
    }
    Ok(out)
}

/// One `${VAR}` reference found in mcp.json, with enough context to be actionable.
#[derive(Debug, PartialEq)]
struct VarRef {
    var: Reference,
    /// The `mcpServers` entry it appeared under, when it appeared under one.
    server: Option<String>,
    /// The `env` key it is the value of. `Some` ⇒ this is the credential case.
    env_key: Option<String>,
}

/// One `${...}` reference as written: the variable name, and the fallback if one was declared.
#[derive(Debug, PartialEq)]
struct Reference {
    name: String,
    fallback: Option<String>,
}

impl Reference {
    /// A name that cannot be an environment variable — the author almost certainly meant
    /// something else. Nesting is not supported, so `${DIR:-${HOME}/fb}` parses as the name
    /// `DIR` with fallback `${HOME`, silently producing a literal `${HOME` in the output. Worth
    /// reporting even though a fallback was declared, because the fallback itself is malformed.
    fn is_malformed(&self) -> bool {
        let suspicious = |s: &str| s.contains("${") || s.contains(char::is_whitespace);
        suspicious(&self.name) || self.fallback.as_deref().is_some_and(suspicious)
    }
}

/// Every `${...}` reference in one string value, as written.
fn refs_in(text: &str) -> Vec<Reference> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(pos) = rest.find("${") {
        let after = &rest[pos + 2..];
        let Some(end) = after.find('}') else { break };
        let token = &after[..end];
        if !token.is_empty() {
            out.push(match token.split_once(":-") {
                Some((name, fb)) => {
                    Reference { name: name.to_string(), fallback: Some(fb.to_string()) }
                }
                None => Reference { name: token.to_string(), fallback: None },
            });
        }
        rest = &after[end + 1..];
    }
    out
}

/// Every `${VAR}` reference in the config the LOADER will actually consume.
///
/// Walks the parsed structure rather than scanning raw text, for two reasons that both bit:
/// a raw scan reads **documentation strings** — the bundled default's `_doc2` explains
/// `${VAR}` in prose, so every out-of-the-box install warned about a variable named `VAR` — and
/// it cannot say *which* server or key a reference belongs to, which is what makes a warning
/// actionable. Keys beginning `_` are documentation by convention and are skipped everywhere.
fn referenced_vars(raw: &str) -> Vec<VarRef> {
    fn walk(v: &Value, server: Option<&str>, env_key: Option<&str>, out: &mut Vec<VarRef>) {
        match v {
            Value::String(s) => {
                for var in refs_in(s) {
                    out.push(VarRef {
                        var,
                        server: server.map(str::to_string),
                        env_key: env_key.map(str::to_string),
                    });
                }
            }
            Value::Array(items) => {
                for item in items {
                    walk(item, server, env_key, out);
                }
            }
            Value::Object(map) => {
                for (k, val) in map {
                    if k.starts_with('_') {
                        continue; // documentation, not configuration
                    }
                    walk(val, server, env_key, out);
                }
            }
            _ => {}
        }
    }

    let Ok(v) = serde_json::from_str::<Value>(raw) else { return Vec::new() };
    let mut out = Vec::new();
    for (k, val) in v.as_object().into_iter().flatten() {
        if k.starts_with('_') {
            continue;
        }
        if k == "mcpServers" {
            for (name, spec) in val.as_object().into_iter().flatten() {
                let Some(spec) = spec.as_object() else { continue };
                for (field, fv) in spec {
                    if field.starts_with('_') {
                        continue;
                    }
                    if field == "env" {
                        for (env_key, ev) in fv.as_object().into_iter().flatten() {
                            walk(ev, Some(name), Some(env_key), &mut out);
                        }
                    } else {
                        walk(fv, Some(name), None, &mut out);
                    }
                }
            }
        } else {
            walk(val, None, None, &mut out);
        }
    }
    out
}

/// Report `${VAR}` references that resolve to nothing.
///
/// Not an error, deliberately. Expansion runs over the WHOLE file before parsing, so failing here
/// would take every unrelated server down with the one that referenced a missing variable — and
/// the bundled default config depends on `${WOOLLAMA_EXAMPLES_DIR}` being unset on a binary-only
/// install. A warning changes nothing about what loads and closes the real gap: today an operator
/// gets no signal at all unless a consumer happens to check.
///
/// `lookup` is injected so tests need no ambient environment — `set_var` from a `#[test]` thread
/// races every concurrently-running test that reads the environment, and on glibc `setenv`
/// alongside `environ` iteration is a genuine data race, not merely flaky.
fn unset_var_warnings_with(raw: &str, lookup: impl Fn(&str) -> Option<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: Vec<(String, Option<String>)> = Vec::new();
    for r in referenced_vars(raw) {
        let raw_value = lookup(&r.var.name);
        // The value that will actually be substituted, fallback included.
        let resolved = match (&r.var.fallback, raw_value.as_deref().unwrap_or("")) {
            (Some(fb), "") => fb.clone(),
            (_, v) => v.to_string(),
        };
        // A bare unset reference is a hard load error now (`reject_missing_vars`), so it can
        // never reach this point. What remains is what an error would be wrong to refuse: a value
        // that RESOLVES to empty inside an env block, and a malformed reference.
        let report = if r.env_key.is_some() {
            // Inside an `env` block the question is what the CHILD receives, not how it was
            // written. `${API_KEY:-}` is a plausible way to say "optional" and still hands the
            // child an empty value it may treat as absent — the one case no in-process consumer
            // can catch, so a declared fallback does not buy silence here.
            resolved.is_empty()
        } else {
            false
        } || r.var.is_malformed();
        if !report {
            continue;
        }
        // Dedup per (variable, server) so one shared variable across a dozen servers names each
        // affected child once, rather than collapsing to a single anonymous line.
        let key = (r.var.name.clone(), r.server.clone());
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        let name = &r.var.name;
        out.push(if r.var.is_malformed() {
            format!(
                "mcp.json: ${{{name}}} looks malformed — `${{VAR:-default}}` does not nest, so a \
                 `${{...}}` inside a fallback is emitted literally. Check this reference."
            )
        } else {
            match (&r.server, &r.env_key) {
                (Some(server), Some(env_key)) => format!(
                    "mcp.json: server '{server}' env '{env_key}' resolves ${{{name}}} to an EMPTY \
                     value — the child may treat it as absent and proceed without it. woollama \
                     cannot check this on the child's behalf."
                ),
                (Some(server), None) => format!(
                    "mcp.json: server '{server}' uses ${{{name}}}, which is unset; it expands to \
                     nothing (declare `${{{name}:-fallback}}` if that is intended)"
                ),
                _ => format!(
                    "mcp.json: ${{{name}}} is unset; it expands to nothing (declare \
                     `${{{name}:-fallback}}` if that is intended)"
                ),
            }
        });
    }
    out
}

fn unset_var_warnings(raw: &str) -> Vec<String> {
    unset_var_warnings_with(raw, |name| std::env::var(name).ok())
}

pub fn load_mcp_servers() -> Result<HashMap<String, McpServerSpec>, String> {
    // Via diagnose_mcp_servers so the startup path and `check-config` cannot report different
    // things — the first version warned only on startup, so the very tool an operator runs to
    // catch a missing variable was the one place that stayed silent.
    let (specs, errors, warnings) = diagnose_mcp_servers()?;
    for e in errors {
        eprintln!("woollamad: {e}, skipping");
    }
    for w in warnings {
        eprintln!("woollamad: {w}");
    }
    Ok(specs)
}

/// Parse already-`${VAR}`-expanded mcp.json text into `(specs, per-server errors)`.
///
/// A malformed *entry* is skipped and reported, never fatal to its siblings — `build_state`
/// degrades a load error to an EMPTY registry, so a whole-file abort would mean the daemon comes
/// up "healthy" with zero MCP servers, silently dropping every unrelated stdio tool. The blast
/// radius of a bad entry is that entry. Only unparseable JSON (nothing is recoverable) is `Err`.
/// Mirrors `McpRegistry::connect`'s own logged-and-skipped posture for a server that won't start.
///
/// Split out from `load_mcp_servers` so tests exercise parsing without touching
/// `WOOLLAMA_CONFIG_DIR` — that env var is process-global, so a test that sets it races every
/// other test that does (see the `load_patterns` test, which owns it).
fn parse_mcp_servers(text: &str) -> Result<McpConfigLoad, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("mcp.json parse error: {e}"))?;
    let mut out = HashMap::new();
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    if let Some(servers) = v.get("mcpServers").and_then(Value::as_object) {
        for (name, s) in servers {
            let url = s.get("url").and_then(Value::as_str).filter(|u| !u.is_empty());
            let command = s.get("command").and_then(Value::as_str).filter(|c| !c.is_empty());
            let spec = match (command, url) {
                (Some(_), Some(_)) => Err(format!(
                    "mcp.json: server '{name}' sets both 'command' and 'url' — a server is \
                     either a stdio subprocess or an HTTP endpoint, not both"
                )),
                (None, None) => Err(format!(
                    "mcp.json: server '{name}' needs either 'command' (stdio) or 'url' (HTTP)"
                )),
                (Some(command), None) => parse_stdio(name, s, command).map(McpServerSpec::Stdio),
                (None, Some(url)) => parse_http(name, s, url).map(|(h, warn)| {
                    warnings.extend(warn);
                    McpServerSpec::Http(h)
                }),
            };
            match spec {
                Ok(spec) => {
                    out.insert(name.clone(), spec);
                }
                // Collected, not returned: one bad entry must not cost the operator every other
                // server in the file (see this function's doc comment).
                Err(e) => errors.push(e),
            }
        }
    }
    Ok((out, errors, warnings))
}

fn parse_stdio(name: &str, s: &Value, command: &str) -> Result<StdioSpec, String> {
    let args = s
        .get("args")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let mut env = HashMap::new();
    if let Some(o) = s.get("env").and_then(Value::as_object) {
        for (k, v) in o {
            // Erroring rather than dropping: a silently discarded `"PORT": 8080` starts a server
            // missing a var the operator believes they set — the same "works one way, misbehaves
            // the other, everything reports healthy" divergence the delegation test exists to
            // prevent. `headers` already errors on this shape; `env` now matches.
            let Some(v) = v.as_str() else {
                return Err(format!(
                    "mcp.json: server '{name}' env '{k}' must be a string (JSON numbers and \
                     booleans are not environment values — quote it)"
                ));
            };
            env.insert(k.clone(), v.to_string());
        }
    }
    Ok(StdioSpec { command: command.to_string(), args, env })
}

/// Returns the spec plus an optional operator warning — returned rather than printed so the
/// WIRING is testable. A warning that is merely `eprintln`'d can be silently disconnected from
/// its trigger, and the predicate's own unit test would still pass.
fn parse_http(name: &str, s: &Value, url: &str) -> Result<(HttpSpec, Option<String>), String> {
    let mut headers = HashMap::new();
    if let Some(o) = s.get("headers").and_then(Value::as_object) {
        for (k, v) in o {
            let Some(v) = v.as_str() else {
                return Err(format!("mcp.json: server '{name}' header '{k}' must be a string"));
            };
            validate_header_value(name, k, v)?;
            headers.insert(k.clone(), v.to_string());
        }
    }
    // Credentials in cleartext on every request, forever. Loopback is exempt (it never leaves the
    // host); anything else carrying a header over plain http is worth saying out loud, since the
    // config that does it looks entirely healthy.
    let warning = (!headers.is_empty() && !is_encrypted_or_local(url)).then(|| {
        format!(
            "MCP server '{name}' sends {} header(s) over plaintext http — credentials will \
             cross the network in the clear; prefer https",
            headers.len()
        )
    });
    Ok((HttpSpec { url: url.to_string(), headers }, warning))
}

/// `https`, or a loopback host where plaintext never leaves the machine.
fn is_encrypted_or_local(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    if lower.starts_with("https://") {
        return true;
    }
    let host = lower.strip_prefix("http://").unwrap_or(&lower);
    let host = host.split(['/', '?', '#']).next().unwrap_or("");
    let host = host.rsplit_once('@').map(|(_, h)| h).unwrap_or(host);
    let host = host.strip_prefix('[').and_then(|h| h.split_once(']')).map(|(h, _)| h).unwrap_or_else(|| {
        host.split_once(':').map(|(h, _)| h).unwrap_or(host)
    });
    host == "localhost" || host == "::1" || host.starts_with("127.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blocked_model_needs_a_reason() {
        let read = |v: &str| parse_blocked(&toml::from_str(&format!("[inferencers.a]\nbase_url='x'\nblocked = {v}\n[inferencers.b]\nbase_url='x'\n")).unwrap());
        let got = read("{ \"v/m\" = \"too slow\" }").unwrap();
        assert_eq!(got["a"]["v/m"], "too slow");
        assert!(!got.contains_key("b"));
        assert!(read("{}").unwrap().get("a").is_none_or(|m| m.is_empty()));
        for bad in ["{ \"v/m\" = \"\" }", "{ \"v/m\" = \"  \" }", "{ \"v/m\" = true }", "[\"v/m\"]"] {
            let e = read(bad).unwrap_err();
            assert!(e.contains("[inferencers.a]") && e.contains("blocked"), "{e}");
        }
    }

    #[test]
    fn a_block_may_not_take_a_name_that_woollama_uses() {
        let names = |t: &str, fabric| parse_blocks(&toml::from_str(t).unwrap(), fabric);
        let ok = "[inferencers.device-b]\nbase_url='x'\n[inferencers.device-a]\nbase_url='x'\n";
        assert_eq!(names(ok, false).unwrap(), ["device-a", "device-b"]);
        assert_eq!(names("", false).unwrap(), Vec::<String>::new());
        for n in ["v1", "w1", "mcp", "tiiny", "woollama"] {
            let e = names(&format!("[inferencers.{n}]\nbase_url='x'\n"), false).unwrap_err();
            assert!(e.contains(&format!("[inferencers.{n}]")), "{e}");
        }
        let f = "[inferencers.fabric]\nbase_url='x'\n";
        assert!(names(f, true).is_err(), "fabric's proxy is mounted at /fabric");
        assert!(names(f, false).is_ok());
    }
    use serde_json::json;

    fn recipe(system: &str) -> Recipe {
        Recipe {
            inferencer: "ollama/qwen3".into(),
            system: system.into(),
            tools: vec![],
            params: None,
            source: PatternSource::Recipe,
            variables: HashMap::new(),
        }
    }

    #[test]
    fn render_substitutes_each_var_like_fabric() {
        // Byte-match fabric's `sysp.replace("{{"+k+"}}", str(v))` — plain string values.
        let r = recipe("You are a {{tone}} summarizer. Depth: {{depth}}.");
        let mut vars = serde_json::Map::new();
        vars.insert("tone".into(), json!("terse"));
        vars.insert("depth".into(), json!("ultra"));
        let out = r.render(&vars, None);
        assert_eq!(out.system, "You are a terse summarizer. Depth: ultra.");
    }

    #[test]
    fn render_leaves_unsupplied_tokens_verbatim_and_overrides_model() {
        let r = recipe("{{greeting}}, {{name}}!");
        let mut vars = serde_json::Map::new();
        vars.insert("greeting".into(), json!("Hi"));
        let out = r.render(&vars, Some("anthropic/claude-sonnet-4-6"));
        assert_eq!(out.system, "Hi, {{name}}!", "unsupplied token stays verbatim");
        assert_eq!(out.inferencer, "anthropic/claude-sonnet-4-6", "model_override replaces inferencer");
    }

    #[test]
    fn render_non_string_value_uses_json_rendering() {
        let r = recipe("n={{n}} on={{on}}");
        let mut vars = serde_json::Map::new();
        vars.insert("n".into(), json!(3));
        vars.insert("on".into(), json!(true));
        assert_eq!(r.render(&vars, None).system, "n=3 on=true");
    }

    #[test]
    fn scan_vars_finds_distinct_tokens_in_order_and_ignores_prose() {
        let vars = scan_vars("{{depth}} then {{language}} then {{depth}} and {{ not a var }} {{ok_1.2-x}}");
        assert_eq!(vars, vec!["depth", "language", "ok_1.2-x"]);
    }

    #[test]
    fn scan_vars_empty_when_none() {
        assert!(scan_vars("plain prompt, no tokens").is_empty());
    }

    #[test]
    fn parse_var_meta_reads_default_choices_description() {
        // toml → serde_json::Value, the same path load_recipes uses.
        let v: Value = toml::from_str(
            r#"
            [tone]
            default = "neutral"
            choices = ["neutral", "terse"]
            description = "Writing tone"
            [depth]
            choices = [1, 2, 3]
            "#,
        )
        .unwrap();
        let m = parse_var_meta(Some(&v));
        let tone = m.get("tone").unwrap();
        assert_eq!(tone.default, Some(json!("neutral")));
        assert_eq!(tone.choices, Some(vec![json!("neutral"), json!("terse")]));
        assert_eq!(tone.description.as_deref(), Some("Writing tone"));
        let depth = m.get("depth").unwrap();
        assert_eq!(depth.default, None); // absent → None (no `null` noise downstream)
        assert_eq!(depth.choices, Some(vec![json!(1), json!(2), json!(3)]));
        // Malformed / missing overlay degrades to empty, never panics.
        assert!(parse_var_meta(None).is_empty());
        assert!(parse_var_meta(Some(&json!("not a table"))).is_empty());
    }

    #[test]
    fn apply_defaults_fills_only_unsupplied_with_a_configured_default() {
        let mut r = recipe("You are a {{tone}} {{role}} about {{topic}}.");
        r.variables.insert("tone".into(), VarMeta { default: Some(json!("neutral")), ..Default::default() });
        r.variables.insert("role".into(), VarMeta { default: Some(json!("assistant")), ..Default::default() });
        // `topic` has metadata but NO default → never auto-filled.
        r.variables.insert("topic".into(), VarMeta { description: Some("subject".into()), ..Default::default() });

        let mut supplied = serde_json::Map::new();
        supplied.insert("tone".into(), json!("wry")); // caller value must win over the default
        let merged = r.apply_defaults(&supplied);

        assert_eq!(merged.get("tone"), Some(&json!("wry")), "caller-supplied wins");
        assert_eq!(merged.get("role"), Some(&json!("assistant")), "unsupplied default filled");
        assert_eq!(merged.get("topic"), None, "no default ⇒ left unset (render keeps it verbatim)");
    }

    #[test]
    fn load_patterns_scans_dir_and_marks_fabric_source() {
        // Isolated temp tree: a config dir with a recipes.toml [patterns] block pointing at
        // a patterns dir holding one `<name>/system.md`.
        let base = std::env::temp_dir().join("woollama-load-patterns-test");
        let _ = std::fs::remove_dir_all(&base);
        let cfg = base.join("config");
        let pats = base.join("patterns");
        std::fs::create_dir_all(cfg.join("x")).unwrap();
        std::fs::create_dir_all(pats.join("scribe-summarize")).unwrap();
        std::fs::write(pats.join("scribe-summarize").join("system.md"), "Summarize {{depth}}.").unwrap();
        // a non-dir and a dir without system.md → both skipped
        std::fs::write(pats.join("loose.txt"), "ignore me").unwrap();
        std::fs::create_dir_all(pats.join("empty-pattern")).unwrap();
        std::fs::write(
            cfg.join("recipes.toml"),
            format!("[patterns]\ndir = \"{}\"\ndefault_inferencer = \"ollama/qwen3:14b-iq4xs\"\n", pats.display()),
        )
        .unwrap();

        std::env::set_var("WOOLLAMA_CONFIG_DIR", &cfg);
        let out = load_patterns().unwrap();
        std::env::remove_var("WOOLLAMA_CONFIG_DIR");

        assert_eq!(out.len(), 1, "only the dir with a system.md is a pattern");
        let r = out.get("scribe-summarize").expect("pattern discovered");
        assert_eq!(r.system, "Summarize {{depth}}.");
        assert_eq!(r.inferencer, "ollama/qwen3:14b-iq4xs");
        assert_eq!(r.source, PatternSource::Fabric);
        let _ = std::fs::remove_dir_all(&base);

        // Case 2 (SAME test fn — `WOOLLAMA_CONFIG_DIR` is process-global, so env-mutating
        // cases must run sequentially, not as parallel `#[test]`s; see orchestrate.rs).
        // No [patterns] block (the bundled default) → opt-out by default.
        let none = std::env::temp_dir().join("woollama-load-patterns-none");
        let _ = std::fs::remove_dir_all(&none);
        std::fs::create_dir_all(&none).unwrap();
        std::fs::write(none.join("recipes.toml"), "[recipes.hello]\ninferencer = \"ollama/x\"\nsystem = \"hi\"\n").unwrap();
        std::env::set_var("WOOLLAMA_CONFIG_DIR", &none);
        let out = load_patterns().unwrap();
        std::env::remove_var("WOOLLAMA_CONFIG_DIR");
        assert!(out.is_empty(), "no [patterns] block → no patterns");
        let _ = std::fs::remove_dir_all(&none);
    }

    /// Parse mcp.json text through the same `${VAR}` expansion `load_mcp_servers` applies,
    /// but WITHOUT `WOOLLAMA_CONFIG_DIR` — that var is process-global, so setting it here
    /// would race the `load_patterns` test that owns it.
    fn servers_from(json: &str) -> Result<HashMap<String, McpServerSpec>, String> {
        let (specs, errors, _warnings) = parse_mcp_servers(&engine::expand_env(json))?;
        // Tests that expect a rejection assert on the per-server error; a bad entry is skipped
        // rather than fatal (see `one_bad_entry_does_not_discard_the_healthy_servers`).
        match errors.into_iter().next() {
            Some(e) => Err(e),
            None => Ok(specs),
        }
    }

    fn caps() -> CapabilityMap {
        // Only the EXCLUSIONS declared — the treadmill-free shape. Nothing says what can chat.
        let mut m = CapabilityMap::new();
        m.insert("embedding".into(), vec!["*Embedding*".into()]);
        m.insert("rerank".into(), vec!["*Reranker*".into()]);
        m
    }

    #[test]
    fn a_model_known_to_be_something_else_cannot_serve_chat() {
        assert_eq!(serves(&caps(), "Qwen/Qwen3-Embedding-0.6B", "chat"), Some(false));
        assert_eq!(serves(&caps(), "Qwen/Qwen3-Reranker-0.6B", "chat"), Some(false));
    }

    #[test]
    fn an_unpredicted_model_stays_eligible() {
        // THE case that made exclusion the right direction. A peer loaded this on a shared
        // device; no allow-list anyone had written would have named it, and every route with an
        // allow-list-shaped config broke. It matches no exclusion, so it stays eligible.
        assert_eq!(serves(&caps(), "zai-org/GLM-4.7-Flash", "chat"), None);
        assert_eq!(serves(&caps(), "Qwen/Qwen3.6-35B-A3B-turbo", "chat"), None);
    }

    #[test]
    fn a_positively_declared_capability_wins_over_another_match() {
        // Belt and braces: if a model matches BOTH its own capability and someone else's, the
        // capability actually asked for wins. Otherwise an over-broad exclusion pattern could
        // veto a model its own declaration allows.
        let mut m = caps();
        m.insert("chat".into(), vec!["*Embedding-Chat*".into()]);
        assert_eq!(serves(&m, "Weird/Embedding-Chat-7B", "chat"), Some(true));
    }

    #[test]
    fn no_declarations_means_unknown_not_ineligible() {
        // A backend nobody has described must behave exactly as before.
        assert_eq!(serves(&CapabilityMap::new(), "anything", "chat"), None);
    }

    #[test]
    fn capabilities_parse_from_an_inferencer_entry() {
        let got = parse_capabilities(
            "[inferencers.device]\nbase_url = \"http://x/v1\"\n\
             [inferencers.device.capabilities]\nembedding = [\"*Embedding*\"]\n\
             [inferencers.plain]\nbase_url = \"http://y/v1\"\n",
        )
        .unwrap();
        assert_eq!(got["device"]["embedding"], vec!["*Embedding*".to_string()]);
        assert!(!got.contains_key("plain"), "an inferencer with no declarations is simply absent");
    }

    #[test]
    fn a_malformed_capability_entry_is_an_error_not_a_silent_drop() {
        let err = parse_capabilities(
            "[inferencers.device]\nbase_url = \"http://x/v1\"\n\
             [inferencers.device.capabilities]\nembedding = \"not-an-array\"\n",
        )
        .unwrap_err();
        assert!(err.contains("device") && err.contains("embedding"), "{err}");
    }

    /// Fake environment, so these tests mutate nothing. `set_var` from a `#[test]` thread races
    /// every concurrently-running test that reads the environment — and on glibc `setenv`
    /// alongside `environ` iteration is a data race, not just flakiness.
    fn env_of<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string())
    }

    #[test]
    fn documentation_strings_are_not_scanned_for_variables() {
        // The bundled default's `_doc2` EXPLAINS `${VAR}` in prose. A raw text scan extracted a
        // variable named `VAR` from it, so every out-of-the-box install led with a warning about
        // something that does not exist — from the feature whose whole purpose is to make
        // warnings trustworthy.
        let warnings = unset_var_warnings_with(DEFAULT_MCP, |_| None);
        assert!(
            !warnings.iter().any(|w| w.contains("${VAR}")),
            "documentation must not be mistaken for configuration: {warnings:?}"
        );
        // And the bundled default declares a fallback for its one real reference, so with the
        // examples absent it says nothing at all — the point of the `:-` form.
        assert!(warnings.is_empty(), "a declared fallback is deliberate, not a mistake: {warnings:?}");

        // A BARE reference is no longer a warning at all — it is a hard load error, checked by
        // `reject_missing_vars` before any of this runs. Pinned here because the two mechanisms
        // must not both claim the same case: the structural walker is what makes the error safe,
        // and a raw-text version of it made woollamad refuse its own bundled config.
        let bare = DEFAULT_MCP.replace(":-/nonexistent", "");
        // Injected lookup: this module documents why tests must not depend on ambient env, and
        // an exported WOOLLAMA_EXAMPLES_DIR made an earlier version of this assertion fail.
        assert!(
            reject_missing_vars_with(&bare, |_| None).is_err(),
            "a bare unset reference must be refused, not merely reported"
        );
        assert!(
            reject_missing_vars_with(DEFAULT_MCP, |_| None).is_ok(),
            "and the shipped default, whose only reference declares a fallback, must load"
        );
    }

    #[test]
    fn an_env_reference_names_the_server_and_key() {
        // `validate_header_value` names the server and header; this must match that convention,
        // or an operator with a dozen servers sharing ${API_KEY} gets one anonymous line.
        let raw = r#"{"mcpServers": {
            "git": {"command": "x", "env": {"API_KEY": "${TOK}"}},
            "fs":  {"command": "y", "env": {"API_KEY": "${TOK}"}}
        }}"#;
        let w = unset_var_warnings_with(raw, |_| None);
        assert_eq!(w.len(), 2, "one line per affected server, not one for the variable: {w:?}");
        assert!(w.iter().any(|l| l.contains("'git'") && l.contains("'API_KEY'")), "{w:?}");
        assert!(w.iter().any(|l| l.contains("'fs'")), "{w:?}");
    }

    #[test]
    fn a_declared_fallback_does_not_buy_silence_inside_an_env_block() {
        // `${API_KEY:-}` is a plausible way to write "this key is optional", and it still hands
        // the child an EMPTY value it may treat as absent. Inside an env block the question is
        // what the child receives, not how it was written — this is the one position no
        // in-process consumer can check, so a fallback must not silence it.
        let raw = r#"{"mcpServers": {"a": {"command": "x", "env": {"API_KEY": "${K:-}"}}}}"#;
        let w = unset_var_warnings_with(raw, |_| None);
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(w[0].contains("EMPTY value"), "{}", w[0]);

        // A fallback that resolves to something real is fine — the child gets a value.
        let raw = r#"{"mcpServers": {"a": {"command": "x", "env": {"API_KEY": "${K:-sk-fallback}"}}}}"#;
        assert!(unset_var_warnings_with(raw, |_| None).is_empty());

        // Outside an env block a declared fallback DOES buy silence: there the author saying
        // "absent is intended" is the whole point of the syntax.
        let raw = r#"{"mcpServers": {"a": {"command": "x", "args": ["${P:-/opt}/s"]}}}"#;
        assert!(unset_var_warnings_with(raw, |_| None).is_empty());
    }

    #[test]
    fn a_malformed_reference_is_refused_with_actionable_advice() {
        // `${${HOME}}` has no fallback, so the missing-variable path would have refused it with
        // "export ${${HOME}" — advice nobody can follow. Report what is actually wrong.
        let raw = r#"{"mcpServers": {"a": {"command": "x", "args": ["${${HOME}}"]}}}"#;
        let err = reject_missing_vars_with(raw, |_| None).unwrap_err();
        assert!(err.contains("malformed"), "{err}");
        assert!(!err.contains("Export it"), "must not advise exporting an unexportable name: {err}");
    }

    #[test]
    fn a_server_name_is_not_a_documentation_key() {
        // `_` marks a documentation KEY, not a namespace. Applying it to server names would let
        // `_disabled` skip the check and then LOAD with a silently-empty command.
        let raw = r#"{"mcpServers": {"_disabled": {"command": "${NOPE}/x"}}}"#;
        assert!(
            reject_missing_vars_with(raw, |_| None).is_err(),
            "a server named `_disabled` is still a server"
        );
    }

    #[test]
    fn a_malformed_reference_is_still_reported() {
        // `${VAR:-default}` does not nest. An author writing shell-style `${DIR:-${HOME}/fb}`
        // gets a literal `${HOME` in a spawn argument. Skipping every token containing `:-`
        // silently swallowed that — the previous code at least emitted a garbled warning.
        let raw = r#"{"mcpServers": {"a": {"command": "x", "args": ["${DIR:-${HOME}/fb}/s.py"]}}}"#;
        let w = unset_var_warnings_with(raw, |_| Some("/set".to_string()));
        assert_eq!(w.len(), 1, "reported even though DIR resolves and a fallback exists: {w:?}");
        assert!(w[0].contains("malformed"), "{}", w[0]);
    }

    #[test]
    fn warnings_now_cover_only_what_an_error_would_be_wrong_to_refuse() {
        // The split, after bare-unset became a hard error:
        //   unset, no fallback   -> ERROR (reject_missing_vars), never a warning
        //   set-but-EMPTY in env -> warning; `FOO=` is a deliberate operator choice, so refusing
        //                           it would make being explicit indistinguishable from a typo
        //   set-but-empty else   -> silence; likely deliberate and nothing consumes it unsafely
        let raw = r#"{"mcpServers": {"a": {"command": "x", "args": ["${P}/s.py"],
            "env": {"API_KEY": "${T}"}}}}"#;

        let w = unset_var_warnings_with(raw, env_of(&[("P", ""), ("T", "")]));
        assert_eq!(w.len(), 1, "only the env-block empty is reported: {w:?}");
        assert!(w[0].contains("env 'API_KEY'") && w[0].contains("EMPTY value"), "{}", w[0]);
        assert!(
            !w[0].contains("is unset"),
            "must not claim 'unset' about a variable that is set-but-empty: {}",
            w[0]
        );

        // Both populated: silence.
        assert!(unset_var_warnings_with(raw, env_of(&[("P", "/opt"), ("T", "sk-1")])).is_empty());
    }

    #[test]
    fn the_bundled_default_loads_its_servers_and_stays_silent() {
        // The invariant a fail-closed change would break, asserted properly. `parse_mcp_servers`
        // returns Ok even when every entry lands in the per-server error vec, so `is_ok()` alone
        // would still pass with ZERO servers loaded — which is exactly the outcome being guarded
        // against.
        let (specs, errors, _) = parse_mcp_servers(&engine::expand_env(DEFAULT_MCP)).unwrap();
        assert_eq!(specs.len(), 2, "the bundled default must yield both example servers");
        assert!(errors.is_empty(), "and none of them may be skipped: {errors:?}");
        // And with the examples dir absent it is SILENT, because the default now declares its
        // fallback with `:-`. That absence is deliberate, so there is nothing to report — the
        // warning channel stays for references that might actually be mistakes.
        assert!(unset_var_warnings_with(DEFAULT_MCP, |_| None).is_empty());
    }

    #[test]
    fn one_bad_entry_does_not_discard_the_healthy_servers() {
        // The blast radius of a bad entry must be that ENTRY, not the file. `build_state` maps a
        // load error to an empty registry, so a whole-file abort means the daemon comes up
        // "healthy" with zero MCP servers — every pre-existing stdio tool gone and every recipe
        // referencing them failing. That is a far worse failure than the misconfiguration.
        let (specs, errors, _warnings) = parse_mcp_servers(&engine::expand_env(
            r#"{"mcpServers": {
                 "good": {"command": "hi"},
                 "bad": {"url": "http://h/mcp", "headers": {"Authorization": "Bearer "}}
               }}"#,
        ))
        .unwrap();
        assert!(specs.contains_key("good"), "a healthy server must survive a sibling's error");
        assert!(!specs.contains_key("bad"), "the invalid server must be skipped");
        assert_eq!(errors.len(), 1, "the operator must still be told, per server: {errors:?}");
        assert!(errors[0].contains("bad") && errors[0].contains("Authorization"), "{errors:?}");
    }

    #[test]
    fn url_form_parses_with_headers() {
        let servers = servers_from(
            r#"{"mcpServers": {"shelf": {"url": "http://127.0.0.1:9200/mcp",
                 "headers": {"Authorization": "Bearer sk-abc"}}}}"#,
        )
        .unwrap();
        match &servers["shelf"] {
            McpServerSpec::Http(h) => {
                assert_eq!(h.url, "http://127.0.0.1:9200/mcp");
                assert_eq!(h.headers.get("Authorization").map(String::as_str), Some("Bearer sk-abc"));
            }
            _ => panic!("expected an Http spec"),
        }
    }

    #[test]
    fn a_server_must_be_exactly_one_of_stdio_or_http() {
        let err = servers_from(r#"{"mcpServers": {"broken": {"args": ["x"]}}}"#).unwrap_err();
        assert!(err.contains("broken") && err.contains("url"), "must name the server and both forms: {err}");

        // Ambiguous rather than merely redundant: silently preferring one would make the other
        // half of the operator's config a lie.
        let err = servers_from(r#"{"mcpServers": {"both": {"command": "x", "url": "http://h/mcp"}}}"#).unwrap_err();
        assert!(err.contains("both"), "must name the server: {err}");
    }

    #[test]
    fn an_unset_token_in_a_header_fails_the_load() {
        // End-to-end version of the fail-open: config text -> expand_env -> validation. The var
        // name is test-specific and never set, so this does not depend on ambient environment.
        let err = servers_from(
            r#"{"mcpServers": {"shelf": {"url": "http://h/mcp",
                 "headers": {"Authorization": "Bearer ${WOOLLAMA_TEST_ABSENT_TOKEN_X9}"}}}}"#,
        )
        .unwrap_err();
        assert!(err.contains("Authorization"), "the unset-var case must fail the load: {err}");
    }

    #[test]
    fn header_values_that_carry_no_credential_are_rejected() {
        // engine::expand_env resolves an UNSET ${VAR} to "" (see its `unwrap_or_default`), so
        // a header sourced from a missing env var arrives here empty or as a bare scheme. Fail
        // closed: a silently credential-less request that a permissive downstream accepts is the
        // worst outcome, because everything reports healthy.
        let err = validate_header_value("shelf", "X-Api-Key", "").unwrap_err();
        assert!(err.contains("shelf") && err.contains("X-Api-Key"), "must name server and header: {err}");

        // "Bearer ${SHELF_TOKEN}" with SHELF_TOKEN unset expands to the literal "Bearer ".
        let err = validate_header_value("shelf", "Authorization", "Bearer ").unwrap_err();
        assert!(err.contains("Authorization"), "must name the header: {err}");
        assert!(validate_header_value("shelf", "Authorization", "Basic").is_err());

        // Error text reaches logs and the operator's terminal; header values carry bearer tokens.
        assert!(!err.contains("Bearer "), "must not echo the value: {err}");
    }

    #[test]
    fn populated_header_values_are_accepted() {
        assert!(validate_header_value("shelf", "Authorization", "Bearer sk-live-abc").is_ok());
        // A single-token value is legitimate when it isn't a bare auth scheme.
        assert!(validate_header_value("shelf", "X-Api-Key", "abc123").is_ok());
        // The bare-scheme rule is gated on the header NAME: `basic` is a plausible real value for
        // an unrelated header, and rejecting it would be wrong AND misleadingly worded.
        assert!(validate_header_value("shelf", "X-Cache-Mode", "basic").is_ok());
        assert!(validate_header_value("shelf", "Proxy-Authorization", "Basic").is_err());
    }

    #[test]
    fn secrets_never_reach_a_debug_rendering() {
        // Both specs hold credentials — `env` is a documented home for a provider key, `headers`
        // for a bearer, and a URL query string can carry a token. A derived Debug on any of them
        // puts the secret into every `{:?}`, log line, and panic message.
        let mut env = HashMap::new();
        env.insert("ANTHROPIC_API_KEY".to_string(), "sk-secret-stdio".to_string());
        let stdio = format!("{:?}", StdioSpec { command: "x".into(), args: vec![], env });
        assert!(!stdio.contains("sk-secret-stdio"), "env value leaked into Debug: {stdio}");
        assert!(stdio.contains("ANTHROPIC_API_KEY"), "the NAME is what makes it debuggable: {stdio}");

        let mut headers = HashMap::new();
        headers.insert("Authorization".to_string(), "Bearer sk-secret-http".to_string());
        let http = format!("{:?}", HttpSpec { url: "https://h/mcp?token=sk-secret-query".into(), headers });
        assert!(!http.contains("sk-secret-http"), "header value leaked into Debug: {http}");
        assert!(!http.contains("sk-secret-query"), "url query credential leaked into Debug: {http}");
    }

    #[test]
    fn a_non_string_env_value_is_an_error_not_a_silent_drop() {
        // Dropping it starts a server missing a var the operator believes they set — the same
        // silent divergence `headers` already errors on.
        let err = servers_from(r#"{"mcpServers": {"s": {"command": "x", "env": {"PORT": 8080}}}}"#).unwrap_err();
        assert!(err.contains("PORT") && err.contains("string"), "{err}");
    }

    #[test]
    fn a_plaintext_credential_warns_and_still_loads() {
        // Exercises the WIRING, not just the predicate: a warning that is disconnected from its
        // trigger would still pass `plaintext_detection_exempts_loopback_only` below.
        let (specs, errors, warnings) = parse_mcp_servers(&engine::expand_env(
            r#"{"mcpServers": {"suite": {"url": "http://mcp.gateway-host.example.com:9200/mcp",
                 "headers": {"Authorization": "Bearer sk-cleartext"}}}}"#,
        ))
        .unwrap();
        assert!(specs.contains_key("suite"), "a plaintext credential warns — it does not block");
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("suite") && warnings[0].contains("plaintext"), "{warnings:?}");
        assert!(!warnings[0].contains("sk-cleartext"), "the warning must not echo the credential");
    }

    #[test]
    fn https_and_loopback_and_headerless_do_not_warn() {
        let quiet = |json: &str| {
            let (_, errors, warnings) = parse_mcp_servers(&engine::expand_env(json)).unwrap();
            assert!(errors.is_empty(), "{errors:?}");
            assert!(warnings.is_empty(), "should not warn: {warnings:?}");
        };
        quiet(r#"{"mcpServers": {"a": {"url": "https://h/mcp", "headers": {"Authorization": "Bearer x"}}}}"#);
        quiet(r#"{"mcpServers": {"b": {"url": "http://127.0.0.1:9200/mcp", "headers": {"Authorization": "Bearer x"}}}}"#);
        // No credential to expose ⇒ nothing to warn about, even over plaintext.
        quiet(r#"{"mcpServers": {"c": {"url": "http://mcp.gateway-host.example.com:9200/mcp"}}}"#);
    }

    #[test]
    fn plaintext_detection_exempts_loopback_only() {
        assert!(is_encrypted_or_local("https://mcp.example.lan:9200/mcp"));
        assert!(is_encrypted_or_local("http://127.0.0.1:9200/mcp"));
        assert!(is_encrypted_or_local("http://localhost/mcp"));
        assert!(is_encrypted_or_local("http://[::1]:9200/mcp"));
        // The case that must warn: a real network hop carrying a credential in the clear.
        assert!(!is_encrypted_or_local("http://mcp.gateway-host.example.com:9200/mcp"));
        assert!(!is_encrypted_or_local("http://10.0.0.5/mcp"));
    }

    #[test]
    fn mcp_server_env_block_is_parsed() {
        // The Python reference parses this key (config.py:136) and hands it to the spawned
        // server via StdioServerParameters.env (manager.py:89). woollamad dropped it in the
        // Rust port, so a documented key was silently ignored; this pins it restored.
        let servers = servers_from(
            r#"{"mcpServers": {"git": {"command": "git-mcp", "env": {"GIT_AUTHOR_NAME": "woollama"}}}}"#,
        )
        .unwrap();
        let McpServerSpec::Stdio(s) = &servers["git"] else { panic!("expected a Stdio spec") };
        assert_eq!(s.env.get("GIT_AUTHOR_NAME").map(String::as_str), Some("woollama"));

        // Case 2 (SAME test fn — `WOOLLAMA_CONFIG_DIR` is process-global): an absent `env` is
        // an empty map, not an error.
        let servers = servers_from(r#"{"mcpServers": {"hello": {"command": "hi"}}}"#).unwrap();
        let McpServerSpec::Stdio(s) = &servers["hello"] else { panic!("expected a Stdio spec") };
        assert!(s.env.is_empty(), "absent 'env' is an empty map, not an error");
    }
}
