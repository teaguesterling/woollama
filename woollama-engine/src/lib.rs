//! woollama-engine — the pure-Rust woollama engine (NO PyO3).
//!
//! This is the reusable heart of the router: the built-in/config inferencer
//! registry, stateless `complete` (+ blocking + streaming), and the recipe↔tool
//! orchestrate loop (`build_setup` + `events_stream`). It speaks `serde_json::Value`
//! and a Rust `ToolProvider` trait at its edges — no Python types cross this
//! boundary. Two consumers wrap it:
//!   - `woollama-core` (cdylib): the PyO3 wheel — wraps `EngineError` as the
//!     `InferenceError` pyclass and bridges a Python `ToolProvider` callback.
//!   - `woollamad` (the `woollama-server` crate's binary): the native router —
//!     dispatches tools to downstream MCP servers (rmcp), from slice 4 onward.
//!
//! Behavior mirrors `woollama.core` in Python; the conformance suite pins it.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_stream::stream;
use futures::stream::Stream;
use serde_json::{json, Value};

pub mod resolver;

// --- structured error ---------------------------------------------------------

/// Structured inference/orchestration error — the pure-Rust core of what the wheel
/// surfaces as `InferenceError(message, kind, status, payload)` and the server maps
/// to an HTTP/MCP error. `payload` carries the raw upstream response verbatim.
#[derive(Debug, Clone)]
pub struct EngineError {
    pub message: String,
    pub kind: Option<String>,
    pub status: Option<i64>,
    pub payload: Option<Value>,
}

impl EngineError {
    pub fn new(message: impl Into<String>, kind: &str, status: i64) -> Self {
        EngineError {
            message: message.into(),
            kind: Some(kind.to_string()),
            status: Some(status),
            payload: None,
        }
    }
    pub fn with_payload(message: impl Into<String>, kind: &str, status: i64, payload: Option<Value>) -> Self {
        EngineError {
            message: message.into(),
            kind: Some(kind.to_string()),
            status: Some(status),
            payload,
        }
    }
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for EngineError {}

// --- the tool seam (replaces the Python `Py<PyAny>` ToolProvider) -------------

/// The recipe↔tool seam. The engine offers the recipe's allow-listed tool schemas
/// to the model and dispatches the calls the model makes. `tool_schemas` is resolved
/// eagerly during setup; `dispatch` runs one call and returns the already-rendered
/// `(content, ok)` (`ok = !is_error`) — a dispatch that errors is reported as
/// `(ERROR: …, false)`, never propagated.
#[async_trait::async_trait]
pub trait ToolProvider: Send + Sync {
    fn tool_schemas(&self, allow: &[String]) -> Result<Vec<Value>, EngineError>;
    async fn dispatch(&self, name: &str, args: &Value) -> (String, bool);
}

// --- inferencers --------------------------------------------------------------

/// A resolved inference backend (OpenAI-compatible endpoint).
#[derive(Clone)]
pub struct Inferencer {
    pub name: String,
    pub base_url: String,
    pub api_key_env: Option<String>,
    /// Provider-specific request fields merged into each ORCHESTRATION request
    /// (NOT into `complete`). ollama keeps native `options`, anthropic gets a sane
    /// max_tokens, clouds get temperature=0 for determinism.
    pub extra_body: Value,
    /// Model discoverability for `GET /v1/models` (issue #3). woollama owns no catalog —
    /// a provider's models surface only if opted in: `models` (explicit ids, no key),
    /// `discover` (live-query the provider's own /v1/models, needs key), `model_patterns`
    /// (fnmatch globs filtering a discovered catalog; empty = all).
    pub models: Vec<String>,
    pub discover: bool,
    pub model_patterns: Vec<String>,
    /// Model-pooling knobs (device backends only; defaults are no-ops for cloud/ollama
    /// providers). Mirrors the Python `Inferencer` dataclass's pooling fields.
    /// The device's management API base (`:8800`); presence enables the pool.
    pub management_url: Option<String>,
    /// Selects a named `[management_protocols.<name>]` block (see `ProtocolSpec`) that
    /// describes how to query/start/stop models on the device. `None` means "use the
    /// server's built-in REST shape" (unaffected by this field).
    pub management_protocol: Option<String>,
    /// Per-model concurrency slot size.
    pub parallel: u32,
    /// Max concurrently-loaded models; `None` => no cap/eviction.
    pub pool_max: Option<u32>,
    pub queue_max: Option<u32>,
    /// Seconds a request may wait before 503 + Retry-After.
    pub queue_timeout: f64,
    /// Seconds the device pool polls for a model to report running after `start`, before the
    /// load fails. Used by REST management protocols; the Ollama protocol ignores it.
    pub load_timeout: f64,
    /// alias -> real model id; reserved key `default`. TOML key is `virtual`
    /// (`virtual` is a Rust keyword, hence the field rename).
    pub virtual_models: std::collections::BTreeMap<String, String>,
    /// A short note the Tiiny web page shows on the device's card. Display only.
    pub note: Option<String>,
    /// The Slurm license that guards the device (for example `tiiny-dev`). The web page
    /// reads its state from `slurm-licenses.json` in the config dir, for a held/free badge. Never inherited from a built-in.
    pub license: Option<String>,
}

/// The built-in providers — same set/URLs/extra_body as `woollama.core.inferencers`.
/// ollama's base honors `$WOOLLAMA_OLLAMA_URL`.
pub fn get_inferencer(provider: &str) -> Option<Inferencer> {
    let cloud = |n: &str, b: &str, k: &str| Inferencer {
        name: n.to_string(),
        base_url: b.to_string(),
        api_key_env: Some(k.to_string()),
        extra_body: json!({"temperature": 0}),
        models: Vec::new(),
        discover: false,
        model_patterns: Vec::new(),
        management_url: None,
        management_protocol: None,
        parallel: 1,
        pool_max: None,
        queue_max: None,
        queue_timeout: 30.0,
        load_timeout: 120.0,
        virtual_models: std::collections::BTreeMap::new(),
        note: None,
        license: None,
    };
    match provider {
        "ollama" => {
            let raw = std::env::var("WOOLLAMA_OLLAMA_URL")
                .unwrap_or_else(|_| "http://localhost:11434".to_string());
            let root = raw.trim_end_matches('/');
            let root = root.strip_suffix("/v1").unwrap_or(root).trim_end_matches('/');
            Some(Inferencer {
                name: "ollama".to_string(),
                base_url: format!("{root}/v1"),
                api_key_env: None,
                extra_body: json!({"options": {"temperature": 0}}),
                models: Vec::new(),
                discover: true, // local catalog is small + needs no key → list it
                model_patterns: Vec::new(),
                management_url: None,
                management_protocol: None,
                parallel: 1,
                pool_max: None,
                queue_max: None,
                queue_timeout: 30.0,
                load_timeout: 120.0,
                virtual_models: std::collections::BTreeMap::new(),
                note: None,
                license: None,
            })
        }
        "anthropic" => Some(Inferencer {
            name: "anthropic".to_string(),
            base_url: "https://api.anthropic.com/v1".to_string(),
            api_key_env: Some("ANTHROPIC_API_KEY".to_string()),
            extra_body: json!({"temperature": 0, "max_tokens": 4096}),
            models: Vec::new(),
            discover: false,
            model_patterns: Vec::new(),
            management_url: None,
            management_protocol: None,
            parallel: 1,
            pool_max: None,
            queue_max: None,
            queue_timeout: 30.0,
            load_timeout: 120.0,
            virtual_models: std::collections::BTreeMap::new(),
            note: None,
            license: None,
        }),
        "openai" => Some(cloud("openai", "https://api.openai.com/v1", "OPENAI_API_KEY")),
        "groq" => Some(cloud("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY")),
        "together" => Some(cloud("together", "https://api.together.ai/v1", "TOGETHER_API_KEY")),
        "openrouter" => Some(cloud("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY")),
        _ => None,
    }
}

pub fn known_providers() -> &'static [&'static str] {
    &["ollama", "anthropic", "openai", "groq", "together", "openrouter"]
}

/// The built-in provider names (parity with `inferencers.names()`).
pub fn provider_names() -> Vec<String> {
    known_providers().iter().map(|s| s.to_string()).collect()
}

fn build_headers(inf: &Inferencer, api_key: Option<&str>) -> Result<HashMap<String, String>, String> {
    if let Some(k) = api_key {
        return Ok(HashMap::from([("Authorization".to_string(), format!("Bearer {k}"))]));
    }
    match &inf.api_key_env {
        None => Ok(HashMap::new()),
        Some(env) => match std::env::var(env) {
            Ok(v) if !v.is_empty() => {
                Ok(HashMap::from([("Authorization".to_string(), format!("Bearer {v}"))]))
            }
            _ => Err(format!("inferencer '{}' requires ${} to be set", inf.name, env)),
        },
    }
}

impl Inferencer {
    /// The OpenAI-compatible chat endpoint (`<base_url>/chat/completions`).
    pub fn chat_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }
    /// The OpenAI-compatible image-generation endpoint (`<base_url>/images/generations`).
    pub fn images_url(&self) -> String {
        format!("{}/images/generations", self.base_url.trim_end_matches('/'))
    }
    /// The OpenAI-compatible embeddings endpoint (`<base_url>/embeddings`).
    pub fn embeddings_url(&self) -> String {
        format!("{}/embeddings", self.base_url.trim_end_matches('/'))
    }
    /// Auth headers from the configured `api_key_env` (empty if none); errors if a
    /// required key env is unset — mirrors Python `Inferencer.headers()`. Used by the
    /// server's passthrough.
    pub fn auth_headers(&self) -> Result<HashMap<String, String>, EngineError> {
        build_headers(self, None).map_err(|e| EngineError::new(e, "invalid_request_error", 400))
    }
}

fn split_model(model: &str) -> (String, String) {
    match model.split_once('/') {
        Some((p, m)) => (p.to_string(), m.to_string()),
        None => (model.to_string(), String::new()),
    }
}

fn obj(v: &Option<Value>) -> Option<&serde_json::Map<String, Value>> {
    v.as_ref().and_then(Value::as_object)
}

// --- streaming deadlines --------------------------------------------------------

// A streaming forward has NO total deadline. reqwest's `timeout` is a total deadline that includes
// reading the body, so the 180 s one these paths used to carry cut every generation longer than
// that. The client then saw "Stream ended without finish_reason", while the same kind of stream
// sent straight to the device ran 651 s and ended normally.
//
// What replaces it: a connect timeout, and an IDLE timeout (reqwest's `read_timeout`, which
// resets on every read and also bounds the wait for the response headers). A stream that keeps
// producing runs as long as it produces; one that goes quiet is abandoned.

/// Connect timeout for a streaming forward. The backends are on the LAN or loopback; a connect
/// that takes longer than this is not going to succeed.
pub const STREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Default for [`stream_idle_timeout`], in seconds.
///
/// The longest silence a healthy backend produces is before the FIRST token, while it processes
/// the prompt (and, on a Tiiny, finishes a model swap). Measured straight to the device:
/// headers at 0.0 s, first token at 165.9 s. After that the gaps are one token apart (15–30 tok/s).
/// 300 s clears the measured worst case by more than half again; a backend silent for five minutes
/// is wedged, and the client is better served by an error than by more waiting.
pub const STREAM_IDLE_TIMEOUT_SECS: f64 = 300.0;

/// How long a streaming forward may go without receiving a byte from the backend.
///
/// `WOOLLAMA_STREAM_IDLE_TIMEOUT` (seconds, fractions allowed) overrides it. The tests use the
/// override to scale minutes down to seconds; an operator can use it the same way.
pub fn stream_idle_timeout() -> Duration {
    stream_idle_timeout_for(std::env::var("WOOLLAMA_STREAM_IDLE_TIMEOUT").ok().as_deref())
}

/// The rule itself, taking the value rather than reading the environment.
pub fn stream_idle_timeout_for(v: Option<&str>) -> Duration {
    let secs = v
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(STREAM_IDLE_TIMEOUT_SECS);
    Duration::from_secs_f64(secs)
}

/// The redirect policy for every HTTP client woollama builds: follow a redirect only within the
/// origin (scheme, host, port) of the original request, up to reqwest's usual limit. A 307 or 308
/// re-sends the body, so following one elsewhere hands the user's prompt to whatever address the
/// backend names. A refused redirect reaches the caller as the 3xx itself.
///
/// A macro, not a function: the engine is on reqwest 0.12 and woollama-server on 0.13.
#[macro_export]
macro_rules! same_origin_redirects {
    () => {
        reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().first().is_some_and(|first| first.origin() == attempt.url().origin()) {
                reqwest::redirect::Policy::default().redirect(attempt)
            } else {
                attempt.stop()
            }
        })
    };
}

/// The HTTP client for a streaming forward. (The engine's own: it is on reqwest 0.12 and
/// woollama-server is on 0.13, so the server builds its own client from the same settings.)
fn streaming_client() -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder()
        .redirect(same_origin_redirects!())
        .connect_timeout(STREAM_CONNECT_TIMEOUT)
        .read_timeout(stream_idle_timeout())
        .build()
}

// --- stateless request build / run -------------------------------------------

/// Everything needed to issue one request. Built synchronously (can fail on
/// unknown provider / missing key) BEFORE going async. Opaque to callers.
pub struct Request {
    url: String,
    body: Value,
    headers: HashMap<String, String>,
    timeout: u64,
    native: bool,
}

pub fn build_request(
    model: &str,
    msgs: Value,
    opts: Option<Value>,
    prms: Option<Value>,
    api_key: Option<&str>,
    base_url: Option<String>,
    stream: bool,
) -> Result<Request, EngineError> {
    let (provider, bare) = split_model(model);
    let inf = get_inferencer(&provider).ok_or_else(|| {
        EngineError::new(
            format!(
                "unknown model namespace: '{model}'. Use 'woollama/<recipe>' or \
                 '<provider>/<model>' for a known inferencer ({}).",
                known_providers().join(", ")
            ),
            "invalid_request_error",
            400,
        )
    })?;
    let base = base_url
        .unwrap_or_else(|| inf.base_url.clone())
        .trim_end_matches('/')
        .to_string();
    let headers = build_headers(&inf, api_key).map_err(|e| EngineError::new(e, "invalid_request_error", 400))?;

    // ollama-native num_ctx routing is non-stream only (matches Python).
    let native = !stream
        && provider == "ollama"
        && obj(&opts).and_then(|o| o.get("num_ctx")).is_some_and(|v| !v.is_null());

    let (url, body, timeout) = if native {
        let mut native_opts = opts.clone().unwrap_or_else(|| json!({}));
        if let (Some(no), Some(po)) = (native_opts.as_object_mut(), obj(&prms)) {
            for (k, v) in po {
                no.insert(k.clone(), v.clone());
            }
        }
        let root = base.strip_suffix("/v1").unwrap_or(&base);
        (
            format!("{root}/api/chat"),
            json!({"model": bare, "messages": msgs, "options": native_opts, "stream": false}),
            600,
        )
    } else {
        let mut body = json!({"model": bare, "messages": msgs, "stream": stream});
        if let Some(o) = &opts {
            body["options"] = o.clone();
        }
        if let Some(po) = obj(&prms) {
            for (k, v) in po {
                body[k] = v.clone();
            }
        }
        (format!("{base}/chat/completions"), body, 180)
    };
    Ok(Request { url, body, headers, timeout, native })
}

/// Pull the assistant text out of the (native or /v1) response, or `Err(msg)` on the
/// upstream-error case.
fn parse_response(data: &Value, native: bool) -> Result<String, String> {
    let content = if native {
        data.get("message").and_then(|m| m.get("content")).and_then(Value::as_str)
    } else {
        data.get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
    };
    let present = if native { data.get("message").is_some() } else { data.get("choices").is_some() };
    match content {
        Some(s) => Ok(s.to_string()),
        None if present => Ok(String::new()),
        None => Err(format!("inferencer error: {data}")),
    }
}

/// Run one stateless turn and return the assistant text (async).
pub async fn run_complete(req: Request) -> Result<String, EngineError> {
    let client = reqwest::Client::builder()
        .redirect(same_origin_redirects!())
        .timeout(Duration::from_secs(req.timeout))
        .build()
        .map_err(|e| EngineError::new(e.to_string(), "server_error", 502))?;
    let mut rb = client.post(&req.url).json(&req.body);
    for (k, v) in &req.headers {
        rb = rb.header(k, v);
    }
    let resp = rb.send().await.map_err(|e| EngineError::new(e.to_string(), "server_error", 502))?;
    // Preserve the real upstream status + body — don't collapse 401/429/503 to a generic 502.
    if !resp.status().is_success() {
        let status = resp.status().as_u16() as i64;
        let body = resp.text().await.unwrap_or_default();
        return Err(EngineError::with_payload(
            "inferencer error", "server_error", status, serde_json::from_str::<Value>(&body).ok(),
        ));
    }
    let data: Value = resp.json().await.map_err(|e| EngineError::new(e.to_string(), "server_error", 502))?;
    parse_response(&data, req.native).map_err(|e| EngineError::new(e, "server_error", 502))
}

/// Synchronous variant — for non-async embedders. Blocks the calling thread.
pub fn run_complete_blocking(req: Request) -> Result<String, EngineError> {
    let client = reqwest::blocking::Client::builder()
        .redirect(same_origin_redirects!())
        .timeout(Duration::from_secs(req.timeout))
        .build()
        .map_err(|e| EngineError::new(e.to_string(), "server_error", 502))?;
    let mut rb = client.post(&req.url).json(&req.body);
    for (k, v) in &req.headers {
        rb = rb.header(k, v);
    }
    let resp = rb.send().map_err(|e| EngineError::new(e.to_string(), "server_error", 502))?;
    // Preserve the real upstream status + body — don't collapse 401/429/503 to a generic 502.
    if !resp.status().is_success() {
        let status = resp.status().as_u16() as i64;
        let body = resp.text().unwrap_or_default();
        return Err(EngineError::with_payload(
            "inferencer error", "server_error", status, serde_json::from_str::<Value>(&body).ok(),
        ));
    }
    let data = resp.json::<Value>().map_err(|e| EngineError::new(e.to_string(), "server_error", 502))?;
    parse_response(&data, req.native).map_err(|e| EngineError::new(e, "server_error", 502))
}

// --- config-driven inferencers (inferencers.toml) + Registry ------------------

fn expanduser(p: &str) -> String {
    if let Some(rest) = p.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return format!("{home}/{rest}");
        }
    } else if p == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return home;
        }
    }
    p.to_string()
}

/// `$config/woollama` — `$WOOLLAMA_CONFIG_DIR` → `$XDG_CONFIG_HOME/woollama` →
/// `~/.config/woollama` (mirrors `config.config_dir`).
pub fn config_dir() -> std::path::PathBuf {
    if let Ok(o) = std::env::var("WOOLLAMA_CONFIG_DIR") {
        if !o.is_empty() {
            return std::path::PathBuf::from(expanduser(&o));
        }
    }
    let base = std::env::var("XDG_CONFIG_HOME")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("{}/.config", std::env::var("HOME").unwrap_or_default()));
    std::path::PathBuf::from(base).join("woollama")
}

/// Expand `${VAR}` and `${VAR:-default}` from the environment, matching the braced form of
/// `os.path.expandvars`. (Braceless `$VAR` is left as-is — a minor divergence.) Public so the
/// server's `mcp.json` loader can reuse it.
///
/// Two forms:
/// - `${VAR}` — unset expands to **empty**. Load-bearing, not an oversight: the bundled default
///   `mcp.json` relies on it, and because expansion runs over a whole file before parsing, an
///   error here would take every unrelated entry down with the one that referenced a missing
///   variable.
/// - `${VAR:-default}` — unset **or empty** expands to `default` (POSIX `:-` semantics). Lets an
///   author say a fallback is deliberate. That distinction is what makes woollama's
///   unset-variable warning trustworthy: a bare `${VAR}` that resolves to nothing may be a
///   mistake, whereas a declared fallback never is, so only the former is reported.
///
/// The default runs to the first `}`, so it cannot itself contain one; nesting is not supported.
///
/// `src/woollama/config.py::_expand_env` mirrors this EXACTLY and must be changed with it — a
/// config file is read by both, and a divergence here is a config that behaves differently
/// depending on which implementation loaded it.
pub fn expand_env(text: &str) -> String {
    expand_env_with(text, |name| std::env::var(name).ok())
}

/// Bare unset `${VAR}` references among a TOML document's **string values**.
///
/// Parses first, deliberately. A raw-text scan reads comments and documentation — woollama's own
/// bundled `mcp.json` explains `${VAR}` in prose, and scanning raw text made the router refuse to
/// load its own default config. Only values the loader will actually consume can be a
/// misconfiguration. An unparseable document yields nothing here; its parse error surfaces next
/// and is the better message anyway.
pub fn missing_vars_in_toml(text: &str) -> Vec<String> {
    missing_vars_in_toml_with(text, |name| std::env::var(name).ok())
}

/// [`missing_vars_in_toml`] with the environment injected (see [`expand_env_with`]).
pub fn missing_vars_in_toml_with(text: &str, lookup: impl Fn(&str) -> Option<String>) -> Vec<String> {
    fn walk(v: &toml::Value, out: &mut Vec<String>, lookup: &dyn Fn(&str) -> Option<String>) {
        match v {
            toml::Value::String(s) => {
                for name in missing_vars_with(s, lookup) {
                    if !out.iter().any(|n| n == &name) {
                        out.push(name);
                    }
                }
            }
            toml::Value::Array(items) => items.iter().for_each(|i| walk(i, out, lookup)),
            // Skip `_`-prefixed keys: documentation by convention, matching the JSON walker and
            // the Python mirror. Without this the same file loads under one implementation and is
            // refused by the other.
            toml::Value::Table(t) => t
                .iter()
                .filter(|(k, _)| !k.starts_with('_'))
                .for_each(|(_, i)| walk(i, out, lookup)),
            _ => {}
        }
    }
    let Ok(doc) = toml::from_str::<toml::Value>(text) else { return Vec::new() };
    let mut out = Vec::new();
    walk(&doc, &mut out, &lookup);
    out
}

/// Bare `${VAR}` references in `text` whose variable is unset, in first-seen order.
///
/// "Bare" means no declared fallback: `${VAR:-x}` is the author saying absence is intended, and is
/// never reported. A variable that is SET but empty is likewise not missing — `FOO=` is an
/// explicit operator choice, and treating it as an error would make a deliberately-empty value
/// indistinguishable from a typo'd name.
///
/// Callers turn a non-empty result into a hard load failure. That is safe to do only because the
/// `:-` form exists: before it, an unset variable could not be distinguished from an intentional
/// one, and refusing would have broken the bundled default config.
pub fn missing_vars(text: &str) -> Vec<String> {
    missing_vars_with(text, |name| std::env::var(name).ok())
}

/// [`missing_vars`] with the environment injected (see [`expand_env_with`] for why).
pub fn missing_vars_with(text: &str, lookup: impl Fn(&str) -> Option<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut rest = text;
    while let Some(pos) = rest.find("${") {
        let after = &rest[pos + 2..];
        let Some(end) = after.find('}') else { break };
        let token = &after[..end];
        if !token.is_empty()
            && !token.contains(":-")
            && lookup(token).is_none()
            && !out.iter().any(|n| n == token)
        {
            out.push(token.to_string());
        }
        rest = &after[end + 1..];
    }
    out
}

/// The standard refusal for a config that references variables which do not exist.
pub fn missing_vars_error(file: &str, missing: &[String]) -> String {
    let names: Vec<String> = missing.iter().map(|n| format!("${{{n}}}")).collect();
    format!(
        "{file} references {} which {} not set: {}. Export {}, or declare a fallback with \
         `${{VAR:-default}}` if absence is intended.",
        if missing.len() == 1 { "a variable" } else { "variables" },
        if missing.len() == 1 { "is" } else { "are" },
        names.join(", "),
        if missing.len() == 1 { "it" } else { "them" },
    )
}

/// [`expand_env`] with the environment injected.
///
/// Tests use this rather than `set_var`: mutating process-wide environment from a `#[test]`
/// thread races every concurrently-running test that reads it, and on glibc `setenv` may realloc
/// `environ` while another thread walks it — undefined behaviour, not merely flakiness. The same
/// seam exists in the server's warning scanner for the same reason.
pub fn expand_env_with(text: &str, lookup: impl Fn(&str) -> Option<String>) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find("${") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 2..];
        match after.find('}') {
            Some(end) => {
                let token = &after[..end];
                match token.split_once(":-") {
                    Some((name, fallback)) => {
                        let value = lookup(name).unwrap_or_default();
                        out.push_str(if value.is_empty() { fallback } else { &value });
                    }
                    None => out.push_str(&lookup(token).unwrap_or_default()),
                }
                rest = &after[end + 1..];
            }
            None => {
                out.push_str(&rest[pos..]);
                return out;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Read + `${VAR}`-expand + parse `$config/inferencers.toml`. `None` if the file doesn't
/// exist. Shared by `load_inferencers_toml` and `load_management_protocols`, which each
/// read a different top-level table out of the same file.
fn load_toml_document() -> Result<Option<(std::path::PathBuf, Value)>, EngineError> {
    let path = config_dir().join("inferencers.toml");
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(_) => return Ok(None),
    };
    // Refuse a config that references variables which do not exist. Deliberately BEFORE
    // expansion: afterwards a missing variable is an empty string, indistinguishable from an
    // intentionally-empty one, which is the whole reason this check has to happen here.
    let missing = missing_vars_in_toml(&text);
    if !missing.is_empty() {
        return Err(EngineError::new(
            missing_vars_error(&path.display().to_string(), &missing),
            "invalid_request_error",
            400,
        ));
    }
    let v: Value = toml::from_str(&expand_env(&text)).map_err(|e| {
        EngineError::new(
            format!("inferencers.toml parse error in {}: {e}", path.display()),
            "invalid_request_error",
            400,
        )
    })?;
    Ok(Some((path, v)))
}

/// Parse `$config/inferencers.toml` into `{name: <spec table>}`. Missing file → `{}`.
fn load_inferencers_toml() -> Result<HashMap<String, serde_json::Map<String, Value>>, EngineError> {
    let Some((path, v)) = load_toml_document()? else { return Ok(HashMap::new()) };
    let raw = match v.get("inferencers") {
        None => return Ok(HashMap::new()),
        Some(Value::Object(o)) => o,
        Some(_) => {
            return Err(EngineError::new(
                format!("inferencers.toml {}: 'inferencers' must be a table", path.display()),
                "invalid_request_error",
                400,
            ))
        }
    };
    let mut out = HashMap::new();
    for (name, entry) in raw {
        let obj = entry.as_object().ok_or_else(|| {
            EngineError::new(
                format!("inferencers.toml {}: '{name}' must be a table", path.display()),
                "invalid_request_error",
                400,
            )
        })?;
        out.insert(name.clone(), obj.clone());
    }
    Ok(out)
}

// --- management protocols ([management_protocols.<name>]) ---------------------

/// One HTTP endpoint used by a `rest` management protocol. `path`/`id_field` apply only
/// to the `running` endpoint: `path` is a dotted lookup into the JSON response for the
/// array/object of currently-loaded models, `id_field` the key holding each model's id
/// when that array holds objects rather than bare strings.
#[derive(Debug, Clone, PartialEq)]
pub struct EndpointSpec {
    pub url: String,
    pub method: Option<String>,
    pub body: Option<String>,
    pub headers: std::collections::BTreeMap<String, String>,
    pub path: Option<String>,
    pub id_field: Option<String>,
}

/// A named, config-defined device management protocol (`[management_protocols.<name>]`),
/// selected per-inferencer via `Inferencer::management_protocol`.
// `ProtocolSpec` values are parsed once per process (config load) and held briefly, never
// hot-path/collection-heavy — the size delta between variants isn't worth boxing `EndpointSpec`
// out of the public shape the server (task 3) matches on.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum ProtocolSpec {
    /// Three explicit HTTP calls: list loaded models, start one, stop one.
    Rest { running: EndpointSpec, start: EndpointSpec, stop: EndpointSpec },
    /// ollama's native `keep_alive` knob (no explicit start/stop calls).
    Ollama { keep_alive: Option<String> },
}

fn protocol_err(path: &std::path::Path, name: &str, key: &str, msg: &str) -> EngineError {
    EngineError::new(
        format!("inferencers.toml {}: management_protocols.{name}.{key}: {msg}", path.display()),
        "invalid_request_error",
        400,
    )
}

/// Parse one `[management_protocols.<name>.endpoints.<op>]` table. `require_path` is set
/// only for the `running` endpoint (`path` is meaningless for `start`/`stop`).
fn parse_endpoint_spec(
    path: &std::path::Path,
    proto_name: &str,
    op: &str,
    endpoints: &serde_json::Map<String, Value>,
    require_path: bool,
) -> Result<EndpointSpec, EngineError> {
    let key = format!("endpoints.{op}");
    let eobj = endpoints
        .get(op)
        .and_then(Value::as_object)
        .ok_or_else(|| protocol_err(path, proto_name, &key, "required table"))?;
    let url = match eobj.get("url") {
        None => return Err(protocol_err(path, proto_name, &format!("{key}.url"), "required")),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err(protocol_err(path, proto_name, &format!("{key}.url"), "must be a string")),
    };
    let method = eobj.get("method").and_then(Value::as_str).map(str::to_string);
    let body = eobj.get("body").and_then(Value::as_str).map(str::to_string);
    let mut headers = std::collections::BTreeMap::new();
    match eobj.get("headers") {
        None => {}
        Some(Value::Object(h)) => {
            for (hk, hv) in h {
                let s = hv.as_str().ok_or_else(|| {
                    protocol_err(path, proto_name, &format!("{key}.headers.{hk}"), "must be a string")
                })?;
                headers.insert(hk.clone(), s.to_string());
            }
        }
        Some(_) => return Err(protocol_err(path, proto_name, &format!("{key}.headers"), "must be a table of strings")),
    }
    let (ep_path, id_field) = if require_path {
        let p = eobj
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| protocol_err(path, proto_name, &format!("{key}.path"), "required"))?
            .to_string();
        let idf = eobj.get("id_field").and_then(Value::as_str).map(str::to_string);
        (Some(p), idf)
    } else {
        (None, None)
    };
    Ok(EndpointSpec { url, method, body, headers, path: ep_path, id_field })
}

/// Parse `[management_protocols.<name>]` out of `$config/inferencers.toml` (same file as
/// `[inferencers.*]`) into typed `ProtocolSpec`s. Missing file, or a file with no
/// `[management_protocols]` section at all, both yield an empty map — this section is
/// entirely optional.
pub fn load_management_protocols() -> Result<HashMap<String, ProtocolSpec>, EngineError> {
    let Some((path, v)) = load_toml_document()? else { return Ok(HashMap::new()) };
    let raw = match v.get("management_protocols") {
        None => return Ok(HashMap::new()),
        Some(Value::Object(o)) => o,
        Some(_) => {
            return Err(EngineError::new(
                format!("inferencers.toml {}: 'management_protocols' must be a table", path.display()),
                "invalid_request_error",
                400,
            ))
        }
    };
    let mut out = HashMap::new();
    for (name, entry) in raw {
        let obj = entry.as_object().ok_or_else(|| {
            EngineError::new(
                format!("inferencers.toml {}: management_protocols.'{name}' must be a table", path.display()),
                "invalid_request_error",
                400,
            )
        })?;
        let kind = match obj.get("kind") {
            None => return Err(protocol_err(&path, name, "kind", "required")),
            Some(Value::String(s)) => s.as_str(),
            Some(_) => return Err(protocol_err(&path, name, "kind", "must be a string")),
        };
        let spec = match kind {
            "rest" => {
                let endpoints = obj
                    .get("endpoints")
                    .and_then(Value::as_object)
                    .ok_or_else(|| protocol_err(&path, name, "endpoints", "required table for kind = \"rest\""))?;
                let running = parse_endpoint_spec(&path, name, "running", endpoints, true)?;
                let start = parse_endpoint_spec(&path, name, "start", endpoints, false)?;
                let stop = parse_endpoint_spec(&path, name, "stop", endpoints, false)?;
                ProtocolSpec::Rest { running, start, stop }
            }
            "ollama" => {
                let keep_alive = obj.get("keep_alive").and_then(Value::as_str).map(str::to_string);
                ProtocolSpec::Ollama { keep_alive }
            }
            other => {
                return Err(protocol_err(
                    &path,
                    name,
                    "kind",
                    &format!("must be 'rest' or 'ollama' (got '{other}')"),
                ))
            }
        };
        out.insert(name.clone(), spec);
    }
    Ok(out)
}

/// Built-ins overlaid by `inferencers.toml`, merged FIELD BY FIELD (mirrors
/// `inferencers._registry`): `base_url`/`extra_body` inherit on FALSY; `api_key_env`
/// inherits on ABSENCE. A new provider must supply `base_url`.
fn build_config_registry() -> Result<HashMap<String, Inferencer>, EngineError> {
    let mut reg: HashMap<String, Inferencer> = HashMap::new();
    for name in known_providers() {
        if let Some(inf) = get_inferencer(name) {
            reg.insert(name.to_string(), inf);
        }
    }
    for (name, spec) in load_inferencers_toml()? {
        let base = reg.get(&name).cloned();
        let base_url = spec
            .get("base_url")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| base.as_ref().map(|b| b.base_url.clone()))
            .ok_or_else(|| {
                EngineError::new(
                    format!(
                        "inferencer '{name}' has no base_url and is not a known built-in to \
                         extend — add base_url in inferencers.toml"
                    ),
                    "invalid_request_error",
                    400,
                )
            })?;
        let api_key_env = if spec.contains_key("api_key_env") {
            spec.get("api_key_env")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        } else {
            base.as_ref().and_then(|b| b.api_key_env.clone())
        };
        let extra_body = spec
            .get("extra_body")
            .filter(|v| v.as_object().is_some_and(|o| !o.is_empty()))
            .cloned()
            .unwrap_or_else(|| base.as_ref().map_or_else(|| json!({}), |b| b.extra_body.clone()));
        // discovery (issue #3): models/model_patterns falsy-or; discover absence-inherit.
        let str_list = |v: Option<&Value>| {
            v.and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect::<Vec<_>>())
                .filter(|l| !l.is_empty())
        };
        let models = str_list(spec.get("models")).or_else(|| base.as_ref().map(|b| b.models.clone())).unwrap_or_default();
        let discover = match spec.get("discover") {
            Some(v) => v.as_bool().unwrap_or(false),
            None => base.as_ref().is_some_and(|b| b.discover),
        };
        let model_patterns =
            str_list(spec.get("model_patterns")).or_else(|| base.as_ref().map(|b| b.model_patterns.clone())).unwrap_or_default();
        // model-pooling knobs (device backends): base_url-style absence-inherit from the
        // built-in being extended, falling back to the documented defaults.
        let management_url = spec
            .get("management_url")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| base.as_ref().and_then(|b| b.management_url.clone()));
        let management_protocol = spec
            .get("management_protocol")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| base.as_ref().and_then(|b| b.management_protocol.clone()));
        let parallel = spec
            .get("parallel")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or_else(|| base.as_ref().map_or(1, |b| b.parallel));
        let pool_max = spec
            .get("pool_max")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .or_else(|| base.as_ref().and_then(|b| b.pool_max));
        let queue_max = spec
            .get("queue_max")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .or_else(|| base.as_ref().and_then(|b| b.queue_max));
        let queue_timeout = spec
            .get("queue_timeout")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| base.as_ref().map_or(30.0, |b| b.queue_timeout));
        // Refused here, not at use: the pool turns it into a `Duration`, which panics on a
        // negative, non-finite or huge value, and a non-number would silently mean 120 s.
        let load_timeout = match spec.get("load_timeout") {
            None => base.as_ref().map_or(120.0, |b| b.load_timeout),
            Some(v) => match v.as_f64() {
                Some(s) if s > 0.0 && s <= 86400.0 => s,
                _ => {
                    return Err(EngineError::new(
                        format!(
                            "inferencer '{name}': load_timeout must be a number of seconds \
                             above 0 and at most 86400, got {v}"
                        ),
                        "invalid_request_error",
                        400,
                    ))
                }
            },
        };
        let virtual_models = spec
            .get("virtual")
            .and_then(Value::as_object)
            .map(|o| {
                o.iter()
                    .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                    .collect::<std::collections::BTreeMap<_, _>>()
            })
            .or_else(|| base.as_ref().map(|b| b.virtual_models.clone()))
            .unwrap_or_default();
        // Display and lookup keys for a device: own value only, never inherited from a built-in.
        let text = |k: &str| spec.get(k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let (note, license) = (text("note"), text("license"));
        reg.insert(
            name.clone(),
            Inferencer {
                name,
                base_url,
                api_key_env,
                extra_body,
                models,
                discover,
                model_patterns,
                management_url,
                management_protocol,
                parallel,
                pool_max,
                queue_max,
                queue_timeout,
                load_timeout,
                virtual_models,
                note,
                license,
            },
        );
    }
    Ok(reg)
}

fn inferencer_to_json(inf: &Inferencer) -> Value {
    json!({
        "name": inf.name,
        "base_url": inf.base_url,
        "api_key_env": inf.api_key_env,
        "extra_body": inf.extra_body,
    })
}

/// An explicit, instance-scoped inferencer set — the embeddable alternative to the
/// built-in lookup. Mirrors `inferencers.ModelRegistry`.
#[derive(Default)]
pub struct Registry {
    infs: HashMap<String, Inferencer>,
}

impl Registry {
    pub fn new() -> Self {
        Registry { infs: HashMap::new() }
    }
    /// Built-ins overlaid by `inferencers.toml` — the same set the server resolves.
    pub fn from_config() -> Result<Registry, EngineError> {
        Ok(Registry { infs: build_config_registry()? })
    }
    pub fn add(&mut self, name: String, base_url: String, api_key_env: Option<String>, extra_body: Value) {
        self.infs.insert(
            name.clone(),
            Inferencer {
                name,
                base_url,
                api_key_env,
                extra_body,
                models: Vec::new(),
                discover: false,
                model_patterns: Vec::new(),
                management_url: None,
                management_protocol: None,
                parallel: 1,
                pool_max: None,
                queue_max: None,
                queue_timeout: 30.0,
                load_timeout: 120.0,
                virtual_models: std::collections::BTreeMap::new(),
                note: None,
                license: None,
            },
        );
    }
    /// Insert an already-built `Inferencer` directly, keyed by its own `name` —
    /// unlike `add`, gives full control over every field (e.g. `management_url`,
    /// pooling knobs). All `Inferencer` fields are `pub`, so callers (chiefly
    /// tests that need a pooled inferencer without touching the process-global
    /// `WOOLLAMA_CONFIG_DIR`/`from_config` path) can build one directly.
    pub fn insert(&mut self, inf: Inferencer) {
        self.infs.insert(inf.name.clone(), inf);
    }
    /// The resolved inferencer as a JSON dict, or None.
    pub fn get_json(&self, provider: &str) -> Option<Value> {
        self.infs.get(provider).map(inferencer_to_json)
    }
    pub fn names(&self) -> Vec<String> {
        let mut n: Vec<String> = self.infs.keys().cloned().collect();
        n.sort();
        n
    }

    /// The resolved inferencers, sorted by name — for `GET /v1/models` discovery (reads
    /// `models`/`discover`/`model_patterns` + base_url/auth for the live query).
    pub fn list(&self) -> Vec<Inferencer> {
        let mut v: Vec<Inferencer> = self.infs.values().cloned().collect();
        v.sort_by(|a, b| a.name.cmp(&b.name));
        v
    }
    pub fn all_json(&self) -> Value {
        let map: serde_json::Map<String, Value> =
            self.infs.iter().map(|(k, inf)| (k.clone(), inferencer_to_json(inf))).collect();
        Value::Object(map)
    }
    pub fn resolve(&self, provider: &str) -> Option<Inferencer> {
        self.infs.get(provider).cloned()
    }
}

// --- the recipe↔tool loop -----------------------------------------------------

/// One progress event from the loop. The wheel/server convert it to their surface
/// shape; the loop stays pure.
pub enum Event {
    Delta(String),
    ToolCall { turn: u32, name: String, args: Value },
    ToolResult { turn: u32, name: String, ok: bool },
    Final(Value),
}

/// Everything the loop needs, resolved EAGERLY before any async work — so an
/// unsupported inferencer / missing key / bad `tool_schemas` fails on the call, not
/// lazily on first iteration. Opaque to callers.
pub struct Setup {
    url: String,
    headers: HashMap<String, String>,
    model: String,
    schemas: Vec<Value>,
    allowed: std::collections::HashSet<String>,
    sorted_allowed: Vec<String>,
    messages: Vec<Value>,
    extra_body: Value,
    params: Option<Value>,
    tools: Arc<dyn ToolProvider>,
}

pub fn build_setup(
    recipe: &Value,
    user_msgs: &Value,
    tools: Arc<dyn ToolProvider>,
    api_key: Option<String>,
    base_url: Option<String>,
    registry: Option<&Registry>,
) -> Result<Setup, EngineError> {
    let inferencer = recipe
        .get("inferencer")
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::new("recipe missing 'inferencer'", "invalid_request_error", 400))?
        .to_string();
    let system = recipe.get("system").and_then(Value::as_str).unwrap_or("").to_string();
    let tool_names: Vec<String> = recipe
        .get("tools")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    let params: Option<Value> = recipe.get("params").filter(|v| !v.is_null()).cloned();

    let (provider, model) = split_model(&inferencer);
    let inf = match registry {
        Some(reg) => reg.resolve(&provider),
        None => get_inferencer(&provider),
    }
    .ok_or_else(|| {
        let known = match registry {
            Some(reg) => reg.names().join(", "),
            None => known_providers().join(", "),
        };
        EngineError::new(
            format!("unsupported inferencer '{inferencer}' (supported providers: {known}, claude-code)"),
            "not_implemented",
            501,
        )
    })?;
    let headers = build_headers(&inf, api_key.as_deref()).map_err(|e| EngineError::new(e, "invalid_request_error", 400))?;
    let base = base_url
        .unwrap_or_else(|| inf.base_url.clone())
        .trim_end_matches('/')
        .to_string();
    let url = format!("{base}/chat/completions");

    // tool_schemas(allow) → the model-facing schemas (the lossless seam).
    let schemas = tools.tool_schemas(&tool_names)?;
    // The allow-list is the BOUNDARY and must match the name the model echoes back: derive it
    // from the advertised function names (a provider may rename — e.g. the MCP provider's
    // `mcp__server__tool`), not from the raw recipe entries.
    let allowed: std::collections::HashSet<String> = schemas
        .iter()
        .filter_map(|s| s.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).map(str::to_string))
        .collect();
    let mut sorted_allowed: Vec<String> = allowed.iter().cloned().collect();
    sorted_allowed.sort();

    // messages = [system] + user_msgs
    let mut messages: Vec<Value> = vec![json!({"role": "system", "content": system})];
    if let Some(arr) = user_msgs.as_array() {
        messages.extend(arr.iter().cloned());
    }

    Ok(Setup {
        url,
        headers,
        model,
        schemas,
        allowed,
        sorted_allowed,
        messages,
        extra_body: inf.extra_body.clone(),
        params,
        tools,
    })
}

/// One streamed tool call, reassembled across SSE chunks.
#[derive(Default)]
struct CallSlot {
    id: Option<String>,
    name: String,
    arguments: String,
}

fn accumulate_tool_calls(chunk: &Value, slots: &mut std::collections::BTreeMap<i64, CallSlot>) {
    let tcs = chunk
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("delta"))
        .and_then(|d| d.get("tool_calls"))
        .and_then(Value::as_array);
    let Some(tcs) = tcs else { return };
    for tc in tcs {
        let idx = tc.get("index").and_then(Value::as_i64).unwrap_or(0);
        let slot = slots.entry(idx).or_default();
        if let Some(id) = tc.get("id").and_then(Value::as_str) {
            if !id.is_empty() {
                slot.id = Some(id.to_string());
            }
        }
        if let Some(f) = tc.get("function") {
            if let Some(n) = f.get("name").and_then(Value::as_str) {
                if !n.is_empty() {
                    slot.name = n.to_string();
                }
            }
            if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                slot.arguments.push_str(a);
            }
        }
    }
}

fn synthesize_calls(slots: std::collections::BTreeMap<i64, CallSlot>) -> Vec<Value> {
    slots
        .into_iter()
        .map(|(idx, s)| {
            json!({
                "id": s.id.unwrap_or_else(|| format!("call_{idx}")),
                "type": "function",
                "function": {"name": s.name, "arguments": s.arguments},
            })
        })
        .collect()
}

fn chunk_content(chunk: &Value) -> Option<&str> {
    chunk
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("delta"))
        .and_then(|d| d.get("content"))
        .and_then(Value::as_str)
}

/// Drain the next complete line (incl. `\n`) from a RAW BYTE buffer, decoding only
/// that complete line (UTF-8 safety across chunk boundaries). None if no full line yet.
fn take_line(buf: &mut Vec<u8>) -> Option<String> {
    let nl = buf.iter().position(|&b| b == b'\n')?;
    let line: Vec<u8> = buf.drain(..=nl).collect();
    Some(String::from_utf8_lossy(&line).into_owned())
}

/// The recipe↔tool loop as a stream of `Event`s — the SINGLE source of truth.
/// `stream_mode` switches the per-turn transport: SSE (emitting `Delta`s,
/// synthesizing the response, reassembling fragmented tool_calls) vs. one non-stream POST.
pub fn events_stream(setup: Setup, stream_mode: bool) -> impl Stream<Item = Result<Event, EngineError>> + Send {
    let Setup {
        url, headers, model, schemas, allowed, sorted_allowed, messages, extra_body, params, tools,
    } = setup;
    stream! {
        let mut messages = messages;
        // Streaming turns get the idle-timeout client; a non-streaming turn keeps its total deadline.
        let built = if stream_mode {
            streaming_client()
        } else {
            reqwest::Client::builder()
                .redirect(same_origin_redirects!())
                .timeout(Duration::from_secs(180))
                .build()
        };
        let client = match built {
            Ok(c) => c,
            Err(e) => { yield Err(EngineError::new(e.to_string(), "server_error", 502)); return; }
        };
        for turn in 1..=8u32 {
            // Omit `tools` when the recipe allow-lists none (Anthropic rejects `tools: []`).
            let mut body = json!({"model": model, "messages": messages, "stream": stream_mode});
            if !schemas.is_empty() { body["tools"] = json!(schemas); }
            if let Some(o) = extra_body.as_object() { for (k, v) in o { body[k] = v.clone(); } }
            if let Some(o) = params.as_ref().and_then(Value::as_object) { for (k, v) in o { body[k] = v.clone(); } }

            let mut rb = client.post(&url).json(&body);
            for (k, v) in &headers { rb = rb.header(k, v); }
            let resp = match rb.send().await {
                Ok(r) => r,
                Err(e) => { yield Err(EngineError::new(e.to_string(), "server_error", 502)); return; }
            };
            // Preserve the real upstream status + body for any non-2xx (don't collapse to 502);
            // hoisted so it covers BOTH the streaming and non-streaming branches below.
            if !resp.status().is_success() {
                let status = resp.status().as_u16() as i64;
                let err_body = resp.text().await.unwrap_or_default();
                yield Err(EngineError::with_payload("inferencer error", "server_error", status,
                                                    serde_json::from_str::<Value>(&err_body).ok()));
                return;
            }

            let content: String;
            let calls: Vec<Value>;
            let response: Value;
            if stream_mode {
                let mut resp = resp;
                let mut buf: Vec<u8> = Vec::new();
                let mut parts: Vec<String> = Vec::new();
                let mut slots: std::collections::BTreeMap<i64, CallSlot> = std::collections::BTreeMap::new();
                let mut flushed = false;
                'read: loop {
                    while let Some(line) = take_line(&mut buf) {
                        let line = line.trim();
                        let Some(payload) = line.strip_prefix("data:") else { continue };
                        let payload = payload.trim();
                        if payload == "[DONE]" { break 'read; }
                        let Ok(chunk) = serde_json::from_str::<Value>(payload) else { continue };
                        if let Some(piece) = chunk_content(&chunk) {
                            if !piece.is_empty() {
                                let piece = piece.to_string();
                                parts.push(piece.clone());
                                yield Ok(Event::Delta(piece));
                            }
                        }
                        accumulate_tool_calls(&chunk, &mut slots);
                    }
                    match resp.chunk().await {
                        Ok(Some(bytes)) => buf.extend_from_slice(&bytes),
                        Ok(None) => {
                            if !buf.is_empty() && !flushed { flushed = true; buf.push(b'\n'); continue; }
                            break 'read;
                        }
                        Err(e) => { yield Err(EngineError::new(e.to_string(), "server_error", 502)); return; }
                    }
                }
                content = parts.join("");
                calls = synthesize_calls(slots);
                response = json!({
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": content,
                                    "tool_calls": if calls.is_empty() { Value::Null } else { Value::Array(calls.clone()) }},
                        "finish_reason": if calls.is_empty() { "stop" } else { "tool_calls" },
                    }],
                });
            } else {
                let data: Value = match resp.json().await {
                    Ok(d) => d,
                    Err(e) => { yield Err(EngineError::new(e.to_string(), "server_error", 502)); return; }
                };
                if data.get("choices").is_none() {
                    yield Err(EngineError::with_payload("inferencer error", "server_error", 502, Some(data.clone())));
                    return;
                }
                let msg = &data["choices"][0]["message"];
                calls = msg.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
                content = msg.get("content").and_then(Value::as_str).unwrap_or("").to_string();
                response = data;
            }

            if calls.is_empty() {
                yield Ok(Event::Final(response));
                return;
            }
            let metas: Vec<(String, Value, String)> = calls.iter().map(|call| {
                let func = call.get("function");
                let name = func.and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("").to_string();
                let args = match func.and_then(|f| f.get("arguments")) {
                    Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                    Some(v) => v.clone(),
                    None => json!({}),
                };
                let id = call.get("id").and_then(Value::as_str).map(str::to_string)
                    .unwrap_or_else(|| format!("call_{turn}_{name}"));
                (name, args, id)
            }).collect();
            messages.push(json!({"role": "assistant", "content": content, "tool_calls": calls}));

            for (name, args, call_id) in &metas {
                yield Ok(Event::ToolCall { turn, name: name.clone(), args: args.clone() });
                let (result, ok) = if !allowed.contains(name) {
                    (format!("ERROR: tool '{name}' is not permitted by this recipe (allowed: {sorted_allowed:?})"), false)
                } else {
                    tools.dispatch(name, args).await
                };
                yield Ok(Event::ToolResult { turn, name: name.clone(), ok });
                messages.push(json!({"role": "tool", "content": result, "tool_call_id": call_id}));
            }
        }
        yield Err(EngineError::new("max turns (8) exceeded", "server_error", 500));
    }
}

// --- streaming (`complete_stream`) -------------------------------------------

enum Delta {
    Yield(String),
    NeedMore,
    Done,
}

/// Pull the next non-empty delta content from complete SSE lines in the RAW BYTE
/// `buf` (consuming them); leaves any trailing partial line. `[DONE]` → `Done`.
fn next_delta(buf: &mut Vec<u8>) -> Delta {
    while let Some(line) = take_line(buf) {
        let line = line.trim();
        if let Some(data) = line.strip_prefix("data:") {
            let data = data.trim();
            if data == "[DONE]" {
                return Delta::Done;
            }
            if let Ok(chunk) = serde_json::from_str::<Value>(data) {
                if let Some(piece) = chunk_content(&chunk) {
                    if !piece.is_empty() {
                        return Delta::Yield(piece.to_string());
                    }
                }
            }
        }
    }
    Delta::NeedMore
}

/// Stream one stateless turn as assistant text deltas (the inferencer's `/v1` SSE).
/// Lazy: nothing is POSTed until the first poll (so a setup/4xx error surfaces on the
/// first `.next()`, matching the Python generator). A 4xx yields one Err (carrying the
/// real upstream status + payload) then ends.
pub fn complete_stream_events(req: Request) -> impl Stream<Item = Result<String, EngineError>> + Send {
    stream! {
        let client = match streaming_client() {
            Ok(c) => c,
            Err(e) => { yield Err(EngineError::new(e.to_string(), "server_error", 502)); return; }
        };
        let mut rb = client.post(&req.url).json(&req.body);
        for (k, v) in &req.headers { rb = rb.header(k, v); }
        let resp = match rb.send().await {
            Ok(r) => r,
            Err(e) => { yield Err(EngineError::new(e.to_string(), "server_error", 502)); return; }
        };
        if !resp.status().is_success() {
            let status = resp.status().as_u16() as i64;
            let body = resp.text().await.unwrap_or_default();
            yield Err(EngineError::with_payload("inferencer error", "server_error", status,
                                                serde_json::from_str::<Value>(&body).ok()));
            return;
        }
        let mut resp = resp;
        let mut buf: Vec<u8> = Vec::new();
        loop {
            match next_delta(&mut buf) {
                Delta::Yield(piece) => yield Ok(piece),
                Delta::Done => return,
                Delta::NeedMore => match resp.chunk().await {
                    Ok(Some(bytes)) => buf.extend_from_slice(&bytes),
                    Ok(None) => return,
                    Err(e) => { yield Err(EngineError::new(e.to_string(), "server_error", 502)); return; }
                },
            }
        }
    }
}


#[cfg(test)]
mod tests {
    /// The `${VAR}` / `${VAR:-default}` contract, pinned as literal cases.
    ///
    /// `src/woollama/config.py::_expand_env` mirrors this function and the SAME cases are
    /// asserted there (`tests/test_config.py`). A config file is read by both implementations, so
    /// a divergence is a config that behaves differently depending on which one loaded it — the
    /// two test lists are the only thing that catches that, since nothing compiles them together.
    /// The override scales the idle timeout; anything unusable falls back to the default rather
    /// than to zero, which would abandon every stream at once.
    #[test]
    fn stream_idle_timeout_override() {
        use super::{stream_idle_timeout_for as t, STREAM_IDLE_TIMEOUT_SECS as D};
        assert_eq!(t(None).as_secs_f64(), D);
        assert_eq!(t(Some("1.5")).as_secs_f64(), 1.5);
        for bad in ["", "0", "-3", "abc", "inf", "NaN"] {
            assert_eq!(t(Some(bad)).as_secs_f64(), D, "{bad:?}");
        }
    }

    #[test]
    fn expand_env_bare_and_defaulted_forms() {
        // Injected environment: no `set_var`, so this races nothing. (`expand_env` is a thin
        // wrapper over this, so testing here covers both.)
        let env = |name: &str| match name {
            "SET" => Some("yes".to_string()),
            "EMPTY" => Some(String::new()),
            _ => None,
        };
        let e = |t: &str| expand_env_with(t, env);

        // Bare form: unset expands to EMPTY. Load-bearing — the bundled default relies on it.
        assert_eq!(e("${UNSET}"), "");
        assert_eq!(e("${SET}"), "yes");

        // POSIX `:-`: unset OR empty takes the fallback.
        assert_eq!(e("${UNSET:-fb}"), "fb");
        assert_eq!(e("${EMPTY:-fb}"), "fb");
        assert_eq!(e("${SET:-fb}"), "yes");

        // Surrounding text, an empty fallback, and a fallback containing the separator.
        assert_eq!(e("a${UNSET:-b}c"), "abc");
        assert_eq!(e("${UNSET:-}"), "");
        assert_eq!(e("${UNSET:-/opt/x:-y}"), "/opt/x:-y");

        // Unchanged edge cases: an unclosed brace emits the remainder verbatim and stops.
        assert_eq!(e("${unclosed"), "${unclosed");
        assert_eq!(e("no vars here"), "no vars here");
    }

    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// A one-shot HTTP server that replies to a single request with `status_line` + `body`.
    fn serve_once(status_line: &'static str, body: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut buf = [0u8; 8192];
                let _ = sock.read(&mut buf); // small request fits in one read; content ignored
                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes());
            }
        });
        format!("http://{addr}/v1/chat/completions")
    }

    fn req(url: String) -> Request {
        Request { url, body: json!({"model": "m", "messages": []}), headers: HashMap::new(), timeout: 5, native: false }
    }

    #[test]
    fn blocking_preserves_real_upstream_status_and_body() {
        let url = serve_once("429 Too Many Requests", r#"{"error":{"message":"rate limited"}}"#);
        let err = run_complete_blocking(req(url)).unwrap_err();
        assert_eq!(err.status, Some(429), "real upstream status must survive, not collapse to 502");
        assert_eq!(err.payload.expect("upstream body carried")["error"]["message"], "rate limited");
    }

    #[test]
    fn async_preserves_real_upstream_status_and_body() {
        let url = serve_once("503 Service Unavailable", r#"{"error":"upstream down"}"#);
        let rt = tokio::runtime::Runtime::new().unwrap();
        let err = rt.block_on(run_complete(req(url))).unwrap_err();
        assert_eq!(err.status, Some(503));
        assert_eq!(err.payload.expect("upstream body carried")["error"], "upstream down");
    }
}
