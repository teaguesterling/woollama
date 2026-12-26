//! The woollama router service (Rust) — the axum HTTP surface over `woollama-engine`.
//!
//! Surface (slices 2–8, see docs/rust-router-port.md):
//!   - `GET /v1/models` — inferencer discovery (static + live) + recipes (slice 8).
//!   - `POST /v1/chat/completions` — passthrough (`<provider>/<model>`, incl. native
//!     num_ctx + streaming) and `woollama/<recipe>` orchestration (incl. streaming),
//!     dispatching tools to the downstream MCP registry; claude-code recipes execute
//!     via the claude CLI.
//!   - `POST /v1/responses` — stateless (incl. streaming) and STATEFUL (claude-resume,
//!     store-backed, managed-agents) with the requires_action pause/resume.
//!   - `/v1/conversations` CRUD + `/items` — the durable handle table.
//!   - `/mcp` — woollama AS an MCP server (Streamable-HTTP), plus a `mcp` stdio subcommand.
//!
//! Remaining: the Unix-socket surface; the cutover (slice 9). Managed-agents' Anthropic
//! wire format is best-effort pending live reconciliation (see managed_agents.rs).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_stream::stream;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures::stream::BoxStream;
use futures::StreamExt;
use serde_json::{json, Value};

use woollama_engine as engine;
use engine::EngineError;

pub mod access;
pub mod auth;
pub mod binding;
mod claude_code;
pub mod clients;
mod config;
mod conversations;
mod device_addr;
mod fabric;
mod installed;
mod managed_agents;
mod mcp_registry;
mod mcp_surface;
mod ollama_native;
mod pattern_backend;
pub mod pool;
mod responses;
mod tiiny;

use mcp_surface::WoollamaMcp;
use pattern_backend::PatternBackend;

pub use config::{load_mcp_servers, load_recipes};
// The reconnect surface is public so an integration test can drive it, and because per-server
// health is meant to be surfaced rather than kept internal.
pub use config::{HttpSpec, McpServerSpec, StdioSpec};
pub use mcp_registry::{spawn_reconnect, McpRegistry, ServerHealth, ServerStatus};

/// `woollamad check-config` — validate the config files and report, without connecting to
/// anything or binding a port. Returns the process exit code: 0 clean, 1 if anything is wrong.
///
/// This exists because a malformed `mcp.json` entry is *skipped*, not fatal (one server's typo
/// must not cost an operator the other eleven), and a skip is otherwise announced only in the
/// boot log — one journal line, read approximately never. A connection failure may self-heal on
/// the next request; a config error will still be there in six weeks. So strictness lives in a
/// deliberate step the operator runs before a reload, rather than in the daemon's startup path.
/// Config faults that must STOP the daemon rather than degrade it.
///
/// `build_state` deliberately degrades most problems — a downstream that won't start is skipped so
/// one bad server can't cost an operator the other eleven. That is right for a *world* fault and
/// wrong for a *config* fault: a `mcp.json` referencing a variable that does not exist makes the
/// whole file unusable, and degrading it means starting with ZERO MCP servers, `conversationStore`
/// silently back to `None` (statelessness restored for non-claude models), no fabric backend —
/// while reporting healthy. Three stderr lines nobody re-reads, which is precisely what
/// `check-config` exists to prevent.
///
/// So this runs BEFORE `build_state` and refuses. It matches the Python reference, which raises
/// out of its lifespan and does not start.
pub fn fatal_config_error() -> Option<String> {
    config::ensure_examples_dir();
    if let Err(e) = config::diagnose_mcp_servers() {
        return Some(e);
    }
    if let Err(e) = config::load_capabilities() {
        return Some(e);
    }
    if let Err(e) = config::load_blocked() {
        return Some(e);
    }
    // A block with a name woollama uses itself would have an address that never answers.
    // A broken clients.toml must not read as "no clients.toml": that would open what it closes.
    if let Err(e) = config::load_blocks().and_then(|b| clients::load(&b)) {
        return Some(e);
    }
    if let Err(e) = engine::Registry::from_config() {
        return Some(e.message);
    }
    // A malformed `[management_protocols.*]` block used to degrade to an empty map, which left
    // every inferencer naming a config-defined protocol with NO POOL — no residency tracking, no
    // eviction, and no `parallel` enforcement, the setting that exists to stop a device wedging —
    // while the router reported healthy. One typo, a whole subsystem silently off (#51).
    //
    // An unknown protocol NAME is different and stays a warn-and-skip: that is one inferencer
    // making one choice, not a file the operator cannot have meant.
    if let Err(e) = engine::load_management_protocols() {
        return Some(e.message);
    }
    None
}

pub fn check_config() -> i32 {
    config::ensure_examples_dir();
    let mut errors = 0usize;

    match config::diagnose_mcp_servers() {
        Err(e) => {
            eprintln!("error: {e}");
            errors += 1;
        }
        Ok((specs, per_server, warnings)) => {
            for e in &per_server {
                eprintln!("error: {e}");
            }
            for w in &warnings {
                eprintln!("warning: {w}");
            }
            errors += per_server.len();
            let mut names: Vec<&str> = specs.keys().map(String::as_str).collect();
            names.sort_unstable();
            println!(
                "mcp.json: {} server(s) usable{}{}",
                specs.len(),
                if names.is_empty() { String::new() } else { format!(" ({})", names.join(", ")) },
                if per_server.is_empty() { String::new() } else { format!(", {} skipped", per_server.len()) },
            );
        }
    }

    match config::load_recipes() {
        Err(e) => {
            eprintln!("error: recipes.toml: {e}");
            errors += 1;
        }
        Ok(r) => println!("recipes.toml: {} recipe(s)", r.len()),
    }

    // Must agree with `fatal_config_error` above: a check that says OK while the daemon refuses
    // moves the failure from a terminal someone is watching to a service that will not restart.
    match engine::load_management_protocols() {
        Err(e) => {
            eprintln!("error: {e}");
            errors += 1;
        }
        Ok(p) if !p.is_empty() => {
            let mut names: Vec<&str> = p.keys().map(String::as_str).collect();
            names.sort_unstable();
            println!("management_protocols: {} defined ({})", p.len(), names.join(", "));
        }
        Ok(_) => {}
    }

    match engine::Registry::from_config() {
        Err(e) => {
            eprintln!("error: {e}");
            errors += 1;
        }
        Ok(_) => println!("inferencers.toml: OK"),
    }

    if let Err(e) = config::load_blocked() {
        eprintln!("error: {e}");
        errors += 1;
    }

    match config::load_blocks() {
        Err(e) => {
            eprintln!("error: {e}");
            errors += 1;
        }
        Ok(b) => {
            println!("addresses: {}", b.iter().map(|n| format!("/{n}/v1")).collect::<Vec<_>>().join(", "));
            match clients::load(&b) {
                Err(e) => {
                    eprintln!("error: {e}");
                    errors += 1;
                }
                Ok(Some(c)) => {
                    let names: Vec<&str> = c.list.iter().map(|c| c.name.as_str()).collect();
                    println!("clients.toml: {} key(s) ({})", names.len(), names.join(", "));
                }
                Ok(None) => {}
            }
        }
    }

    if errors == 0 {
        println!("config OK");
        0
    } else {
        eprintln!("{errors} problem(s) found");
        1
    }
}

/// Shared, process-lifetime server state: loaded recipes, the connected downstream MCP
/// registry, and the inferencer registry. Built once at startup, shared via axum state.
pub struct AppState {
    pub recipes: HashMap<String, config::Recipe>,
    pub registry: Arc<mcp_registry::McpRegistry>,
    pub inferencers: engine::Registry,
    /// The inferencers somebody wrote in `inferencers.toml`, sorted: each has an address, `/<name>/v1`.
    pub blocks: Vec<String>,
    /// The keys of `clients.toml`.
    pub clients: Arc<clients::ClientStore>,
    /// Models the operator refuses, by inferencer, each with the reason.
    pub blocked: HashMap<String, config::Blocked>,
    /// What each device has installed.
    pub installed: installed::InstalledCache,
    /// One `(DeviceModelManager, Gate)` pair per management-capable inferencer
    /// (declares a `management_url`), built from `inferencers` at startup. Consulted
    /// by the chat passthrough to take the pooled (load-on-demand + queued) path.
    pub pools: Arc<pool::PoolRegistry>,
    /// The mcp.json specs (for claude-code delegation, which writes a per-recipe
    /// --mcp-config from the referenced subset).
    pub mcp_specs: HashMap<String, config::McpServerSpec>,
    /// Per-inferencer `[inferencers.<name>.capabilities]` declarations (issue #20). Empty for an
    /// inferencer that declares none, which means "unknown" everywhere and so no behaviour change.
    pub capabilities: HashMap<String, config::CapabilityMap>,
    /// Per-inferencer `anthropic_base_url` declarations from `inferencers.toml` for native
    /// `/v1/messages` passthrough.
    pub anthropic_base_urls: HashMap<String, String>,
    /// The durable conversation handle table (stateful /v1/responses + /v1/conversations).
    pub conversations: Arc<conversations::Conversations>,
    /// An external conversation store (issue #2), wired from mcp.json's
    /// `conversationStore`. When present, non-claude models become stateful (store-backed).
    pub store: Option<Arc<dyn conversations::StoreProvider>>,
    /// The Anthropic Managed Agents backend (claude-agent/* models). Paid; errors at
    /// turn time if ANTHROPIC_API_KEY is unset.
    pub managed_agents: Arc<managed_agents::ManagedAgents>,
    /// Pluggable `/w1/` pattern backends (fabric, future providers), constructed from config.
    /// The native recipes path is the built-in core; these are consulted after it (recipes win
    /// on a name collision, then registration order). See `pattern_backend`.
    pub pattern_backends: Vec<Arc<dyn PatternBackend>>,
}

impl AppState {
    fn backend_for_model(&self, model: &str) -> Option<&'static str> {
        conversations::backend_for_model(model, self.store.is_some())
    }
}

/// Load config + connect the downstream MCP servers. Errors are logged and degraded to
/// empty (the router still starts) rather than fatal.
pub async fn build_state() -> AppState {
    // Resolve WOOLLAMA_EXAMPLES_DIR before any config load — the bundled mcp.json expands it.
    config::ensure_examples_dir();
    let mut recipes = config::load_recipes().unwrap_or_else(|e| {
        eprintln!("woollamad: recipes load error: {e}");
        HashMap::new()
    });
    // Opt-in `[patterns]` directory scan (fabric-style patterns). recipes.toml wins on a
    // name collision — a hand-authored recipe overrides an auto-discovered pattern.
    match config::load_patterns() {
        Ok(patterns) => {
            for (name, r) in patterns {
                recipes.entry(name).or_insert(r);
            }
        }
        Err(e) => eprintln!("woollamad: patterns load error: {e}"),
    }
    let capabilities = config::load_capabilities().unwrap_or_else(|e| {
        eprintln!("woollamad: capabilities load error: {e}");
        HashMap::new()
    });
    let blocked = config::load_blocked().unwrap_or_else(|e| {
        eprintln!("woollamad: blocked models load error: {e}");
        HashMap::new()
    });
    let blocks = config::load_blocks().unwrap_or_else(|e| {
        eprintln!("woollamad: no device addresses: {e}");
        Vec::new()
    });
    let anthropic_base_urls = config::load_anthropic_base_urls().unwrap_or_else(|e| {
        eprintln!("woollamad: anthropic_base_urls load error: {e}");
        HashMap::new()
    });
    let specs = config::load_mcp_servers().unwrap_or_else(|e| {
        eprintln!("woollamad: mcp.json load error: {e}");
        HashMap::new()
    });
    let registry = Arc::new(mcp_registry::McpRegistry::connect(specs.clone()).await);
    // Retry anything that didn't come up. Background-only: a request never triggers a fetch, so
    // `list_tools` keeps serving a cached snapshot and federated topologies can't recurse.
    mcp_registry::spawn_reconnect(registry.clone(), specs.clone());
    let inferencers = engine::Registry::from_config().unwrap_or_else(|e| {
        eprintln!("woollamad: inferencers load error: {e}");
        engine::Registry::new()
    });
    // `fatal_config_error()` refuses to start on a malformed block before we get here (#51), so
    // this degrade-to-empty is unreachable in the daemon. It is kept for the library callers that
    // build state directly, and it now says which failure it is degrading — the previous version
    // printed the error and silently disabled pooling for every device naming a protocol.
    let management_protocols = engine::load_management_protocols().unwrap_or_else(|e| {
        eprintln!(
            "woollamad: management_protocols are unusable and pooling is DISABLED for every \
             inferencer naming one: {e}"
        );
        HashMap::new()
    });
    // A bad `management_protocol` NAME is a different failure: `from_registry` warns and skips
    // that device (see its doc comment), so there is no whole-registry error path here.
    let pools = Arc::new(pool::PoolRegistry::from_registry(&inferencers, &management_protocols));
    // Durable handle table at $WOOLLAMA_STATE_DIR/conversations.json (in-memory if unset).
    let state_path = std::env::var("WOOLLAMA_STATE_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|d| std::path::PathBuf::from(d).join("conversations.json"));
    let conversations = Arc::new(conversations::Conversations::new(state_path));
    // Optional external conversation store (makes non-claude models stateful).
    let store: Option<Arc<dyn conversations::StoreProvider>> = match config::load_conversation_store() {
        Ok(Some(config::ConvStoreConfig::Http { url })) => Some(Arc::new(conversations::HttpStoreProvider::new(&url))),
        Ok(Some(config::ConvStoreConfig::Mcp { server })) => {
            Some(Arc::new(conversations::McpStoreProvider::new(registry.clone(), server)))
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!("woollamad: conversationStore config error: {e}");
            None
        }
    };
    // Opt-in: persist + reuse the managed-agents env/agent ids across restarts (default off →
    // each process creates its own). Requires WOOLLAMA_STATE_DIR for somewhere to write them.
    let ma_persist = {
        let on = std::env::var("WOOLLAMA_MANAGED_AGENTS_PERSIST")
            .map(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);
        let dir = std::env::var("WOOLLAMA_STATE_DIR").ok().filter(|s| !s.is_empty());
        match (on, dir) {
            (true, Some(d)) => Some(std::path::PathBuf::from(d).join("managed_agents.json")),
            (true, None) => {
                eprintln!("woollamad: WOOLLAMA_MANAGED_AGENTS_PERSIST is set but WOOLLAMA_STATE_DIR is unset \u{2014} env/agent ids will NOT persist");
                None
            }
            _ => None,
        }
    };
    let managed_agents = Arc::new(managed_agents::ManagedAgents::new(ma_persist));
    // Pluggable pattern backends, assembled from config by the composition root — this is the
    // ONLY place backends are constructed, and it names no concrete backend type (see
    // `pattern_backend::register_all`). Registration order = dispatch order after native recipes.
    let pattern_backends = pattern_backend::register_all().await;
    let clients = Arc::new(clients::ClientStore::open(&blocks));
    AppState {
        recipes,
        registry,
        inferencers,
        blocks,
        clients,
        blocked,
        installed: installed::InstalledCache::from_env(),
        pools,
        mcp_specs: specs,
        capabilities,
        anthropic_base_urls,
        conversations,
        store,
        managed_agents,
        pattern_backends,
    }
}

/// The TCP host/port to bind — `$WOOLLAMA_ADDRESS=host[:port]`, else `127.0.0.1:0`.
pub fn resolve_tcp_target() -> (String, u16) {
    match std::env::var("WOOLLAMA_ADDRESS") {
        Ok(addr) if !addr.is_empty() => parse_tcp_address(&addr),
        _ => ("127.0.0.1".to_string(), 0),
    }
}

/// Parse a `WOOLLAMA_ADDRESS` value into `(host, port)`. Handles IPv4/host `host:port`,
/// bracketed IPv6 `[::1]:8080`, a bare IP with no port (`127.0.0.1`, `::1` → ephemeral port),
/// `:port` (empty host → loopback), and a bare host. Port defaults to 0 (ephemeral) when
/// absent/unparseable.
///
/// The old first-`:`-split broke every IPv6 form: a bare `::1` silently became `127.0.0.1`, and
/// `[::]:8080`/`[::1]:8080` produced host `"["` — which then PANICS `TcpListener::bind`. (The auth
/// bind-gate fails safe on the bad host, but a legitimate IPv6 bind was simply non-functional.)
fn parse_tcp_address(addr: &str) -> (String, u16) {
    // A full socket address, including bracketed IPv6 with a port (`[::1]:8080`).
    if let Ok(sa) = addr.parse::<std::net::SocketAddr>() {
        return (sa.ip().to_string(), sa.port());
    }
    // A bare IP with no port (IPv4 or IPv6, optionally bracketed) → ephemeral port.
    let bare = addr.strip_prefix('[').and_then(|s| s.strip_suffix(']')).unwrap_or(addr);
    if let Ok(ip) = bare.parse::<std::net::IpAddr>() {
        return (ip.to_string(), 0);
    }
    // Hostname forms: split on the LAST `:` so a bare hostname stays whole and `host:port` /
    // `:port` work. (Anything bracketed or multi-colon already matched a branch above.)
    match addr.rsplit_once(':') {
        Some((host, port)) => (
            if host.is_empty() { "127.0.0.1".to_string() } else { host.to_string() },
            port.parse().unwrap_or(0),
        ),
        None => (addr.to_string(), 0),
    }
}

/// `GET /v1/tools` — what tools this router actually has, and the health of every configured
/// downstream (issue #23).
///
/// Two things make this more than a debugging nicety once federation is in play:
/// a downstream that is retrying appears here **with its last error**, rather than being silently
/// absent — absence and not-yet-connected are indistinguishable from the outside, and a router
/// that showed neither would look healthy with its tools quietly gone. And each tool names the
/// server it came from, which is the only way to read a federated namespace without driving an
/// MCP handshake by hand.
///
/// `tools` keeps the Python reference's shape (`<server>.<tool>` names); `data` and `servers` are
/// additive.
async fn list_tools(State(state): State<Arc<AppState>>) -> Response {
    // ONE snapshot for both halves: two reads would let a reconnect land between them and return
    // a server reported `retrying` with 0 tools whose tools already appear in `data`.
    let (listing, statuses) = state.registry.introspect();
    let tools: Vec<String> = listing.iter().map(|(s, bare, _)| format!("{s}.{bare}")).collect();
    let data: Vec<Value> = listing
        .iter()
        .map(|(server, bare, wire)| json!({"name": wire, "server": server, "tool": bare}))
        .collect();
    let servers: Vec<Value> = statuses
        .into_iter()
        .map(|s| {
            let mut o = json!({
                "name": s.name,
                "transport": s.transport,
                "health": s.health.as_str(),
                "tools": s.tools,
            });
            match &s.health {
                crate::mcp_registry::ServerHealth::Retrying { attempts, last_error } => {
                    o["attempts"] = json!(attempts);
                    o["last_error"] = json!(last_error);
                }
                crate::mcp_registry::ServerHealth::Failed { reason } => o["reason"] = json!(reason),
                crate::mcp_registry::ServerHealth::Connected => {}
            }
            o
        })
        .collect();
    axum::Json(json!({"tools": tools, "data": data, "servers": servers})).into_response()
}

/// The axum app (shared by the binary and the integration tests). Mounts woollama's own
/// MCP surface at `/mcp` (Streamable-HTTP) on the same port — the per-session factory
/// shares the one `AppState` (and thus the one downstream registry).
pub fn router(state: Arc<AppState>) -> Router {
    use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
    use rmcp::transport::streamable_http_server::StreamableHttpService;

    let mcp_state = state.clone();
    let mcp_svc = StreamableHttpService::new(
        move || Ok(WoollamaMcp { state: mcp_state.clone() }),
        Arc::new(LocalSessionManager::default()),
        Default::default(),
    );
    let mut router = Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/tools", get(list_tools))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages_create))
        .route("/v1/images/generations", post(images_generations))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/responses", post(responses_create))
        .route("/v1/conversations", post(conversations_create).get(conversations_list))
        .route("/v1/conversations/{conv_id}", get(conversations_get).delete(conversations_delete))
        .route("/v1/conversations/{conv_id}/items", get(conversations_items))
        .route("/w1/patterns", get(w1_patterns))
        .route("/w1/patterns/{name}/render", post(w1_render))
        .route("/w1/patterns/{name}/run", post(w1_run))
        .route("/tiiny", get(|| async { axum::response::Redirect::permanent("/tiiny/") }))
        .route("/tiiny/", get(tiiny::page))
        .route("/tiiny/api/devices", get(tiiny::devices_api))
        .route("/tiiny/api/devices/{name}/models", get(tiiny::models_api))
        .route("/tiiny/api/devices/{name}/fit", get(tiiny::fit_api))
        .merge(device_addr::routes());
    // Mount a transparent reverse-proxy at `/{id}/*` for each backend that offers one — the id
    // comes from `backend.id()`, so no backend name is hardcoded here. Reserved prefixes are
    // skipped so a backend can't shadow woollama's own surface.
    for b in &state.pattern_backends {
        let id = b.id();
        if !b.proxies() {
            continue;
        }
        if config::RESERVED_NAMES.contains(&id) {
            eprintln!("woollamad: backend '{id}' proxy NOT mounted — reserved path prefix");
            continue;
        }
        router = router
            .route(&format!("/{id}"), any(backend_proxy))
            .route(&format!("/{id}/"), any(backend_proxy))
            .route(&format!("/{id}/{{*rest}}"), any(backend_proxy));
    }
    // Raise the request-body cap from axum's 2 MiB default: base64-encoded vision images
    // (`image_url` data-URLs on `/w1/.../run` and `/v1/chat/completions`) routinely exceed it, so
    // a real photo would 413 before reaching the model. 32 MiB comfortably holds a max-size image
    // (`fabric::MAX_IMAGE_BYTES` = 20 MiB decoded ≈ 27 MiB base64) plus the JSON envelope.
    router
        .nest_service("/mcp", mcp_svc)
        .layer(axum::extract::DefaultBodyLimit::max(32 * 1024 * 1024))
        .layer(axum::middleware::from_fn_with_state(state.clone(), access::gate))
        // Outermost, so every route is covered — including the reverse-proxy mounts above and
        // anything added later. A layer someone must remember to attach per-route is a layer that
        // will be missing from the route that matters.
        .layer(axum::middleware::from_fn(access_log))
        .with_state(state)
}

/// Serve woollama's MCP surface over stdio — the `woollamad mcp` subcommand (what
/// an MCP client puts in its mcp.json). stdout is the JSON-RPC channel; logs go to stderr.
pub async fn serve_mcp_stdio(state: Arc<AppState>) -> Result<(), Box<dyn std::error::Error>> {
    let running = rmcp::serve_server(WoollamaMcp { state }, (tokio::io::stdin(), tokio::io::stdout())).await?;
    running.waiting().await?;
    Ok(())
}

// --- error helpers ------------------------------------------------------------

fn err_response(status: StatusCode, message: impl Into<String>, kind: &str) -> Response {
    (status, Json(json!({"error": {"message": message.into(), "type": kind}}))).into_response()
}

/// An error with a stable `code` that a program can test. The message is for a person: it says what
/// to do next.
pub(crate) fn coded(status: StatusCode, code: &str, message: impl Into<String>, kind: &str) -> Response {
    (status, Json(json!({"error": {"message": message.into(), "type": kind, "code": code}}))).into_response()
}

fn unreachable_response(name: &str) -> Response {
    coded(StatusCode::BAD_GATEWAY, "device_unreachable", format!("{name} did not answer."), "server_error")
}

fn no_answer_line(name: &str, why: &str) -> String {
    let why: String = why.chars().take(400).collect();
    format!("woollamad: '{name}' did not answer: {why:?}")
}

/// The one answer for each way a device can fail to take a request.
///
/// 503 means "come back": it carries `Retry-After`, and the message counts what is ahead of the
/// caller. 502 means that coming back will not help until somebody looks at the device.
fn pool_err(name: &str, manager: &pool::DeviceModelManager, e: pool::PoolError) -> Response {
    let later = |code, message: String, secs: u64| {
        let mut r = coded(StatusCode::SERVICE_UNAVAILABLE, code, format!("{message} Try again in {secs} s."), "server_error");
        r.headers_mut().insert(axum::http::header::RETRY_AFTER, secs.into());
        r
    };
    let busy = |secs: f64| {
        let (run, wait) = manager.counts();
        let runs = if run == 1 { "1 request runs".to_string() } else { format!("{run} requests run") };
        let waits = if wait == 1 { "1 waits".to_string() } else { format!("{wait} wait") };
        later("device_busy", format!("{name} is busy: {runs}, {waits}."), secs as u64)
    };
    match e {
        pool::PoolError::Backpressure(secs) => busy(secs),
        // `Gate::enter` turns this into `Backpressure` once the queue timeout is spent, so it should
        // not get here. If that is ever missed, "busy" is still the truth: capacity is full.
        pool::PoolError::SwapBlocked => busy(manager.retry_after()),
        pool::PoolError::LoadTimeout { model, secs } => {
            later("model_loading", format!("\"{model}\" is still loading on {name} after {secs} s."), 30)
        }
        pool::PoolError::Unreachable(why) => {
            eprintln!("{}", no_answer_line(name, &why));
            unreachable_response(name)
        }
        pool::PoolError::Device(msg) => coded(StatusCode::BAD_GATEWAY, "device_error", format!("{name}: device error: {msg}"), "server_error"),
    }
}

fn engine_err_response(e: EngineError) -> Response {
    let status = StatusCode::from_u16(e.status.unwrap_or(500) as u16)
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let kind = e.kind.clone().unwrap_or_else(|| "server_error".to_string());
    match e.payload {
        Some(payload) => (status, Json(payload)).into_response(),
        None => err_response(status, e.message, &kind),
    }
}

/// Forward a JSON POST upstream.
///
/// Returns the small `ForwardFailure` rather than a built `Response`: an `Err` carrying a whole
/// `axum::Response` is over clippy's `result_large_err` threshold, and that cost is paid on the
/// success path too, since a `Result` is as large as its largest variant. Callers that just want
/// to relay the failure call `.into_response(name)`; the pooled path asks `model_may_be_gone()` first.
async fn forward_post(
    url: String,
    body: &Value,
    headers: &HashMap<String, String>,
    timeout: u64,
) -> Result<reqwest::Response, ForwardFailure> {
    forward_post_classified(url, body, headers, timeout).await
}

/// Why a forwarded request failed, in the only terms the pooled path cares about.
///
/// Named variants rather than a `(Response, bool)` pair: the bool needed a comment at every call
/// site to say which way round it went, and an `Err` carrying a whole `Response` is large enough
/// that clippy's `result_large_err` rejects it. Carrying the message and building the response on
/// demand keeps the error small and says what happened.
enum ForwardFailure {
    /// Nothing accepted the connection. As `ConnectionFailed` for the pool; for the caller it is
    /// plainer: there is nobody there.
    Refused(String),
    /// The connection never opened in the time we give it. The caller reads the same as for
    /// `Refused`. The pool does not: a slow network says nothing about the model.
    NeverOpened(String),
    /// The connection did not work — reset, refused, closed mid-response. This is what a model
    /// instance being torn down looks like from here, so the pool must stop believing it is
    /// resident (#48).
    ConnectionFailed(String),
    /// A timeout, or our own failure to build a client. Says nothing about whether the model is
    /// still there: it may be perfectly healthy and slow, and marking it for reload would evict
    /// and cold-load a hot model for nothing.
    Inconclusive(String),
}

impl ForwardFailure {
    fn model_may_be_gone(&self) -> bool {
        matches!(self, ForwardFailure::ConnectionFailed(_) | ForwardFailure::Refused(_))
    }

    fn into_response(self, inf: &engine::Inferencer) -> Response {
        let name = &inf.name;
        match self {
            ForwardFailure::Refused(why) | ForwardFailure::NeverOpened(why) => {
                eprintln!("{}", no_answer_line(name, &why));
                // A device on the operator's own network is on or off. Elsewhere it may be DNS, TLS
                // or a proxy, and the caller may not see our log.
                if tiiny::is_device(inf) {
                    return unreachable_response(name);
                }
                coded(StatusCode::BAD_GATEWAY, "device_unreachable", format!("{name} did not answer: {why}."), "server_error")
            }
            ForwardFailure::ConnectionFailed(m) | ForwardFailure::Inconclusive(m) => {
                coded(StatusCode::BAD_GATEWAY, "device_error", m, "server_error")
            }
        }
    }
}

/// `forward_post`, plus whether the failure suggests the model INSTANCE is gone rather than
/// merely slow. Only the pooled path needs the second half — see the call sites in
/// `passthrough_pooled` and #48.
///
/// The distinction is the whole point. A **timeout** means "no answer yet": the model may be
/// perfectly healthy and just slow, and marking it for reload would evict and cold-load it for
/// nothing — turning a slow request into a 30-second one and a hot model into a cold one. Every
/// other transport failure means the connection itself did not work, which is exactly what a
/// dying instance looks like from here.
async fn forward_post_classified(
    url: String,
    body: &Value,
    headers: &HashMap<String, String>,
    timeout: u64,
) -> Result<reqwest::Response, ForwardFailure> {
    let client = reqwest::Client::builder()
        .redirect(woollama_engine::same_origin_redirects!())
        .timeout(Duration::from_secs(timeout))
        .build()
        // Our own failure to build a client says nothing about the model.
        .map_err(|e| ForwardFailure::Inconclusive(e.to_string()))?;
    send_classified(client, url, body, headers, &format!("forward timeout of {timeout}s")).await
}

/// `forward_post_classified` for a STREAMING forward: a connect timeout and an idle timeout, and
/// no total deadline, so a long generation is not cut while it is still producing. The reasons
/// and the values are at `engine::STREAM_IDLE_TIMEOUT_SECS`. Relay the body with `relay_sse`,
/// which turns a mid-body failure into an error event instead of a silently short body.
async fn forward_post_stream(
    url: String,
    body: &Value,
    headers: &HashMap<String, String>,
) -> Result<reqwest::Response, ForwardFailure> {
    let client = reqwest::Client::builder()
        .redirect(woollama_engine::same_origin_redirects!())
        .connect_timeout(engine::STREAM_CONNECT_TIMEOUT)
        .read_timeout(engine::stream_idle_timeout())
        .build()
        .map_err(|e| ForwardFailure::Inconclusive(e.to_string()))?;
    let limit = format!("connect timeout of {}s", engine::STREAM_CONNECT_TIMEOUT.as_secs());
    send_classified(client, url, body, headers, &limit).await
}

/// The innermost reason. The outer ones only say "error sending request", with the URL.
fn root_cause(e: &dyn std::error::Error) -> String {
    let mut e = e;
    while let Some(inner) = e.source() {
        e = inner;
    }
    e.to_string()
}

/// `limit` names the timeout this client enforces, for the message a timeout produces. Without
/// it the client sees reqwest's "error sending request for url (...)", which reads like a backend
/// failure, and retries the same long request into the same wall.
async fn send_classified(
    client: reqwest::Client,
    url: String,
    body: &Value,
    headers: &HashMap<String, String>,
    limit: &str,
) -> Result<reqwest::Response, ForwardFailure> {
    let mut rb = client.post(&url).json(body);
    for (k, v) in headers {
        rb = rb.header(k, v);
    }
    // The next hop logs the original caller, not this woollamad. A configured header wins.
    if !headers.keys().any(|k| k.eq_ignore_ascii_case(CALLER_HEADER)) {
        if let Ok(c) = CALLER.try_with(|c| c.clone()) {
            rb = rb.header(CALLER_HEADER, c);
        }
    }
    rb.send().await.map_err(|e| {
        if e.is_timeout() && e.is_connect() {
            ForwardFailure::NeverOpened(format!("no connection within woollama's {limit}"))
        } else if e.is_timeout() {
            ForwardFailure::Inconclusive(format!(
                "woollama: no answer from {url} within woollama's {limit}; the backend may still be working"
            ))
        } else if e.is_connect() {
            ForwardFailure::Refused(root_cause(&e))
        } else {
            ForwardFailure::ConnectionFailed(e.to_string())
        }
    })
}

/// Marks a response whose status came from the BACKEND rather than from woollama.
///
/// Recorded where it is known — at the point of relaying — because the access-log layer cannot
/// tell the difference from outside, and inferring it is exactly the mistake this exists to stop.
/// A `502` we generated on a dead connection and a `502` the backend sent are indistinguishable
/// in the response; only the code that produced it knows which happened.
#[derive(Clone, Copy)]
struct RelayedFrom(u16);

async fn relay_json(resp: reqwest::Response) -> Response {
    let upstream = resp.status().as_u16();
    let status = StatusCode::from_u16(upstream).unwrap_or(StatusCode::BAD_GATEWAY);
    let inner = upstream_served(&resp);
    let data: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    let mut out = (status, Json(data)).into_response();
    out.extensions_mut().insert(RelayedFrom(upstream));
    if let Some(s) = inner {
        out.extensions_mut().insert(UpstreamServed(s));
    }
    out
}

/// Which route and which model served a reply. A reply's body carries only the bare id the
/// backend chose, so a client that asked for `device/default` cannot tell what answered; callers
/// have compared device clock times to prove it. The handler that picked the route (and, on the
/// pooled path, resolved `default`) records it here; `access_log` writes it as the
/// `x-woollama-route` / `x-woollama-model` headers and into the access line.
#[derive(Clone, Debug, PartialEq)]
struct Served {
    route: String,
    model: String,
}

/// The `Served` pair that an upstream woollamad reported, when this hop relays to one.
#[derive(Clone)]
struct UpstreamServed(Served);

const ROUTE_HEADER: &str = "x-woollama-route";
const MODEL_HEADER: &str = "x-woollama-model";

fn upstream_served(resp: &reqwest::Response) -> Option<Served> {
    let h = |n: &str| resp.headers().get(n).and_then(|v| v.to_str().ok()).map(str::to_string);
    Some(Served { route: h(ROUTE_HEADER)?, model: h(MODEL_HEADER)? })
}

/// Record the route and model on a response, unless a deeper step already recorded them (the
/// pooled path knows the resolved model; its caller knows only the requested one).
fn tag_served(mut resp: Response, route: &str, model: &str) -> Response {
    if resp.extensions().get::<Served>().is_none() {
        resp.extensions_mut().insert(Served { route: route.to_string(), model: model.to_string() });
    }
    resp
}

/// What this hop reports: its own route, and through a relay to another woollamad, the inner
/// route appended and the inner model, so a client behind a forwarder still learns the real model.
fn compose_served(own: Option<&Served>, inner: Option<&Served>) -> Option<Served> {
    let own = own?;
    Some(match inner {
        Some(i) => Served { route: format!("{}/{}", own.route, i.route), model: i.model.clone() },
        None => own.clone(),
    })
}

/// Write the composed pair as headers. A value that is not a valid header value is left out of
/// the headers; the access line still names it.
fn apply_served(resp: &mut Response) -> Option<Served> {
    let served = compose_served(
        resp.extensions().get::<Served>(),
        resp.extensions().get::<UpstreamServed>().map(|u| &u.0),
    )?;
    let headers = resp.headers_mut();
    for (name, value) in [(ROUTE_HEADER, &served.route), (MODEL_HEADER, &served.model)] {
        if let Ok(v) = axum::http::HeaderValue::from_str(value) {
            headers.insert(name, v);
        }
    }
    Some(served)
}

/// Did the backend's answer say that this model may no longer be resident?
///
/// A 5xx may mean the model went away underneath us, which is how beta device firmware refused a
/// model it was not running (#38). tiiny_os 0.1.38 refuses with `404` and
/// `"type":"model_not_found"` instead. The type is checked because a bare 404 can mean anything,
/// such as a wrong route, and reloading on one would cold-load a healthy model for nothing.
///
/// This field does not separate "not loaded" from "does not exist". It does not need to: a false
/// positive costs one forced `start` on the next request, and `start` is what settles the question.
/// An id the device cannot load fails there as a 502, and the marker is taken once, so it cannot loop.
fn says_model_is_gone(upstream: u16, body: &Value) -> bool {
    upstream >= 500 || (upstream == 404 && body["error"]["type"] == "model_not_found")
}

/// `relay_json` for a pooled request. A concrete model id never re-reads residency, so without the
/// marker `ensure_loaded` short-circuits on a stale belief and EVERY later request fails the same way.
async fn relay_json_pooled(resp: reqwest::Response, manager: &pool::DeviceModelManager, real_id: &str) -> Response {
    let upstream = resp.status().as_u16();
    let status = StatusCode::from_u16(upstream).unwrap_or(StatusCode::BAD_GATEWAY);
    let inner = upstream_served(&resp);
    let data: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if says_model_is_gone(upstream, &data) {
        manager.mark_needs_reload(real_id);
    }
    let mut out = (status, Json(data)).into_response();
    out.extensions_mut().insert(RelayedFrom(upstream));
    if let Some(s) = inner {
        out.extensions_mut().insert(UpstreamServed(s));
    }
    out
}

/// One line per request, so the component in the middle of every call can say what it did.
///
/// woollamad is the mandated path for all device traffic and, until this, said nothing on the
/// success path — nine `eprintln!`s, all failures. Three separate investigations in one evening
/// read a silence as evidence: no nginx entry, no device session, no journal line. Each was a log
/// silent about things it never recorded, taken for a log that would have spoken (#49).
///
/// `origin` is the field that earns this. It answers the question a caller cannot answer from
/// outside — did this status come from the backend, or from us?
///
///   origin=relayed upstream=504   the backend said so
///   origin=local                  woollamad produced it (the 180s forward timeout -> 502)
///   (no line at all)              the request never reached woollamad
///
/// The three are only distinguishable because a line is emitted on EVERY outcome, including those
/// with no upstream response. A blank field that means two things answers wrongly rather than not
/// at all — a null must say why it is null.
fn access_log_enabled() -> bool {
    access_log_enabled_for(std::env::var("WOOLLAMA_ACCESS_LOG").ok().as_deref())
}

/// The rule itself, taking the value rather than reading the environment.
///
/// Split out so a test can exercise THIS function instead of a copy of its condition. The
/// version before it took an argument could only be tested by re-deriving `matches!(...)` in the
/// test and comparing that to the expected answer — which passes whatever this function does, and
/// is a check whose operand comes from inside the thing it checks.
fn access_log_enabled_for(v: Option<&str>) -> bool {
    !matches!(v, Some("0") | Some("false") | Some("off"))
}

/// The line itself, as a pure function so the format is testable without capturing stderr.
fn format_access_line(
    method: &str,
    path: &str,
    status: u16,
    elapsed_ms: u128,
    upstream: Option<u16>,
    served: Option<&Served>,
    caller: Option<&str>,
) -> String {
    let origin = match upstream {
        Some(u) => format!("origin=relayed upstream={u}"),
        None => "origin=local".to_string(),
    };
    let mut line = format!("woollamad: {method} {path} {status} {elapsed_ms}ms {origin}");
    if let Some(s) = served {
        // A client chooses the model id, and the route is resolved from it: same rule as caller.
        line.push_str(&format!(" route={} model={}", log_safe(&s.route, ID_MAX), log_safe(&s.model, ID_MAX)));
    }
    if let Some(c) = caller {
        line.push_str(&format!(" caller={c}"));
    }
    line
}

/// The header a client sets to name itself, and that a hop sets on its forward so the next
/// woollamad logs the original caller rather than the hop. One token is shared by every client,
/// so the token cannot name the caller; this header is self-declared, and the log says only what
/// the client claimed.
const CALLER_HEADER: &str = "x-woollama-caller";
const CALLER_MAX: usize = 64;
const ID_MAX: usize = 128;

/// A value as the access line may hold it: only `[A-Za-z0-9._/:@-]`, at most `max` characters,
/// `-` when nothing is left. No space, `=`, CR or LF survives, so a value cannot add a field or a
/// line.
fn log_safe(v: &str, max: usize) -> String {
    let c: String = v.chars().filter(|c| c.is_ascii_alphanumeric() || "._/:@-".contains(*c)).take(max).collect();
    if c.is_empty() { "-".to_string() } else { c }
}

/// Who sent this request, as the access line names it: the `x-woollama-caller` header if the
/// client set one, else `ua:` and the first product token of its User-Agent, else `-`. Only
/// `[A-Za-z0-9._/:@-]` survives, so a value cannot add a field to the line or forge one.
fn caller_from(headers: &axum::http::HeaderMap) -> String {
    let get = |n: axum::http::header::HeaderName| headers.get(n).and_then(|v| v.to_str().ok()).map(str::trim);
    let clean = |v: &str| log_safe(v, CALLER_MAX);
    if let Some(c) = get(axum::http::header::HeaderName::from_static(CALLER_HEADER)).map(clean) {
        if c != "-" {
            return c;
        }
    }
    if let Some(ua) = get(axum::http::header::USER_AGENT).and_then(|u| u.split_whitespace().next()).map(clean) {
        if ua != "-" {
            return format!("ua:{ua}");
        }
    }
    "-".to_string()
}

tokio::task_local! {
    /// The caller of the request this task serves, so `send_classified` can pass it on to the next
    /// hop without threading it through every handler.
    static CALLER: String;
}

/// A request in flight. If the handler's future is dropped before it answers — the client went
/// away, so axum dropped the handler — `Drop` writes the line the normal path never reached:
/// `499 ... origin=cancelled`. Without it, a client that gave up while queued behind the device
/// gate left no line at all, which reads the same as "the request never reached woollamad".
struct InFlight {
    method: String,
    path: String,
    caller: String,
    started: std::time::Instant,
    answered: bool,
    emit: fn(&str),
}

impl InFlight {
    fn cancelled_line(&self) -> String {
        format!(
            "woollamad: {} {} 499 {}ms origin=cancelled{} caller={}",
            self.method,
            self.path,
            self.started.elapsed().as_millis(),
            // Still set here: tokio drops a scoped future inside its scope.
            access::Access::log_field(),
            self.caller
        )
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if !self.answered {
            (self.emit)(&self.cancelled_line());
        }
    }
}

fn eprint_line(line: &str) {
    eprintln!("{line}");
}

async fn access_log(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let caller = caller_from(req.headers());
    if !access_log_enabled() {
        let mut resp = CALLER.scope(caller, next.run(req)).await;
        apply_served(&mut resp);
        return resp;
    }
    let mut flight = InFlight {
        method: req.method().to_string(),
        path: req.uri().path().to_string(),
        caller: caller.clone(),
        started: std::time::Instant::now(),
        answered: false,
        emit: eprint_line,
    };
    let mut resp = CALLER.scope(caller, next.run(req)).await;
    flight.answered = true;
    let served = apply_served(&mut resp);
    let upstream = resp.extensions().get::<RelayedFrom>().map(|r| r.0);
    let line = format_access_line(
        &flight.method,
        &flight.path,
        resp.status().as_u16(),
        flight.started.elapsed().as_millis(),
        upstream,
        served.as_ref(),
        None,
    );
    eprint_line(&format!("{line}{} caller={}", access::Access::log_field(), flight.caller));
    resp
}

// --- SSE helpers --------------------------------------------------------------

pub(crate) fn now_secs() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

pub(crate) fn chatcmpl_id() -> String {
    format!("chatcmpl-{}", uuid::Uuid::new_v4().simple())
}

/// Next complete `\n`-terminated line from a raw byte buffer (UTF-8-safe), or None.
pub(crate) fn take_line(buf: &mut Vec<u8>) -> Option<String> {
    let nl = buf.iter().position(|&b| b == b'\n')?;
    let line: Vec<u8> = buf.drain(..=nl).collect();
    Some(String::from_utf8_lossy(&line).into_owned())
}

/// One OpenAI `chat.completion.chunk` SSE frame.
pub(crate) fn chat_chunk(cid: &str, created: i64, model: &str, delta: Value, finish: Option<&str>) -> Bytes {
    let payload = json!({
        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    });
    Bytes::from(format!("data: {}\n\n", serde_json::to_string(&payload).unwrap()))
}

pub(crate) fn sse_response(body: Body) -> Response {
    Response::builder()
        .header("content-type", "text/event-stream")
        .body(body)
        .unwrap_or_else(|_| err_response(StatusCode::BAD_GATEWAY, "stream build failed", "server_error"))
}

// --- relaying an upstream stream ------------------------------------------------

/// Relay an upstream OpenAI SSE body to the client, and say how it ended.
///
/// Passing the chunks straight through is what this replaced, and it failed silently: when the
/// upstream failed mid-body, the error went to `Body::from_stream`, which just ends the body. The
/// client got no error event, no final chunk and no `[DONE]` — pi reported "Stream ended without
/// finish_reason", and the only log line was the access line, written at header time as a `200`.
///
/// Now a mid-body failure becomes an OpenAI-style error event and `[DONE]`. OpenAI-compatible
/// clients raise an `error` event as an error with its message (the openai SDK throws `APIError`
/// on `data.error`), so the reason reaches the user.
///
/// Only complete SSE events are forwarded. The bytes after the last event boundary are held until
/// the next chunk completes them. If the upstream dies in the middle of an event, its half is
/// dropped; forwarding it would glue it to the error event and make that unparseable as well.
///
/// `hold` is dropped when the body ends, however it ends — the pooled path passes its gate slot.
fn relay_sse<H: Send + 'static>(resp: reqwest::Response, label: String, hold: H) -> Response {
    let inner = upstream_served(&resp);
    let body = stream! {
        let _hold = hold;
        let mut log = StreamEndLog::new(label);
        let mut pending: Vec<u8> = Vec::new();
        let mut bs = resp.bytes_stream();
        loop {
            match bs.next().await {
                Some(Ok(bytes)) => {
                    log.record(bytes.len());
                    pending.extend_from_slice(&bytes);
                    if let Some(end) = last_event_end(&pending) {
                        let out: Vec<u8> = pending.drain(..end).collect();
                        yield Ok::<Bytes, std::io::Error>(Bytes::from(out));
                    }
                }
                Some(Err(e)) => {
                    let msg = describe_stream_error(&e);
                    log.outcome = Some(StreamOutcome::UpstreamError(msg.clone()));
                    yield Ok(upstream_error_event(&msg));
                    break;
                }
                None => {
                    // A clean end: whatever is held is the upstream's last word, complete or not.
                    if !pending.is_empty() {
                        yield Ok(Bytes::from(std::mem::take(&mut pending)));
                    }
                    log.outcome = Some(StreamOutcome::Complete);
                    break;
                }
            }
        }
    };
    let mut out = sse_response(Body::from_stream(body));
    if let Some(s) = inner {
        out.extensions_mut().insert(UpstreamServed(s));
    }
    out
}

/// The index just past the last SSE event boundary (a blank line) in `buf`, if there is one.
fn last_event_end(buf: &[u8]) -> Option<usize> {
    let lf = buf.windows(2).rposition(|w| w == b"\n\n").map(|i| i + 2);
    let crlf = buf.windows(4).rposition(|w| w == b"\r\n\r\n").map(|i| i + 4);
    lf.max(crlf)
}

/// The error event, then `[DONE]`, that ends a stream whose upstream failed.
fn upstream_error_event(message: &str) -> Bytes {
    let payload = json!({"error": {"message": message, "type": "upstream_error"}});
    Bytes::from(format!("data: {payload}\n\ndata: [DONE]\n\n"))
}

/// Why the upstream stream failed, in words a user can act on.
///
/// reqwest's own `Display` for a body failure is "error decoding response body" or "request or
/// response body error", which says nothing. The cause is in the `source()` chain.
fn describe_stream_error(e: &reqwest::Error) -> String {
    if e.is_timeout() {
        return format!(
            "woollama: the upstream sent nothing for {}s and the stream was abandoned",
            engine::stream_idle_timeout().as_secs_f64()
        );
    }
    let mut parts = vec![e.to_string()];
    let mut src = std::error::Error::source(e);
    while let Some(s) = src {
        let text = s.to_string();
        if !parts.iter().any(|p| p.contains(&text)) {
            parts.push(text);
        }
        src = s.source();
    }
    format!("woollama: the upstream stream failed: {}", parts.join(": "))
}

/// How a relayed stream ended.
enum StreamOutcome {
    Complete,
    UpstreamError(String),
}

/// Writes one `stream-end` line when the relay ends — however it ends.
///
/// The access line is written when the HEADERS go out, so a stream cut minutes later still logs
/// as `200` in about 100 ms. This is the line that says what happened to the body. It is written
/// on drop, so a client that goes away (the generator is dropped mid-stream, with no outcome set)
/// is logged too, as `client_disconnected`.
///
/// `chunks` and `bytes` count what the UPSTREAM sent. The time runs from dispatch to the
/// upstream, so it excludes any wait at the gate.
struct StreamEndLog {
    label: String,
    started: std::time::Instant,
    chunks: u64,
    bytes: u64,
    outcome: Option<StreamOutcome>,
}

impl StreamEndLog {
    fn new(label: String) -> Self {
        StreamEndLog { label, started: std::time::Instant::now(), chunks: 0, bytes: 0, outcome: None }
    }

    fn record(&mut self, n: usize) {
        self.chunks += 1;
        self.bytes += n as u64;
    }
}

impl Drop for StreamEndLog {
    fn drop(&mut self) {
        if access_log_enabled() {
            eprintln!(
                "{}",
                format_stream_end_line(
                    &self.label,
                    self.started.elapsed().as_millis(),
                    self.chunks,
                    self.bytes,
                    self.outcome.as_ref(),
                )
            );
        }
    }
}

/// The `stream-end` line, as a pure function so the format is testable without capturing stderr.
fn format_stream_end_line(
    label: &str,
    elapsed_ms: u128,
    chunks: u64,
    bytes: u64,
    outcome: Option<&StreamOutcome>,
) -> String {
    // The label holds the client-chosen model id: same rule as the access line.
    let head = format!("woollamad: stream-end model={}", log_safe(label, 2 * ID_MAX));
    let tail = format!("{elapsed_ms}ms chunks={chunks} bytes={bytes}");
    match outcome {
        Some(StreamOutcome::Complete) => format!("{head} outcome=complete {tail}"),
        Some(StreamOutcome::UpstreamError(m)) => format!("{head} outcome=upstream_error {tail} error={m:?}"),
        None => format!("{head} outcome=client_disconnected {tail}"),
    }
}

/// num_ctx + stream → native `/api/chat` NDJSON, translated frame-by-frame to OpenAI SSE.
async fn native_stream(
    inf: &engine::Inferencer,
    fwd: &Value,
    headers: &HashMap<String, String>,
    model: &str,
) -> Response {
    let url = ollama_native::native_chat_url(&inf.base_url);
    let req = ollama_native::to_native_request(fwd);
    let resp = match forward_post_stream(url, &req, headers).await {
        Ok(r) => r,
        Err(e) => return e.into_response(inf),
    };
    if !resp.status().is_success() {
        return relay_json(resp).await;
    }
    let model = model.to_string();
    let label = format!("{}/{model}", inf.name);
    let body = Body::from_stream(stream! {
        let mut log = StreamEndLog::new(label);
        let mut t = ollama_native::SseTranslator::new(&model);
        let mut buf: Vec<u8> = Vec::new();
        let mut bs = resp.bytes_stream();
        loop {
            match bs.next().await {
                Some(Ok(bytes)) => {
                    log.record(bytes.len());
                    buf.extend_from_slice(&bytes);
                    while let Some(line) = take_line(&mut buf) {
                        for out in t.translate(&line) {
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(out));
                        }
                    }
                }
                // Translation is line by line, so a half line left in `buf` is never sent and
                // cannot corrupt the error event.
                Some(Err(e)) => {
                    let msg = describe_stream_error(&e);
                    log.outcome = Some(StreamOutcome::UpstreamError(msg.clone()));
                    yield Ok(upstream_error_event(&msg));
                    break;
                }
                None => {
                    log.outcome = Some(StreamOutcome::Complete);
                    break;
                }
            }
        }
    });
    sse_response(body)
}

/// woollama/<recipe> + stream → run the loop over SSE and emit `chat.completion.chunk`
/// frames: a role chunk, the content deltas, then exactly one stop terminator + [DONE].
/// Primed before returning so a setup/first-turn error maps to an HTTP status.
async fn orchestrate_stream(
    state: Arc<AppState>,
    recipe: config::Recipe,
    messages: Value,
    model: String,
) -> Response {
    // claude-code is non-streaming: run it, then surface the whole answer as one delta.
    if let Err(e) = check_blocked(&state, &recipe.inferencer) {
        return engine_err_response(e);
    }
    if let Some(cc_model) = recipe.inferencer.strip_prefix("claude-code/") {
        let text = match run_claude_recipe(&state, &recipe, &messages, cc_model).await {
            Ok(resp) => resp["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string(),
            Err(e) => return engine_err_response(e),
        };
        let cid = chatcmpl_id();
        let created = now_secs();
        let body = Body::from_stream(stream! {
            yield Ok::<Bytes, std::io::Error>(chat_chunk(&cid, created, &model, json!({"role": "assistant"}), None));
            if !text.is_empty() {
                yield Ok(chat_chunk(&cid, created, &model, json!({"content": text}), None));
            }
            yield Ok(chat_chunk(&cid, created, &model, json!({}), Some("stop")));
            yield Ok(Bytes::from("data: [DONE]\n\n"));
        });
        return sse_response(body);
    }
    let recipe_val = recipe.to_value();
    let provider: Arc<dyn engine::ToolProvider> =
        Arc::new(mcp_registry::RegistryToolProvider { reg: state.registry.clone() });
    let setup = match engine::build_setup(&recipe_val, &messages, provider, None, None, Some(&state.inferencers)) {
        Ok(s) => s,
        Err(e) => return engine_err_response(e),
    };
    let mut s = Box::pin(engine::events_stream(setup, true));
    let first_ev = match s.next().await {
        Some(Err(e)) => return engine_err_response(e),
        Some(Ok(ev)) => Some(ev),
        None => None,
    };
    let cid = chatcmpl_id();
    let created = now_secs();
    let body = Body::from_stream(stream! {
        yield Ok::<Bytes, std::io::Error>(chat_chunk(&cid, created, &model, json!({"role": "assistant"}), None));
        if let Some(engine::Event::Delta(c)) = first_ev {
            yield Ok(chat_chunk(&cid, created, &model, json!({"content": c}), None));
        }
        while let Some(item) = s.next().await {
            match item {
                Ok(engine::Event::Delta(c)) => {
                    yield Ok(chat_chunk(&cid, created, &model, json!({"content": c}), None));
                }
                Ok(_) => {}
                Err(e) => {
                    let payload = e.payload.clone().unwrap_or_else(|| json!({"error": {"message": e.message, "type": e.kind}}));
                    yield Ok(Bytes::from(format!("data: {}\n\n", serde_json::to_string(&payload).unwrap())));
                    break;
                }
            }
        }
        yield Ok(chat_chunk(&cid, created, &model, json!({}), Some("stop")));
        yield Ok(Bytes::from("data: [DONE]\n\n"));
    });
    sse_response(body)
}

/// Stream a stateless /v1/responses turn as OpenAI Responses SSE (the canonical
/// created → output_item.added → content_part.added → output_text.delta* →
/// output_text.done → content_part.done → output_item.done → completed sequence).
/// Primed before returning so a setup error maps to an HTTP status.
async fn responses_stream(mut source: BoxStream<'static, Result<String, EngineError>>, model: String) -> Response {
    let first_delta = match source.next().await {
        Some(Err(e)) => return engine_err_response(e),
        Some(Ok(d)) => Some(d),
        None => None,
    };
    let resp_id = responses::new_id("resp");
    let item_id = responses::new_id("msg");
    let created = now_secs();
    let body = Body::from_stream(stream! {
        let mut seq = 0i64;
        yield Ok::<Bytes, std::io::Error>(responses::resp_ev("response.created", seq,
            json!({"response": responses::build_response_full(&resp_id, &model, "", "in_progress", created)}))); seq += 1;
        yield Ok(responses::resp_ev("response.output_item.added", seq,
            json!({"output_index": 0, "item": responses::msg_item(&item_id, "", false)}))); seq += 1;
        yield Ok(responses::resp_ev("response.content_part.added", seq,
            json!({"item_id": item_id, "output_index": 0, "content_index": 0,
                   "part": {"type": "output_text", "text": "", "annotations": []}}))); seq += 1;

        let mut chunks: Vec<String> = Vec::new();
        if let Some(d) = first_delta {
            chunks.push(d.clone());
            yield Ok(responses::resp_ev("response.output_text.delta", seq,
                json!({"item_id": item_id, "output_index": 0, "content_index": 0, "logprobs": [], "delta": d}))); seq += 1;
        }
        while let Some(item) = source.next().await {
            match item {
                Ok(piece) => {
                    chunks.push(piece.clone());
                    yield Ok(responses::resp_ev("response.output_text.delta", seq,
                        json!({"item_id": item_id, "output_index": 0, "content_index": 0, "logprobs": [], "delta": piece}))); seq += 1;
                }
                Err(e) => {
                    yield Ok(responses::resp_ev("error", seq, json!({"message": e.message, "code": e.kind}))); seq += 1;
                    break;
                }
            }
        }
        let full = chunks.concat();
        yield Ok(responses::resp_ev("response.output_text.done", seq,
            json!({"item_id": item_id, "output_index": 0, "content_index": 0, "logprobs": [], "text": full}))); seq += 1;
        yield Ok(responses::resp_ev("response.content_part.done", seq,
            json!({"item_id": item_id, "output_index": 0, "content_index": 0,
                   "part": {"type": "output_text", "text": full, "annotations": []}}))); seq += 1;
        yield Ok(responses::resp_ev("response.output_item.done", seq,
            json!({"output_index": 0, "item": responses::msg_item(&item_id, &full, true)}))); seq += 1;
        yield Ok(responses::resp_ev("response.completed", seq,
            json!({"response": responses::build_response_full(&resp_id, &model, &full, "completed", created)})));
    });
    sse_response(body)
}

// --- orchestration (shared by chat-completions + responses) -------------------

/// The mcp.json entry for each server a recipe's tools reference — the subset claude-code
/// delegation hands the child as its `--mcp-config`. Errors if a referenced server isn't
/// configured.
///
/// `env` is forwarded so a server behaves identically in woollama's own loop and under
/// delegation; omitting it would make a tool work one way and silently misbehave the other.
fn referenced_mcp_servers(
    specs: &HashMap<String, config::McpServerSpec>,
    tools: &[String],
) -> Result<HashMap<String, Value>, EngineError> {
    let mut servers = HashMap::new();
    for t in tools {
        let server = t.split_once('.').map(|(s, _)| s).unwrap_or(t.as_str());
        if servers.contains_key(server) {
            continue;
        }
        let Some(spec) = specs.get(server) else {
            return Err(EngineError::new(
                format!("recipe references MCP server '{server}' not in mcp.json config"),
                "invalid_request_error",
                400,
            ));
        };
        let entry = match spec {
            config::McpServerSpec::Stdio(s) => {
                json!({"command": s.command, "args": s.args, "env": s.env})
            }
            // Refused rather than translated. Claude Code's mcp.json CAN express an HTTP server,
            // but emitting one would have the child connect to the downstream ITSELF — a network
            // peer woollama never brokers — putting it outside the allow-list boundary that makes
            // delegation containable. (Secrets on disk are not the distinction: the stdio arm
            // above already writes `env` into the same file, which `claude_code` creates under a
            // 0700 `tempfile::tempdir()` that unlinks on drop.) Out of scope for issue #19.
            config::McpServerSpec::Http(_) => {
                return Err(EngineError::new(
                    format!(
                        "recipe references MCP server '{server}', which is a 'url' (HTTP) server — \
                         claude-code delegation cannot hand an HTTP downstream to the child process"
                    ),
                    "invalid_request_error",
                    400,
                ))
            }
        };
        servers.insert(server.to_string(), entry);
    }
    Ok(servers)
}

/// Run a `claude-code/<model>` recipe: tool-less completion, or delegation when the
/// recipe allow-lists tools (Claude owns the loop). Returns an OpenAI dict.
async fn run_claude_recipe(
    state: &AppState,
    recipe: &config::Recipe,
    messages: &Value,
    model: &str,
) -> Result<Value, EngineError> {
    let cc_err = |e: claude_code::ClaudeCodeError| EngineError::new(format!("claude-code backend: {e}"), "server_error", 502);
    if recipe.tools.is_empty() {
        claude_code::run_completion(&recipe.system, messages, model).await.map_err(cc_err)
    } else {
        let servers = referenced_mcp_servers(&state.mcp_specs, &recipe.tools)?;
        claude_code::run_delegated(&recipe.system, messages, model, &recipe.tools, &servers, 8)
            .await
            .map_err(cc_err)
    }
}

/// Run a recipe to completion and return the final OpenAI response dict. A
/// `claude-code/<model>` recipe runs through the executor; otherwise tools are
/// dispatched to the downstream MCP registry via the engine loop. Shared by the HTTP
/// handlers and the MCP `chat` tool; each maps the `EngineError` to its own surface.
pub(crate) async fn orchestrate_recipe(
    state: &AppState,
    recipe: &config::Recipe,
    messages: &Value,
) -> Result<Value, EngineError> {
    check_blocked(state, &recipe.inferencer)?;
    if let Some(cc_model) = recipe.inferencer.strip_prefix("claude-code/") {
        return run_claude_recipe(state, recipe, messages, cc_model).await;
    }
    let recipe_val = recipe.to_value();
    let provider: Arc<dyn engine::ToolProvider> =
        Arc::new(mcp_registry::RegistryToolProvider { reg: state.registry.clone() });
    let setup = engine::build_setup(&recipe_val, messages, provider, None, None, Some(&state.inferencers))?;
    let mut s = Box::pin(engine::events_stream(setup, false));
    while let Some(item) = s.next().await {
        match item {
            Ok(engine::Event::Final(resp)) => return Ok(resp),
            Ok(_) => continue,
            Err(e) => return Err(e),
        }
    }
    Err(EngineError::new("orchestrate: loop ended without a final response", "server_error", 500))
}

// --- GET /v1/models -----------------------------------------------------------

/// `GET /v1/models` (slice 8): each inferencer's opted-in models (static `models` +
/// optional live `discover`, namespaced `provider/<id>`) plus `woollama/<recipe>`.
async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut data: Vec<Value> = Vec::new();
    let access = access::Access::current(&state);
    for inf in state.inferencers.list().into_iter().filter(|i| access.may_use(&i.name)) {
        let mut seen = std::collections::HashSet::new();
        let mut ids = inf.models.clone();
        if inf.discover {
            if let Ok(found) = discover_models(&inf).await {
                ids.extend(found);
            }
        }
        // No list in the config: the device itself says what it has.
        if inf.models.is_empty() {
            if let Ok(list) = state.installed.get(&inf).await {
                ids.extend(list.models.into_iter().map(|m| m.id));
            }
        }
        let caps = state.capabilities.get(&inf.name).cloned().unwrap_or_default();
        // What is RESIDENT right now, for a management-capable inferencer. `/v1/models` is
        // otherwise a catalogue rather than a readiness signal: it lists a model the backend is
        // not running, so a caller cannot tell "this exists" from "this will answer" except by
        // sending a request that may 503 after a thirty-second load. Reported by a caller who hit
        // exactly that.
        //
        // Read through to the backend, sharing the same coalescing window `default` resolution
        // uses — so listing models does not add a device round trip per request. An inferencer
        // with no pool contributes nothing here and its entries carry no `loaded` field at all,
        // because "unknown" must not be reported as "no".
        let residency = loaded_now(&state, &inf.name).await;
        for id in ids {
            if seen.insert(id.clone()) {
                let mut entry =
                    json!({"id": format!("{}/{id}", inf.name), "object": "model", "owned_by": inf.name});
                // Only DECLARED capability is surfaced here: this list includes models that are not
                // resident, and discovery only describes what is loaded. Absent means undeclared,
                // never "cannot".
                let declared: Vec<&str> = caps
                    .iter()
                    .filter(|(_, pats)| pats.iter().any(|p| fnmatch(p, &id)))
                    .map(|(name, _)| name.as_str())
                    .collect();
                if !declared.is_empty() {
                    entry["capabilities"] = json!(declared);
                }
                if let Some(resident) = &residency {
                    // NECESSARY, NOT SUFFICIENT. This says the model is in memory, not that a
                    // call will succeed: a resident model may be unservable on the endpoint
                    // called, may crash on certain inputs, or may be evicted by another consumer
                    // between this read and the request. Callers that treat it as a pre-flight
                    // guarantee will be surprised the same way a caller treating `/v1/models` as
                    // a readiness signal was — which is why this field exists.
                    entry["loaded"] = json!(resident.contains(&id));
                }
                data.push(entry);
            }
        }
        // A model the backend is RUNNING but the operator never declared is still routable as
        // `<provider>/<id>`, and it is the one that will answer right now. Omitting it hides the
        // answer to the question this endpoint is being asked — "which model will respond?" —
        // from a caller who is willing to use whatever is up.
        if let Some(resident) = &residency {
            let mut extra: Vec<&String> = resident.iter().filter(|id| !seen.contains(*id)).collect();
            extra.sort();
            for id in extra {
                data.push(json!({
                    "id": format!("{}/{id}", inf.name),
                    "object": "model",
                    "owned_by": inf.name,
                    "loaded": true,
                    // Flagged so a caller can tell a declared catalogue entry from something that
                    // merely happens to be up — the operator did not promise this one.
                    "undeclared": true,
                }));
            }
        }
    }
    if !access.full {
        return Json(json!({"object": "list", "data": data}));
    }
    let mut recipe_names: Vec<String> = state.recipes.keys().cloned().collect();
    recipe_names.sort();
    for r in recipe_names {
        data.push(json!({"id": format!("woollama/{r}"), "object": "model", "owned_by": "woollama"}));
    }
    // Backend-sourced patterns are addressable as `woollama/<name>` too — but only when the
    // backend can actually run them here (no per-call model slot in /v1), so /v1/models stays
    // honest. (They're always in /w1/patterns.) Minus names already claimed.
    let mut seen: std::collections::HashSet<String> = state.recipes.keys().cloned().collect();
    for backend in &state.pattern_backends {
        if !backend.v1_addressable() {
            continue;
        }
        let mut infos = backend.list();
        infos.sort_by(|a, b| a.name.cmp(&b.name));
        for info in infos {
            if seen.insert(info.name.clone()) {
                data.push(json!({"id": format!("woollama/{}", info.name), "object": "model", "owned_by": "woollama"}));
            }
        }
    }
    Json(json!({"object": "list", "data": data}))
}

/// What is loaded right now. `None`: no pool, or the device did not answer. A failed read means we
/// could not see, NOT that nothing is loaded — saying "no" there would be the same conflation
/// `Residency::current` exists to prevent.
async fn loaded_now(state: &AppState, name: &str) -> Option<std::collections::HashSet<String>> {
    // `loaded` is an extra in a list. A device that hangs may not hold up the list for it.
    const PATIENCE: Duration = Duration::from_secs(2);
    let (manager, _) = state.pools.get(name)?;
    let r = tokio::time::timeout(PATIENCE, manager.residency()).await.ok()?;
    r.current.then(|| r.models.into_iter().collect())
}

/// `GET /<name>/v1/models`: what this one place can serve, under the ids it uses itself. A device is
/// asked what it has installed; for any other inferencer it is what `/v1/models` shows for it.
async fn block_models(state: &AppState, inf: &engine::Inferencer) -> Response {
    let name = &inf.name;
    let (models, current) = if tiiny::is_device(inf) {
        match state.installed.get(inf).await {
            Ok(list) => (list.models, list.current),
            Err(f) if f.answered == Some(false) => return unreachable_response(name),
            Err(f) => {
                let m = format!("{name}: could not read its models: {f}");
                return coded(StatusCode::BAD_GATEWAY, "device_error", m, "server_error");
            }
        }
    } else {
        let mut ids = inf.models.clone();
        if inf.discover {
            match discover_models(inf).await {
                Ok(found) => ids.extend(found),
                Err(()) if ids.is_empty() => return unreachable_response(name),
                Err(()) => {}
            }
        }
        ids.sort();
        ids.dedup();
        (ids.into_iter().map(|id| installed::Model { id, kind: None }).collect(), true)
    };
    let loaded = if current { loaded_now(state, name).await } else { None };
    let base = |id: &str| json!({"id": id, "object": "model", "owned_by": name});
    let mut data: Vec<Value> = inf.virtual_models.keys().map(|k| base(k)).collect();
    for m in models.iter().filter(|m| !inf.virtual_models.contains_key(&m.id)) {
        let mut e = base(&m.id);
        if let Some(k) = &m.kind {
            e["kind"] = json!(k);
        }
        if let Some(l) = &loaded {
            e["loaded"] = json!(l.contains(&m.id));
        }
        data.push(e);
    }
    let mut resp = Json(json!({"object": "list", "data": data})).into_response();
    if !current {
        resp.headers_mut().insert("x-woollama-stale", axum::http::HeaderValue::from_static("1"));
    }
    resp
}

/// `GET /<name>/v1/status`: what this place is doing. It asks past the queue, answers within a second
/// and never loads a model. `null` means that nobody could look, which is not the same as "nothing".
async fn block_status(state: &AppState, inf: &engine::Inferencer) -> Response {
    const PATIENCE: Duration = Duration::from_millis(900);
    let name = &inf.name;
    let headers = inf.auth_headers().unwrap_or_default();
    if !tiiny::is_device(inf) {
        let url = format!("{}/models", inf.base_url.trim_end_matches('/'));
        let client = reqwest::Client::builder().redirect(woollama_engine::same_origin_redirects!()).timeout(PATIENCE).build();
        let answers = match client {
            Ok(c) => headers.iter().fold(c.get(url), |rb, (k, v)| rb.header(k, v)).send().await.is_ok(),
            Err(_) => false,
        };
        return Json(json!({"name": name, "reachable": answers})).into_response();
    }
    let seen = tokio::time::timeout(PATIENCE, tiiny::running(inf)).await;
    let seen = seen.unwrap_or_else(|_| Err(tiiny::Failure::silent("no answer in time")));
    let (reachable, error) = match &seen {
        Ok(_) => (Some(true), None),
        Err(f) => (f.answered, (f.answered != Some(false)).then(|| f.why.clone())),
    };
    let (running, waiting) = state.pools.get(name).map_or((0, 0), |(m, _)| m.counts());
    let (loaded, loading) = seen.ok().unzip();
    let mut out = json!({
        "name": name, "reachable": reachable, "loaded": loaded, "loading": loading,
        "running": running, "waiting": waiting,
    });
    if let Some(e) = error {
        out["error"] = json!(e);
    }
    Json(out).into_response()
}

/// Does this place have a model with exactly this id? `false` also when nobody can tell.
pub(crate) async fn has_model(state: &AppState, inf: &engine::Inferencer, id: &str) -> bool {
    if inf.models.iter().any(|m| m == id) {
        return true;
    }
    if tiiny::is_device(inf) {
        return state.installed.known(inf).await.is_some_and(|l| l.find(id).is_some());
    }
    let found = tokio::time::timeout(Duration::from_secs(2), discover_models(inf));
    inf.discover && found.await.is_ok_and(|r| r.is_ok_and(|ids| ids.iter().any(|m| m == id)))
}

/// Live-query a provider's own `/v1/models`, filtered by its `model_patterns` (empty =
/// all). Errors (missing key / unreachable / non-200) are the caller's cue to skip.
async fn discover_models(inf: &engine::Inferencer) -> Result<Vec<String>, ()> {
    let headers = inf.auth_headers().map_err(|_| ())?;
    let client = reqwest::Client::builder().redirect(woollama_engine::same_origin_redirects!()).timeout(Duration::from_secs(10)).build().map_err(|_| ())?;
    let mut rb = client.get(format!("{}/models", inf.base_url.trim_end_matches('/')));
    for (k, v) in &headers {
        rb = rb.header(k, v);
    }
    let r = rb.send().await.map_err(|_| ())?;
    if !r.status().is_success() {
        return Err(());
    }
    let v: Value = r.json().await.map_err(|_| ())?;
    let mut ids: Vec<String> = v
        .get("data")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|m| m.get("id").and_then(Value::as_str).map(String::from)).collect())
        .unwrap_or_default();
    if !inf.model_patterns.is_empty() {
        ids.retain(|id| inf.model_patterns.iter().any(|p| fnmatch(p, id)));
    }
    Ok(ids)
}

/// fnmatch-style glob (`*` any run, `?` one char) — mirrors Python's `fnmatch` filtering.
pub(crate) fn fnmatch(pattern: &str, name: &str) -> bool {
    fn m(p: &[u8], n: &[u8]) -> bool {
        match p.split_first() {
            None => n.is_empty(),
            Some((b'*', rest)) => m(rest, n) || (!n.is_empty() && m(p, &n[1..])),
            Some((b'?', rest)) => !n.is_empty() && m(rest, &n[1..]),
            Some((c, rest)) => !n.is_empty() && n[0] == *c && m(rest, &n[1..]),
        }
    }
    m(pattern.as_bytes(), name.as_bytes())
}

// --- /w1/ (woollama-native): pattern templating -------------------------------
// `/v1/*` is OpenAI-compatible; templating is not an OpenAI concept, so it lives under
// woollama's own `/w1/` namespace. Patterns ARE recipes (see config::Recipe::render):
// render substitutes `{{var}}`, then the EXISTING orchestration path runs. Patterns also
// stay in `/v1/models` as `woollama/<name>` for OpenAI-client addressability.

/// The `variables` array a native recipe surfaces in `/w1/patterns`: one object per scanned
/// `{{var}}` (in [`config::scan_vars`] order), enriched with the recipe's
/// [`config::Recipe::variables`] overlay (`default`/`choices`/`description`). Absent metadata
/// fields are omitted, so a plain `{{var}}` with no overlay is just `{"name": "x"}`. The list
/// is driven by `scan_vars` (what the template actually uses); an overlay entry whose name
/// isn't in the system is dropped (we never advertise a variable that substitutes nothing).
fn w1_variable_infos(recipe: &config::Recipe) -> Vec<Value> {
    config::scan_vars(&recipe.system)
        .into_iter()
        .map(|name| {
            let mut obj = serde_json::Map::new();
            if let Some(meta) = recipe.variables.get(&name) {
                if let Some(default) = &meta.default {
                    obj.insert("default".into(), default.clone());
                }
                if let Some(choices) = &meta.choices {
                    obj.insert("choices".into(), Value::Array(choices.clone()));
                }
                if let Some(description) = &meta.description {
                    obj.insert("description".into(), json!(description));
                }
            }
            obj.insert("name".into(), json!(name));
            Value::Object(obj)
        })
        .collect()
}

/// `GET /w1/patterns` — discovery. Native recipes (with scanned `{{var}}` names + any
/// metadata overlay) + fabric's library (source `"fabric"`, names only). On a name collision
/// the native recipe WINS (recipes.toml/dir scan override an auto-sourced fabric pattern), so
/// it is the one listed.
async fn w1_patterns(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut entries: Vec<(&String, &config::Recipe)> = state.recipes.iter().collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    let mut data: Vec<Value> = entries
        .iter()
        .map(|(name, r)| {
            json!({"name": name, "variables": w1_variable_infos(r), "source": r.source.as_str()})
        })
        .collect();
    // Pluggable backends, after native (native recipes win on a name collision, then
    // registration order). De-dup so two backends offering the same name list it once.
    let mut seen: std::collections::HashSet<String> = state.recipes.keys().cloned().collect();
    for backend in &state.pattern_backends {
        let mut infos = backend.list();
        infos.sort_by(|a, b| a.name.cmp(&b.name));
        for info in infos {
            if seen.insert(info.name.clone()) {
                data.push(json!({"name": info.name, "variables": info.variables, "source": info.source}));
            }
        }
    }
    Json(json!({"data": data}))
}

/// `POST /w1/patterns/{name}/render` — render-without-run (cosmic-fabric's `assemble`).
/// Body `{input, variables}` → `{"prompt": "<system, {{vars}} substituted>\n\n<input>"}`.
async fn w1_render(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    let variables = body.get("variables").and_then(Value::as_object).cloned().unwrap_or_default();
    let input = body.get("input").and_then(Value::as_str).unwrap_or("");
    // Native recipe WINS on a name collision; else the first backend that has it.
    let system = if let Some(recipe) = state.recipes.get(&name) {
        // Fill author-configured defaults for any variable the caller didn't supply.
        let variables = recipe.apply_defaults(&variables);
        Some(config::render_system(&recipe.system, &variables))
    } else {
        let mut rendered = None;
        for backend in &state.pattern_backends {
            if backend.has(&name) {
                rendered = backend.render(&name, &variables).await;
                break;
            }
        }
        rendered
    };
    match system {
        Some(system) => Json(json!({"prompt": format!("{system}\n\n{input}")})).into_response(),
        None => err_response(StatusCode::NOT_FOUND, format!("unknown pattern '{name}'"), "not_found"),
    }
}

/// `POST /w1/patterns/{name}/run` — templated run + infer. Body `{input (string | OpenAI
/// messages array), variables, model (per-call inferencer override), stream, options}`.
/// Renders the pattern, then reuses the EXISTING orchestration/streaming path → an OpenAI
/// chat-completion object (or OpenAI SSE when `stream:true`).
async fn w1_run(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    // Native recipe WINS on a name collision; else dispatch to the first backend that has it.
    if let Some(recipe) = state.recipes.get(&name) {
        return w1_run_native(&state, recipe, &name, &body).await;
    }
    for backend in &state.pattern_backends {
        if backend.has(&name) {
            return backend.run(&name, &body).await;
        }
    }
    err_response(StatusCode::NOT_FOUND, format!("unknown pattern '{name}'"), "not_found")
}

/// Run a NATIVE recipe pattern through the engine path (render `{{var}}`, per-call model +
/// options overrides, then the existing orchestration/streaming dispatch).
async fn w1_run_native(state: &Arc<AppState>, recipe: &config::Recipe, name: &str, body: &Value) -> Response {
    let variables = body.get("variables").and_then(Value::as_object).cloned().unwrap_or_default();
    // Fill author-configured defaults for any variable the caller didn't supply (the same
    // overlay `/w1/patterns/{name}/render` applies — both route through `apply_defaults`).
    let variables = recipe.apply_defaults(&variables);
    let model_override = body.get("model").and_then(Value::as_str);
    let mut rendered = recipe.render(&variables, model_override);
    // Per-call `options` (e.g. temperature) override the recipe's bound params.
    if let Some(opts) = body.get("options").and_then(Value::as_object) {
        let mut params = rendered.params.as_ref().and_then(Value::as_object).cloned().unwrap_or_default();
        for (k, v) in opts {
            params.insert(k.clone(), v.clone());
        }
        rendered.params = Some(Value::Object(params));
    }
    // `input` is either a bare string (→ one user message) or an OpenAI messages array.
    let messages = match body.get("input") {
        Some(Value::Array(arr)) => Value::Array(arr.clone()),
        Some(Value::String(s)) => json!([{"role": "user", "content": s}]),
        _ => json!([]),
    };
    let model_label = model_override.map(String::from).unwrap_or_else(|| format!("woollama/{name}"));
    if body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        return orchestrate_stream(state.clone(), rendered, messages, model_label).await;
    }
    match orchestrate_recipe(state, &rendered, &messages).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => engine_err_response(e),
    }
}

/// `/{backend-id}/*` — TRANSPARENT reverse-proxy of a pattern backend's native API. The
/// backend (selected by the first path segment) streams the response back verbatim — SSE-safe,
/// status + content-type preserved. Backends carry provider keys, so woollama's bind stays
/// loopback/UDS by default. Generic: no backend name appears here.
async fn backend_proxy(
    State(state): State<Arc<AppState>>,
    method: axum::http::Method,
    uri: axum::extract::OriginalUri,
    headers: axum::http::HeaderMap,
    body: Bytes,
) -> Response {
    let full = uri.0.path_and_query().map(|pq| pq.as_str()).unwrap_or("/");
    let id = full.trim_start_matches('/').split(['/', '?']).next().unwrap_or("");
    let Some(backend) = state.pattern_backends.iter().find(|b| b.id() == id && b.proxies()) else {
        return err_response(StatusCode::SERVICE_UNAVAILABLE, format!("no backend '{id}' configured"), "server_error");
    };
    // Strip the `/{id}` mount prefix, preserving the rest of the path + query string.
    let rest = full.strip_prefix(&format!("/{id}")).filter(|s| !s.is_empty()).unwrap_or("/");
    let ct = headers.get("content-type").and_then(|v| v.to_str().ok());
    backend.proxy(method, rest, ct, body).await
}

// --- POST /v1/chat/completions ------------------------------------------------

async fn chat_completions(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let routed = served_route(&state, &body);
    let resp = chat_completions_inner(state, body).await;
    match routed {
        Some((route, model)) => tag_served(resp, &route, &model),
        None => resp,
    }
}

// --- POST /v1/messages (native Anthropic Messages passthrough) ----------------

async fn messages_create(
    State(state): State<Arc<AppState>>,
    req_headers: axum::http::HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let routed = served_route(&state, &body);
    let resp = messages_create_inner(state, &req_headers, body).await;
    let resp = to_anthropic_error(resp).await;
    match routed {
        Some((route, model)) => tag_served(resp, &route, &model),
        None => resp,
    }
}

/// Rewrite woollama's own OpenAI-shaped error responses on `/v1/messages` into Anthropic's
/// `{"type":"error","error":{"type":"<kind>","message":"..."}}` envelope, preserving status,
/// headers (e.g. `Retry-After`), and extensions. Relayed upstream responses are untouched.
async fn to_anthropic_error(resp: Response) -> Response {
    if resp.status().is_success() || resp.extensions().get::<RelayedFrom>().is_some() {
        return resp;
    }
    let (mut parts, body) = resp.into_parts();
    let bytes = match axum::body::to_bytes(body, 1024 * 1024).await {
        Ok(b) => b,
        Err(_) => return Response::from_parts(parts, Body::empty()),
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    if val.get("type").and_then(Value::as_str) == Some("error") {
        return Response::from_parts(parts, Body::from(bytes));
    }
    let Some(err) = val.get("error") else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    let raw_kind = err.get("type").and_then(Value::as_str).unwrap_or("api_error");
    let kind = match (parts.status, raw_kind) {
        (StatusCode::SERVICE_UNAVAILABLE, _) => "overloaded_error",
        (_, "server_error") => "api_error",
        (_, "not_found") => "not_found_error",
        (_, k) => k,
    };
    let message = err.get("message").and_then(Value::as_str).unwrap_or("");
    let out = json!({
        "type": "error",
        "error": {"type": kind, "message": message}
    })
    .to_string();
    parts.headers.remove(axum::http::header::CONTENT_LENGTH);
    parts.headers.insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    Response::from_parts(parts, Body::from(out))
}

fn messages_url_for(state: &AppState, provider: &str, inf: &engine::Inferencer) -> Option<String> {
    if let Some(base) = state.anthropic_base_urls.get(provider) {
        return Some(format!("{}/messages", base.trim_end_matches('/')));
    }
    if provider == "anthropic" {
        return Some(format!("{}/messages", inf.base_url.trim_end_matches('/')));
    }
    None
}

fn anthropic_forward_headers(req_headers: &axum::http::HeaderMap) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if let Some(v) = req_headers.get("anthropic-version").and_then(|v| v.to_str().ok()) {
        out.insert("anthropic-version".to_string(), v.to_string());
    } else {
        out.insert("anthropic-version".to_string(), "2023-06-01".to_string());
    }
    if let Some(v) = req_headers.get("anthropic-beta").and_then(|v| v.to_str().ok()) {
        out.insert("anthropic-beta".to_string(), v.to_string());
    }
    out
}

async fn messages_create_inner(
    state: Arc<AppState>,
    req_headers: &axum::http::HeaderMap,
    body: Value,
) -> Response {
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    if let Err(e) = check_allowed(&state, &model) {
        return engine_err_response(e);
    }
    let provider = model.split('/').next().unwrap_or("");
    let Some(inf) = state.inferencers.resolve(provider) else {
        return err_response(
            StatusCode::BAD_REQUEST,
            format!(
                "unknown model namespace: '{model}'. Use '<provider>/<model>' for a known \
                 inferencer ({}).",
                names_for_caller(&state)
            ),
            "invalid_request_error",
        );
    };

    let Some(target_url) = messages_url_for(&state, provider, &inf) else {
        return err_response(
            StatusCode::BAD_REQUEST,
            format!(
                "inferencer '{provider}' does not speak the Anthropic Messages API natively \
                 (set 'anthropic_base_url' in inferencers.toml if it does); no translation is \
                 performed."
            ),
            "invalid_request_error",
        );
    };

    let bare = model.split_once('/').map_or("", |(_, rest)| rest).to_string();
    if bare != "default" {
        if let Some(r) = refuse_model(&state, &inf, &bare, "chat").await {
            return r;
        }
    }

    let extra_headers = anthropic_forward_headers(req_headers);

    if inf.management_url.is_some() {
        if let Some((manager, gate)) = state.pools.get(provider) {
            return passthrough_pooled_to(
                target_url,
                &extra_headers,
                &state,
                &inf,
                manager,
                gate,
                &body,
                &bare,
            )
            .await;
        }
    }

    let mut headers = match inf.auth_headers() {
        Ok(mut h) => {
            if provider == "anthropic" {
                if let Some(bearer) = h.remove("Authorization") {
                    let key = bearer.strip_prefix("Bearer ").unwrap_or(&bearer).to_string();
                    h.insert("x-api-key".to_string(), key);
                }
            }
            h
        }
        Err(e) => return engine_err_response(e),
    };
    headers.extend(extra_headers);

    let mut fwd = body.clone();
    fwd["model"] = json!(bare);
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);

    if stream {
        return passthrough_stream_to(target_url, &inf, &fwd, &headers).await;
    }

    fwd["stream"] = json!(false);
    match forward_post(target_url, &fwd, &headers, 180).await {
        Ok(resp) => relay_json(resp).await,
        Err(e) => e.into_response(&inf),
    }
}

/// The route and model a `<provider>/<model>` request names, when the provider is a known
/// inferencer. `woollama/<recipe>` is not a device route, so it is not tagged.
fn served_route(state: &AppState, body: &Value) -> Option<(String, String)> {
    let model = body.get("model").and_then(Value::as_str)?;
    let (provider, bare) = model.split_once('/')?;
    // A refusal must not tell, by its headers, that the name exists.
    if provider == "woollama" || !access::Access::current(state).may_use(provider) {
        return None;
    }
    state.inferencers.resolve(provider)?;
    Some((provider.to_string(), bare.to_string()))
}

async fn chat_completions_inner(state: Arc<AppState>, body: Value) -> Response {
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    if let Err(e) = check_allowed(&state, &model) {
        return engine_err_response(e);
    }

    if let Some(name) = model.strip_prefix("woollama/") {
        // Native recipe WINS; else a backend pattern (it resolves its own model — fabric uses
        // fabric.default_model since /v1 has no per-call model slot).
        if let Some(recipe) = state.recipes.get(name) {
            let messages = body.get("messages").cloned().unwrap_or_else(|| json!([]));
            if body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
                return orchestrate_stream(state.clone(), recipe.clone(), messages, model).await;
            }
            return match orchestrate_recipe(&state, recipe, &messages).await {
                Ok(resp) => Json(resp).into_response(),
                Err(e) => engine_err_response(e),
            };
        }
        for backend in &state.pattern_backends {
            if backend.has(name) {
                // Re-shape the OpenAI request as a `/w1/run`-style body (messages as input);
                // no `model` — the backend supplies it (e.g. fabric.default_model).
                let run_body = json!({
                    "input": body.get("messages").cloned().unwrap_or_else(|| json!([])),
                    "stream": body.get("stream").and_then(Value::as_bool).unwrap_or(false),
                });
                return backend.run(name, &run_body).await;
            }
        }
        return err_response(StatusCode::NOT_FOUND, format!("unknown recipe '{name}'"), "not_found");
    }

    let provider = model.split('/').next().unwrap_or("");
    let Some(inf) = state.inferencers.resolve(provider) else {
        return err_response(
            StatusCode::BAD_REQUEST,
            format!(
                "unknown model namespace: '{model}'. Use 'woollama/<recipe>' or \
                 '<provider>/<model>' for a known inferencer ({}).",
                names_for_caller(&state)
            ),
            "invalid_request_error",
        );
    };

    let bare = model.split_once('/').map_or("", |(_, rest)| rest).to_string();

    // Refuse a CONCRETE model the operator declared cannot chat, before either dispatch path.
    // Deliberately above the pooled/non-pooled split: a pooled inferencer is not the only kind
    // that can be pointed at an embedder, and a check that only guards one path is worse than
    // none because it reads as covered. (`default` is not a concrete id — it is resolved against
    // residency and filtered there.)
    if bare != "default" {
        if let Some(r) = refuse_model(&state, &inf, &bare, "chat").await {
            return r;
        }
    }

    // Management-capable inferencer (declares a `management_url`) with a built pool:
    // resolve virtual models, load-on-demand, and queue/serialize through the Gate.
    // Everything else (incl. a management_url inferencer somehow missing its pool)
    // keeps today's exact stateless-relay path, unchanged.
    if inf.management_url.is_some() {
        if let Some((manager, gate)) = state.pools.get(provider) {
            return passthrough_pooled(&state, &inf, manager, gate, &body, &bare).await;
        }
    }

    let headers = match inf.auth_headers() {
        Ok(h) => h,
        Err(e) => return engine_err_response(e),
    };

    let mut fwd = body.clone();
    fwd["model"] = json!(bare);
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);

    if provider == "ollama" && ollama_native::wants_native(&fwd) {
        if stream {
            return native_stream(&inf, &fwd, &headers, &bare).await;
        }
        return passthrough_native(&inf, &fwd, &headers, &bare).await;
    }

    if stream {
        return passthrough_stream(&inf, &fwd, &headers).await;
    }

    fwd["stream"] = json!(false);
    match forward_post(inf.chat_url(), &fwd, &headers, 180).await {
        Ok(resp) => relay_json(resp).await,
        Err(e) => e.into_response(&inf),
    }
}

// --- POST /v1/images/generations ----------------------------------------------

/// Text-to-image passthrough: `<provider>/<model>` -> that inferencer's OpenAI-compat
/// `/v1/images/generations` (e.g. the device's Z-Image-Turbo). Always non-streaming. Image
/// generation runs for tens of seconds, so it gets a generous timeout rather than the chat
/// path's 180s.
async fn images_generations(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    if let Err(e) = check_allowed(&state, &model) {
        return engine_err_response(e);
    }
    let provider = model.split('/').next().unwrap_or("");
    let Some(inf) = state.inferencers.resolve(provider) else {
        return err_response(
            StatusCode::BAD_REQUEST,
            format!(
                "unknown model namespace: '{model}'. Use '<provider>/<model>' for a known \
                 inferencer ({}).",
                names_for_caller(&state)
            ),
            "invalid_request_error",
        );
    };
    // Refuse a model the operator has declared cannot serve this endpoint, rather than letting
    // the backend answer — issue #20's motivating case is a backend that responds to an
    // unsupported request by taking the whole model service down.
    let bare = model.split_once('/').map(|(_, b)| b).unwrap_or("");
    if let Some(r) = refuse_model(&state, &inf, bare, "image").await {
        return r;
    }

    let headers = match inf.auth_headers() {
        Ok(h) => h,
        Err(e) => return engine_err_response(e),
    };

    let bare = model.split_once('/').map_or("", |(_, rest)| rest).to_string();
    let mut fwd = body.clone();
    fwd["model"] = json!(bare);

    // The same gate chat and embeddings take. Image generation runs for tens of seconds on the
    // same device, so leaving it out would be the longest overlap of all. `_slot` is a NAMED
    // binding for the reason given in `embeddings`.
    let pool = state.pools.get(provider);
    let _slot = match pool {
        Some((manager, gate)) => match gate.enter(&bare).await {
            Ok(s) => Some(s),
            Err(e) => return pool_err(&inf.name, manager, e),
        },
        None => None,
    };

    match (forward_post(inf.images_url(), &fwd, &headers, 300).await, pool) {
        (Ok(resp), Some((manager, _))) => relay_json_pooled(resp, manager, &bare).await,
        (Ok(resp), None) => relay_json(resp).await,
        (Err(e), pool) => {
            if let (true, Some((manager, _))) = (e.model_may_be_gone(), pool) {
                manager.mark_needs_reload(&bare);
            }
            e.into_response(&inf)
        }
    }
}

// --- POST /v1/embeddings -------------------------------------------------------

/// Text-embedding passthrough: `<provider>/<model>` -> that inferencer's OpenAI-compat
/// `/v1/embeddings` (e.g. the device's Qwen3-Embedding). For local vectorization/RAG through
/// woollama. Embeddings are quick, so the chat path's 180s timeout is plenty.
async fn embeddings(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let routed = served_route(&state, &body);
    let resp = embeddings_inner(state, body).await;
    match routed {
        Some((route, model)) => tag_served(resp, &route, &model),
        None => resp,
    }
}

async fn embeddings_inner(state: Arc<AppState>, body: Value) -> Response {
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    if let Err(e) = check_allowed(&state, &model) {
        return engine_err_response(e);
    }
    let provider = model.split('/').next().unwrap_or("");
    let Some(inf) = state.inferencers.resolve(provider) else {
        return err_response(
            StatusCode::BAD_REQUEST,
            format!(
                "unknown model namespace: '{model}'. Use '<provider>/<model>' for a known \
                 inferencer ({}).",
                names_for_caller(&state)
            ),
            "invalid_request_error",
        );
    };
    // Refuse a model the operator has declared cannot serve this endpoint, rather than letting
    // the backend answer — issue #20's motivating case is a backend that responds to an
    // unsupported request by taking the whole model service down.
    let bare = model.split_once('/').map(|(_, b)| b).unwrap_or("");
    if let Some(r) = refuse_model(&state, &inf, bare, "embedding").await {
        return r;
    }

    let headers = match inf.auth_headers() {
        Ok(h) => h,
        Err(e) => return engine_err_response(e),
    };

    let bare = model.split_once('/').map_or("", |(_, rest)| rest).to_string();
    let mut fwd = body.clone();
    fwd["model"] = json!(bare);

    // Take the SAME gate the chat path takes, for inferencers that have one.
    //
    // This route used to be a bare passthrough, which made embeddings the one way to
    // reach a managed device WITHOUT load-on-demand, without the in-flight permit and
    // without the queue. That is not a theoretical hole. A bulk embedding client and a
    // chat client then reach the device concurrently, and on the Tiiny that is the
    // documented wedge condition: every request times out while the device still looks
    // healthy — low load, no dmesg errors — and recovery needs ALL models stopped, not
    // just the embedder. A bulk embedding run beside resident chat models is enough
    // to wedge the embedder.
    //
    // `enter` also ensures the model is loaded, so an embedding request now brings the
    // embedder up the same way a chat request brings a chat model up, instead of 404ing
    // or 503ing on an evicted embedder.
    //
    // Bound to a NAMED binding, not `_`: `let _ = ...` drops the `Slot` immediately and
    // would release the permit before the request it exists to cover.
    let pool = state.pools.get(provider);
    let _slot = match pool {
        Some((manager, gate)) => match gate.enter(&bare).await {
            Ok(s) => Some(s),
            Err(e) => return pool_err(&inf.name, manager, e),
        },
        // An inferencer with no management URL (plain Ollama, a remote API) has no gate
        // and never had one here. Unchanged for those.
        None => None,
    };

    // The gate only helps while the pool's belief is true, so keep it true the way chat does.
    match (forward_post(inf.embeddings_url(), &fwd, &headers, 180).await, pool) {
        (Ok(resp), Some((manager, _))) => relay_json_pooled(resp, manager, &bare).await,
        (Ok(resp), None) => relay_json(resp).await,
        (Err(e), pool) => {
            if let (true, Some((manager, _))) = (e.model_may_be_gone(), pool) {
                manager.mark_needs_reload(&bare);
            }
            e.into_response(&inf)
        }
    }
}

async fn passthrough_native(
    inf: &engine::Inferencer,
    fwd: &Value,
    headers: &HashMap<String, String>,
    model: &str,
) -> Response {
    let url = ollama_native::native_chat_url(&inf.base_url);
    let req = ollama_native::to_native_request(fwd);
    let resp = match forward_post(url, &req, headers, 600).await {
        Ok(r) => r,
        Err(e) => return e.into_response(inf),
    };
    if !resp.status().is_success() {
        return relay_json(resp).await;
    }
    match resp.json::<Value>().await {
        Ok(native) => Json(ollama_native::from_native_response(&native, model)).into_response(),
        Err(e) => err_response(StatusCode::BAD_GATEWAY, e.to_string(), "server_error"),
    }
}

async fn passthrough_stream(
    inf: &engine::Inferencer,
    fwd: &Value,
    headers: &HashMap<String, String>,
) -> Response {
    passthrough_stream_to(inf.chat_url(), inf, fwd, headers).await
}

async fn passthrough_stream_to(
    url: String,
    inf: &engine::Inferencer,
    fwd: &Value,
    headers: &HashMap<String, String>,
) -> Response {
    let resp = match forward_post_stream(url, fwd, headers).await {
        Ok(r) => r,
        Err(e) => return e.into_response(inf),
    };
    if !resp.status().is_success() {
        return relay_json(resp).await;
    }
    let label = format!("{}/{}", inf.name, fwd["model"].as_str().unwrap_or(""));
    relay_sse(resp, label, ())
}

/// Warn once per inferencer that `default` resolution has fallen open. Once, not per request:
/// this sits on the request path, and the condition persists until either the config or the
/// device's residency changes.
fn warn_fail_open(name: &str) {
    static WARNED: std::sync::Mutex<Option<std::collections::HashSet<String>>> = std::sync::Mutex::new(None);
    let mut guard = WARNED.lock().expect("warn set poisoned");
    let seen = guard.get_or_insert_with(std::collections::HashSet::new);
    if seen.insert(name.to_string()) {
        eprintln!(
            "woollamad: inferencer '{name}': none of its configured `models` is loaded on the \
             device, so `{name}/default` is falling back to ANY resident model — which may be one \
             that cannot serve this endpoint (an embedding or rerank model will fail the chat \
             path). Add the model you expect to serve `default` to this inferencer's `models`."
        );
    }
}

fn blocked_reason<'a>(state: &'a AppState, name: &str, model: &str) -> Option<&'a str> {
    state.blocked.get(name)?.get(model).map(String::as_str)
}

fn refusal(code: &str, message: String) -> EngineError {
    let mut e = EngineError::new(message.clone(), "permission_error", 403);
    e.payload = Some(json!({"error": {"message": message, "type": "permission_error", "code": code}}));
    e
}

pub(crate) fn not_allowed(access: &access::Access, block: &str) -> EngineError {
    refusal("not_allowed", access.not_allowed(&block.chars().take(ID_MAX).collect::<String>()))
}

/// The names an error may list: only what the caller may use.
fn names_for_caller(state: &AppState) -> String {
    let access = access::Access::current(state);
    state.inferencers.names().into_iter().filter(|n| access.may_use(n)).collect::<Vec<_>>().join(", ")
}

/// `Err` if this request's key may not use `<provider>/<model>`. Every handler that takes a model asks
/// this first, before a device or the queue sees anything.
fn check_allowed(state: &AppState, full: &str) -> Result<(), EngineError> {
    let access = access::Access::current(state);
    let provider = full.split('/').next().unwrap_or("");
    // No model: the handler says so, or takes the one of a stored conversation, and that is checked.
    if provider.is_empty() {
        return Ok(());
    }
    // A recipe names its own device: that one is checked where the recipe runs.
    if provider == "woollama" {
        return if access.full { Ok(()) } else { Err(refusal("needs_full", access.needs_full("recipes"))) };
    }
    if access.may_use(provider) { Ok(()) } else { Err(not_allowed(&access, provider)) }
}

/// `Err` if the key may not use this `<provider>/<model>`, or the operator blocks it. For the ways in that do not go through
/// `refuse_model`: recipes and `/v1/responses`, which hand the request to the engine.
fn check_blocked(state: &AppState, full: &str) -> Result<(), EngineError> {
    check_allowed(state, full)?;
    let Some((name, model)) = full.split_once('/') else { return Ok(()) };
    let Some(why) = blocked_reason(state, name, model) else { return Ok(()) };
    let message = format!("\"{model}\" is blocked on {name}: {}.", why.trim_end_matches('.'));
    let mut e = EngineError::new(message.clone(), "invalid_request_error", 400);
    e.payload = Some(json!({"error": {"message": message, "type": "invalid_request_error", "code": "model_blocked"}}));
    Err(e)
}

/// Why `bare` cannot serve `capability` here, as an answer to send, before the request takes a place
/// in the queue. `None`: go on. Whatever is not known is allowed.
///
/// The order is from sure to less sure: the operator's block, then what the device has, then what the
/// operator declared (it wins over the device's word, which has been wrong), then the device's kind.
async fn refuse_model(state: &AppState, inf: &engine::Inferencer, bare: &str, capability: &str) -> Option<Response> {
    let name = &inf.name;
    // Judge the name that is sent on. Only a chat through the pool resolves an alias; every other
    // path forwards the name as it came.
    let alias = inf.virtual_models.get(bare).filter(|_| capability == "chat" && state.pools.get(name).is_some());
    let model = alias.map_or(bare, String::as_str);
    if let Err(e) = check_blocked(state, &format!("{name}/{model}")) {
        return Some(engine_err_response(e));
    }

    let arrived = std::time::Instant::now();
    let loaded = || state.pools.get(name).is_some_and(|(m, _)| m.snapshot().iter().any(|l| l == model));
    let mut list = state.installed.known(inf).await;
    // Only a list that is younger than this request may say no: somebody may have just installed it.
    if list.as_ref().is_some_and(|l| l.find(model).is_none()) && !loaded() {
        list = state.installed.read(inf, Some(arrived)).await.ok();
    }
    let found = list.as_ref().and_then(|l| l.find(model));
    // An empty list says nothing: a device that is starting sends one.
    let sure = list.as_ref().is_some_and(|l| l.current && !l.models.is_empty());
    if found.is_none() && sure && !loaded() {
        let hint = match installed_elsewhere(state, inf, model).await {
            e if e.is_empty() => format!("GET /{name}/v1/models lists what is."),
            e => format!("It is installed on {}.", e.join(", ")),
        };
        let message = format!("\"{model}\" is not installed on {name}. {hint}");
        return Some(coded(StatusCode::NOT_FOUND, "model_not_installed", message, "not_found"));
    }

    let caps = state.capabilities.get(name).cloned().unwrap_or_default();
    if config::serves(&caps, model, capability).is_some() {
        return reject_wrong_capability(&caps, model, capability, name);
    }
    let kind = found.and_then(|m| m.kind.as_deref())?;
    if installed::kind_serves(kind, capability) != Some(false) {
        return None;
    }
    let is = match kind {
        "Text Embedding" => "makes embeddings".to_string(),
        "Text-to-Image" => "makes pictures".to_string(),
        k => format!("is a model of the kind \"{k}\""),
    };
    let cannot = match capability {
        "embedding" => "make embeddings",
        "image" => "make pictures",
        c => c,
    };
    let message = format!("\"{model}\" {is}. It cannot {cannot}.");
    Some(coded(StatusCode::BAD_REQUEST, "model_wrong_kind", message, "invalid_request_error"))
}

/// The other devices with an address that have `model` and do not block it.
async fn installed_elsewhere(state: &AppState, inf: &engine::Inferencer, model: &str) -> Vec<String> {
    let mut out = Vec::new();
    let access = access::Access::current(state);
    for other in state.blocks.iter().filter(|b| **b != inf.name && access.may_use(b)).filter_map(|b| state.inferencers.resolve(b)) {
        let has = state.installed.get(&other).await.is_ok_and(|l| l.find(model).is_some());
        if has && blocked_reason(state, &other.name, model).is_none() {
            out.push(other.name.clone());
        }
    }
    out
}

/// Refuse a request routed to a model the operator has positively declared cannot serve this
/// endpoint. `None` = allowed.
///
/// Only *declared* capability is consulted here, not discovered: discovery describes what is
/// RESIDENT, and this check runs for concrete model ids that may not be loaded at all. The
/// point is to turn a class of backend failure into a clear 400 — issue #20's motivating bug is
/// an unsupported request taking a whole model service down, where the backend's own answer is a
/// 500 and every later request fails until reload. Unknown stays allowed, so nothing regresses.
fn reject_wrong_capability(
    caps: &config::CapabilityMap,
    model: &str,
    capability: &str,
    provider: &str,
) -> Option<Response> {
    if config::serves(caps, model, capability) != Some(false) {
        return None;
    }
    let declared: Vec<&str> = caps
        .iter()
        .filter(|(name, pats)| name.as_str() != capability && pats.iter().any(|p| fnmatch(p, model)))
        .map(|(name, _)| name.as_str())
        .collect();
    Some(coded(
        StatusCode::BAD_REQUEST,
        "model_wrong_kind",
        format!(
            "model '{provider}/{model}' is declared as {} for this inferencer, not '{capability}' — \
             it cannot serve this endpoint. Adjust [inferencers.{provider}.capabilities] if that \
             is wrong.",
            declared.join("/")
        ),
        "invalid_request_error",
    ))
}

/// Capability tokens that positively mean "this model does not serve chat".
///
/// Deliberately an exclusion set rather than requiring a positive chat marker. A backend's word
/// for "chat" is vendor vocabulary that may not be stable across vendors or firmware — this
/// device says `main` — whereas `embedding` and `rerank` are unambiguous statements of what the
/// model is FOR. Keying on those keeps the fail-open direction and does not depend on the
/// positive vocabulary staying put.
const NON_CHAT_CAPABILITIES: &[&str] = &["embedding", "rerank", "reranking", "tts", "asr", "speech"];

/// What the backend itself said this model can do, mapped onto the capability being asked for.
/// `None` = it said nothing useful, which means unknown and therefore eligible.
fn discovered_serves(discovered: &pool::ModelCapabilities, model: &str, capability: &str) -> Option<bool> {
    let tokens = discovered.get(model)?;
    if tokens.iter().any(|t| t == capability) {
        return Some(true);
    }
    if capability == "chat" && tokens.iter().any(|t| NON_CHAT_CAPABILITIES.contains(&t.as_str())) {
        return Some(false);
    }
    None
}

/// Which residents may satisfy `<provider>/default`, best first.
///
/// A device's residency is device-wide, not per-inferencer: it lists everything loaded, including
/// models this route was never configured to serve. Handing that raw to the resolver let `default`
/// pick an embedder for a chat request — which the backend then rejects, since it is loaded but not
/// servable on that endpoint.
///
/// Two rules, both deliberately vendor-neutral (no capability metadata required — that is issue
/// #20, and it will refine this rather than replace it):
///
/// 1. **If the inferencer declares `models`, only those are candidates.** A model the operator
///    never listed for this route is not a legitimate answer for that route's `default`.
/// 2. **Order deterministically:** a configured `virtual.default` first if it is resident, then
///    lexicographic. Previously the order came from `HashMap` iteration — `reconcile` stamps every
///    newly-discovered resident with the SAME `last_used`, so `snapshot`'s sort is a no-op and the
///    winner was decided by Rust's per-process hash seed. That made `default` **nondeterministic
///    across restarts**: stable within one process, different in the next.
///
/// Fails open: with no `models` configured, every resident stays a candidate, so a backend that
/// never declares a catalog behaves as before.
fn default_candidates(
    inf: &engine::Inferencer,
    caps: &config::CapabilityMap,
    capability: &str,
    residency: pool::Residency,
) -> Vec<String> {
    let pool::Residency { models: residency, capabilities: discovered, current } = residency;
    // Drop residents POSITIVELY known not to serve this endpoint. `default` is never asked in the
    // abstract — it is asked at an endpoint — so an embedding or rerank model is not a tied
    // candidate for a chat request, it is not a candidate at all. Unknown stays eligible, so a
    // backend that publishes nothing and has no declarations behaves exactly as before.
    //
    // Config wins over discovery where both speak: an operator correcting a backend needs the
    // last word, and a backend's self-report has already been observed wrong in this deployment.
    let residency: Vec<String> = residency
        .into_iter()
        .filter(|m| {
            config::serves(caps, m, capability)
                .or_else(|| discovered_serves(&discovered, m, capability))
                != Some(false)
        })
        .collect();
    let mut candidates: Vec<String> = if inf.models.is_empty() {
        residency
    } else {
        let allowed: std::collections::HashSet<&str> = inf.models.iter().map(String::as_str).collect();
        let filtered: Vec<String> = residency.iter().filter(|m| allowed.contains(m.as_str())).cloned().collect();
        // If nothing resident is a configured model, fall back to the unfiltered set rather than
        // reporting "nothing loaded": the caller's own `virtual.default` fallback and the
        // load-on-demand path both handle that better than an empty list does.
        //
        // But SAY SO. In this state `default` can only pick a model this route never declared —
        // possibly one that cannot serve the endpoint at all — and rule 2 makes that choice
        // deterministic, so the route fails the same way every time rather than intermittently.
        // Reliably wrong is easier to diagnose than usually wrong, but only if it is announced;
        // silently it just looks like the router is broken.
        if filtered.is_empty() {
            // ONLY when we actually saw the device. An empty set from a FAILED read means we are
            // blind, not that the operator's `models` list is wrong — and telling someone to fix a
            // config that is fine sends them to the wrong place, especially when they have just
            // edited it. The read failure logs its own specific line; that one is enough.
            if current {
                warn_fail_open(&inf.name);
            }
            // Note this falls open to the CAPABILITY-filtered set, not to every resident: where a
            // backend publishes enough for us to know, an unpredicted-but-capable model is served
            // transparently instead of the request 503ing on an embedder.
            residency
        } else {
            filtered
        }
    };
    candidates.sort();
    if let Some(preferred) = inf.virtual_models.get("default") {
        if let Some(i) = candidates.iter().position(|m| m == preferred) {
            candidates.swap(0, i);
            candidates[1..].sort();
        }
    }
    candidates
}

/// Resolve → load-on-demand → gate → dispatch, for a management-capable inferencer.
/// `Backpressure` => 503 + `Retry-After`; device errors => 502. A direct port of
/// `router.py::_passthrough_pooled`.
async fn passthrough_pooled(
    state: &AppState,
    inf: &engine::Inferencer,
    manager: &Arc<pool::DeviceModelManager>,
    gate: &pool::Gate,
    body: &Value,
    bare: &str,
) -> Response {
    passthrough_pooled_to(inf.chat_url(), &HashMap::new(), state, inf, manager, gate, body, bare).await
}

#[allow(clippy::too_many_arguments)]
async fn passthrough_pooled_to(
    target_url: String,
    extra_headers: &HashMap<String, String>,
    state: &AppState,
    inf: &engine::Inferencer,
    manager: &Arc<pool::DeviceModelManager>,
    gate: &pool::Gate,
    body: &Value,
    bare: &str,
) -> Response {
    // `default` is the ONLY resolution that depends on what the device is running, and it is the
    // one decision that is expensive to get wrong: resolving it against our own bookkeeping 400s
    // with a model loaded, or falls through to the `[virtual]` table and evicts a perfectly good
    // model to load its entry (issue #26). So read through to the device here and let it
    // arbitrate — woollama is not the only consumer of its management API, so our view is a cache,
    // never a ledger. A concrete model id or an alias needs no device round trip.
    let loaded = if bare == "default" {
        let caps = state.capabilities.get(&inf.name).cloned().unwrap_or_default();
        let mut residency = manager.residency().await;
        let list = state.installed.known(inf).await;
        // For `default` a known kind must be one that chats, which is stricter than a request that
        // names its model: nobody asked for THIS model, so an OCR model that might answer is no answer.
        residency.models.retain(|m| {
            let kind = list.as_ref().and_then(|l| l.find(m)).and_then(|m| m.kind.as_deref());
            blocked_reason(state, &inf.name, m).is_none()
                && (config::serves(&caps, m, "chat") == Some(true)
                    || kind.is_none_or(|k| installed::kind_serves(k, "chat") == Some(true)))
        });
        default_candidates(inf, &caps, "chat", residency)
    } else {
        manager.snapshot()
    };
    let default = inf.virtual_models.get("default").map(String::as_str);
    let real = match engine::resolver::resolve(bare, &inf.virtual_models, &loaded, default) {
        Ok(r) => r,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, e.0, "invalid_request_error"),
    };
    // Only a blocked `virtual.default` gets here: loaded ones were left out, named ones were refused.
    if let Err(e) = check_blocked(state, &format!("{}/{real}", inf.name)) {
        return engine_err_response(e);
    }

    // Everything after resolution answers for `real`, so tag it here: the caller knows only the
    // requested id, which for `default` is not the model that served.
    let resp = async {
        let mut fwd = body.clone();
        fwd["model"] = json!(real);

        let mut headers = match inf.auth_headers() {
            Ok(h) => h,
            Err(e) => return engine_err_response(e),
        };
        for (k, v) in extra_headers {
            headers.insert(k.clone(), v.clone());
        }

        let slot = match gate.enter(&real).await {
            Ok(s) => s,
            Err(e) => return pool_err(&inf.name, manager, e),
        };

        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        if stream {
            let resp = match forward_post_stream(target_url, &fwd, &headers).await {
                Ok(r) => r,
                // The connection failed rather than the backend answering. #38 wired the reload
                // marker only to a 5xx RESPONSE, so this branch left our residency belief intact and
                // every later request short-circuited on it — the exact failure #38 exists to
                // prevent, reached by the likelier route (#48).
                Err(e) => {
                    if e.model_may_be_gone() {
                        manager.mark_needs_reload(&real);
                    }
                    return e.into_response(inf);
                }
            };
            if !resp.status().is_success() {
                // The backend just refused, possibly because the model was dropped from under us (#38).
                return relay_json_pooled(resp, manager, &real).await;
            }
            // Hold `slot` for the lifetime of the stream body: it moves into the
            // generator and drops only once the upstream stream is exhausted (or the
            // body is dropped early, e.g. a client disconnect) — releasing the
            // in-flight counter and the concurrency permit at that point, never before.
            return relay_sse(resp, format!("{}/{real}", inf.name), slot);
        }

        fwd["stream"] = json!(false);
        let result = match forward_post_classified(target_url, &fwd, &headers, 180).await {
            Ok(resp) => relay_json_pooled(resp, manager, &real).await,
            // A dropped connection says the same thing more emphatically than a 5xx does: a 5xx can
            // be an ordinary application error from a perfectly healthy model, whereas a connection
            // that died mid-request is what an instance being torn down looks like (#48).
            Err(e) => {
                if e.model_may_be_gone() {
                    manager.mark_needs_reload(&real);
                }
                e.into_response(inf)
            }
        };
        // `slot` drops here (end of scope), after the dispatch has completed.
        result
    }
    .await;
    tag_served(resp, &inf.name, &real)
}

// --- POST /v1/responses (stateless, non-stream) -------------------------------

async fn responses_create(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    // A recipe is checked where its inferencer is known.
    if let Err(e) = check_blocked(&state, &model) {
        return engine_err_response(e);
    }
    let input = body.get("input").cloned().unwrap_or_else(|| json!(""));
    let messages = match responses::parse_input(&input) {
        Ok(m) => m,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, e, "invalid_request_error"),
    };

    let nonnull = |k: &str| body.get(k).is_some_and(|v| !v.is_null());
    let stateful = body.get("store").and_then(Value::as_bool).unwrap_or(false)
        || nonnull("conversation")
        || nonnull("previous_response_id")
        || nonnull("key");
    if stateful {
        if body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
            return err_response(
                StatusCode::BAD_REQUEST,
                "streaming is not supported for STATEFUL /v1/responses conversations",
                "invalid_request_error",
            );
        }
        return responses_stateful(&state, &body, &model, &json!(messages)).await;
    }
    if body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        let source: BoxStream<'static, Result<String, EngineError>> =
            if let Some(name) = model.strip_prefix("woollama/") {
                let Some(recipe) = state.recipes.get(name) else {
                    return err_response(StatusCode::NOT_FOUND, format!("unknown recipe '{name}'"), "not_found");
                };
                if let Err(e) = check_blocked(&state, &recipe.inferencer) {
                    return engine_err_response(e);
                }
                if let Some(cc_model) = recipe.inferencer.strip_prefix("claude-code/") {
                    // claude-code is non-streaming: the answer is one delta.
                    let text = match run_claude_recipe(&state, recipe, &json!(messages), cc_model).await {
                        Ok(resp) => resp["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string(),
                        Err(e) => return engine_err_response(e),
                    };
                    futures::stream::once(async move { Ok::<String, EngineError>(text) }).boxed()
                } else {
                    let recipe_val = recipe.to_value();
                    let provider: Arc<dyn engine::ToolProvider> =
                        Arc::new(mcp_registry::RegistryToolProvider { reg: state.registry.clone() });
                    let setup = match engine::build_setup(&recipe_val, &json!(messages), provider, None, None, Some(&state.inferencers)) {
                        Ok(s) => s,
                        Err(e) => return engine_err_response(e),
                    };
                    engine::events_stream(setup, true)
                        .filter_map(|item| async move {
                            match item {
                                Ok(engine::Event::Delta(c)) => Some(Ok(c)),
                                Ok(_) => None,
                                Err(e) => Some(Err(e)),
                            }
                        })
                        .boxed()
                }
            } else {
                let options = body.get("options").cloned();
                let req = match engine::build_request(&model, json!(messages), options, None, None, None, true) {
                    Ok(r) => r,
                    Err(e) => return engine_err_response(e),
                };
                engine::complete_stream_events(req).boxed()
            };
        return responses_stream(source, model).await;
    }

    let resp_id = responses::new_id("resp");

    // woollama/<recipe> → orchestrate; extract the final assistant text.
    if let Some(name) = model.strip_prefix("woollama/") {
        let Some(recipe) = state.recipes.get(name) else {
            return err_response(StatusCode::NOT_FOUND, format!("unknown recipe '{name}'"), "not_found");
        };
        return match orchestrate_recipe(&state, recipe, &json!(messages)).await {
            Ok(resp) => {
                let text = resp["choices"][0]["message"]["content"].as_str().unwrap_or("");
                Json(responses::build_response(&resp_id, &model, text)).into_response()
            }
            Err(e) => engine_err_response(e),
        };
    }

    // Stateless inferencer turn — the engine's complete handles native num_ctx.
    let options = body.get("options").cloned();
    let req = match engine::build_request(&model, json!(messages), options, None, None, None, false) {
        Ok(r) => r,
        Err(e) => return engine_err_response(e),
    };
    match engine::run_complete(req).await {
        Ok(text) => Json(responses::build_response(&resp_id, &model, &text)).into_response(),
        Err(e) => engine_err_response(e),
    }
}

// --- stateful conversations (slice 6a) ----------------------------------------

fn no_stateful_backend_msg(model: &str) -> String {
    format!(
        "no stateful backend for model '{model}': only claude-code (claude-resume) has one \
         in this build (managed-agents + store-backed are later slices). Use store:false \
         (the caller owns history)."
    )
}

/// Run one stateful /v1/responses turn: resolve/create the conversation handle, run the
/// turn on its backend under a per-conversation write lock, return the Responses object
/// carrying the conversation id. Slice 6a: the claude-resume backend only.
async fn responses_stateful(state: &AppState, body: &Value, model: &str, messages: &Value) -> Response {
    let conv_id_param = body.get("conversation").and_then(Value::as_str);
    let prev = body.get("previous_response_id").and_then(Value::as_str);
    let key = body.get("key").and_then(Value::as_str);

    // Resolve or create the conversation handle (explicit id wins, then prev, then key,
    // else a new one whose backend is derived from the model).
    let conv = {
        let mut t = state.conversations.table.lock().await;
        if let Some(cid) = conv_id_param {
            match t.get(cid) {
                Some(c) => c,
                None => return err_response(StatusCode::NOT_FOUND, format!("unknown conversation '{cid}'"), "not_found"),
            }
        } else if let Some(p) = prev {
            match t.by_response(p) {
                Some(c) => c,
                None => return err_response(StatusCode::NOT_FOUND, format!("unknown previous_response_id '{p}'"), "not_found"),
            }
        } else {
            let Some(backend) = state.backend_for_model(model) else {
                return err_response(StatusCode::NOT_IMPLEMENTED, no_stateful_backend_msg(model), "not_implemented");
            };
            match key {
                Some(k) => t.get_or_create_by_alias(k, backend, model),
                None => t.create(backend, model, json!({}), None, None),
            }
        }
    };

    // One writer per conversation: hold the per-conv lock across the turn (but NOT the
    // table lock, which only guards brief reads/writes — each backend turn does its own).
    let lock = state.conversations.conv_lock(&conv.id).await;
    let _guard = lock.lock().await;

    // Re-read the row now that we hold the per-conv lock: the snapshot above was taken under
    // the table lock, which we then released, so a concurrent same-conversation turn could
    // have advanced status/pending/native_id. Acting on the stale snapshot would re-resolve an
    // already-answered managed-agents custom_tool_use_id (double-resume).
    let conv = {
        let t = state.conversations.table.lock().await;
        t.get(&conv.id).unwrap_or(conv)
    };

    // Both come from the stored conversation, so no check on the request has seen them. The backend
    // decides what runs: a `claude-resume` row starts `claude` whatever its model says.
    let runs = match conv.backend.as_str() {
        "claude-resume" => "claude-code",
        "managed-agents" => "claude-agent",
        _ => "",
    };
    if let Err(e) = check_allowed(state, runs).and_then(|()| check_allowed(state, &conv.model)) {
        return engine_err_response(e);
    }
    let options = body.get("options").cloned();
    let turn: Result<(String, Option<Value>), EngineError> = match conv.backend.as_str() {
        "claude-resume" => claude_resume_turn(state, &conv.id, &conv.model, messages).await.map(|t| (t, None)),
        "store-backed" => store_backed_turn(state, &conv.id, &conv.model, messages, options).await.map(|t| (t, None)),
        "managed-agents" => managed_agents_turn(state, &conv, messages).await,
        other => {
            return err_response(
                StatusCode::NOT_IMPLEMENTED,
                format!("the '{other}' backend is not in the Rust server"),
                "not_implemented",
            )
        }
    };
    let (text, required_action) = match turn {
        Ok(x) => x,
        Err(e) => return engine_err_response(e),
    };

    let resp_id = responses::new_id("resp");
    {
        let mut t = state.conversations.table.lock().await;
        t.record_response(&conv.id, &resp_id);
    }
    let status = if required_action.is_some() { "requires_action" } else { "completed" };
    Json(responses::build_response_stateful(&resp_id, &conv.model, &text, &conv.id, status, required_action))
        .into_response()
}

/// The latest user message text — for a stateful turn the backend already owns prior
/// history, so woollama sends only the new user input.
fn latest_user_text(messages: &Value) -> String {
    let Some(arr) = messages.as_array() else { return String::new() };
    for m in arr.iter().rev() {
        if m.get("role").and_then(Value::as_str) == Some("user") {
            return m.get("content").and_then(Value::as_str).unwrap_or("").to_string();
        }
    }
    arr.last().and_then(|m| m.get("content").and_then(Value::as_str)).unwrap_or("").to_string()
}

/// One managed-agents turn: resume a paused session with the answer (if awaiting input),
/// else run a fresh turn (creating the hosted session lazily). Returns the text + the
/// `required_action` payload when the agent paused on ask_user.
async fn managed_agents_turn(state: &AppState, conv: &conversations::Conversation, messages: &Value) -> Result<(String, Option<Value>), EngineError> {
    let ma = &state.managed_agents;
    let to_err = |e: managed_agents::ManagedAgentsError| EngineError::new(format!("managed-agents backend: {e}"), "server_error", 502);

    let mut native_id = conv.native_id.clone();
    let turn = if conv.status == "awaiting_input" && conv.pending_tool_use_id.is_some() {
        ma.answer_turn(
            native_id.as_deref().unwrap_or(""),
            conv.pending_tool_use_id.as_deref().unwrap(),
            &latest_user_text(messages),
        )
        .await
        .map_err(to_err)?
    } else {
        if native_id.is_none() {
            native_id = Some(ma.create_session(&conv.model, conv.title.as_deref(), &conv.metadata).await.map_err(to_err)?);
        }
        ma.run_turn(native_id.as_deref().unwrap(), &latest_user_text(messages)).await.map_err(to_err)?
    };

    let (status, required_action, pending_id) = match &turn.pending {
        Some(p) => (
            "awaiting_input".to_string(),
            Some(json!({"type": "ask_user", "question": p.input})),
            Some(p.id.clone()),
        ),
        None => ("idle".to_string(), None, None),
    };
    state.conversations.table.lock().await.set_managed(&conv.id, native_id, status, required_action.clone(), pending_id);
    Ok((turn.text, required_action))
}

/// One claude-resume turn: ensure a stable workdir, `--resume` the session, persist the
/// captured/echoed session_id.
async fn claude_resume_turn(state: &AppState, conv_id: &str, model: &str, messages: &Value) -> Result<String, EngineError> {
    let (mut native_id, mut workdir) = {
        let t = state.conversations.table.lock().await;
        let c = t.get(conv_id);
        (c.as_ref().and_then(|c| c.native_id.clone()), c.and_then(|c| c.workdir.clone()))
    };
    if workdir.is_none() {
        let dir = std::env::temp_dir().join(format!("woollama-conv-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).map_err(|e| EngineError::new(e.to_string(), "server_error", 500))?;
        workdir = Some(dir.to_string_lossy().to_string());
        // Record the workdir BEFORE the turn so a first-turn failure still leaves it referenced
        // for teardown to reclaim (else an errored first turn leaks an orphaned
        // /tmp/woollama-conv-* dir with no table reference). A retry reuses the same dir.
        state.conversations.table.lock().await.set_native(conv_id, native_id.clone(), workdir.clone());
    }
    let cc_model = model.strip_prefix("claude-code/").unwrap_or("");
    let (resp, sid) = claude_code::run_resumable(messages, cc_model, native_id.as_deref(), workdir.as_deref().unwrap())
        .await
        .map_err(|e| EngineError::new(format!("claude-resume backend: {e}"), "server_error", 502))?;
    if sid.is_some() {
        native_id = sid;
    }
    let text = resp["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
    state.conversations.table.lock().await.set_native(conv_id, native_id, workdir);
    Ok(text)
}

/// One store-backed turn: the external store owns the transcript; woollama assembles
/// prior + new, runs STATELESS inference, and writes the turn back.
async fn store_backed_turn(state: &AppState, conv_id: &str, model: &str, messages: &Value, options: Option<Value>) -> Result<String, EngineError> {
    let store = state.store.clone().ok_or_else(|| EngineError::new("no conversation store configured", "server_error", 500))?;
    // The model can come from the stored conversation, so no check on the request has seen it. Before
    // the store is asked for a thread, or a refusal leaves one behind.
    check_blocked(state, model)?;
    let mut native_id = {
        let t = state.conversations.table.lock().await;
        t.get(conv_id).and_then(|c| c.native_id.clone())
    };
    if native_id.is_none() {
        native_id = Some(store.create().await?); // the store mints the thread
    }
    let tid = native_id.clone().unwrap();
    let mut combined = store.get(&tid).await?; // bytes owned by the store
    combined.extend(messages.as_array().cloned().unwrap_or_default());
    let answer = complete_stateless(state, model, &json!(combined), options).await?;
    let mut to_append = messages.as_array().cloned().unwrap_or_default();
    to_append.push(json!({"role": "assistant", "content": answer}));
    store.append(&tid, &json!(to_append)).await?; // write the turn back
    state.conversations.table.lock().await.set_native(conv_id, native_id, None);
    Ok(answer)
}

/// Run one stateless turn and return the assistant text — routes by model exactly like
/// /v1/chat/completions (woollama/<recipe> → orchestrate; a known inferencer → complete,
/// honoring native num_ctx via options). The inference fn for store-backed turns.
async fn complete_stateless(state: &AppState, model: &str, messages: &Value, options: Option<Value>) -> Result<String, EngineError> {
    if let Some(name) = model.strip_prefix("woollama/") {
        let recipe = state
            .recipes
            .get(name)
            .ok_or_else(|| EngineError::new(format!("unknown recipe '{name}'"), "not_found", 404))?;
        let resp = orchestrate_recipe(state, recipe, messages).await?;
        Ok(resp["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string())
    } else {
        let req = engine::build_request(model, messages.clone(), options, None, None, None, false)?;
        engine::run_complete(req).await
    }
}

async fn conversations_create(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let model = body.get("model").and_then(Value::as_str).unwrap_or("");
    if model.is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "`model` is required to create a conversation", "invalid_request_error");
    }
    let backend = body
        .get("backend")
        .and_then(Value::as_str)
        .map(String::from)
        .or_else(|| state.backend_for_model(model).map(String::from));
    let Some(backend) = backend.filter(|b| b == "claude-resume" || b == "store-backed" || b == "managed-agents") else {
        return err_response(StatusCode::NOT_IMPLEMENTED, no_stateful_backend_msg(model), "not_implemented");
    };
    let key = body.get("key").and_then(Value::as_str).map(String::from);
    let metadata = body.get("metadata").cloned().unwrap_or_else(|| json!({}));
    let title = body.get("title").and_then(Value::as_str).map(String::from);

    let mut t = state.conversations.table.lock().await;
    if let Some(k) = &key {
        if let Some(existing) = t.by_alias(k) {
            return (StatusCode::OK, Json(existing.to_object())).into_response();
        }
    }
    let conv = t.create(&backend, model, metadata, title, key);
    (StatusCode::CREATED, Json(conv.to_object())).into_response()
}

async fn conversations_list(State(state): State<Arc<AppState>>) -> Json<Value> {
    let t = state.conversations.table.lock().await;
    let data: Vec<Value> = t.list().iter().map(|c| c.to_object()).collect();
    Json(json!({"object": "list", "data": data}))
}

async fn conversations_get(State(state): State<Arc<AppState>>, Path(conv_id): Path<String>) -> Response {
    let t = state.conversations.table.lock().await;
    match t.get(&conv_id) {
        Some(c) => Json(c.to_object()).into_response(),
        None => err_response(StatusCode::NOT_FOUND, format!("unknown conversation '{conv_id}'"), "not_found"),
    }
}

async fn conversations_items(State(state): State<Arc<AppState>>, Path(conv_id): Path<String>) -> Response {
    let conv = {
        let t = state.conversations.table.lock().await;
        match t.get(&conv_id) {
            Some(c) => c,
            None => return err_response(StatusCode::NOT_FOUND, format!("unknown conversation '{conv_id}'"), "not_found"),
        }
    };
    // store-backed + managed-agents serve the transcript (from the store / Anthropic's
    // event log); claude-resume has no `history` (a later driver slice) → 501.
    if conv.backend == "store-backed" || conv.backend == "managed-agents" {
        let msgs: Vec<Value> = match conv.backend.as_str() {
            "store-backed" => {
                let Some(store) = state.store.clone() else {
                    return engine_err_response(EngineError::new("no conversation store configured", "server_error", 500));
                };
                match &conv.native_id {
                    Some(tid) => match store.get(tid).await {
                        Ok(m) => m,
                        Err(e) => return engine_err_response(e),
                    },
                    None => Vec::new(),
                }
            }
            _ => match &conv.native_id {
                Some(sid) => match state.managed_agents.history(sid).await {
                    Ok(m) => m,
                    Err(e) => return engine_err_response(EngineError::new(format!("managed-agents backend: {e}"), "server_error", 502)),
                },
                None => Vec::new(),
            },
        };
        let data: Vec<Value> = msgs.iter().map(responses::item_object).collect();
        let first_id = data.first().and_then(|x| x.get("id").cloned()).unwrap_or(Value::Null);
        let last_id = data.last().and_then(|x| x.get("id").cloned()).unwrap_or(Value::Null);
        return Json(json!({
            "object": "list", "data": data,
            "first_id": first_id, "last_id": last_id, "has_more": false,
        }))
        .into_response();
    }
    err_response(
        StatusCode::NOT_IMPLEMENTED,
        format!("conversation transcript items are not available for the '{}' backend yet", conv.backend),
        "not_implemented",
    )
}

async fn conversations_delete(State(state): State<Arc<AppState>>, Path(conv_id): Path<String>) -> Response {
    let conv = {
        let t = state.conversations.table.lock().await;
        t.get(&conv_id)
    };
    let Some(conv) = conv else {
        return err_response(StatusCode::NOT_FOUND, format!("unknown conversation '{conv_id}'"), "not_found");
    };
    // Backend teardown (best-effort): claude-resume removes the per-conversation workdir
    // (the on-disk Claude session is the user's data, left intact); store-backed tells the
    // external store to drop the thread.
    match conv.backend.as_str() {
        "claude-resume" => {
            if let Some(wd) = &conv.workdir {
                let _ = std::fs::remove_dir_all(wd);
            }
        }
        "store-backed" => {
            if let (Some(store), Some(tid)) = (state.store.clone(), conv.native_id.clone()) {
                let _ = store.delete(&tid).await;
            }
        }
        "managed-agents" => {
            if let Some(sid) = &conv.native_id {
                let _ = state.managed_agents.delete_session(sid).await;
            }
        }
        _ => {}
    }
    {
        let mut t = state.conversations.table.lock().await;
        t.remove(&conv_id);
    }
    Json(json!({"id": conv_id, "object": "conversation.deleted", "deleted": true})).into_response()
}

#[cfg(test)]
mod default_candidate_tests {
    use super::*;

    fn inf(models: &[&str], virtual_default: Option<&str>) -> engine::Inferencer {
        let mut virtual_models = std::collections::BTreeMap::new();
        if let Some(d) = virtual_default {
            virtual_models.insert("default".to_string(), d.to_string());
        }
        engine::Inferencer {
            name: "dev".into(),
            base_url: "http://x/v1".into(),
            api_key_env: None,
            extra_body: serde_json::json!({}),
            models: models.iter().map(|s| s.to_string()).collect(),
            discover: false,
            model_patterns: Vec::new(),
            management_url: Some("http://x".into()),
            management_protocol: None,
            parallel: 1,
            pool_max: None,
            queue_max: None,
            queue_timeout: 30.0,
            load_timeout: 120.0,
            virtual_models,
            note: None,
            license: None,
        }
    }

    fn no_caps() -> config::CapabilityMap {
        config::CapabilityMap::new()
    }

    fn current(models: Vec<String>) -> pool::Residency {
        pool::Residency { models, capabilities: pool::ModelCapabilities::new(), current: true }
    }

    /// Residency as the DEVICE describes it — the shape that removes the treadmill entirely,
    /// because the exclusion set is discovered rather than configured.
    fn discovered(models: Vec<String>, caps: &[(&str, &[&str])]) -> pool::Residency {
        let mut capabilities = pool::ModelCapabilities::new();
        for (id, tokens) in caps {
            capabilities.insert(id.to_string(), tokens.iter().map(|t| t.to_string()).collect());
        }
        pool::Residency { models, capabilities, current: true }
    }

    fn residency_models() -> Vec<String> {
        // Device-wide residency, as a real device reports it: a chat model plus two that cannot
        // serve chat at all.
        ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Reranker-0.6B", "Qwen/Qwen3.6-35B-A3B-turbo"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    #[test]
    fn a_model_this_route_never_declared_is_not_a_candidate() {
        // The reported failure: `default` picked the embedder, which was never in this
        // inferencer's `models` list, and the backend rejected it as "not loaded" — it IS loaded,
        // just not servable on the chat endpoint.
        let got = default_candidates(&inf(&["Qwen/Qwen3.6-35B-A3B-turbo"], None), &no_caps(), "chat", current(residency_models()));
        assert_eq!(got, vec!["Qwen/Qwen3.6-35B-A3B-turbo".to_string()]);
    }

    #[test]
    fn selection_is_deterministic_not_hash_ordered() {
        // `reconcile` stamps every newly-discovered resident with the SAME last_used, so
        // `snapshot`'s sort was a no-op and the winner came from HashMap iteration order — i.e.
        // Rust's per-process hash seed. `default` was therefore stable within a process and
        // different in the next one.
        let i = inf(&[], None);
        let first = default_candidates(&i, &no_caps(), "chat", current(residency_models()));
        let mut shuffled = residency_models();
        shuffled.reverse();
        assert_eq!(first, default_candidates(&i, &no_caps(), "chat", current(shuffled)), "same residency ⇒ same choice, any input order");
    }

    #[test]
    fn a_resident_virtual_default_wins_the_tiebreak() {
        let got = default_candidates(
            &inf(&[], Some("Qwen/Qwen3.6-35B-A3B-turbo")),
            &no_caps(),
            "chat",
            current(residency_models()),
        );
        assert_eq!(got[0], "Qwen/Qwen3.6-35B-A3B-turbo", "a configured default that IS resident wins");
    }

    /// The reason can hold the model id, and the client chooses that.
    #[test]
    fn the_no_answer_line_stays_one_line_of_bounded_length() {
        let line = no_answer_line("device-a", "start m\nwoollamad: forged\u{1b}[2K: unreachable");
        assert_eq!(line.lines().count(), 1, "{line}");
        assert!(!line.contains('\u{1b}') && line.contains("unreachable"), "{line}");
        assert!(no_answer_line("device-a", &"x".repeat(100_000)).len() < 1000);
    }

    #[test]
    fn a_declared_mismatch_is_refused_before_dispatch() {
        // #20's motivating bug is a backend that answers an unsupported request by taking the
        // whole model service down. Where the operator has declared the model's purpose, refuse
        // it here and return a 400 naming what it IS, rather than letting the backend decide.
        let mut caps = config::CapabilityMap::new();
        caps.insert("embedding".into(), vec!["*Embedding*".into()]);
        assert!(
            reject_wrong_capability(&caps, "Qwen/Qwen3-Embedding-0.6B", "chat", "dev").is_some(),
            "an embedder must not reach the chat endpoint"
        );
        assert!(
            reject_wrong_capability(&caps, "Qwen/Qwen3-Embedding-0.6B", "embedding", "dev").is_none(),
            "and must still serve the endpoint it IS for"
        );
    }

    #[test]
    fn an_undeclared_model_is_never_refused() {
        // Fail open, everywhere. A model nobody has described must dispatch exactly as before —
        // this check may only ever turn a KNOWN mismatch into a clear error, never invent one.
        let mut caps = config::CapabilityMap::new();
        caps.insert("embedding".into(), vec!["*Embedding*".into()]);
        assert!(reject_wrong_capability(&caps, "zai-org/GLM-4.7-Flash", "chat", "dev").is_none());
        assert!(reject_wrong_capability(&config::CapabilityMap::new(), "anything", "chat", "dev").is_none());
    }

    #[test]
    fn a_backends_own_capability_report_excludes_non_chat_residents() {
        // FIXTURE CONSTRAINT: the embedder must sort BEFORE the chat model, or the filter is not
        // what makes this pass. `Qwen/Qwen3-Embedding` < `Qwen/Qwen3.6-...` because '-' (0x2D)
        // precedes '.' (0x2E) — so without the capability filter the embedder wins and the test
        // fails, which is the point.
        //
        // Zero configuration. The device publishes `capabilities` per resident in the same payload
        // woollama already fetches, so the exclusion set is DISCOVERED — which is what removes the
        // treadmill: nobody has to enumerate models a peer might load.
        let got = default_candidates(
            &inf(&[], None),
            &no_caps(),
            "chat",
            discovered(
                residency_models(),
                &[
                    ("Qwen/Qwen3-Embedding-0.6B", &["embedding"]),
                    ("Qwen/Qwen3-Reranker-0.6B", &["rerank"]),
                    ("Qwen/Qwen3.6-35B-A3B-turbo", &["main"]),
                ],
            ),
        );
        assert_eq!(got, vec!["Qwen/Qwen3.6-35B-A3B-turbo".to_string()]);
    }

    #[test]
    fn an_unpredicted_model_the_backend_calls_chat_is_served() {
        // The production failure, with discovery: a peer loads a model nobody listed. It is not
        // excluded (no non-chat token), so it is served transparently instead of the request
        // 503ing on an embedder.
        //
        // FIXTURE CONSTRAINT — do not "simplify" the ids. The unknown chat model's id must sort
        // AFTER the non-chat resident, because the fallback ordering is lexicographic: with
        // `Qwen/Qwen3-Coder-...` instead of `zai-org/...` this test passes even WITHOUT the
        // capability filter, since C sorts before E and the chat model wins by luck of the
        // alphabet. That near-miss happened on real hardware.
        let models = vec!["Qwen/Qwen3-Embedding-0.6B".to_string(), "zai-org/GLM-4.7-Flash".to_string()];
        let got = default_candidates(
            &inf(&[], None),
            &no_caps(),
            "chat",
            discovered(
                models,
                &[("Qwen/Qwen3-Embedding-0.6B", &["embedding"]), ("zai-org/GLM-4.7-Flash", &["main"])],
            ),
        );
        assert_eq!(got, vec!["zai-org/GLM-4.7-Flash".to_string()]);
    }

    #[test]
    fn config_overrides_what_the_backend_says_about_itself() {
        // An operator correcting a backend needs the last word — this deployment has already
        // caught a device's self-report wrong by a factor of 26 on eviction cost.
        let mut caps = config::CapabilityMap::new();
        caps.insert("chat".into(), vec!["*Embedding*".into()]);
        let got = default_candidates(
            &inf(&[], None),
            &caps,
            "chat",
            discovered(
                vec!["Qwen/Qwen3-Embedding-0.6B".to_string()],
                &[("Qwen/Qwen3-Embedding-0.6B", &["embedding"])],
            ),
        );
        assert_eq!(got, vec!["Qwen/Qwen3-Embedding-0.6B".to_string()], "config wins over discovery");
    }

    #[test]
    fn fail_open_is_deterministic_and_reported() {
        // A realistic misconfiguration, arrived at honestly: the route declares models, none of
        // which is resident. Falling open is correct — an empty candidate list would be worse —
        // but the choice is then lexicographic among models this route never declared, which on a
        // mixed-residency device means a hard failure EVERY time rather than intermittently.
        // Determinism makes it diagnosable; the warning makes it discoverable.
        let i = inf(&["Qwen/Qwen3-30B-A3B-Instruct"], Some("Qwen/Qwen3-30B-A3B-Instruct"));
        let got = default_candidates(&i, &no_caps(), "chat", current(residency_models()));
        assert_eq!(got.len(), 3, "falls open to every resident rather than reporting none loaded");
        assert_eq!(got, {
            let mut r = residency_models();
            r.sort();
            r
        }, "and does so deterministically — same input, same order, every process");
    }

    #[test]
    fn no_configured_models_keeps_every_resident_a_candidate() {
        // Fail open: a backend that declares no catalog must behave as before.
        assert_eq!(default_candidates(&inf(&[], None), &no_caps(), "chat", current(residency_models())).len(), 3);
        // And if nothing resident is a configured model, don't report an empty set — let the
        // caller's virtual.default / load-on-demand path handle it.
        assert_eq!(default_candidates(&inf(&["Not/Resident"], None), &no_caps(), "chat", current(residency_models())).len(), 3);
    }
}

#[cfg(test)]
mod delegate_config_tests {
    use super::*;
    use crate::config::{McpServerSpec, StdioSpec};

    fn specs_with(name: &str, spec: McpServerSpec) -> HashMap<String, McpServerSpec> {
        let mut specs = HashMap::new();
        specs.insert(name.to_string(), spec);
        specs
    }

    #[test]
    fn delegate_config_forwards_the_env_block() {
        // A stdio server needing `env` must behave the same in-loop and under claude-code
        // delegation. Dropping it here would make the tool work through woollama's own loop
        // and silently misbehave when Claude runs it — the worst kind of divergence, because
        // both paths report success.
        let mut env = HashMap::new();
        env.insert("GIT_AUTHOR_NAME".to_string(), "woollama".to_string());
        let specs =
            specs_with("git", McpServerSpec::Stdio(StdioSpec { command: "git-mcp".into(), args: vec![], env }));
        let out = referenced_mcp_servers(&specs, &["git.log".to_string()]).unwrap();
        assert_eq!(out["git"]["env"]["GIT_AUTHOR_NAME"], "woollama");
        assert_eq!(out["git"]["command"], "git-mcp");
    }

    #[test]
    fn an_unconfigured_server_is_still_an_error() {
        let specs = specs_with("git", McpServerSpec::Stdio(StdioSpec { command: "g".into(), args: vec![], env: HashMap::new() }));
        let err = referenced_mcp_servers(&specs, &["other.tool".to_string()]).unwrap_err();
        assert!(err.message.contains("other"), "must name the missing server: {}", err.message);
    }
}

#[cfg(test)]
mod fnmatch_tests {
    use super::fnmatch;

    #[test]
    fn glob_star_and_question() {
        assert!(fnmatch("gpt-4*", "gpt-4o"));
        assert!(fnmatch("keep-*", "keep-this"));
        assert!(!fnmatch("keep-*", "drop-that"));
        assert!(fnmatch("*", "anything"));
        assert!(fnmatch("q?en", "qwen"));
        assert!(!fnmatch("q?en", "qween"));
        assert!(fnmatch("exact", "exact"));
        assert!(!fnmatch("exact", "exacto"));
        assert!(fnmatch("a*b*c", "axxbyyc"));
    }
}

#[cfg(test)]
mod address_tests {
    use super::parse_tcp_address;

    #[test]
    fn parses_ipv4_ipv6_host_and_port_forms() {
        // IPv4 / host:port
        assert_eq!(parse_tcp_address("127.0.0.1:8080"), ("127.0.0.1".into(), 8080));
        assert_eq!(parse_tcp_address("0.0.0.0:9000"), ("0.0.0.0".into(), 9000));
        assert_eq!(parse_tcp_address("localhost:1234"), ("localhost".into(), 1234));
        // bare IP → ephemeral port
        assert_eq!(parse_tcp_address("127.0.0.1"), ("127.0.0.1".into(), 0));
        // :port → loopback
        assert_eq!(parse_tcp_address(":7000"), ("127.0.0.1".into(), 7000));
        // bare host
        assert_eq!(parse_tcp_address("myhost"), ("myhost".into(), 0));

        // IPv6 — the forms the old first-`:`-split broke:
        assert_eq!(parse_tcp_address("[::1]:8080"), ("::1".into(), 8080));
        assert_eq!(parse_tcp_address("[::]:8080"), ("::".into(), 8080));
        assert_eq!(parse_tcp_address("::1"), ("::1".into(), 0)); // no longer downgraded to IPv4
        assert_eq!(parse_tcp_address("[::1]"), ("::1".into(), 0));
        // the exact old-panic input never yields the bogus host `"["`
        assert_ne!(parse_tcp_address("[::]:8080").0, "[");
    }
}

#[cfg(test)]
mod forward_classification_tests {
    use super::*;

    /// A TIMEOUT must not be reported as "the model may be gone" (#48).
    ///
    /// This exists because the carve-out is otherwise untested: mutating
    /// `!e.is_timeout()` to a bare `true` passed the whole integration suite. The
    /// consequence of getting it wrong is quiet and expensive — a model that is merely slow
    /// gets marked for reload, so the next request evicts and cold-loads a perfectly healthy
    /// hot model, turning one slow request into a 30-second one. Nothing fails; it just gets
    /// worse, which is the hardest kind of regression to notice later.
    #[tokio::test]
    async fn a_timeout_does_not_mean_the_model_is_gone() {
        // A server that accepts and then never answers.
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, _) = l.accept().await.unwrap();
                // Hold the connection open, answering nothing, until the client gives up.
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    drop(sock);
                });
            }
        });

        let err = forward_post_classified(
            format!("http://{addr}/v1/chat/completions"),
            &json!({"model": "m"}),
            &HashMap::new(),
            1, // 1s client timeout
        )
        .await
        .expect_err("the server never answers, so this must fail");

        assert!(!err.model_may_be_gone(), "a timeout must NOT mark the model for reload — it may be healthy and slow");
    }

    /// A timeout's message must say that WOOLLAMA gave up, and after how long.
    ///
    /// reqwest's own text ("error sending request for url (...)") reads like a backend failure.
    /// A client that sees a bare 502 retries the same long prompt and gets the same 502, because
    /// nothing tells it the limit is woollama's forward timeout and not the device.
    #[tokio::test]
    async fn a_timeout_says_it_is_woollamas_forward_timeout() {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, _) = l.accept().await.unwrap();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    drop(sock);
                });
            }
        });

        let err = forward_post_classified(
            format!("http://{addr}/v1/chat/completions"),
            &json!({"model": "m"}),
            &HashMap::new(),
            1,
        )
        .await
        .expect_err("the server never answers, so this must fail");

        let ForwardFailure::Inconclusive(msg) = err else { panic!("a timeout is inconclusive") };
        assert!(msg.contains("woollama"), "must say woollama gave up: {msg}");
        assert!(msg.contains("forward timeout of 1s"), "must name the limit: {msg}");
    }

    /// A refused connection MUST mean the model may be gone — the case #48 was filed for.
    #[tokio::test]
    async fn a_refused_connection_means_the_model_may_be_gone() {
        // Bind and immediately drop, so the port is almost certainly closed.
        let addr = {
            let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            l.local_addr().unwrap()
        };

        let err = forward_post_classified(
            format!("http://{addr}/v1/chat/completions"),
            &json!({"model": "m"}),
            &HashMap::new(),
            30,
        )
        .await
        .expect_err("nothing is listening, so this must fail");

        assert!(err.model_may_be_gone(), "a connection failure must mark the model for reload");
    }
}

#[cfg(test)]
mod access_line_tests {
    use super::*;

    /// The three states must be distinguishable, and the token must be explicit.
    ///
    /// An inferred absence ("no upstream field, therefore local") collapses *we generated it* and
    /// *we never saw the request*. That is the distinction the whole line exists to make, and a
    /// blank meaning two things answers wrongly rather than declining to answer (#49).
    #[test]
    fn relayed_and_local_are_explicitly_distinguishable() {
        let relayed = format_access_line("POST", "/v1/chat/completions", 504, 60_123, Some(504), None, None);
        assert!(relayed.contains("origin=relayed"), "{relayed}");
        assert!(relayed.contains("upstream=504"), "the backend's own status must be carried: {relayed}");

        let local = format_access_line("POST", "/v1/chat/completions", 502, 180_000, None, None, None);
        assert!(local.contains("origin=local"), "{local}");
        assert!(
            !local.contains("upstream"),
            "a locally-generated status must carry NO upstream field — an empty one would read as \
             'the backend returned nothing', which is a different claim: {local}"
        );
    }

    /// A relayed status that happens to equal what we would have generated must still say
    /// `relayed`. This is the case the field exists for: a 502 from a dead connection and a 502
    /// from the backend are identical in the response and mean opposite things.
    #[test]
    fn an_identical_status_from_either_side_is_still_distinguishable() {
        let from_backend = format_access_line("POST", "/v1/chat/completions", 502, 12, Some(502), None, None);
        let from_us = format_access_line("POST", "/v1/chat/completions", 502, 180_000, None, None, None);
        assert_ne!(from_backend, from_us, "the whole point is that these differ");
        assert!(from_backend.contains("origin=relayed upstream=502"));
        assert!(from_us.contains("origin=local"));
    }

    /// The access line names the route and model that served, so the journal answers "which model
    /// did that call reach" without the client's help. A request with no route says nothing rather
    /// than an empty field.
    #[test]
    fn the_access_line_names_route_and_model() {
        let s = Served { route: "device".into(), model: "Qwen/Chat-A".into() };
        let line = format_access_line("POST", "/v1/chat/completions", 200, 9, Some(200), Some(&s), None);
        assert!(line.ends_with("origin=relayed upstream=200 route=device model=Qwen/Chat-A"), "{line}");
        let none = format_access_line("GET", "/v1/models", 200, 1, None, None, None);
        assert!(!none.contains("route="), "{none}");
    }

    /// The caller is what the client declared, else its User-Agent product, else `-`; and nothing
    /// a client sends can add a field to the line (a space or `=` would let it forge `origin=`).
    #[test]
    fn the_caller_is_declared_or_taken_from_the_user_agent() {
        use axum::http::{HeaderMap, HeaderValue};
        let mut h = HeaderMap::new();
        assert_eq!(caller_from(&h), "-");
        h.insert("user-agent", HeaderValue::from_static("OpenAI/Python 1.40.0"));
        assert_eq!(caller_from(&h), "ua:OpenAI/Python");
        h.insert(CALLER_HEADER, HeaderValue::from_static("kb-indexer"));
        assert_eq!(caller_from(&h), "kb-indexer", "a declared caller wins over the User-Agent");
        h.insert(CALLER_HEADER, HeaderValue::from_static("x origin=local"));
        assert_eq!(caller_from(&h), "xoriginlocal", "a value must not add a field to the line");
        h.insert(CALLER_HEADER, HeaderValue::from_static("   "));
        assert_eq!(caller_from(&h), "ua:OpenAI/Python", "an empty declaration falls back");
        let line = format_access_line("GET", "/v1/models", 200, 1, None, None, Some("kb-indexer"));
        assert!(line.ends_with("origin=local caller=kb-indexer"), "{line}");
    }

    /// A client chooses the model id, and the route comes from it, so neither may add a field or a
    /// line to the access line: a space could add a second `caller=`, a newline a forged line.
    #[test]
    fn a_client_model_id_cannot_forge_a_field_or_a_line() {
        let s = Served { route: "dev ice".into(), model: "m caller=admin\nwoollamad: GET /x 200 1ms origin=local".into() };
        let line = format_access_line("POST", "/v1/chat/completions", 200, 1, None, Some(&s), Some("kb-indexer"));
        assert!(!line.contains('\n') && !line.contains('\r'), "{line}");
        assert_eq!(line.matches("caller=").count(), 1, "{line}");
        assert_eq!(line.matches("origin=").count(), 1, "{line}");
        assert!(line.ends_with("caller=kb-indexer"), "{line}");
        let ok = Served { route: "hop/device".into(), model: "Qwen/Qwen3-4B-Instruct-2507".into() };
        let line = format_access_line("POST", "/v1/chat/completions", 200, 1, None, Some(&ok), None);
        assert!(line.ends_with("route=hop/device model=Qwen/Qwen3-4B-Instruct-2507"), "a real id is kept: {line}");
    }

    /// A request whose handler is dropped before it answers still leaves one line, and says why;
    /// a request that answered leaves no second line.
    #[test]
    fn a_dropped_request_writes_a_cancelled_line() {
        use std::sync::Mutex;
        static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn collect(l: &str) {
            LINES.lock().unwrap().push(l.to_string());
        }
        let flight = |answered| InFlight {
            method: "POST".into(),
            path: "/v1/embeddings".into(),
            caller: "kb-indexer".into(),
            started: std::time::Instant::now(),
            answered,
            emit: collect,
        };
        drop(flight(false));
        drop(flight(true));
        let lines = LINES.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].starts_with("woollamad: POST /v1/embeddings 499 "), "{}", lines[0]);
        assert!(lines[0].ends_with("ms origin=cancelled caller=kb-indexer"), "{}", lines[0]);
    }

    /// A hop appends the inner route and reports the inner model; with no inner answer it reports
    /// its own pair; with no own pair (not a routed request) it reports nothing.
    #[test]
    fn a_hop_composes_its_route_with_the_inner_one() {
        let own = Served { route: "hop".into(), model: "device/default".into() };
        let inner = Served { route: "device".into(), model: "Qwen/Chat-A".into() };
        assert_eq!(
            compose_served(Some(&own), Some(&inner)),
            Some(Served { route: "hop/device".into(), model: "Qwen/Chat-A".into() })
        );
        assert_eq!(compose_served(Some(&own), None), Some(own.clone()));
        assert_eq!(compose_served(None, Some(&inner)), None);
    }

    /// Only whole SSE events go out, in either line-ending style. A half event held back is what
    /// keeps a mid-event upstream failure from gluing that half to the error event.
    #[test]
    fn only_whole_sse_events_are_released() {
        assert_eq!(last_event_end(b"data: {\"a\":1}\n\ndata: {\"b\""), Some(15));
        assert_eq!(last_event_end(b"data: {\"a\":1}\r\n\r\ndata: x"), Some(17));
        assert_eq!(last_event_end(b"data: {\"a\":1}\n"), None, "one newline ends a line, not an event");
        assert_eq!(last_event_end(b""), None);
    }

    /// The three endings of a stream must be distinguishable, and an upstream error must carry
    /// its reason in a form that survives quotes inside it.
    #[test]
    fn the_stream_end_line_names_how_the_stream_ended() {
        let ok = format_stream_end_line("device/m", 651_000, 6003, 900_000, Some(&StreamOutcome::Complete));
        assert_eq!(ok, "woollamad: stream-end model=device/m outcome=complete 651000ms chunks=6003 bytes=900000");
        let err = StreamOutcome::UpstreamError("reset \"by peer\"".into());
        let bad = format_stream_end_line("device/m", 2_000, 1, 10, Some(&err));
        assert!(bad.contains("outcome=upstream_error") && bad.ends_with(r#"error="reset \"by peer\"""#), "{bad}");
        let gone = format_stream_end_line("device/m", 2_000, 1, 10, None);
        assert!(gone.contains("outcome=client_disconnected"), "{gone}");
    }

    /// The stream-end label holds the client-chosen model id, so it follows the access line's rule.
    #[test]
    fn the_stream_end_label_escapes_a_client_model_id() {
        let line = format_stream_end_line("device/m x=\"y\"\nwoollamad: z", 5, 1, 2, Some(&StreamOutcome::Complete));
        assert_eq!(line.lines().count(), 1, "{line}");
        assert_eq!(line.split(' ').count(), 7, "one field per name, none added: {line}");
        assert!(line.starts_with("woollamad: stream-end model=device/mxywoollamad:z outcome=complete"), "{line}");
    }

    /// Disabling is opt-out, not opt-in. The default has to be ON: the defect this closes is that
    /// woollamad said nothing, and a diagnostic nobody enabled is the same as no diagnostic.
    #[test]
    fn the_access_log_defaults_to_on() {
        for (v, want) in [
            (None, true),           // unset => ON. The defect being closed is that woollamad said
                                    // nothing; a diagnostic nobody enabled is no diagnostic.
            (Some("0"), false),
            (Some("false"), false),
            (Some("off"), false),
            (Some("1"), true),
            (Some(""), true),       // set-but-empty is not "off"
        ] {
            // Calls the real function. An earlier version of this test re-derived the `matches!`
            // condition and compared it to `want`, which passes whatever the function does —
            // f(x) == f(x) with extra steps.
            assert_eq!(access_log_enabled_for(v), want, "WOOLLAMA_ACCESS_LOG={v:?}");
        }
    }
}
