//! Who sent this request, and what they may use.
//!
//! The key layer of a listener ([`crate::auth`]) decides it once and sets [`ACCESS`] for the request.
//! Two places ask: [`gate`], which closes the paths a key may not reach, and `check_allowed`, which
//! every handler that takes a model asks before it does anything else.

use std::sync::Arc;

use axum::body::{Body, HttpBody};
use axum::extract::{Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use futures::StreamExt;

use crate::clients::Client;
use crate::{coded, config, to_anthropic_error, AppState};

#[derive(Clone, Debug)]
pub struct Access {
    /// The client's name for the log. `None`: a local caller who needs no key.
    pub name: Option<String>,
    /// The blocks and providers it may use. `None`: all.
    pub allow: Option<Vec<String>>,
    pub full: bool,
    pub page: bool,
    pub max_requests: Option<usize>,
}

tokio::task_local! {
    pub static ACCESS: Access;
}

impl Access {
    /// A caller on the unix socket or on stdio, or on loopback where nothing asks for a key.
    pub fn local() -> Self {
        Access { name: None, allow: None, full: true, page: false, max_requests: None }
    }
    /// `WOOLLAMA_TOKEN`.
    pub fn shared() -> Self {
        Access { name: Some(crate::clients::SHARED.to_string()), ..Access::local() }
    }
    pub fn of(c: &Client) -> Self {
        Access { name: Some(c.name.clone()), allow: Some(c.allow.clone()), full: c.full, page: c.page, max_requests: c.max_requests }
    }
    /// The request being served. When there are clients and nothing decided, it may use nothing: a
    /// listener without the key layer must not be the open one.
    pub(crate) fn current(state: &AppState) -> Self {
        ACCESS.try_with(Clone::clone).unwrap_or_else(|_| match state.clients.current() {
            None => Access::local(),
            Some(_) => Access { name: None, allow: Some(Vec::new()), full: false, page: false, max_requests: None },
        })
    }
    pub fn may_use(&self, block: &str) -> bool {
        self.allow.as_ref().is_none_or(|a| a.iter().any(|b| b == block))
    }
    /// ` key=<name>` for the access line, or nothing.
    pub(crate) fn log_field() -> String {
        ACCESS.try_with(|a| a.name.as_ref().map(|n| format!(" key={n}"))).ok().flatten().unwrap_or_default()
    }
    fn who(&self) -> String {
        self.name.as_ref().map_or("This request".to_string(), |n| format!("The key \"{n}\""))
    }
    pub(crate) fn not_allowed(&self, block: &str) -> String {
        let list = self.allow.as_deref().unwrap_or_default();
        let may = if list.is_empty() { "no device".to_string() } else { list.join(", ") };
        format!("{} may not use {block}. It may use: {may}.", self.who())
    }
    pub(crate) fn needs_full(&self, what: &str) -> String {
        format!("{} may not use {what}. It needs 'full = true' in clients.toml.", self.who())
    }
}

/// The paths of a key without `full`. Everything else is closed, so a new route starts closed.
const MODEL_PATHS: &[&str] = &["/v1/models", "/v1/chat/completions", "/v1/messages", "/v1/embeddings", "/v1/images/generations"];

fn opens(a: &Access, state: &AppState, method: &Method, path: &str) -> bool {
    if a.full {
        return true;
    }
    if a.page {
        return matches!(*method, Method::GET | Method::HEAD) && (path == "/tiiny" || path.starts_with("/tiiny/"));
    }
    if MODEL_PATHS.contains(&path) {
        return true;
    }
    // `/<name>/v1…`, unless woollama itself or a proxied backend answers under that name.
    let mut parts = path.trim_start_matches('/').split('/');
    let (name, v1) = (parts.next().unwrap_or(""), parts.next());
    path.starts_with('/')
        && !path.starts_with("//")
        && v1 == Some("v1")
        && !name.contains('%')
        && !config::RESERVED_NAMES.contains(&name)
        && !state.pattern_backends.iter().any(|b| b.id() == name)
}

/// Inside the access log, so that a refusal has a line, and around every route.
pub(crate) async fn gate(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let access = Access::current(&state);
    if !opens(&access, &state, req.method(), req.uri().path()) {
        let what = req.uri().path().chars().take(100).collect::<String>();
        return coded(StatusCode::FORBIDDEN, "needs_full", access.needs_full(&what), "permission_error");
    }
    let (Some(max), Some(name)) = (access.max_requests.filter(|_| req.method() == Method::POST), &access.name) else {
        return next.run(req).await;
    };
    let Some(place) = state.clients.place(name, max) else {
        let requests = if max == 1 { "request" } else { "requests" };
        let message = format!("The key \"{name}\" already has {max} {requests} running or waiting.");
        let mut busy = coded(StatusCode::TOO_MANY_REQUESTS, "key_busy", message, "rate_limit_error");
        busy.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
        return if req.uri().path().ends_with("/messages") { to_anthropic_error(busy).await } else { busy };
    };
    // The place is free again when the last byte is out, or the client is gone.
    let mut resp = next.run(req).await;
    if let Some(n) = resp.body().size_hint().exact() {
        resp.headers_mut().insert(header::CONTENT_LENGTH, n.into()); // a stream does not know it
    }
    resp.map(|body| {
        Body::from_stream(body.into_data_stream().map(move |part| {
            let _held = &place;
            part
        }))
    })
}
