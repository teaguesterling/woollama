//! `/<name>/v1/...`: an address for each inferencer that is written in `inferencers.toml`, where the
//! model ids are the backend's own.
//!
//! An address only puts `<name>/` before the model and calls the handler that `/v1` uses. It holds no
//! dispatch code of its own, on purpose: the pool, the gate and the access line are then shared, and an
//! address cannot become a second way into a device that serves one request at a time.
//!
//! Only blocks somebody wrote get an address. The built-in cloud providers are resolvable at `/v1`,
//! but nobody named them here, and an address is easier to reach by mistake than a prefix.

use std::sync::Arc;

use axum::extract::{FromRequest, Path, Request, State};
use axum::http::{Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::{coded, AppState};

/// One catch-all route, so an unknown name gets the same answer for every method and path.
pub(crate) fn routes() -> Router<Arc<AppState>> {
    // A client that was given only the base URL gets the same kind of answer.
    let bare = |state, Path(name): Path<String>, req| serve(state, Path((name, String::new())), req);
    Router::new().route("/{name}/v1", any(bare)).route("/{name}/v1/", any(bare)).route("/{name}/v1/{*rest}", any(serve))
}

async fn serve(State(state): State<Arc<AppState>>, Path((name, rest)): Path<(String, String)>, req: Request) -> Response {
    let rest = rest.trim_end_matches('/');
    let resp = dispatch(state, &name, rest, req).await;
    // `/messages` answers in Anthropic's form, whoever refuses. A no-op on an answer that is already in it.
    if rest == "messages" { crate::to_anthropic_error(resp).await } else { resp }
}

async fn dispatch(state: Arc<AppState>, name: &str, rest: &str, req: Request) -> Response {
    let access = crate::access::Access::current(&state);
    if !access.may_use(name) {
        return crate::engine_err_response(crate::not_allowed(&access, name));
    }
    if !state.blocks.iter().any(|b| b == name) {
        let known: Vec<&str> = state.blocks.iter().map(String::as_str).filter(|b| access.may_use(b)).collect();
        return coded(
            StatusCode::NOT_FOUND,
            "unknown_device",
            format!("There is no device \"{name}\". Known: {}.", known.join(", ")),
            "not_found",
        );
    }
    if req.method() == Method::GET && matches!(rest, "models" | "status") {
        let Some(inf) = state.inferencers.resolve(name) else { return crate::unreachable_response(name) };
        return if rest == "models" { crate::block_models(&state, &inf).await } else { crate::block_status(&state, &inf).await };
    }
    if req.method() != Method::POST || !matches!(rest, "chat/completions" | "messages" | "embeddings" | "images/generations") {
        return coded(
            StatusCode::NOT_FOUND,
            "unknown_path",
            format!("{} /{name}/v1/{rest} does not exist.", req.method()),
            "not_found",
        );
    }
    let Some(inf) = state.inferencers.resolve(name) else { return crate::unreachable_response(name) };
    let headers = req.headers().clone();
    let mut body = match Json::<Value>::from_request(req, &state).await {
        Ok(Json(b)) => b,
        Err(e) => return e.into_response(),
    };
    let model = body.get("model").and_then(Value::as_str).unwrap_or("");
    let bare = match model.strip_prefix(name).and_then(|m| m.strip_prefix('/')) {
        // `<name>/<model>` is accepted too, but a backend can have a real id that starts so.
        Some(cut) if cut.is_empty() || !crate::has_model(&state, &inf, model).await => cut,
        _ => model,
    };
    if bare.is_empty() {
        return coded(
            StatusCode::BAD_REQUEST,
            "model_missing",
            format!("Name a model in \"model\". GET /{name}/v1/models lists them."),
            "invalid_request_error",
        );
    }
    body["model"] = json!(format!("{name}/{bare}"));
    let (state, body) = (State(state), Json(body));
    match rest {
        "chat/completions" => crate::chat_completions(state, body).await,
        "messages" => crate::messages_create(state, headers, body).await,
        "embeddings" => crate::embeddings(state, body).await,
        _ => crate::images_generations(state, body).await,
    }
}
