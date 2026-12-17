//! Read-only web view of the Tiiny devices (`/tiiny/`). See docs/design/tiiny-web.md.
//!
//! A device is an inferencer with a `management_url` and the built-in `device` protocol. The key
//! comes from the inferencer's `api_key_env` through `auth_headers()`; it never reaches the page
//! or any response body. Every device call is a GET with a short timeout.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::future::join_all;
use serde_json::{json, Value};

use crate::AppState;
use woollama_engine as engine;

const TIMEOUT: Duration = Duration::from_secs(5);
const PAGE: &str = include_str!("tiiny.html");

/// Inferencers that are Tiiny-style devices: a `management_url` and the built-in protocol.
fn devices(state: &AppState) -> Vec<engine::Inferencer> {
    state
        .inferencers
        .list()
        .into_iter()
        .filter(|i| i.management_url.is_some() && matches!(i.management_protocol.as_deref(), None | Some("device")))
        .collect()
}

fn client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .redirect(woollama_engine::same_origin_redirects!())
        .timeout(TIMEOUT)
        .build()
        .map_err(|e| format!("http client: {e}"))
}

async fn get_json(c: &reqwest::Client, base: &str, path: &str, h: &HashMap<String, String>) -> Result<Value, String> {
    let mut rb = c.get(format!("{}{path}", base.trim_end_matches('/')));
    for (k, v) in h {
        rb = rb.header(k, v);
    }
    let r = rb.send().await.map_err(|e| if e.is_timeout() { "timed out".into() } else if e.is_connect() { "unreachable".into() } else { "request failed".to_string() })?;
    let status = r.status();
    if !status.is_success() {
        return Err(format!("device answered {status}"));
    }
    r.json().await.map_err(|_| "device sent invalid JSON".to_string())
}

/// The array inside a list response: a bare array, or under `data`/`models`/`items`.
fn items(v: &Value) -> Vec<&Value> {
    if let Some(a) = v.as_array() {
        return a.iter().collect();
    }
    for k in ["data", "models", "items"] {
        if let Some(a) = v.get(k).and_then(Value::as_array) {
            return a.iter().collect();
        }
    }
    Vec::new()
}

fn s<'a>(m: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| m.get(*k).and_then(Value::as_str)).filter(|x| !x.is_empty())
}

fn model_id(m: &Value) -> Option<&str> {
    s(m, &["model_id", "fullname", "id", "name"])
}

fn truthy(m: &Value, keys: &[&str]) -> bool {
    keys.iter().any(|k| match m.get(*k) {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(t)) => t.eq_ignore_ascii_case("true"),
        _ => false,
    })
}

fn alias_of(m: &Value) -> Option<String> {
    if let Some(a) = s(m, &["alias"]) {
        return Some(a.to_string());
    }
    let list = m.get("aliases")?.as_array()?;
    let v: Vec<&str> = list.iter().filter_map(Value::as_str).collect();
    (!v.is_empty()).then(|| v.join(", "))
}

/// What is loaded: id -> (npu_usage, alias). Reads `instances.running[]` (objects) and the bare
/// `running[]` ids, so a response that carries only one of them still works.
fn loaded(running: &Value) -> HashMap<String, (Option<f64>, Option<String>)> {
    let mut out = HashMap::new();
    if let Some(a) = running.get("running").and_then(Value::as_array) {
        for x in a {
            if let Some(id) = x.as_str().or_else(|| model_id(x)) {
                out.entry(id.to_string()).or_insert((None, None));
            }
        }
    }
    if let Some(a) = running.pointer("/instances/running").and_then(Value::as_array) {
        for x in a {
            if let Some(id) = model_id(x) {
                out.insert(id.to_string(), (x.get("npu_usage").and_then(Value::as_f64), alias_of(x)));
            }
        }
    }
    out
}

/// Merge installed + loaded + catalog into rows. Installed first, then catalog-only rows.
pub(crate) fn build_rows(installed: &Value, running: &Value, catalog: Option<&Value>) -> Vec<Value> {
    let load = loaded(running);
    let mut seen = HashSet::new();
    let mut rows = Vec::new();
    for m in items(installed) {
        let Some(id) = model_id(m) else { continue };
        if !seen.insert(id.to_string()) {
            continue;
        }
        let l = load.get(id);
        rows.push(json!({
            "id": id,
            "name": s(m, &["name", "display_name"]).unwrap_or(id),
            "type": s(m, &["type", "model_type"]),
            "npu_usage": l.and_then(|x| x.0).or_else(|| m.get("npu_usage").and_then(Value::as_f64)),
            "version": s(m, &["version"]),
            "source": s(m, &["source"]),
            "installed": true,
            "loaded": l.is_some(),
            "alias": l.and_then(|x| x.1.clone()).or_else(|| alias_of(m)),
            "update_available": truthy(m, &["update_available", "UpdateAvailable", "has_update"]),
        }));
    }
    if let Some(cat) = catalog {
        for m in items(cat) {
            let Some(id) = model_id(m) else { continue };
            if !seen.insert(id.to_string()) {
                continue;
            }
            rows.push(json!({
                "id": id,
                "name": s(m, &["name", "display_name"]).unwrap_or(id),
                "type": s(m, &["type", "model_type"]),
                "npu_usage": m.get("npu_usage").and_then(Value::as_f64),
                "version": s(m, &["version"]),
                "source": s(m, &["source"]),
                "installed": false,
                "loaded": false,
                "alias": null,
                "update_available": false,
            }));
        }
    }
    rows
}

/// Collect one device. `catalog` costs one more call; the summary skips it.
async fn collect(inf: &engine::Inferencer, with_catalog: bool) -> Result<(Vec<Value>, Option<String>), String> {
    let base = inf.management_url.as_deref().unwrap_or_default();
    let h = inf.auth_headers().map_err(|e| e.message)?;
    let c = client()?;
    let (installed, running) = tokio::join!(
        get_json(&c, base, "/api/v1/models/", &h),
        get_json(&c, base, "/api/v1/models/running", &h)
    );
    let installed = installed.map_err(|e| format!("installed list: {e}"))?;
    let running = running.map_err(|e| format!("running list: {e}"))?;
    let mut catalog_error = None;
    let catalog = if with_catalog {
        match get_json(&c, base, "/api/v1/models/online_models", &h).await {
            Ok(v) => Some(v),
            Err(e) => {
                catalog_error = Some(format!("catalog: {e}"));
                None
            }
        }
    } else {
        None
    };
    Ok((build_rows(&installed, &running, catalog.as_ref()), catalog_error))
}

pub(crate) async fn devices_api(State(state): State<Arc<AppState>>) -> Response {
    let devs = devices(&state);
    let out = join_all(devs.iter().map(|inf| async move {
        let mut o = json!({"name": inf.name, "management_url": inf.management_url});
        match collect(inf, false).await {
            Ok((rows, _)) => {
                let on = |k: &str| rows.iter().filter(|r| r[k] == true).count();
                let npu: f64 = rows.iter().filter(|r| r["loaded"] == true).filter_map(|r| r["npu_usage"].as_f64()).sum();
                o["ok"] = json!(true);
                o["installed_count"] = json!(on("installed"));
                o["loaded_count"] = json!(on("loaded"));
                o["update_count"] = json!(on("update_available"));
                o["npu_used"] = json!(npu);
            }
            Err(e) => {
                o["ok"] = json!(false);
                o["error"] = json!(e);
            }
        }
        o
    }))
    .await;
    Json(json!({"devices": out})).into_response()
}

pub(crate) async fn models_api(State(state): State<Arc<AppState>>, Path(name): Path<String>) -> Response {
    let Some(inf) = devices(&state).into_iter().find(|i| i.name == name) else {
        return (StatusCode::NOT_FOUND, Json(json!({"error": format!("no device named '{name}'")}))).into_response();
    };
    match collect(&inf, true).await {
        Ok((rows, catalog_error)) => Json(json!({"name": name, "models": rows, "catalog_error": catalog_error})).into_response(),
        Err(e) => Json(json!({"name": name, "models": [], "error": e})).into_response(),
    }
}

pub(crate) async fn page() -> Response {
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], PAGE).into_response()
}
