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

/// One physical device, possibly served by several router entries (`dev`, `dev-embed`).
/// The key is the management address: host and port, case and trailing slash ignored.
/// The device is named by its shortest entry (ties: alphabetical); `served_as` lists them all.
fn physical_devices(state: &AppState) -> Vec<(engine::Inferencer, Vec<String>)> {
    let mut groups: Vec<(String, Vec<engine::Inferencer>)> = Vec::new();
    for inf in devices(state) {
        let key = inf.management_url.as_deref().unwrap_or_default().trim().trim_end_matches('/').to_ascii_lowercase();
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, g)) => g.push(inf),
            None => groups.push((key, vec![inf])),
        }
    }
    groups
        .into_iter()
        .map(|(_, mut g)| {
            g.sort_by(|a, b| (a.name.len(), &a.name).cmp(&(b.name.len(), &b.name)));
            let names = g.iter().map(|i| i.name.clone()).collect::<Vec<_>>();
            let mut sorted = names.clone();
            sorted.sort();
            (g.remove(0), sorted)
        })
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

/// The array inside a list response: a bare array, or under `data` (both references accept both).
fn items(v: &Value) -> Vec<&Value> {
    if let Some(a) = v.as_array() {
        return a.iter().collect();
    }
    v.get("data").and_then(Value::as_array).map(|a| a.iter().collect()).unwrap_or_default()
}

fn s<'a>(m: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| m.get(*k).and_then(Value::as_str)).filter(|x| !x.is_empty())
}

fn model_id(m: &Value) -> Option<&str> {
    s(m, &["model_id", "fullname", "id", "name"])
}

/// `need_update`: the only update field there is. It is a bool on each row of `GET /models/`
/// (homelab `tiiny/update-check.py:28-57`). Anything else is "unknown", never `false`.
fn need_update(m: &Value) -> Option<bool> {
    m.get("need_update").and_then(Value::as_bool)
}

/// `version` is an integer on the device (e.g. 20261110); show it as text.
fn version(m: &Value) -> Option<String> {
    match m.get("version")? {
        Value::Number(n) => Some(n.to_string()),
        Value::String(t) if !t.is_empty() => Some(t.clone()),
        _ => None,
    }
}

/// What the NPU holds, from `instances.running[]`: id -> (npu_usage, status).
/// The instance `status` is "loading" until "running" (tinyOSWeb `types.go:RunningInstance`), so a
/// loading model is not loaded. The bare `running[]` id list has no status and is not read.
fn instances(running: &Value) -> HashMap<String, (Option<f64>, Option<String>)> {
    let mut out = HashMap::new();
    if let Some(a) = running.pointer("/instances/running").and_then(Value::as_array) {
        for x in a {
            if let Some(id) = x.get("model_id").and_then(Value::as_str) {
                out.insert(id.to_string(), (x.get("npu_usage").and_then(Value::as_f64), x.get("status").and_then(Value::as_str).map(str::to_string)));
            }
        }
    }
    out
}

/// Merge installed + loaded + catalog into rows. Installed first, then catalog-only rows.
pub(crate) fn build_rows(installed: &Value, running: &Value, catalog: Option<&Value>) -> Vec<Value> {
    let load = instances(running);
    let mut seen = HashSet::new();
    let mut rows = Vec::new();
    for m in items(installed) {
        let Some(id) = model_id(m) else { continue };
        if !seen.insert(id.to_string()) {
            continue;
        }
        let l = load.get(id);
        let status = l.and_then(|x| x.1.as_deref());
        rows.push(json!({
            "id": id,
            "name": s(m, &["name", "display_name"]).unwrap_or(id),
            "type": s(m, &["type"]),
            "npu_usage": l.and_then(|x| x.0).or_else(|| m.get("npu_usage").and_then(Value::as_f64)),
            "version": version(m),
            "source": s(m, &["source"]),
            "installed": true,
            "loaded": status == Some("running"),
            "loading": status == Some("loading"),
            "update_available": need_update(m),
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
                "type": s(m, &["type"]),
                "npu_usage": m.get("npu_usage").and_then(Value::as_f64),
                "version": version(m),
                "source": s(m, &["source"]),
                "installed": false,
                "loaded": false,
                "loading": false,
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
    let devs = physical_devices(&state);
    let out = join_all(devs.iter().map(|(inf, served_as)| async move {
        let mut o = json!({"name": inf.name, "management_url": inf.management_url, "served_as": served_as});
        match collect(inf, false).await {
            Ok((rows, _)) => {
                let on = |k: &str| rows.iter().filter(|r| r[k] == true).count();
                let npu: f64 = rows.iter().filter(|r| r["loaded"] == true).filter_map(|r| r["npu_usage"].as_f64()).sum();
                o["ok"] = json!(true);
                o["installed_count"] = json!(on("installed"));
                o["loaded_count"] = json!(on("loaded"));
                o["loading_count"] = json!(on("loading"));
                // Unknown (null) unless every installed row says; absence is not "0 updates".
                let inst: Vec<&Value> = rows.iter().filter(|r| r["installed"] == true).collect();
                o["update_count"] = if !inst.is_empty() && inst.iter().all(|r| r["update_available"].is_boolean()) {
                    json!(inst.iter().filter(|r| r["update_available"] == true).count())
                } else {
                    Value::Null
                };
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
