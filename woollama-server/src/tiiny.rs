//! Read-only web view of the Tiiny devices (`/tiiny/`). See docs/design/tiiny-web.md.
//!
//! A device is an inferencer with a `management_url` and the built-in `device` protocol. The key
//! comes from the inferencer's `api_key_env` through `auth_headers()`; it never reaches the page
//! or any response body. Every device call is a GET with a short timeout.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, Query, State};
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
            let mut rep = g.remove(0);
            // The device is one thing: a note or license set on any of its entries applies.
            rep.note = rep.note.take().or_else(|| g.iter().find_map(|i| i.note.clone()));
            rep.license = rep.license.take().or_else(|| g.iter().find_map(|i| i.license.clone()));
            (rep, sorted)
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

/// Run a read-only Slurm client command. `WOOLLAMA_SLURM_DIR` names the folder that holds the
/// tools (tests, or a host where they are not on `PATH`). A missing tool, a non-zero exit, a
/// timeout or non-UTF-8 output is `None`: the caller shows "unknown", never a guess.
async fn slurm(tool: &str, args: &[&str]) -> Option<String> {
    let prog = match std::env::var_os("WOOLLAMA_SLURM_DIR") {
        Some(d) => std::path::Path::new(&d).join(tool),
        None => tool.into(),
    };
    let run = tokio::process::Command::new(prog).args(args).kill_on_drop(true).stdin(std::process::Stdio::null()).output();
    let out = tokio::time::timeout(Duration::from_secs(3), run).await.ok()?.ok()?;
    out.status.success().then(|| String::from_utf8(out.stdout).ok()).flatten()
}

/// `Used` for one license in `scontrol show lic` output (`LicenseName=x` then `Used=n`).
fn license_used(scontrol: &str, name: &str) -> Option<u64> {
    let mut cur = "";
    for t in scontrol.split_whitespace() {
        if let Some(n) = t.strip_prefix("LicenseName=") {
            cur = n;
        } else if let (true, Some(u)) = (cur == name, t.strip_prefix("Used=")) {
            return u.parse().ok();
        }
    }
    None
}

/// The running job that holds `name`, as "id jobname", from `squeue -o "%i|%j|%W"` lines.
fn license_holder(squeue: &str, name: &str) -> Option<String> {
    squeue.lines().find_map(|l| {
        let mut f = l.splitn(3, '|');
        let (id, job, lic) = (f.next()?, f.next()?, f.next()?);
        lic.split(',').any(|x| x.split(':').next() == Some(name)).then(|| format!("{} {}", id.trim(), job.trim()))
    })
}

/// `{name, state: held|free|unknown, holder}`. Read-only: `scontrol show lic`, then `squeue`.
async fn license(name: &str, scontrol: Option<&str>, squeue: Option<&str>) -> Value {
    let used = scontrol.and_then(|o| license_used(o, name));
    let (state, holder) = match used {
        None => ("unknown", None),
        Some(0) => ("free", None),
        Some(_) => ("held", squeue.and_then(|o| license_holder(o, name))),
    };
    json!({"name": name, "state": state, "holder": holder})
}

/// Today's date minus `back` days, as `YYYY-MM-DD` (UTC). Civil-from-days, no date crate.
fn date_back(back: u64) -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let z = (secs / 86400).saturating_sub(back) as i64 + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{:02}-{:02}", yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// Disk and tokens of one device. Each is `null` when the device does not answer or answers in
/// another shape: absence is not zero.
async fn disk_and_usage(inf: &engine::Inferencer) -> (Value, Value) {
    let base = inf.management_url.as_deref().unwrap_or_default();
    let (Ok(h), Ok(c)) = (inf.auth_headers(), client()) else { return (Value::Null, Value::Null) };
    let start = format!("/api/v1/statistics/week_usage?start_date={}", date_back(6));
    let (disk, usage) = tokio::join!(get_json(&c, base, "/api/v1/sys/storage", &h), get_json(&c, base, &start, &h));
    let disk = disk.ok().and_then(|v| {
        let d = v.get("data")?;
        let n = |k: &str| d.get(k).and_then(Value::as_u64);
        Some(json!({"total_bytes": n("total_bytes")?, "used_bytes": n("used_bytes")?, "remaining_bytes": n("remaining_bytes")?}))
    });
    let usage = usage.ok().and_then(|v| {
        let (mut r, mut p, mut c) = (0u64, 0u64, 0u64);
        for models in v.as_object()?.values() {
            for m in models.as_object()?.values() {
                let n = |k: &str| m.get(k).and_then(Value::as_u64).unwrap_or(0);
                (r, p, c) = (r + n("request_count"), p + n("prompt_tokens"), c + n("completion_tokens"));
            }
        }
        Some(json!({"requests": r, "prompt": p, "completion": c}))
    });
    (disk.unwrap_or(Value::Null), usage.unwrap_or(Value::Null))
}

#[derive(serde::Deserialize)]
pub(crate) struct FitQuery {
    model: Option<String>,
}

/// `GET /tiiny/api/devices/{name}/fit?model=ID`: would a load evict anything? A read of the
/// device's `unload_candidate`. The id goes into a device path, so only id characters pass.
pub(crate) async fn fit_api(State(state): State<Arc<AppState>>, Path(name): Path<String>, Query(q): Query<FitQuery>) -> Response {
    let Some(inf) = devices(&state).into_iter().find(|i| i.name == name) else {
        return (StatusCode::NOT_FOUND, Json(json!({"error": format!("no device named '{name}'")}))).into_response();
    };
    let model = q.model.unwrap_or_default();
    let clean = !model.is_empty() && !model.contains("..") && model.chars().all(|c| c.is_ascii_alphanumeric() || "._-/".contains(c));
    if !clean {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "query 'model' is required and must be a model id"}))).into_response();
    }
    let base = inf.management_url.as_deref().unwrap_or_default();
    let got = match (inf.auth_headers(), client()) {
        (Ok(h), Ok(c)) => get_json(&c, base, &format!("/api/v1/models/{model}/unload_candidate"), &h).await,
        _ => Err("no usable device client".to_string()),
    };
    let mut o = json!({"name": name, "model": model, "unload_required": null, "npu_required": null, "npu_available": null, "evicts": null});
    match got {
        Ok(v) => {
            let v = v.get("data").filter(|d| d.is_object()).unwrap_or(&v);
            let req = v.get("unload_required").and_then(Value::as_bool);
            o["unload_required"] = json!(req);
            o["npu_required"] = v.get("npu_required").cloned().unwrap_or(Value::Null);
            o["npu_available"] = v.get("npu_available").cloned().unwrap_or(Value::Null);
            if req == Some(true) {
                o["evicts"] = v.get("model_id").cloned().unwrap_or(Value::Null);
            }
            if req.is_none() {
                o["error"] = json!("device sent no unload_required");
            }
        }
        Err(e) => o["error"] = json!(e),
    }
    Json(o).into_response()
}

pub(crate) async fn devices_api(State(state): State<Arc<AppState>>) -> Response {
    let devs = physical_devices(&state);
    // One read of Slurm for every card, and only when some device names a license.
    let (scontrol, squeue) = if devs.iter().any(|(i, _)| i.license.is_some()) {
        tokio::join!(slurm("scontrol", &["show", "lic"]), slurm("squeue", &["-h", "-t", "R", "-o", "%i|%j|%W"]))
    } else {
        (None, None)
    };
    let (scontrol, squeue) = (scontrol.as_deref(), squeue.as_deref());
    let out = join_all(devs.iter().map(|(inf, served_as)| async move {
        let mut o = json!({"name": inf.name, "management_url": inf.management_url, "served_as": served_as, "note": inf.note,
            "disk": null, "week_tokens": null, "license": null});
        if let Some(l) = &inf.license {
            o["license"] = license(l, scontrol, squeue).await;
        }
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
                (o["disk"], o["week_tokens"]) = disk_and_usage(inf).await;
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
