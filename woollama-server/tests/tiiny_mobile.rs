//! Mobile TiinyOS v1 (read-only): the extra fields on `/tiiny/api/devices` (`note`, `disk`,
//! `week_tokens`, `license`) and the fit check `/tiiny/api/devices/{name}/fit?model=ID`.
//!
//! Device shapes come from TTt `docs/device-api.md` section 4d (measured, firmware 0.1.60):
//! `sys/storage` -> `data.{total,used,remaining}_bytes`; `statistics/week_usage` ->
//! `{date: {model: {request_count, prompt_tokens, completion_tokens}}}`; `unload_candidate` ->
//! `unload_required`, `npu_required`, `npu_available`, `model_id`.
//! The license state is a `slurm-licenses.json` file in the config dir (see tiiny_license_file.rs).
//!
//! What the tests protect: absence is not zero (an endpoint the device lacks gives `null`, never
//! `0`); the license badge never names a job; nothing but GET reaches the device; no key leaks.
//! Own file: `WOOLLAMA_CONFIG_DIR` and the key env var are process-global.

use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::{Json, Router};
use serde_json::{json, Value};

const KEY: &str = "sekrit-mobile-key-5678";

#[derive(Clone)]
struct Dev(Arc<Mutex<Vec<String>>>, bool);

/// `full: false` is a unit that has no storage, statistics or fit endpoint (404).
async fn device(State(Dev(seen, full)): State<Dev>, req: axum::extract::Request) -> Response {
    seen.lock().unwrap().push(format!("{} {}", req.method(), req.uri().path()));
    match req.uri().path() {
        "/api/v1/models/" => Json(json!({"data": [{"model_id": "Qwen/Qwen3-8B", "name": "Qwen3-8B", "type": "Text Generation", "version": 1, "need_update": false}]})).into_response(),
        "/api/v1/models/running" => Json(json!({"running": [], "instances": {"running": []}})).into_response(),
        "/api/v1/sys/storage" if full => Json(json!({"data": {"total_bytes": 100, "used_bytes": 40, "remaining_bytes": 60}})).into_response(),
        "/api/v1/statistics/week_usage" if full => Json(json!({
            "2026-12-18": {"Qwen3-8B": {"request_count": 2, "prompt_tokens": 100, "completion_tokens": 50}},
            "2026-12-19": {"Qwen3-8B": {"request_count": 1, "prompt_tokens": 10, "completion_tokens": 5},
                           "Embed": {"request_count": 4, "prompt_tokens": 7, "completion_tokens": 0}}
        })).into_response(),
        "/api/v1/models/Qwen/Qwen3-8B/unload_candidate" if full => {
            Json(json!({"unload_required": true, "npu_required": 28, "npu_available": 12, "model_id": "Qwen/Qwen3.6-35B-A3B-Turbo"})).into_response()
        }
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn spawn(router: Router) -> String {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, router).await.unwrap() });
    url
}

#[tokio::test]
async fn card_fields_fit_and_license() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let full = spawn(Router::new().fallback(any(device)).with_state(Dev(seen.clone(), true))).await;
    let bare = spawn(Router::new().fallback(any(device)).with_state(Dev(seen.clone(), false))).await;
    let cfg = tempfile::tempdir().unwrap();
    std::fs::write(cfg.path().join("recipes.toml"), "").unwrap();
    std::fs::write(cfg.path().join("mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    std::fs::write(
        cfg.path().join("inferencers.toml"),
        format!(
            "[inferencers.pyg]\nbase_url=\"{full}\"\nmanagement_url=\"{full}\"\napi_key_env=\"TIINY_MOBILE_KEY\"\nlicense=\"tiiny-pyg\"\nnote=\"NPU is faulty\"\n\
             [inferencers.puff]\nbase_url=\"{bare}\"\nmanagement_url=\"{bare}\"\napi_key_env=\"TIINY_MOBILE_KEY\"\nlicense=\"tiiny-puff\"\n\
             [inferencers.ghost]\nbase_url=\"{bare}x\"\nmanagement_url=\"{bare}/x\"\napi_key_env=\"TIINY_MOBILE_KEY\"\nlicense=\"tiiny-ghost\"\n\
             [inferencers.nolic]\nbase_url=\"{bare}y\"\nmanagement_url=\"{bare}/y\"\napi_key_env=\"TIINY_MOBILE_KEY\"\n"
        ),
    )
    .unwrap();
    // The host timer's file: pyg is held, puff is free, ghost is not listed at all.
    let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    std::fs::write(
        cfg.path().join("slurm-licenses.json"),
        json!({"written_at": at, "licenses": {"tiiny-pyg": {"total": 1, "used": 1}, "tiiny-puff": {"total": 1, "used": 0}}}).to_string(),
    )
    .unwrap();
    std::env::set_var("WOOLLAMA_CONFIG_DIR", cfg.path());
    std::env::set_var("TIINY_MOBILE_KEY", KEY);
    let state = Arc::new(woollama_server::build_state().await);
    let base = spawn(woollama_server::router(state)).await;
    let get = |p: &str| {
        let u = format!("{base}{p}");
        async move {
            let r = reqwest::get(u).await.unwrap();
            (r.status().as_u16(), r.text().await.unwrap())
        }
    };

    let (_, body) = get("/tiiny/api/devices").await;
    assert!(!body.contains(KEY), "the key must never reach a response: {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let dev = |n: &str| v["devices"].as_array().unwrap().iter().find(|d| d["name"] == n).unwrap_or_else(|| panic!("{n}: {body}")).clone();

    let pyg = dev("pyg");
    assert_eq!(pyg["note"], "NPU is faulty", "{body}");
    assert_eq!(pyg["disk"], json!({"total_bytes": 100, "used_bytes": 40, "remaining_bytes": 60}), "{body}");
    assert_eq!(pyg["week_tokens"], json!({"requests": 7, "prompt": 117, "completion": 55}), "{body}");
    assert_eq!(pyg["license"], json!({"name": "tiiny-pyg", "state": "held"}), "{body}");

    let puff = dev("puff");
    assert_eq!(puff["note"], Value::Null, "{body}");
    assert_eq!(puff["disk"], Value::Null, "a device with no storage endpoint has unknown disk, not zero: {body}");
    assert_eq!(puff["week_tokens"], Value::Null, "unknown usage is null, not zero: {body}");
    assert_eq!(puff["license"], json!({"name": "tiiny-puff", "state": "free"}), "{body}");

    assert_eq!(dev("ghost")["license"], json!({"name": "tiiny-ghost", "state": "unknown"}), "a license the file does not list is unknown: {body}");
    assert_eq!(dev("nolic")["license"], Value::Null, "no license configured, no badge: {body}");

    // Fit check: a read of the device's own answer.
    let (st, body) = get("/tiiny/api/devices/pyg/fit?model=Qwen/Qwen3-8B").await;
    assert_eq!(st, 200, "{body}");
    let f: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(f["unload_required"], true, "{body}");
    assert_eq!(f["npu_required"], 28, "{body}");
    assert_eq!(f["npu_available"], 12, "{body}");
    assert_eq!(f["evicts"], "Qwen/Qwen3.6-35B-A3B-Turbo", "{body}");
    assert!(!body.contains(KEY));
    assert_eq!(get("/tiiny/api/devices/nope/fit?model=x").await.0, 404);
    assert_eq!(get("/tiiny/api/devices/pyg/fit").await.0, 400, "model is required");
    // Rejected ids: an empty id, `..` anywhere, and characters outside `[A-Za-z0-9._-/]`.
    let before = seen.lock().unwrap().len();
    for bad in ["", "..", "a/../b", "a%20b", "a;b", "a%3Fb", "a%23b", "a%5Cb"] {
        let (st, body) = get(&format!("/tiiny/api/devices/pyg/fit?model={bad}")).await;
        assert_eq!(st, 400, "model={bad:?} must be rejected: {body}");
    }
    assert_eq!(seen.lock().unwrap().len(), before, "a rejected id never reaches the device");
    let (st, body) = get("/tiiny/api/devices/puff/fit?model=Qwen/Qwen3-8B").await;
    assert_eq!(st, 200, "{body}");
    let f: Value = serde_json::from_str(&body).unwrap();
    assert!(f["error"].is_string() && f["unload_required"].is_null(), "a device that cannot answer gives an error, never a guessed fit: {body}");

    let calls = seen.lock().unwrap().clone();
    assert!(calls.iter().all(|c| c.starts_with("GET ")), "only GET may reach a device: {calls:?}");
}
