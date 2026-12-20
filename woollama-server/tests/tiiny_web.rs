//! The read-only Tiiny web view: `/tiiny/`, `/tiiny/api/devices`, `/tiiny/api/devices/{name}/models`.
//!
//! The fake device speaks the shapes the two references show, not shapes guessed here:
//! - `/api/v1/models/` rows: homelab `tiiny/tests/fixtures/models.json` (a recorded reply;
//!   `model_id`, `fullname`, `downloaded_time`, `version` as an INTEGER, `need_update` as a bool,
//!   `update_desc`, `status`) plus `name`/`type`/`npu_usage` from tinyOSWeb `internal/device/types.go`.
//!   `need_update` is how an update is found: homelab `tiiny/update-check.py:28-57`.
//! - `/api/v1/models/running`: tinyOSWeb `internal/device/testdata/running_models.json` and
//!   `types.go:RunningInstance` (instance `status` is "loading" until "running"; no alias field).
//! - `online_models`: no row sample exists in either reference; rows use the installed-row fields.
//!
//! What the tests protect: one unit offline must not break the page; the key is sent to the
//! device and never appears in a response; nothing but GET reaches the device.

use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::{Json, Router};
use serde_json::{json, Value};

const KEY: &str = "sekrit-device-key-1234";

#[derive(Clone, Default)]
struct Seen(Arc<Mutex<Vec<String>>>);

/// `with_need_update: false` is a unit whose rows carry no update field at all.
#[derive(Clone)]
struct Dev(Seen, bool);

async fn device(State(Dev(seen, with_need_update)): State<Dev>, req: axum::extract::Request) -> Response {
    seen.0.lock().unwrap().push(format!("{} {}", req.method(), req.uri().path()));
    let headers: &HeaderMap = req.headers();
    if headers.get("authorization").and_then(|v| v.to_str().ok()) != Some(&format!("Bearer {KEY}")) {
        return (StatusCode::UNAUTHORIZED, "no").into_response();
    }
    match req.uri().path() {
        "/api/v1/models/" => {
            let mut rows = json!([
                {"model_id": "Qwen/Qwen3.6-35B-A3B-Turbo", "fullname": "Qwen/Qwen3.6-35B-A3B-Turbo", "name": "Qwen3.6-35B-A3B-Turbo",
                 "type": "Image-Text-to-Text", "downloaded_time": 1796012159, "version": 20261110, "need_update": false, "update_desc": null, "status": "running"},
                {"model_id": "Qwen/Qwen3-ASR-1.7B", "fullname": "Qwen/Qwen3-ASR-1.7B", "name": "Qwen3-ASR-1.7B", "type": "ASR", "npu_usage": 24,
                 "downloaded_time": 1786627238, "version": 20260609, "need_update": true, "update_desc": "delete the old model and download the new one", "status": "downloaded"},
                {"model_id": "Qwen/Qwen3-8B", "fullname": "Qwen/Qwen3-8B", "name": "Qwen3-8B", "type": "Text Generation", "npu_usage": 28,
                 "downloaded_time": 1786627999, "version": 20260610, "need_update": false, "update_desc": null, "status": "downloaded"},
                {"model_id": "Qwen/Qwen3-Embedding-0.6B", "fullname": "Qwen/Qwen3-Embedding-0.6B", "name": "Qwen3-Embedding-0.6B", "type": "Embedding", "npu_usage": 10,
                 "downloaded_time": 1786628000, "version": 20260611, "need_update": false, "update_desc": null, "status": "running"}
            ]);
            if !with_need_update {
                for r in rows.as_array_mut().unwrap() {
                    r.as_object_mut().unwrap().remove("need_update");
                }
            }
            Json(json!({"object": "list", "data": rows})).into_response()
        }
        // tinyOSWeb testdata/running_models.json: `running` holds ids, `instances.running[]` the
        // detail. An instance is "loading" until it is "running" (types.go:RunningInstance).
        "/api/v1/models/running" => Json(json!({
            "running": ["Qwen/Qwen3.6-35B-A3B-Turbo", "Qwen/Qwen3-Embedding-0.6B"],
            "instances": {"running": [
                {"model_id": "Qwen/Qwen3.6-35B-A3B-Turbo", "instance_id": "i-1", "port": 9098, "npu_usage": 49, "type": "Image-Text-to-Text",
                 "capabilities": ["main"], "status": "running", "display_name": "Qwen3.6-35B-A3B-Turbo", "input": "Text", "output": "Text", "progress": 100},
                {"model_id": "Qwen/Qwen3-Embedding-0.6B", "instance_id": "i-2", "port": 9099, "npu_usage": 10, "type": "Embedding",
                 "capabilities": ["main"], "status": "loading", "display_name": "Qwen3-Embedding-0.6B", "input": "Text", "output": "Text", "progress": 40}
            ]}
        })).into_response(),
        "/api/v1/models/online_models" => Json(json!([
            {"model_id": "Qwen/Qwen3-8B", "name": "Qwen3-8B"},
            {"model_id": "google/gemma-4-26B-A4B-it", "name": "gemma-4-26B-A4B-it", "type": "Image-Text-to-Text", "npu_usage": 37}
        ])).into_response(),
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn spawn(router: Router) -> String {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, router).await.unwrap() });
    url
}

/// One test body: `WOOLLAMA_CONFIG_DIR` and the key env var are process-global.
#[tokio::test]
async fn devices_and_models_read_only_and_keyless_on_the_wire() {
    let seen = Seen::default();
    let up = spawn(Router::new().fallback(any(device)).with_state(Dev(seen.clone(), true))).await;
    // A unit whose rows carry no update field: its update count must be unknown, never 0.
    let old = spawn(Router::new().fallback(any(device)).with_state(Dev(seen.clone(), false))).await;
    // `nokey` needs its own unit: entries that share a management address are one device.
    let nokey = spawn(Router::new().fallback(any(device)).with_state(Dev(seen.clone(), true))).await;
    // A port nothing listens on: an offline unit.
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };

    let cfg = tempfile::tempdir().unwrap();
    std::fs::write(cfg.path().join("recipes.toml"), "").unwrap();
    std::fs::write(cfg.path().join("mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    std::fs::write(
        cfg.path().join("inferencers.toml"),
        format!(
            "[inferencers.puff]\nbase_url=\"{up}\"\nmanagement_url=\"{up}\"\napi_key_env=\"TIINY_WEB_TEST_KEY\"\n\
             [inferencers.pyg]\nbase_url=\"{dead}\"\nmanagement_url=\"{dead}\"\napi_key_env=\"TIINY_WEB_TEST_KEY\"\n\
             [inferencers.old]\nbase_url=\"{old}\"\nmanagement_url=\"{old}\"\napi_key_env=\"TIINY_WEB_TEST_KEY\"\n\
             [inferencers.nokey]\nbase_url=\"{nokey}\"\nmanagement_url=\"{nokey}\"\napi_key_env=\"TIINY_WEB_TEST_UNSET\"\n"
        ),
    )
    .unwrap();
    std::env::set_var("WOOLLAMA_CONFIG_DIR", cfg.path());
    std::env::set_var("TIINY_WEB_TEST_KEY", KEY);
    std::env::remove_var("TIINY_WEB_TEST_UNSET");
    let state = Arc::new(woollama_server::build_state().await);
    let base = spawn(woollama_server::router(state)).await;
    let c = reqwest::Client::new();
    let get = |p: &str| {
        let u = format!("{base}{p}");
        let c = c.clone();
        async move {
            let r = c.get(u).send().await.unwrap();
            (r.status().as_u16(), r.text().await.unwrap())
        }
    };

    // The page is embedded, with no external resource.
    let (st, page) = get("/tiiny/").await;
    assert_eq!(st, 200);
    assert!(page.contains("Tiiny devices"));
    for ext in ["src=\"http", "href=\"http", "url(http", "@import"] {
        assert!(!page.contains(ext), "page loads an outside resource: {ext}");
    }

    // One unit offline, one without its key: each reports its own error; the good one is fine.
    let (st, body) = get("/tiiny/api/devices").await;
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    let dev = |n: &str| v["devices"].as_array().unwrap().iter().find(|d| d["name"] == n).cloned().unwrap_or_else(|| panic!("no {n}: {body}"));
    let puff = dev("puff");
    assert_eq!(puff["ok"], true, "{body}");
    // 4 installed; 1 running + 1 loading (loading is NOT loaded); 1 row with need_update=true.
    assert_eq!(
        (puff["installed_count"].clone(), puff["loaded_count"].clone(), puff["loading_count"].clone(), puff["update_count"].clone()),
        (json!(4), json!(1), json!(1), json!(1))
    );
    assert_eq!(puff["npu_used"], 49.0, "only the running instance counts");
    // No update field on the rows: unknown (null), never 0.
    let old = dev("old");
    assert_eq!(old["ok"], true, "{body}");
    assert!(old["update_count"].is_null(), "update count must be unknown, not {}", old["update_count"]);
    assert_eq!(old["installed_count"], 4);
    assert_eq!(dev("pyg")["ok"], false);
    assert_eq!(dev("pyg")["error"], "installed list: unreachable");
    assert_eq!(dev("nokey")["ok"], false);
    assert!(dev("nokey")["error"].as_str().unwrap().contains("TIINY_WEB_TEST_UNSET"), "names the env var");
    // The openai-only providers built in (no management_url) are not devices.
    assert_eq!(v["devices"].as_array().unwrap().len(), 4, "{body}");

    // Models: installed, loaded with NPU, loading, an update, and a catalog-only row.
    let (st, body) = get("/tiiny/api/devices/puff/models").await;
    assert_eq!(st, 200);
    let m: Value = serde_json::from_str(&body).unwrap();
    assert!(m["catalog_error"].is_null());
    let row = |id: &str| m["models"].as_array().unwrap().iter().find(|r| r["id"] == id).cloned().unwrap_or_else(|| panic!("no {id}: {body}"));
    let big = row("Qwen/Qwen3.6-35B-A3B-Turbo");
    assert_eq!((big["loaded"].clone(), big["loading"].clone(), big["npu_usage"].clone()), (json!(true), json!(false), json!(49.0)));
    assert_eq!(big["version"], "20261110", "version is an integer on the device; shown as text");
    assert!(big.get("alias").is_none(), "neither reference has an alias");
    let emb = row("Qwen/Qwen3-Embedding-0.6B");
    assert_eq!((emb["loaded"].clone(), emb["loading"].clone()), (json!(false), json!(true)), "status loading is not loaded");
    assert_eq!(row("Qwen/Qwen3-ASR-1.7B")["update_available"], true);
    assert_eq!(big["update_available"], false);
    // Unknown, not false, when the row has no need_update.
    let (_, ob) = get("/tiiny/api/devices/old/models").await;
    let om: Value = serde_json::from_str(&ob).unwrap();
    assert!(om["models"][0]["update_available"].is_null(), "{ob}");
    assert_eq!(row("Qwen/Qwen3-8B")["installed"], true, "in both lists: one row, installed");
    let cat = row("google/gemma-4-26B-A4B-it");
    assert_eq!((cat["installed"].clone(), cat["loaded"].clone()), (json!(false), json!(false)));
    assert_eq!(m["models"].as_array().unwrap().len(), 5);

    // An offline unit gives an error in the body, not a failed page.
    let (st, body) = get("/tiiny/api/devices/pyg/models").await;
    assert_eq!(st, 200);
    assert!(body.contains("unreachable"));
    assert_eq!(get("/tiiny/api/devices/nope/models").await.0, 404);
    // Not a device: a built-in inferencer without management_url.
    assert_eq!(get("/tiiny/api/devices/ollama/models").await.0, 404);

    // The key reached the device and never the browser.
    assert!(!page.contains(KEY));
    // (bodies above were all checked by the asserts; check the raw ones again for the key)
    for p in ["/tiiny/api/devices", "/tiiny/api/devices/puff/models", "/tiiny/api/devices/nokey/models"] {
        assert!(!get(p).await.1.contains(KEY), "{p} leaked the key");
    }
    // Read-only: every call the device saw was a GET of a known read path (v1 mobile adds disk
    // and weekly usage; the fit check has its own test in tiiny_mobile.rs).
    let calls = seen.0.lock().unwrap().clone();
    assert!(!calls.is_empty());
    const READ: [&str; 3] = ["GET /api/v1/models/", "GET /api/v1/sys/storage", "GET /api/v1/statistics/week_usage"];
    for c in &calls {
        assert!(READ.iter().any(|p| c.starts_with(p)), "unexpected device call: {c}");
    }
}
