//! The read-only Tiiny web view: `/tiiny/`, `/tiiny/api/devices`, `/tiiny/api/devices/{name}/models`.
//!
//! The fake device speaks the shapes in docs/design/tiiny-web.md. The `running` shape is the
//! measured 0.1.38 one (`instances.running[]` with `model_id`, `npu_usage`). The `/models/` and
//! `online_models` shapes are ASSUMPTIONS (the survey recorded CLI tables, not API JSON).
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

async fn device(State(seen): State<Seen>, req: axum::extract::Request) -> Response {
    seen.0.lock().unwrap().push(format!("{} {}", req.method(), req.uri().path()));
    let headers: &HeaderMap = req.headers();
    if headers.get("authorization").and_then(|v| v.to_str().ok()) != Some(&format!("Bearer {KEY}")) {
        return (StatusCode::UNAUTHORIZED, "no").into_response();
    }
    match req.uri().path() {
        "/api/v1/models/" => Json(json!({"data": [
            {"model_id": "Qwen/Qwen3.6-35B-A3B-Turbo", "name": "Qwen3.6-35B-A3B-Turbo", "type": "Image-Text-to-Text", "version": "20261118", "source": "Store"},
            {"model_id": "Qwen/Qwen3-ASR-1.7B", "name": "Qwen3-ASR-1.7B", "type": "ASR", "npu_usage": 24, "update_available": true},
            {"model_id": "Qwen/Qwen3-8B", "name": "Qwen3-8B", "type": "Text Generation", "npu_usage": 28}
        ]})).into_response(),
        "/api/v1/models/running" => Json(json!({
            "object": "list", "running": ["Qwen/Qwen3.6-35B-A3B-Turbo"], "pending": [],
            "instances": {"running": [{"model_id": "Qwen/Qwen3.6-35B-A3B-Turbo", "npu_usage": 49, "aliases": ["default"]}], "pending": []}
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
    let up = spawn(Router::new().fallback(any(device)).with_state(seen.clone())).await;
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
             [inferencers.nokey]\nbase_url=\"{up}\"\nmanagement_url=\"{up}\"\napi_key_env=\"TIINY_WEB_TEST_UNSET\"\n"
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
    assert_eq!((puff["installed_count"].clone(), puff["loaded_count"].clone(), puff["update_count"].clone()), (json!(3), json!(1), json!(1)));
    assert_eq!(puff["npu_used"], 49.0);
    assert_eq!(dev("pyg")["ok"], false);
    assert_eq!(dev("pyg")["error"], "installed list: unreachable");
    assert_eq!(dev("nokey")["ok"], false);
    assert!(dev("nokey")["error"].as_str().unwrap().contains("TIINY_WEB_TEST_UNSET"), "names the env var");
    // The openai-only providers built in (no management_url) are not devices.
    assert_eq!(v["devices"].as_array().unwrap().len(), 3, "{body}");

    // Models: installed, loaded with alias and NPU, an update, and a catalog-only row.
    let (st, body) = get("/tiiny/api/devices/puff/models").await;
    assert_eq!(st, 200);
    let m: Value = serde_json::from_str(&body).unwrap();
    assert!(m["catalog_error"].is_null());
    let row = |id: &str| m["models"].as_array().unwrap().iter().find(|r| r["id"] == id).cloned().unwrap_or_else(|| panic!("no {id}: {body}"));
    let big = row("Qwen/Qwen3.6-35B-A3B-Turbo");
    assert_eq!((big["loaded"].clone(), big["alias"].clone(), big["npu_usage"].clone()), (json!(true), json!("default"), json!(49.0)));
    assert_eq!(row("Qwen/Qwen3-ASR-1.7B")["update_available"], true);
    assert_eq!(row("Qwen/Qwen3-8B")["installed"], true, "in both lists: one row, installed");
    let cat = row("google/gemma-4-26B-A4B-it");
    assert_eq!((cat["installed"].clone(), cat["loaded"].clone()), (json!(false), json!(false)));
    assert_eq!(m["models"].as_array().unwrap().len(), 4);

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
    // Read-only: every call the device saw was a GET of one of three paths.
    let calls = seen.0.lock().unwrap().clone();
    assert!(!calls.is_empty());
    for c in &calls {
        assert!(c.starts_with("GET /api/v1/models/"), "unexpected device call: {c}");
    }
}
