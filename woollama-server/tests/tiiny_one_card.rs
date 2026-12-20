//! Two inferencer entries that point at one physical Tiiny device are one device in
//! `/tiiny/api/devices`, listed with every router entry name that serves it.
//! Red first: before the grouping, the API returned one device per inferencer entry.
//! Its own file because `WOOLLAMA_CONFIG_DIR` and the key env var are process-global.

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::any;
use axum::{Json, Router};
use serde_json::{json, Value};

async fn device(req: axum::extract::Request) -> axum::response::Response {
    match req.uri().path() {
        "/api/v1/models/" => Json(json!({"data": [
            {"model_id": "Qwen/Qwen3-8B", "name": "Qwen3-8B", "type": "Text Generation", "version": 1, "need_update": false, "status": "downloaded"}
        ]})).into_response(),
        "/api/v1/models/running" => Json(json!({"running": [], "instances": {"running": []}})).into_response(),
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
async fn entries_on_one_device_are_one_device() {
    let one = spawn(Router::new().fallback(any(device))).await;
    let two = spawn(Router::new().fallback(any(device))).await;
    let cfg = tempfile::tempdir().unwrap();
    std::fs::write(cfg.path().join("recipes.toml"), "").unwrap();
    std::fs::write(cfg.path().join("mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    // `pyg-embed` is listed first and has a trailing slash: neither may change the grouping.
    std::fs::write(
        cfg.path().join("inferencers.toml"),
        format!(
            "[inferencers.pyg-embed]\nbase_url=\"{one}\"\nmanagement_url=\"{one}/\"\napi_key_env=\"TIINY_CARD_KEY\"\n\
             [inferencers.pyg]\nbase_url=\"{one}\"\nmanagement_url=\"{one}\"\napi_key_env=\"TIINY_CARD_KEY\"\n\
             [inferencers.puff]\nbase_url=\"{two}\"\nmanagement_url=\"{two}\"\napi_key_env=\"TIINY_CARD_KEY\"\n"
        ),
    )
    .unwrap();
    std::env::set_var("WOOLLAMA_CONFIG_DIR", cfg.path());
    std::env::set_var("TIINY_CARD_KEY", "k");
    let state = Arc::new(woollama_server::build_state().await);
    let base = spawn(woollama_server::router(state)).await;
    let get = |p: &str| {
        let u = format!("{base}{p}");
        async move { reqwest::get(u).await.unwrap().text().await.unwrap() }
    };

    let body = get("/tiiny/api/devices").await;
    let v: Value = serde_json::from_str(&body).unwrap();
    let devs = v["devices"].as_array().unwrap();
    assert_eq!(devs.len(), 2, "two physical devices, got: {body}");
    let pyg = devs.iter().find(|d| d["name"] == "pyg").unwrap_or_else(|| panic!("device is named by the shortest entry: {body}"));
    assert_eq!(pyg["served_as"], json!(["pyg", "pyg-embed"]), "{body}");
    assert_eq!(pyg["installed_count"], 1, "the device's own count, not summed: {body}");
    let puff = devs.iter().find(|d| d["name"] == "puff").unwrap();
    assert_eq!(puff["served_as"], json!(["puff"]));

    // Every existing router name still opens its device's model list.
    for n in ["pyg", "pyg-embed", "puff"] {
        let m: Value = serde_json::from_str(&get(&format!("/tiiny/api/devices/{n}/models")).await).unwrap();
        assert_eq!(m["models"].as_array().unwrap().len(), 1, "{n}");
    }
}
