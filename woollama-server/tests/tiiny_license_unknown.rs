//! When the router host has no Slurm client tools, a device with a configured license shows
//! `state: "unknown"`. The page never guesses "free". Own file: process-global env.

use std::sync::Arc;

use axum::routing::any;
use axum::{Json, Router};
use serde_json::{json, Value};

async fn spawn(router: Router) -> String {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, router).await.unwrap() });
    url
}

#[tokio::test]
async fn no_slurm_tools_means_license_state_unknown() {
    let dev = spawn(Router::new().fallback(any(|| async { Json(json!({"data": [], "running": [], "instances": {"running": []}})) }))).await;
    let cfg = tempfile::tempdir().unwrap();
    std::fs::write(cfg.path().join("recipes.toml"), "").unwrap();
    std::fs::write(cfg.path().join("mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    std::fs::write(
        cfg.path().join("inferencers.toml"),
        format!("[inferencers.pyg]\nbase_url=\"{dev}\"\nmanagement_url=\"{dev}\"\napi_key_env=\"TIINY_NOSLURM_KEY\"\nlicense=\"tiiny-pyg\"\n"),
    )
    .unwrap();
    let empty = tempfile::tempdir().unwrap();
    std::env::set_var("WOOLLAMA_CONFIG_DIR", cfg.path());
    std::env::set_var("WOOLLAMA_SLURM_DIR", empty.path());
    std::env::set_var("TIINY_NOSLURM_KEY", "k");
    let state = Arc::new(woollama_server::build_state().await);
    let base = spawn(woollama_server::router(state)).await;
    let v: Value = reqwest::get(format!("{base}/tiiny/api/devices")).await.unwrap().json().await.unwrap();
    assert_eq!(v["devices"][0]["license"], json!({"name": "tiiny-pyg", "state": "unknown", "holder": null}), "{v}");
}
