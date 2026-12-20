//! The license badge reads `slurm-licenses.json` in the config dir, written by a host timer
//! (the router's container has no Slurm tools). It shows only `held`, `free` or `unknown`:
//! no job id and no job name, because the page is readable by the whole LAN.
//! `unknown` is the answer for a stale, missing, malformed or unlisted entry: never a guess.
//! Own file: `WOOLLAMA_CONFIG_DIR` is process-global. One test fn, scenarios in order.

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

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()
}

#[tokio::test]
async fn badge_follows_the_license_file() {
    let dev = spawn(Router::new().fallback(any(|| async { Json(json!({"data": [], "running": [], "instances": {"running": []}})) }))).await;
    let cfg = tempfile::tempdir().unwrap();
    std::fs::write(cfg.path().join("recipes.toml"), "").unwrap();
    std::fs::write(cfg.path().join("mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    std::fs::write(
        cfg.path().join("inferencers.toml"),
        format!("[inferencers.pyg]\nbase_url=\"{dev}\"\nmanagement_url=\"{dev}\"\napi_key_env=\"TIINY_LICFILE_KEY\"\nlicense=\"tiiny-pyg\"\n"),
    )
    .unwrap();
    std::env::set_var("WOOLLAMA_CONFIG_DIR", cfg.path());
    std::env::set_var("TIINY_LICFILE_KEY", "k");
    let state = Arc::new(woollama_server::build_state().await);
    let base = spawn(woollama_server::router(state)).await;
    let file = cfg.path().join("slurm-licenses.json");

    let badge = |why: &'static str| {
        let base = base.clone();
        async move {
            let body = reqwest::get(format!("{base}/tiiny/api/devices")).await.unwrap().text().await.unwrap();
            let v: Value = serde_json::from_str(&body).unwrap();
            (why, v["devices"][0]["license"].clone(), body)
        }
    };
    let write = |at: u64, lic: Value| std::fs::write(&file, json!({"written_at": at, "licenses": lic}).to_string()).unwrap();

    // Missing file.
    let (why, l, _) = badge("missing file").await;
    assert_eq!(l, json!({"name": "tiiny-pyg", "state": "unknown"}), "{why}");

    // Fresh, used >= total: held. The file's job-ish extras must not reach the response.
    write(now(), json!({"tiiny-pyg": {"total": 1, "used": 1, "job": "4242 bench-run"}, "gpu2080ti": {"total": 1, "used": 0}}));
    let (why, l, body) = badge("fresh held").await;
    assert_eq!(l, json!({"name": "tiiny-pyg", "state": "held"}), "{why}");
    assert!(!body.contains("4242") && !body.contains("bench-run") && !body.contains("holder"), "no job id or name in any response: {body}");

    // Fresh, used < total: free.
    write(now(), json!({"tiiny-pyg": {"total": 1, "used": 0}}));
    assert_eq!(badge("fresh free").await.1, json!({"name": "tiiny-pyg", "state": "free"}));

    // Stale: older than 120 s, even though it says free.
    write(now() - 121, json!({"tiiny-pyg": {"total": 1, "used": 0}}));
    assert_eq!(badge("stale").await.1, json!({"name": "tiiny-pyg", "state": "unknown"}));

    // Just inside the window is still fresh.
    write(now() - 100, json!({"tiiny-pyg": {"total": 1, "used": 1}}));
    assert_eq!(badge("100 s old").await.1, json!({"name": "tiiny-pyg", "state": "held"}));

    // License not listed.
    write(now(), json!({"tiiny-other": {"total": 1, "used": 1}}));
    assert_eq!(badge("unlisted").await.1, json!({"name": "tiiny-pyg", "state": "unknown"}));

    // Malformed: not JSON, wrong shape, missing counts, missing written_at.
    for (why, text) in [
        ("not json", "{".to_string()),
        ("wrong shape", "[1,2]".to_string()),
        ("counts missing", json!({"written_at": now(), "licenses": {"tiiny-pyg": {"total": 1}}}).to_string()),
        ("no written_at", json!({"licenses": {"tiiny-pyg": {"total": 1, "used": 0}}}).to_string()),
    ] {
        std::fs::write(&file, text).unwrap();
        assert_eq!(badge(why).await.1, json!({"name": "tiiny-pyg", "state": "unknown"}), "{why}");
    }
}
