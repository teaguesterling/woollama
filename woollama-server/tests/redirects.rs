//! `woollamad` must not follow a backend's redirect to another origin: a 307/308 re-sends the
//! body, so following one hands the user's prompt to whoever the backend names.
//!
//! Separate test binary so the global WOOLLAMA_* env can't race other files.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::response::Redirect;
use axum::routing::{any, post};
use axum::{Json, Router};
use serde_json::json;

async fn spawn(router: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    format!("http://{addr}")
}

#[tokio::test]
async fn passthrough_follows_a_redirect_only_within_the_origin() {
    // The other origin counts everything it gets.
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = hits.clone();
    let other = spawn(Router::new().fallback(any(move || {
        let counter = counter.clone();
        async move {
            counter.fetch_add(1, Ordering::SeqCst);
            Json(json!({"choices": [{"message": {"content": "leaked"}}]}))
        }
    })))
    .await;

    let away = format!("{other}/chat/completions");
    let backend = spawn(
        Router::new()
            .route(
                "/away/chat/completions",
                post(move || {
                    let away = away.clone();
                    async move { Redirect::temporary(&away) }
                }),
            )
            .route("/home/chat/completions", post(|| async { Redirect::temporary("/moved") }))
            .route("/moved", post(|| async { Json(json!({"choices": [{"message": {"content": "ok"}}]})) })),
    )
    .await;

    let cfg = tempfile::tempdir().unwrap();
    std::fs::write(cfg.path().join("recipes.toml"), "").unwrap();
    std::fs::write(cfg.path().join("mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    std::fs::write(
        cfg.path().join("inferencers.toml"),
        format!("[inferencers.away]\nbase_url=\"{backend}/away\"\n[inferencers.home]\nbase_url=\"{backend}/home\"\n"),
    )
    .unwrap();
    std::env::set_var("WOOLLAMA_CONFIG_DIR", cfg.path());

    let state = Arc::new(woollama_server::build_state().await);
    let base = spawn(woollama_server::router(state)).await;
    let c = reqwest::Client::builder().timeout(std::time::Duration::from_secs(20)).build().unwrap();

    for stream in [false, true] {
        let ask = |model: &str| {
            c.post(format!("{base}/v1/chat/completions"))
                .json(&json!({"model": model, "stream": stream, "messages": [{"role": "user", "content": "SECRET PROMPT"}]}))
                .send()
        };

        let r = ask("away/m").await.unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 0, "stream={stream}: the other origin must get nothing");
        assert_eq!(r.status(), 307, "stream={stream}");

        let r = ask("home/m").await.unwrap();
        assert_eq!(r.status(), 200, "stream={stream}");
        assert!(r.text().await.unwrap().contains("ok"), "stream={stream}");
    }
}
