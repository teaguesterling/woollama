//! Integration tests for `POST /v1/messages` (native Anthropic Messages passthrough).
//!
//! Separate test binary because `WOOLLAMA_CONFIG_DIR` / `WOOLLAMA_TOKEN` are process-global.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Path as AxPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures::StreamExt;
use serde_json::{json, Value};

static ENV: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Default)]
struct DeviceInner {
    running: HashSet<String>,
    started: Vec<String>,
    stopped: Vec<String>,
    in_flight: u32,
    max_in_flight: u32,
    requests: Vec<CapturedRequest>,
    never_finish_start: bool,
}

#[derive(Clone)]
struct CapturedRequest {
    endpoint: String,
    body: Value,
    headers: HashMap<String, String>,
}

#[derive(Clone)]
struct FakeDevice {
    inner: Arc<StdMutex<DeviceInner>>,
    hold_ms: Arc<AtomicU64>,
    sse_payload: Arc<StdMutex<Vec<u8>>>,
}

impl FakeDevice {
    fn new(running: &[&str]) -> Self {
        Self {
            inner: Arc::new(StdMutex::new(DeviceInner {
                running: running.iter().map(|s| s.to_string()).collect(),
                ..Default::default()
            })),
            hold_ms: Arc::new(AtomicU64::new(0)),
            sse_payload: Arc::new(StdMutex::new(Vec::new())),
        }
    }
}

fn capture_headers(headers: &HeaderMap) -> HashMap<String, String> {
    headers
        .iter()
        .filter_map(|(k, v)| v.to_str().ok().map(|s| (k.as_str().to_ascii_lowercase(), s.to_string())))
        .collect()
}

async fn handle_mgmt_get(State(dev): State<FakeDevice>, AxPath(rest): AxPath<String>) -> Response {
    if rest != "running" {
        return (StatusCode::NOT_FOUND, Json(json!({"error": "not found"}))).into_response();
    }
    let running: Vec<String> = dev.inner.lock().unwrap().running.iter().cloned().collect();
    (StatusCode::OK, Json(json!({"object": "list", "running": running, "pending": []}))).into_response()
}

async fn handle_mgmt_post(State(dev): State<FakeDevice>, AxPath(rest): AxPath<String>) -> Response {
    if let Some(id) = rest.strip_suffix("/start") {
        let mut inner = dev.inner.lock().unwrap();
        inner.started.push(id.to_string());
        if !inner.never_finish_start {
            inner.running.insert(id.to_string());
        }
        return (StatusCode::OK, Json(json!({"ok": true}))).into_response();
    }
    if let Some(id) = rest.strip_suffix("/stop") {
        let mut inner = dev.inner.lock().unwrap();
        inner.stopped.push(id.to_string());
        inner.running.remove(id);
        return (StatusCode::OK, Json(json!({"ok": true}))).into_response();
    }
    (StatusCode::NOT_FOUND, Json(json!({"error": "not found"}))).into_response()
}

async fn handle_chat(State(dev): State<FakeDevice>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    {
        let mut inner = dev.inner.lock().unwrap();
        inner.requests.push(CapturedRequest {
            endpoint: "chat".to_string(),
            body: body.clone(),
            headers: capture_headers(&headers),
        });
        inner.in_flight += 1;
        inner.max_in_flight = inner.max_in_flight.max(inner.in_flight);
    }
    let hold = dev.hold_ms.load(Ordering::SeqCst);
    if hold > 0 {
        tokio::time::sleep(Duration::from_millis(hold)).await;
    }
    dev.inner.lock().unwrap().in_flight -= 1;
    (
        StatusCode::OK,
        Json(json!({"id": "chatcmpl-1", "choices": [{"message": {"content": "ok"}}]})),
    )
        .into_response()
}

async fn handle_messages(State(dev): State<FakeDevice>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    {
        let mut inner = dev.inner.lock().unwrap();
        inner.requests.push(CapturedRequest {
            endpoint: "messages".to_string(),
            body: body.clone(),
            headers: capture_headers(&headers),
        });
        inner.in_flight += 1;
        inner.max_in_flight = inner.max_in_flight.max(inner.in_flight);
    }

    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if stream {
        let payload = dev.sse_payload.lock().unwrap().clone();
        let hold = dev.hold_ms.load(Ordering::SeqCst);
        let inner = dev.inner.clone();
        // Split into multiple chunks to exercise SSE buffering/pass-through and hold in_flight
        // until the stream finishes.
        let s = async_stream::stream! {
            let mid = payload.len() / 2;
            if mid > 0 {
                yield Ok::<Bytes, std::io::Error>(Bytes::copy_from_slice(&payload[..mid]));
            }
            if hold > 0 {
                tokio::time::sleep(Duration::from_millis(hold)).await;
            }
            yield Ok::<Bytes, std::io::Error>(Bytes::copy_from_slice(&payload[mid..]));
            inner.lock().unwrap().in_flight -= 1;
        };
        return Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .body(Body::from_stream(s))
            .unwrap();
    }

    let hold = dev.hold_ms.load(Ordering::SeqCst);
    if hold > 0 {
        tokio::time::sleep(Duration::from_millis(hold)).await;
    }
    dev.inner.lock().unwrap().in_flight -= 1;

    (
        StatusCode::OK,
        Json(json!({
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [{"type": "text", "text": "hello from device"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        })),
    )
        .into_response()
}

async fn spawn_router(router: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    format!("http://{addr}")
}

async fn spawn_device(dev: FakeDevice) -> String {
    spawn_router(
        Router::new()
            .route("/api/v1/models/{*rest}", get(handle_mgmt_get).post(handle_mgmt_post))
            .route("/openai/v1/chat/completions", post(handle_chat))
            .route("/anthropic/v1/messages", post(handle_messages))
            .route("/v1/messages", post(handle_messages))
            .with_state(dev),
    )
    .await
}

async fn boot_woollama(toml_body: &str, with_auth: bool) -> (String, tempfile::TempDir) {
    let cfg = tempfile::tempdir().unwrap();
    std::fs::write(cfg.path().join("recipes.toml"), "").unwrap();
    std::fs::write(cfg.path().join("mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    std::fs::write(cfg.path().join("inferencers.toml"), toml_body).unwrap();

    let state = {
        std::env::set_var("WOOLLAMA_CONFIG_DIR", cfg.path());
        std::env::set_var("WOOLLAMA_STATE_DIR", cfg.path());
        Arc::new(woollama_server::build_state().await)
    };
    let app = if with_auth {
        woollama_server::router(state)
            .layer(axum::middleware::from_fn(woollama_server::auth::require_surface_auth))
    } else {
        woollama_server::router(state)
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
            .await
            .unwrap()
    });
    (base, cfg)
}

#[tokio::test]
async fn routing_model_mapping_headers_and_4xx() {
    let _env = ENV.lock().await;
    std::env::remove_var("WOOLLAMA_TOKEN");
    std::env::set_var("TEST_TIINY_KEY", "dev-secret-key");

    let dev = FakeDevice::new(&["qwen3-8b"]);
    let dev_url = spawn_device(dev.clone()).await;

    let toml_cfg = format!(
        r#"
[inferencers.tiiny]
base_url = "{dev_url}/openai/v1"
anthropic_base_url = "{dev_url}/anthropic/v1"
management_url = "{dev_url}"
api_key_env = "TEST_TIINY_KEY"
parallel = 1
pool_max = 2
queue_timeout = 5

[inferencers.tiiny.virtual]
default = "qwen3-32b"
coder = "qwen3-coder-30b"

[inferencers.tiiny.capabilities]
embedding = ["*embed*"]

[inferencers.plain]
base_url = "{dev_url}/openai/v1"
"#
    );
    let (base, _cfg) = boot_woollama(&toml_cfg, false).await;
    let client = reqwest::Client::new();

    // 1) Concrete model routing + anthropic-version + upstream Bearer auth + served headers.
    let resp = client
        .post(format!("{base}/v1/messages"))
        .header("anthropic-version", "2023-06-01")
        .header("anthropic-beta", "tools-2024-04-04")
        .header("x-woollama-caller", "claude-cli")
        .json(&json!({
            "model": "tiiny/qwen3-8b",
            "max_tokens": 128,
            "system": "Be terse.",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers().get("x-woollama-route").unwrap(), "tiiny");
    assert_eq!(resp.headers().get("x-woollama-model").unwrap(), "qwen3-8b");
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["content"][0]["text"], "hello from device");
    assert_eq!(body["model"], "qwen3-8b");

    {
        let inner = dev.inner.lock().unwrap();
        let last = inner.requests.last().unwrap();
        assert_eq!(last.endpoint, "messages");
        assert_eq!(last.body["model"], "qwen3-8b");
        assert_eq!(last.body["system"], "Be terse.");
        assert_eq!(last.headers.get("authorization").map(String::as_str), Some("Bearer dev-secret-key"));
        assert_eq!(last.headers.get("anthropic-version").map(String::as_str), Some("2023-06-01"));
        assert_eq!(last.headers.get("anthropic-beta").map(String::as_str), Some("tools-2024-04-04"));
        assert_eq!(last.headers.get("x-woollama-caller").map(String::as_str), Some("claude-cli"));
    }

    // 2) Virtual `default` resolves to resident `qwen3-8b` (without loading `qwen3-32b`).
    let resp = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "tiiny/default",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers().get("x-woollama-model").unwrap(), "qwen3-8b");

    // 3) Virtual alias `coder` maps to `qwen3-coder-30b` and loads it on demand.
    let resp = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "tiiny/coder",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers().get("x-woollama-model").unwrap(), "qwen3-coder-30b");
    assert!(dev.inner.lock().unwrap().started.contains(&"qwen3-coder-30b".to_string()));

    // 4) Device/inferencer WITHOUT `anthropic_base_url` returns a clear 4xx (not translated).
    let resp = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "plain/some-model",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);

    // 5) Unknown namespace returns 400.
    let resp = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "nonexistent/foo",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);

    // 6) Non-chat capability model refused with 400.
    let resp = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "tiiny/bge-embed-large",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);

    std::env::remove_var("TEST_TIINY_KEY");
}

#[tokio::test]
async fn surface_auth_gates_v1_messages() {
    let _env = ENV.lock().await;
    let dev = FakeDevice::new(&["qwen3-8b"]);
    let dev_url = spawn_device(dev.clone()).await;

    let toml_cfg = format!(
        r#"
[inferencers.tiiny]
base_url = "{dev_url}/openai/v1"
anthropic_base_url = "{dev_url}/anthropic/v1"
"#
    );
    std::env::set_var("WOOLLAMA_TOKEN", "surface-secret");
    let (base, _cfg) = boot_woollama(&toml_cfg, true).await;
    let client = reqwest::Client::new();

    let payload = json!({
        "model": "tiiny/qwen3-8b",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}]
    });

    let r = client.post(format!("{base}/v1/messages")).json(&payload).send().await.unwrap();
    assert_eq!(r.status(), 401);

    let r = client
        .post(format!("{base}/v1/messages"))
        .bearer_auth("wrong")
        .json(&payload)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 401);

    let r = client
        .post(format!("{base}/v1/messages"))
        .bearer_auth("surface-secret")
        .json(&payload)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    // Surface token must NOT be forwarded to the device.
    assert!(!dev.inner.lock().unwrap().requests[0].headers.contains_key("authorization"));

    std::env::remove_var("WOOLLAMA_TOKEN");
}

#[tokio::test]
async fn sse_stream_with_tool_use_passed_through_byte_exact() {
    let _env = ENV.lock().await;
    std::env::remove_var("WOOLLAMA_TOKEN");

    let dev = FakeDevice::new(&["qwen3-8b"]);
    let raw_sse = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"qwen3-8b\",\"stop_reason\":null}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_01\",\"name\":\"get_weather\",\"input\":{}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\\\"SF\\\"}\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":12}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n"
    );
    *dev.sse_payload.lock().unwrap() = raw_sse.as_bytes().to_vec();
    let dev_url = spawn_device(dev).await;

    let toml_cfg = format!(
        r#"
[inferencers.tiiny]
base_url = "{dev_url}/openai/v1"
anthropic_base_url = "{dev_url}/anthropic/v1"
management_url = "{dev_url}"
parallel = 1
"#
    );
    let (base, _cfg) = boot_woollama(&toml_cfg, false).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "tiiny/qwen3-8b",
            "max_tokens": 128,
            "stream": true,
            "messages": [{"role": "user", "content": "weather in SF?"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let ct = resp.headers().get("content-type").unwrap().to_str().unwrap().to_string();
    assert!(ct.contains("text/event-stream"), "got content-type {ct}");

    let mut received = Vec::new();
    let mut bs = resp.bytes_stream();
    while let Some(chunk) = bs.next().await {
        received.extend_from_slice(&chunk.unwrap());
    }
    assert_eq!(received, raw_sse.as_bytes());
}

#[tokio::test]
async fn device_gate_eviction_and_load_timeout_apply_to_v1_messages() {
    let _env = ENV.lock().await;
    std::env::remove_var("WOOLLAMA_TOKEN");

    // 1) Shared device gate between /v1/messages (streaming) and /v1/chat/completions,
    //    plus pool_max=1 eviction and queue_timeout=0.05 backpressure.
    let dev = FakeDevice::new(&["model-a"]);
    dev.hold_ms.store(120, Ordering::SeqCst);
    *dev.sse_payload.lock().unwrap() =
        b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_vec();
    let dev_url = spawn_device(dev.clone()).await;

    let toml_cfg = format!(
        r#"
[inferencers.tiiny]
base_url = "{dev_url}/openai/v1"
anthropic_base_url = "{dev_url}/anthropic/v1"
management_url = "{dev_url}"
parallel = 1
pool_max = 1
queue_max = 4
queue_timeout = 0.5
load_timeout = 0.05
"#
    );
    let (base, _cfg) = boot_woollama(&toml_cfg, false).await;
    let client = reqwest::Client::new();

    // Launch a streaming /v1/messages and a /v1/chat/completions concurrently.
    let c1 = client.clone();
    let b1 = base.clone();
    let t1 = tokio::spawn(async move {
        let r = c1
            .post(format!("{b1}/v1/messages"))
            .json(&json!({"model": "tiiny/model-a", "max_tokens": 8, "stream": true, "messages": []}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 200);
        let _ = r.bytes().await.unwrap();
    });
    let c2 = client.clone();
    let b2 = base.clone();
    let t2 = tokio::spawn(async move {
        let r = c2
            .post(format!("{b2}/v1/chat/completions"))
            .json(&json!({"model": "tiiny/model-a", "messages": []}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 200);
    });
    t1.await.unwrap();
    t2.await.unwrap();
    assert_eq!(dev.inner.lock().unwrap().max_in_flight, 1, "device gate must serialize across routes");

    // 2) Eviction: pool_max=1, requesting model-b stops model-a and starts model-b.
    dev.hold_ms.store(0, Ordering::SeqCst);
    let r = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({"model": "tiiny/model-b", "max_tokens": 8, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    {
        let inner = dev.inner.lock().unwrap();
        assert!(inner.stopped.contains(&"model-a".to_string()));
        assert!(inner.started.contains(&"model-b".to_string()));
    }

    // 3) load_timeout=0.05: a model that is still starting is a reason to come back, so 503.
    dev.inner.lock().unwrap().never_finish_start = true;
    let r = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({"model": "tiiny/model-c", "max_tokens": 8, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 503);
    assert_eq!(r.headers()["retry-after"], "30");
}

#[tokio::test]
async fn builtin_anthropic_sends_x_api_key_and_anthropic_version() {
    let _env = ENV.lock().await;
    std::env::remove_var("WOOLLAMA_TOKEN");
    std::env::set_var("ANTHROPIC_API_KEY", "sk-ant-test-key");

    let dev = FakeDevice::new(&[]);
    let dev_url = spawn_device(dev.clone()).await;

    let toml_cfg = format!(
        r#"
[inferencers.anthropic]
base_url = "{dev_url}/v1"
"#
    );
    let (base, _cfg) = boot_woollama(&toml_cfg, false).await;
    let client = reqwest::Client::new();

    let r = client
        .post(format!("{base}/v1/messages"))
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "anthropic/claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);

    let inner = dev.inner.lock().unwrap();
    let last = inner.requests.last().expect("upstream request recorded");
    assert_eq!(last.headers.get("x-api-key").map(String::as_str), Some("sk-ant-test-key"));
    assert!(
        !last.headers.contains_key("authorization"),
        "built-in anthropic must not send Authorization: Bearer on /v1/messages, saw {:?}",
        last.headers
    );
    assert_eq!(
        last.headers.get("anthropic-version").map(String::as_str),
        Some("2023-06-01")
    );
}

fn assert_anthropic_error(status: StatusCode, body: &Value, expected_status: u16, expected_type: &str) {
    assert_eq!(status.as_u16(), expected_status, "unexpected status, body={body}");
    assert_eq!(body.get("type").and_then(Value::as_str), Some("error"), "expected top-level type=error, body={body}");
    let err = body.get("error").expect("expected error object");
    assert_eq!(err.get("type").and_then(Value::as_str), Some(expected_type), "unexpected error.type, body={body}");
    assert!(
        err.get("message").and_then(Value::as_str).is_some_and(|m| !m.is_empty()),
        "expected non-empty error.message, body={body}"
    );
}

#[tokio::test]
async fn woollama_errors_on_v1_messages_use_anthropic_shape() {
    let _env = ENV.lock().await;

    // 1) Auth fail (401) uses Anthropic error shape.
    std::env::set_var("WOOLLAMA_TOKEN", "secret-tok");
    let (auth_base, _auth_cfg) = boot_woollama("", true).await;
    let client = reqwest::Client::new();
    let r = client
        .post(format!("{auth_base}/v1/messages"))
        .json(&json!({"model": "anthropic/claude-sonnet-4-6", "max_tokens": 8, "messages": []}))
        .send()
        .await
        .unwrap();
    let status = r.status();
    let body: Value = r.json().await.unwrap();
    assert_anthropic_error(status, &body, 401, "authentication_error");
    std::env::remove_var("WOOLLAMA_TOKEN");

    // 2) Bad model (unknown namespace -> 400) and no device (no anthropic_base_url -> 400).
    let dev = FakeDevice::new(&["m1"]);
    dev.hold_ms.store(150, Ordering::SeqCst);
    let dev_url = spawn_device(dev.clone()).await;
    let toml_cfg = format!(
        r#"
[inferencers.tiiny]
base_url = "{dev_url}/openai/v1"
anthropic_base_url = "{dev_url}/anthropic/v1"
management_url = "{dev_url}"
parallel = 1
queue_max = 1
queue_timeout = 0.05

[inferencers.plain]
base_url = "{dev_url}/openai/v1"
"#
    );
    let (base, _cfg) = boot_woollama(&toml_cfg, false).await;

    let r = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({"model": "nonexistent/foo", "max_tokens": 8, "messages": []}))
        .send()
        .await
        .unwrap();
    let status = r.status();
    let body: Value = r.json().await.unwrap();
    assert_anthropic_error(status, &body, 400, "invalid_request_error");

    let r = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({"model": "plain/m1", "max_tokens": 8, "messages": []}))
        .send()
        .await
        .unwrap();
    let status = r.status();
    let body: Value = r.json().await.unwrap();
    assert_anthropic_error(status, &body, 400, "invalid_request_error");

    // 3) Queue timeout / backpressure (503 + Retry-After) uses Anthropic error shape.
    let c1 = client.clone();
    let b1 = base.clone();
    let t1 = tokio::spawn(async move {
        c1.post(format!("{b1}/v1/messages"))
            .json(&json!({"model": "tiiny/m1", "max_tokens": 8, "messages": []}))
            .send()
            .await
            .unwrap()
    });
    // Give t1 a moment to enter the single-slot gate.
    tokio::time::sleep(Duration::from_millis(20)).await;
    let r = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({"model": "tiiny/m1", "max_tokens": 8, "messages": []}))
        .send()
        .await
        .unwrap();
    let status = r.status();
    assert!(r.headers().contains_key("retry-after"), "503 must include Retry-After");
    let body: Value = r.json().await.unwrap();
    assert_anthropic_error(status, &body, 503, "overloaded_error");
    let _ = t1.await;
}
