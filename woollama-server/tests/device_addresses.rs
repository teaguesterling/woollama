//! `/<name>/v1/...`: an address for each configured inferencer, with the backend's real model ids.
//!
//! The property that matters most is that an address is NOT a second way into a device. It must
//! share the pool and the gate with `/v1` + `<name>/<model>`, because overlapping requests are what
//! wedges a one-request-at-a-time device.
//!
//! `WOOLLAMA_CONFIG_DIR` is process-global, so `ENV` is held while a router reads its config.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::StreamExt;
use serde_json::{json, Value};

static ENV: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Default)]
struct Inner {
    /// Rows of `GET /api/v1/models/`: id and the device's own word for the kind of model.
    installed: Vec<(String, Option<String>)>,
    running: BTreeSet<String>,
    started: Vec<String>,
    /// (endpoint, model) of every request that reached the backend.
    served: Vec<(String, String)>,
    in_flight: u32,
    max_in_flight: u32,
    list_reads: u32,
    list_fails: bool,
    /// The list endpoint accepts a connection and does not answer.
    list_mute: bool,
    /// `running` is refused, as a device does after its key changed.
    running_fails: bool,
    /// `start` is accepted, and the model never becomes `running`.
    start_hangs: bool,
    /// `start` is refused with a 500.
    start_fails: bool,
    /// The model service accepts a connection and does not answer.
    mute: bool,
    hold: Duration,
}

#[derive(Clone)]
struct Device {
    inner: Arc<Mutex<Inner>>,
    url: String,
}

impl Device {
    fn with<T>(&self, f: impl FnOnce(&mut Inner) -> T) -> T {
        f(&mut self.inner.lock().unwrap())
    }
    fn served(&self) -> Vec<(String, String)> {
        self.with(|i| i.served.clone())
    }
    fn last_model(&self) -> String {
        self.served().last().expect("no request reached the backend").1.clone()
    }
}

type Shared = Arc<Mutex<Inner>>;

async fn models_get(State(st): State<Shared>, Path(rest): Path<String>) -> Response {
    if st.lock().unwrap().mute {
        tokio::time::sleep(Duration::from_secs(20)).await;
    }
    let i = st.lock().unwrap();
    if rest != "running" {
        return StatusCode::NOT_FOUND.into_response();
    }
    if i.running_fails {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let ids: Vec<&String> = i.running.iter().collect();
    let mut detail: Vec<Value> = ids.iter().map(|id| json!({"model_id": id, "status": "running"})).collect();
    detail.extend(i.started.iter().filter(|id| !i.running.contains(*id)).map(|id| json!({"model_id": id, "status": "loading"})));
    Json(json!({"running": ids, "instances": {"running": detail}})).into_response()
}

async fn models_list(State(st): State<Shared>) -> Response {
    if st.lock().unwrap().list_mute {
        tokio::time::sleep(Duration::from_secs(20)).await;
    }
    let mut i = st.lock().unwrap();
    i.list_reads += 1;
    if i.list_fails {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    let rows: Vec<Value> = i
        .installed
        .iter()
        .map(|(id, kind)| match kind {
            Some(k) => json!({"model_id": id, "type": k}),
            None => json!({"model_id": id}),
        })
        .collect();
    Json(json!(rows)).into_response()
}

async fn models_post(State(st): State<Shared>, Path(rest): Path<String>) -> Response {
    let mut i = st.lock().unwrap();
    if let Some(id) = rest.strip_suffix("/start") {
        if i.start_fails {
            return (StatusCode::INTERNAL_SERVER_ERROR, "npu says no").into_response();
        }
        i.started.push(id.to_string());
        if !i.start_hangs {
            i.running.insert(id.to_string());
        }
    } else if let Some(id) = rest.strip_suffix("/stop") {
        i.running.remove(id);
    } else {
        return StatusCode::NOT_FOUND.into_response();
    }
    Json(json!({"ok": true})).into_response()
}

/// Leaves the count when the request ends OR when the response body is dropped.
struct InFlight(Shared);
impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.lock().unwrap().in_flight -= 1;
    }
}

async fn serve(st: Shared, endpoint: &str, body: Value) -> Response {
    let model = body["model"].as_str().unwrap_or("").to_string();
    let hold = {
        let mut i = st.lock().unwrap();
        i.served.push((endpoint.to_string(), model.clone()));
        i.in_flight += 1;
        i.max_in_flight = i.max_in_flight.max(i.in_flight);
        i.hold
    };
    let guard = InFlight(st.clone());
    if body["stream"] == true {
        // One event, then silence: only a client that goes away ends it.
        let first = futures::stream::once(async { Ok::<_, std::io::Error>("data: {\"n\":1}\n\n".to_string()) });
        let rest = futures::stream::unfold(guard, |g| async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            Some((Ok(": still here\n\n".to_string()), g))
        });
        return ([("content-type", "text/event-stream")], Body::from_stream(first.chain(rest))).into_response();
    }
    tokio::time::sleep(hold).await;
    drop(guard);
    Json(json!({"model": model, "choices": [{"message": {"role": "assistant", "content": "ok"}}]})).into_response()
}

async fn chat(State(st): State<Shared>, Json(b): Json<Value>) -> Response {
    serve(st, "chat", b).await
}
async fn embed(State(st): State<Shared>, Json(b): Json<Value>) -> Response {
    serve(st, "embeddings", b).await
}
async fn image(State(st): State<Shared>, Json(b): Json<Value>) -> Response {
    serve(st, "images", b).await
}
async fn catalog(State(st): State<Shared>) -> Response {
    let i = st.lock().unwrap();
    let rows: Vec<Value> = i.installed.iter().map(|(id, _)| json!({"id": id})).collect();
    Json(json!({"data": rows})).into_response()
}

async fn spawn(router: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    format!("http://{addr}")
}

/// A device with `installed` models, of which `running` are loaded.
async fn device(installed: &[(&str, &str)], running: &[&str]) -> Device {
    let inner = Arc::new(Mutex::new(Inner {
        installed: installed
            .iter()
            .map(|(id, k)| (id.to_string(), (!k.is_empty()).then(|| k.to_string())))
            .collect(),
        running: running.iter().map(|s| s.to_string()).collect(),
        hold: Duration::from_millis(200),
        ..Default::default()
    }));
    let app = Router::new()
        .route("/api/v1/models/", get(models_list))
        .route("/api/v1/models/{*rest}", get(models_get).post(models_post))
        .route("/v1/models", get(catalog))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/embeddings", post(embed))
        .route("/v1/images/generations", post(image))
        .with_state(inner.clone());
    Device { inner, url: spawn(app).await }
}

const CHAT: (&str, &str) = ("vendor/chat-1", "Text Generation");
const EMBED: (&str, &str) = ("vendor/embed-1", "Text Embedding");

fn block(name: &str, dev: &Device, more: &str) -> String {
    format!("[inferencers.{name}]\nbase_url = \"{u}/v1\"\nmanagement_url = \"{u}\"\n{more}\n", u = dev.url)
}

async fn router_with(inferencers: &str) -> String {
    router_env(inferencers, &[]).await
}

/// `env` is set only while the router is built: that is when it is read.
async fn router_env(inferencers: &str, env: &[(&str, &str)]) -> String {
    router_recipes(inferencers, "", env).await
}

async fn router_recipes(inferencers: &str, recipes: &str, env: &[(&str, &str)]) -> String {
    let cfg = tempfile::tempdir().unwrap();
    std::fs::write(cfg.path().join("recipes.toml"), recipes).unwrap();
    std::fs::write(cfg.path().join("mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    std::fs::write(cfg.path().join("inferencers.toml"), inferencers).unwrap();
    let state = {
        let _env = ENV.lock().await;
        std::env::set_var("WOOLLAMA_CONFIG_DIR", cfg.path());
        env.iter().for_each(|(k, v)| std::env::set_var(k, v));
        let state = woollama_server::build_state().await;
        env.iter().for_each(|(k, _)| std::env::remove_var(k));
        state
    };
    spawn(woollama_server::router(Arc::new(state))).await
}

/// `device-a` (a device, with a favourite) and `plain` (no management address).
async fn two_blocks(dev: &Device) -> String {
    let plain = format!("[inferencers.plain]\nbase_url = \"{}/v1\"\ndiscover = true\n", dev.url);
    router_with(&(block("device-a", dev, "virtual = { default = \"vendor/chat-1\" }") + &plain)).await
}

struct Reply {
    status: u16,
    headers: reqwest::header::HeaderMap,
    body: Value,
}
impl Reply {
    async fn of(r: reqwest::Response) -> Reply {
        let (status, headers) = (r.status().as_u16(), r.headers().clone());
        let text = r.text().await.unwrap();
        Reply { status, headers, body: serde_json::from_str(&text).unwrap_or(Value::String(text)) }
    }
    fn code(&self) -> &str {
        self.body["error"]["code"].as_str().unwrap_or("-")
    }
    fn message(&self) -> &str {
        self.body["error"]["message"].as_str().unwrap_or("-")
    }
}

async fn send(base: &str, path: &str, body: Value) -> Reply {
    Reply::of(reqwest::Client::new().post(format!("{base}{path}")).json(&body).send().await.unwrap()).await
}
async fn fetch(base: &str, path: &str) -> Reply {
    Reply::of(reqwest::get(format!("{base}{path}")).await.unwrap()).await
}
fn ask(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

// --- the address ---------------------------------------------------------------

#[tokio::test]
async fn a_real_model_name_works_at_the_devices_own_address() {
    let dev = device(&[CHAT, EMBED], &["vendor/chat-1"]).await;
    let base = two_blocks(&dev).await;

    let r = send(&base, "/device-a/v1/chat/completions", ask("vendor/chat-1")).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.headers["x-woollama-route"], "device-a");
    assert_eq!(r.headers["x-woollama-model"], "vendor/chat-1");
    assert_eq!(dev.last_model(), "vendor/chat-1", "the backend must see its own id, with no prefix");

    let r = send(&base, "/device-a/v1/chat/completions", ask("default")).await;
    assert_eq!((r.status, dev.last_model().as_str()), (200, "vendor/chat-1"));

    // Someone who still types the old form gets what they meant.
    let r = send(&base, "/device-a/v1/chat/completions", ask("device-a/vendor/chat-1")).await;
    assert_eq!((r.status, dev.last_model().as_str()), (200, "vendor/chat-1"), "{}", r.body);

    let r = send(&base, "/device-a/v1/embeddings", json!({"model": "vendor/embed-1", "input": "x"})).await;
    assert_eq!((r.status, dev.last_model().as_str()), (200, "vendor/embed-1"), "{}", r.body);

    // A block with no management address has an address too.
    let r = send(&base, "/plain/v1/chat/completions", ask("vendor/chat-1")).await;
    assert_eq!((r.status, dev.last_model().as_str()), (200, "vendor/chat-1"), "{}", r.body);

    // And the old form at the old address still works.
    let r = send(&base, "/v1/chat/completions", ask("device-a/vendor/chat-1")).await;
    assert_eq!((r.status, dev.last_model().as_str()), (200, "vendor/chat-1"), "{}", r.body);
}

#[tokio::test]
async fn the_address_and_v1_never_put_two_requests_on_one_device() {
    let dev = device(&[CHAT, EMBED], &["vendor/chat-1", "vendor/embed-1"]).await;
    let base = two_blocks(&dev).await;
    let (a, b, c) = tokio::join!(
        send(&base, "/device-a/v1/chat/completions", ask("vendor/chat-1")),
        send(&base, "/v1/chat/completions", ask("device-a/vendor/chat-1")),
        send(&base, "/device-a/v1/embeddings", json!({"model": "vendor/embed-1", "input": "x"})),
    );
    assert_eq!((a.status, b.status, c.status), (200, 200, 200));
    assert_eq!(dev.served().len(), 3);
    assert_eq!(dev.with(|i| i.max_in_flight), 1, "an address must share the device's queue");
}

#[tokio::test]
async fn a_stream_that_the_client_drops_frees_the_device() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    let base = two_blocks(&dev).await;
    let mut body = ask("vendor/chat-1");
    body["stream"] = json!(true);
    let r = reqwest::Client::new()
        .post(format!("{base}/device-a/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let mut s = r.bytes_stream();
    assert!(s.next().await.unwrap().unwrap().starts_with(b"data:"));
    drop(s);
    let started = Instant::now();
    let r = send(&base, "/device-a/v1/chat/completions", ask("vendor/chat-1")).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(started.elapsed() < Duration::from_secs(5), "took {:?}", started.elapsed());
}

#[tokio::test]
async fn an_unknown_address_says_which_ones_exist() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    let base = two_blocks(&dev).await;
    for path in ["/device-z/v1/chat/completions", "/device-z/v1/anything/else"] {
        for r in [send(&base, path, ask("x")).await, fetch(&base, path).await] {
            assert_eq!((r.status, r.code()), (404, "unknown_device"), "{path}: {}", r.body);
            assert!(r.message().contains("\"device-z\""), "{}", r.message());
            assert!(r.message().contains("device-a, plain"), "{}", r.message());
        }
    }
    // A provider that is built in, and that nobody wrote a block for, has no address: a request
    // must not reach a paid service that the operator never named.
    let r = send(&base, "/openai/v1/chat/completions", ask("x")).await;
    assert_eq!((r.status, r.code()), (404, "unknown_device"), "{}", r.body);
    // A known device, a path that is not served there.
    let r = send(&base, "/device-a/v1/responses", json!({"model": "vendor/chat-1", "input": "x"})).await;
    assert_eq!((r.status, r.code()), (404, "unknown_path"), "{}", r.body);
    assert!(dev.served().is_empty());
}

#[tokio::test]
async fn a_slash_at_the_end_changes_nothing() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    let base = two_blocks(&dev).await;
    assert_eq!(fetch(&base, "/device-a/v1/models/").await.status, 200);
    assert_eq!(send(&base, "/device-a/v1/chat/completions/", ask("vendor/chat-1")).await.status, 200);
    let r = send(&base, "/device-a/v1/messages/", ask("vendor/none")).await;
    assert_eq!(r.body["type"], "error", "messages keeps its form: {}", r.body);
    // A base URL with nothing behind it still says what is wrong.
    for (path, code) in [("/device-a/v1", "unknown_path"), ("/device-a/v1/", "unknown_path"), ("/device-z/v1", "unknown_device")] {
        let r = fetch(&base, path).await;
        assert_eq!((r.status, r.code()), (404, code), "{path}: {}", r.body);
    }
}

#[tokio::test]
async fn a_real_id_that_starts_with_the_address_keeps_its_name() {
    // OpenRouter has a model `openrouter/auto`.
    let dev = device(&[CHAT, ("device-a/auto", "Text Generation"), ("plain/auto", "")], &[]).await;
    let base = two_blocks(&dev).await;
    for name in ["device-a", "plain"] {
        let path = format!("/{name}/v1/chat/completions");
        for (asked, sent) in [(format!("{name}/auto"), format!("{name}/auto")), (format!("{name}/vendor/chat-1"), "vendor/chat-1".into())] {
            let r = send(&base, &path, ask(&asked)).await;
            assert_eq!((r.status, dev.last_model()), (200, sent), "{asked}: {}", r.body);
        }
    }
}

#[tokio::test]
async fn a_request_with_no_usable_model_is_a_400_and_reaches_no_device() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    let base = two_blocks(&dev).await;
    for body in [json!({}), json!({"model": ""}), json!({"model": 7}), json!({"model": "device-a/"}), json!([]), json!("x")] {
        for path in ["chat/completions", "embeddings", "images/generations", "messages"] {
            let r = send(&base, &format!("/device-a/v1/{path}"), body.clone()).await;
            assert_eq!(r.status, 400, "{path} {body}: {}", r.body);
        }
    }
    assert!(dev.served().is_empty() && dev.with(|i| i.started.is_empty()));
}

#[tokio::test]
async fn messages_keeps_the_anthropic_error_form() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    let base = two_blocks(&dev).await;
    for (path, status) in [("/device-a/v1/messages", 400), ("/device-z/v1/messages", 404)] {
        let r = send(&base, path, ask("vendor/chat-1")).await;
        assert_eq!((r.status, &r.body["type"]), (status, &json!("error")), "{path}: {}", r.body);
        assert!(r.body["error"]["message"].is_string(), "{}", r.body);
    }
}

// --- what is installed ---------------------------------------------------------

fn ids(r: &Reply) -> Vec<&str> {
    r.body["data"].as_array().unwrap_or_else(|| panic!("{}", r.body)).iter().map(|m| m["id"].as_str().unwrap()).collect()
}
fn entry<'a>(r: &'a Reply, id: &str) -> &'a Value {
    r.body["data"].as_array().unwrap().iter().find(|m| m["id"] == id).unwrap_or_else(|| panic!("no {id} in {}", r.body))
}

#[tokio::test]
async fn the_address_lists_what_the_device_has_installed() {
    let dev = device(&[CHAT, EMBED, ("vendor/odd-1", "")], &["vendor/chat-1"]).await;
    let base = two_blocks(&dev).await;
    let r = fetch(&base, "/device-a/v1/models").await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(ids(&r), ["default", "vendor/chat-1", "vendor/embed-1", "vendor/odd-1"]);
    assert_eq!(
        entry(&r, "vendor/chat-1"),
        &json!({"id": "vendor/chat-1", "object": "model", "owned_by": "device-a", "kind": "Text Generation", "loaded": true})
    );
    assert_eq!(entry(&r, "vendor/embed-1")["loaded"], false);
    assert!(entry(&r, "vendor/odd-1").get("kind").is_none(), "no kind means the device gave none");
    fetch(&base, "/device-a/v1/models").await;
    assert_eq!(dev.with(|i| i.list_reads), 1, "the list is kept for a minute");

    // A block with no management address: the provider's own list, with its own ids.
    let r = fetch(&base, "/plain/v1/models").await;
    assert_eq!(ids(&r), ["vendor/chat-1", "vendor/embed-1", "vendor/odd-1"]);
}

#[tokio::test]
async fn v1_models_shows_the_installed_models_of_a_block_with_no_list() {
    let dev = device(&[CHAT, EMBED], &["vendor/chat-1"]).await;
    let listed = block("listed", &dev, "models = [\"vendor/chat-1\"]");
    let base = router_with(&(block("device-a", &dev, "") + &listed)).await;
    let r = fetch(&base, "/v1/models").await;
    let mine: Vec<&str> = ids(&r).into_iter().filter(|i| i.starts_with("device-a/")).collect();
    assert_eq!(mine, ["device-a/vendor/chat-1", "device-a/vendor/embed-1"]);
    assert!(entry(&r, "device-a/vendor/chat-1").get("undeclared").is_none(), "{}", r.body);
    // A block with a list keeps its list.
    let theirs: Vec<&str> = ids(&r).into_iter().filter(|i| i.starts_with("listed/")).collect();
    assert_eq!(theirs, ["listed/vendor/chat-1"]);
}

#[tokio::test]
async fn a_device_that_stops_answering_shows_its_last_list_and_says_so() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    let base = router_env(&block("device-a", &dev, "virtual = { default = \"vendor/chat-1\" }"), &[("WOOLLAMA_INSTALLED_TTL_MS", "0")]).await;
    let r = fetch(&base, "/device-a/v1/models").await;
    assert!(r.headers.get("x-woollama-stale").is_none());
    dev.with(|i| i.list_fails = true);
    let r = fetch(&base, "/device-a/v1/models").await;
    assert_eq!((r.status, ids(&r)), (200, vec!["default", "vendor/chat-1"]));
    assert_eq!(r.headers["x-woollama-stale"], "1");
}

#[tokio::test]
async fn a_device_that_fails_is_asked_once_and_not_by_every_request() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    dev.with(|i| i.list_fails = true);
    let base = two_blocks(&dev).await;
    for _ in 0..10 {
        let r = fetch(&base, "/device-a/v1/models").await;
        // It did answer, so nobody is sent to look at the network.
        assert_eq!((r.status, r.code()), (502, "device_error"), "{}", r.body);
        assert!(r.message().contains("500"), "{}", r.message());
    }
    // Each request would otherwise wait out the timeout of a device that is switched off.
    assert_eq!(dev.with(|i| i.list_reads), 1);
}

#[tokio::test]
async fn a_device_that_hangs_does_not_hold_up_its_model_list() {
    // One router reads the list again each time; the other still holds a list that is good.
    for ttl in ["0", "60000"] {
        let dev = device(&[CHAT], &["vendor/chat-1"]).await;
        let base = router_env(&block("device-a", &dev, DEFAULT), &[("WOOLLAMA_INSTALLED_TTL_MS", ttl)]).await;
        assert_eq!(entry(&fetch(&base, "/device-a/v1/models").await, "vendor/chat-1")["loaded"], true);
        dev.with(|i| (i.mute, i.list_mute) = (true, true));
        // What was read a moment ago still counts as known. Wait until it does not.
        tokio::time::sleep(Duration::from_millis(2500)).await;
        for _ in 0..2 {
            let started = Instant::now();
            let r = fetch(&base, "/device-a/v1/models").await;
            assert!(started.elapsed() < Duration::from_secs(4), "ttl {ttl}: took {:?}", started.elapsed());
            assert_eq!((r.status, ids(&r)), (200, vec!["default", "vendor/chat-1"]));
            assert!(entry(&r, "vendor/chat-1").get("loaded").is_none(), "nobody could look: {}", r.body);
            assert_eq!(r.headers.contains_key("x-woollama-stale"), ttl == "0");
        }
    }
}

#[tokio::test]
async fn the_model_list_and_the_status_say_what_is_wrong() {
    // The device refuses us, as it does when its key has changed.
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    dev.with(|i| (i.list_fails, i.running_fails) = (true, true));
    let no_key = block("no-key", &dev, "api_key_env = \"WOOLLAMA_TEST_KEY_NOT_SET\"");
    let base = router_with(&(block("device-a", &dev, "") + &no_key)).await;
    let r = fetch(&base, "/device-a/v1/status").await;
    assert_eq!((&r.body["reachable"], &r.body["loaded"]), (&json!(true), &Value::Null), "{}", r.body);
    assert!(r.body["error"].as_str().unwrap_or("").contains("401"), "{}", r.body);

    // Our own setup is wrong, and no request was sent.
    let r = fetch(&base, "/no-key/v1/models").await;
    assert_eq!((r.status, r.code()), (502, "device_error"), "{}", r.body);
    assert!(r.message().contains("WOOLLAMA_TEST_KEY_NOT_SET"), "{}", r.message());
    let r = fetch(&base, "/no-key/v1/status").await;
    assert_eq!(r.body["reachable"], Value::Null, "nobody asked the device: {}", r.body);

    // The device is silent.
    let mute = device(&[CHAT], &[]).await;
    mute.with(|i| i.list_mute = true);
    let base = router_with(&block("device-a", &mute, "")).await;
    let started = Instant::now();
    let r = fetch(&base, "/device-a/v1/models").await;
    assert_eq!((r.status, r.code(), r.message()), (502, "device_unreachable", "device-a did not answer."));
    assert!(started.elapsed() < Duration::from_secs(4), "took {:?}", started.elapsed());
}

// --- why a model cannot be used ------------------------------------------------

const DEFAULT: &str = "virtual = { default = \"vendor/chat-1\" }";

#[tokio::test]
async fn a_blocked_model_is_refused_with_the_operators_reason() {
    let dev = device(&[CHAT, ("vendor/bad-1", "Text Generation")], &[]).await;
    let more = format!("{DEFAULT}\nblocked = {{ \"vendor/bad-1\" = \"failed the test of 2020-01-02\" }}");
    let base = router_with(&block("device-a", &dev, &more)).await;
    for (path, model) in [("/device-a/v1", "vendor/bad-1"), ("/v1", "device-a/vendor/bad-1")] {
        let r = send(&base, &format!("{path}/chat/completions"), ask(model)).await;
        assert_eq!((r.status, r.code()), (400, "model_blocked"), "{}", r.body);
        assert_eq!(r.message(), "\"vendor/bad-1\" is blocked on device-a: failed the test of 2020-01-02.");
    }
    assert!(dev.served().is_empty() && dev.with(|i| i.started.is_empty()));
    // `default` passes over it, although it is the one that is loaded.
    dev.with(|i| i.running.insert("vendor/bad-1".into()));
    let r = send(&base, "/device-a/v1/chat/completions", ask("default")).await;
    assert_eq!((r.status, dev.last_model().as_str()), (200, "vendor/chat-1"), "{}", r.body);
}

#[tokio::test]
async fn a_model_that_is_not_installed_is_refused_and_the_other_device_is_named() {
    let a = device(&[CHAT], &["vendor/chat-1"]).await;
    let b = device(&[CHAT, ("vendor/big-1", "Text Generation")], &[]).await;
    let base = router_with(&(block("device-a", &a, DEFAULT) + &block("device-b", &b, DEFAULT))).await;
    let r = send(&base, "/device-a/v1/chat/completions", ask("vendor/big-1")).await;
    assert_eq!((r.status, r.code()), (404, "model_not_installed"), "{}", r.body);
    assert_eq!(r.message(), "\"vendor/big-1\" is not installed on device-a. It is installed on device-b.");
    let r = send(&base, "/device-a/v1/chat/completions", ask("vendor/none")).await;
    assert_eq!(r.message(), "\"vendor/none\" is not installed on device-a. GET /device-a/v1/models lists what is.");
    for (path, body) in [("embeddings", json!({"model": "vendor/none", "input": "x"})), ("images/generations", json!({"model": "vendor/none", "prompt": "x"}))] {
        let r = send(&base, &format!("/device-a/v1/{path}"), body).await;
        assert_eq!((r.status, r.code()), (404, "model_not_installed"), "{path}: {}", r.body);
    }
    assert!(a.served().is_empty() && a.with(|i| i.started.is_empty()));
}

#[tokio::test]
async fn a_model_installed_a_moment_ago_works() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    let base = two_blocks(&dev).await;
    fetch(&base, "/device-a/v1/models").await;
    // The list is a moment old, and already wrong. Only a list that was read after the request
    // came in may say no.
    dev.with(|i| i.installed.push(("vendor/new-1".into(), Some("Text Generation".into()))));
    let r = send(&base, "/device-a/v1/chat/completions", ask("vendor/new-1")).await;
    assert_eq!((r.status, dev.last_model().as_str()), (200, "vendor/new-1"), "{}", r.body);
    // A client that repeats a wrong name does not make the device read its list each time.
    let (before, started) = (dev.with(|i| i.list_reads), Instant::now());
    let wrong = (0..10).map(|_| send(&base, "/device-a/v1/chat/completions", ask("vendor/none")));
    assert!(futures::future::join_all(wrong).await.iter().all(|r| r.status == 404));
    for _ in 0..3 {
        assert_eq!(send(&base, "/device-a/v1/chat/completions", ask("vendor/none")).await.status, 404);
    }
    let reads = dev.with(|i| i.list_reads) - before;
    assert!(u64::from(reads) <= started.elapsed().as_secs() + 2, "{reads} reads in {:?}", started.elapsed());
}

#[tokio::test]
async fn a_slow_list_does_not_delay_a_model_that_is_known() {
    let dev = device(&[CHAT, EMBED], &["vendor/chat-1"]).await;
    dev.with(|i| i.hold = Duration::ZERO);
    // Every list is old at once.
    let base = router_env(&block("device-a", &dev, DEFAULT), &[("WOOLLAMA_INSTALLED_TTL_MS", "0")]).await;
    fetch(&base, "/device-a/v1/models").await;
    dev.with(|i| i.list_mute = true);
    for model in ["vendor/chat-1", "default", "vendor/chat-1"] {
        let started = Instant::now();
        let r = send(&base, "/device-a/v1/chat/completions", ask(model)).await;
        assert_eq!(r.status, 200, "{}", r.body);
        assert!(started.elapsed() < Duration::from_secs(1), "{model} took {:?}", started.elapsed());
    }
}

#[tokio::test]
async fn an_old_list_is_read_again_behind_the_request() {
    let dev = device(&[CHAT, EMBED], &["vendor/chat-1"]).await;
    let base = router_env(&block("device-a", &dev, DEFAULT), &[("WOOLLAMA_INSTALLED_TTL_MS", "0")]).await;
    fetch(&base, "/device-a/v1/models").await;
    let before = dev.with(|i| i.list_reads);
    assert_eq!(send(&base, "/device-a/v1/chat/completions", ask("vendor/chat-1")).await.status, 200);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(dev.with(|i| i.list_reads) > before, "a model that somebody deletes must be noticed");
}

#[tokio::test]
async fn with_no_list_the_request_goes_to_the_device() {
    let dev = device(&[], &["vendor/chat-1"]).await;
    // An empty list says nothing: the device may be starting.
    let base = two_blocks(&dev).await;
    assert_eq!(send(&base, "/device-a/v1/chat/completions", ask("vendor/chat-1")).await.status, 200);
    assert_eq!(send(&base, "/device-a/v1/chat/completions", ask("vendor/chat-2")).await.status, 200);
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    dev.with(|i| i.list_fails = true);
    let base = two_blocks(&dev).await;
    assert_eq!(send(&base, "/device-a/v1/chat/completions", ask("vendor/chat-2")).await.status, 200);
}

#[tokio::test]
async fn a_model_of_the_wrong_kind_is_refused_and_the_operator_has_the_last_word() {
    let ocr = ("vendor/ocr-1", "Image-to-Text");
    let dev = device(&[CHAT, EMBED, ocr, ("vendor/odd-1", ""), ("vendor/asr-1", "ASR")], &[]).await;
    let base = two_blocks(&dev).await;
    let chat = |m: &'static str| send(&base, "/device-a/v1/chat/completions", ask(m));

    let r = chat("vendor/embed-1").await;
    assert_eq!((r.status, r.code()), (400, "model_wrong_kind"), "{}", r.body);
    assert_eq!(r.message(), "\"vendor/embed-1\" makes embeddings. It cannot chat.");
    assert_eq!(chat("vendor/asr-1").await.message(), "\"vendor/asr-1\" is a model of the kind \"ASR\". It cannot chat.");
    let r = send(&base, "/device-a/v1/embeddings", json!({"model": "vendor/chat-1", "input": "x"})).await;
    assert_eq!((r.status, r.code()), (400, "model_wrong_kind"), "{}", r.body);
    assert_eq!(r.message(), "\"vendor/chat-1\" is a model of the kind \"Text Generation\". It cannot make embeddings.");
    let r = send(&base, "/device-a/v1/images/generations", json!({"model": "vendor/chat-1", "prompt": "x"})).await;
    assert_eq!(r.message(), "\"vendor/chat-1\" is a model of the kind \"Text Generation\". It cannot make pictures.");
    assert!(dev.served().is_empty() && dev.with(|i| i.started.is_empty()));

    // No kind, or one that may well do it: the device decides.
    assert_eq!(chat("vendor/odd-1").await.status, 200);
    assert_eq!(chat("vendor/ocr-1").await.status, 200);

    let caps = "[inferencers.device-a.capabilities]\nchat = [\"vendor/embed-1\"]\n";
    let base = router_with(&block("device-a", &dev, caps)).await;
    assert_eq!(send(&base, "/device-a/v1/chat/completions", ask("vendor/embed-1")).await.status, 200);
}

#[tokio::test]
async fn default_is_a_loaded_chat_model_and_nothing_else() {
    // `a-…` sorts first: the alphabet must not be what decides.
    let models = [CHAT, ("vendor/chat-2", "Image-Text-to-Text"), ("a/ocr-1", "Image-to-Text"), ("a/decide-1", "Text Classification"), ("a/odd-1", "")];
    for (running, want) in [
        (vec!["a/ocr-1", "a/decide-1", "vendor/chat-2"], "vendor/chat-2"),
        (vec!["a/ocr-1", "a/decide-1"], "vendor/chat-1"),   // none loaded: the favourite is
        (vec!["vendor/chat-1", "vendor/chat-2"], "vendor/chat-1"),
        (vec!["a/odd-1"], "a/odd-1"),                       // the device gives no kind: as before
    ] {
        let dev = device(&models, &running).await;
        let base = two_blocks(&dev).await;
        let r = send(&base, "/device-a/v1/chat/completions", ask("default")).await;
        assert_eq!((r.status, dev.last_model().as_str()), (200, want), "loaded {running:?}: {}", r.body);
        assert_eq!(r.headers["x-woollama-model"], want);
    }
}

#[tokio::test]
async fn a_blocked_favourite_is_an_error_and_is_never_loaded() {
    let dev = device(&[CHAT], &[]).await;
    let more = format!("{DEFAULT}\nblocked = {{ \"vendor/chat-1\" = \"too slow.\" }}");
    let base = router_with(&block("device-a", &dev, &more)).await;
    let r = send(&base, "/device-a/v1/chat/completions", ask("default")).await;
    assert_eq!((r.status, r.code()), (400, "model_blocked"), "{}", r.body);
    assert!(r.message().ends_with(": too slow."), "{}", r.message());
    assert!(dev.with(|i| i.started.is_empty()));
}

// --- waiting, and what the device is doing -------------------------------------

/// Wait until the device has `n` requests in work.
async fn until_running(dev: &Device, n: u32) {
    for _ in 0..200 {
        if dev.with(|i| i.in_flight) == n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("never saw {n} requests on the device");
}

/// Wait until `status` says that `n` requests wait.
async fn until_waiting(base: &str, n: u64) -> Value {
    for _ in 0..200 {
        let r = fetch(base, "/device-a/v1/status").await;
        if r.body["waiting"] == n {
            return r.body;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("never saw {n} waiting");
}

fn retry_after(r: &Reply) -> &str {
    r.headers.get("retry-after").map_or("-", |v| v.to_str().unwrap())
}

#[tokio::test]
async fn a_busy_device_says_what_it_is_doing_and_when_to_come_back() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    dev.with(|i| i.hold = Duration::from_millis(1500));
    let base = router_with(&block("device-a", &dev, "parallel = 1\nqueue_max = 1")).await;
    let one = || {
        let base = base.clone();
        tokio::spawn(async move { send(&base, "/device-a/v1/chat/completions", ask("vendor/chat-1")).await.status })
    };
    let first = one();
    until_running(&dev, 1).await;
    let second = one();
    let status = until_waiting(&base, 1).await;
    assert_eq!(
        status,
        json!({"name": "device-a", "reachable": true, "loaded": ["vendor/chat-1"], "loading": [], "running": 1, "waiting": 1})
    );

    let r = send(&base, "/device-a/v1/chat/completions", ask("vendor/chat-1")).await;
    assert_eq!((r.status, r.code(), retry_after(&r)), (503, "device_busy", "5"), "{}", r.body);
    assert_eq!(r.message(), "device-a is busy: 1 request runs, 1 waits. Try again in 5 s.");
    assert_eq!((first.await.unwrap(), second.await.unwrap()), (200, 200));
}

#[tokio::test]
async fn a_model_that_still_loads_says_so() {
    let dev = device(&[CHAT, EMBED], &[]).await;
    dev.with(|i| i.start_hangs = true);
    let base = router_with(&block("device-a", &dev, "load_timeout = 0.3\npoll_interval = 0.05")).await;
    let embed = json!({"model": "vendor/embed-1", "input": "x"});
    for (path, model, body) in [("chat/completions", "vendor/chat-1", ask("vendor/chat-1")), ("embeddings", "vendor/embed-1", embed)] {
        let r = send(&base, &format!("/device-a/v1/{path}"), body).await;
        assert_eq!((r.status, r.code(), retry_after(&r)), (503, "model_loading", "30"), "{}", r.body);
        assert_eq!(r.message(), format!("\"{model}\" is still loading on device-a after 0.3 s. Try again in 30 s."));
    }
    let before = dev.with(|i| i.started.len());
    let r = fetch(&base, "/device-a/v1/status").await;
    assert_eq!((&r.body["loaded"], &r.body["loading"]), (&json!([]), &json!(["vendor/chat-1", "vendor/embed-1"])));
    assert_eq!(dev.with(|i| i.started.len()), before, "status must never load a model");
}

#[tokio::test]
async fn a_device_that_fails_is_told_from_one_that_does_not_answer() {
    let dev = device(&[CHAT], &[]).await;
    dev.with(|i| i.start_fails = true);
    let base = two_blocks(&dev).await;
    let r = send(&base, "/device-a/v1/chat/completions", ask("vendor/chat-1")).await;
    assert_eq!((r.status, r.code()), (502, "device_error"), "{}", r.body);
    assert!(r.message().contains("npu says no"), "the device's own words help: {}", r.message());

    // Nothing listens on the management port, or on the port that answers requests.
    let up = device(&[CHAT], &["vendor/chat-1"]).await;
    let dead = "http://127.0.0.1:1";
    let base = router_with(&format!(
        "[inferencers.device-a]\nbase_url = \"{dead}/v1\"\nmanagement_url = \"{dead}\"\n\
         [inferencers.half]\nbase_url = \"{dead}/v1\"\nmanagement_url = \"{}\"\n",
        up.url
    ))
    .await;
    for name in ["device-a", "half"] {
        for stream in [false, true] {
            let mut body = ask("vendor/chat-1");
            body["stream"] = json!(stream);
            let started = Instant::now();
            let r = send(&base, &format!("/{name}/v1/chat/completions"), body).await;
            assert_eq!((r.status, r.code()), (502, "device_unreachable"), "{name}: {}", r.body);
            assert_eq!(r.message(), format!("{name} did not answer."));
            assert!(started.elapsed() < Duration::from_secs(2), "took {:?}", started.elapsed());
        }
    }
}

#[tokio::test]
async fn a_cloud_provider_that_cannot_be_reached_says_why() {
    // For a device the short text is enough. Here it may be DNS, TLS or a proxy.
    let base = router_with("[inferencers.cloud]\nbase_url = \"http://127.0.0.1:1/v1\"\n").await;
    for stream in [false, true] {
        let mut body = ask("m");
        body["stream"] = json!(stream);
        let r = send(&base, "/cloud/v1/chat/completions", body).await;
        assert_eq!((r.status, r.code()), (502, "device_unreachable"), "{}", r.body);
        assert!(r.message().starts_with("cloud did not answer: "), "{}", r.message());
        assert!(r.message().to_lowercase().contains("refused"), "{}", r.message());
    }
}

/// An address where a connection is never accepted and never refused, as with a device that is
/// switched off: the listener's queue is full, so the kernel drops each new attempt.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_connection_that_never_opens_is_no_answer_and_unloads_nothing() {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let full = socket.listen(1).unwrap();
    let addr = full.local_addr().unwrap();
    let mut queue = Vec::new();
    while let Ok(Ok(c)) = tokio::time::timeout(Duration::from_millis(300), tokio::net::TcpStream::connect(addr)).await {
        queue.push(c);
        assert!(queue.len() < 50, "the queue never fills on this system");
    }
    let up = device(&[CHAT], &["vendor/chat-1"]).await;
    let base = router_with(&format!(
        "[inferencers.device-a]\nbase_url = \"http://{addr}/v1\"\nmanagement_url = \"{}\"\n",
        up.url
    ))
    .await;
    let mut body = ask("vendor/chat-1");
    body["stream"] = json!(true);
    let r = send(&base, "/device-a/v1/chat/completions", body).await;
    assert_eq!((r.status, r.code()), (502, "device_unreachable"), "{}", r.body);
    assert_eq!(r.message(), "device-a did not answer.");
    assert!(up.with(|i| i.started.is_empty()), "a slow network is no reason to load the model again");
}

#[tokio::test]
async fn status_answers_in_a_second_whatever_the_device_does() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    let base = two_blocks(&dev).await;
    dev.with(|i| i.mute = true);
    let started = Instant::now();
    let r = fetch(&base, "/device-a/v1/status").await;
    assert!(started.elapsed() < Duration::from_secs(1), "took {:?}", started.elapsed());
    // null, not []: nobody could look.
    assert_eq!(
        (r.status, r.body),
        (200, json!({"name": "device-a", "reachable": false, "loaded": null, "loading": null, "running": 0, "waiting": 0}))
    );
    let r = fetch(&base, "/plain/v1/status").await;
    assert_eq!((r.status, r.body), (200, json!({"name": "plain", "reachable": true})));
    assert!(dev.with(|i| i.started.is_empty()));
}

#[tokio::test]
async fn a_blocked_model_is_blocked_on_every_way_in() {
    let dev = device(&[CHAT], &["vendor/chat-1"]).await;
    let recipes = "[recipes.r]\ninferencer = \"device-a/vendor/chat-1\"\nsystem = \"s\"\ntools = []\n";
    let base = router_recipes(&block("device-a", &dev, "blocked = { \"vendor/chat-1\" = \"too slow\" }"), recipes, &[]).await;
    for model in ["device-a/vendor/chat-1", "woollama/r"] {
        for stream in [false, true] {
            let mut chat = ask(model);
            chat["stream"] = json!(stream);
            for (path, body) in [("/v1/chat/completions", chat), ("/v1/responses", json!({"model": model, "input": "x", "stream": stream}))] {
                let r = send(&base, path, body).await;
                assert_eq!((r.status, r.code()), (400, "model_blocked"), "{path} {model} stream={stream}: {}", r.body);
            }
        }
    }
    // Stateful. (For a recipe this needs a conversation store, and then takes the path above.)
    let r = send(&base, "/v1/responses", json!({"model": "device-a/vendor/chat-1", "input": "x", "store": true})).await;
    assert_eq!((r.status, r.code()), (400, "model_blocked"), "stateful: {}", r.body);
    assert!(dev.served().is_empty(), "{:?}", dev.served());
}

#[tokio::test]
async fn the_check_is_about_the_name_that_is_sent_on() {
    // Embeddings and pictures send a name on as it is: aliases are for chat. So the name itself is
    // what must be allowed, and not the model that a chat request would mean by it.
    let dev = device(&[EMBED, ("vendor/bad-1", "Text Embedding")], &["vendor/embed-1", "vendor/bad-1"]).await;
    let more = "virtual = { \"vendor/bad-1\" = \"vendor/embed-1\", fast = \"vendor/embed-1\" }\nblocked = { \"vendor/bad-1\" = \"wrong numbers\" }";
    let base = router_with(&block("device-a", &dev, more)).await;
    for (model, status, code) in [("vendor/bad-1", 400, "model_blocked"), ("fast", 404, "model_not_installed")] {
        let r = send(&base, "/device-a/v1/embeddings", json!({"model": model, "input": "x"})).await;
        assert_eq!((r.status, r.code()), (status, code), "{model}: {}", r.body);
    }
    assert!(dev.served().is_empty(), "{:?}", dev.served());
}
