//! `clients.toml`: a key for each machine, app or person, and what that key may use.
//!
//! The file holds hashes only. A key that reaches too much is silent (nobody reports a request that
//! worked), so these tests ask first what a key may NOT do.

use std::process::Command;

use woollama_server::clients::{new_key, parse, Kind};

const H1: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const H2: &str = "2222222222222222222222222222222222222222222222222222222222222222";

fn blocks() -> Vec<String> {
    vec!["device-a".to_string(), "device-b".to_string()]
}

#[test]
fn a_good_file_is_read() {
    let text = format!(
        r#"
[clients.laptop]
kind   = "host"
sha256 = "{H1}"
allow  = ["device-a", "openai"]
max_requests = 2

[clients.status-page]
kind   = "app"
sha256 = "{H2}"
allow  = []
page   = true
"#
    );
    let c = parse(&text, &blocks()).unwrap();
    assert_eq!(c.list.len(), 2);
    let laptop = c.list.iter().find(|c| c.name == "laptop").unwrap();
    assert_eq!(laptop.kind, Kind::Host);
    assert_eq!(laptop.allow, ["device-a", "openai"]);
    assert_eq!(laptop.max_requests, Some(2));
    assert!(!laptop.full && !laptop.page);
    assert!(c.list.iter().find(|c| c.name == "status-page").unwrap().page);
    assert_eq!(c.file_sha256.len(), 64);
}

#[test]
fn a_file_with_a_mistake_is_refused_and_the_client_is_named() {
    let one = |name: &str, body: &str| format!("[clients.{name}]\n{body}\n");
    let ok = format!("kind = \"host\"\nsha256 = \"{H1}\"\nallow = [\"device-a\"]");
    assert!(parse(&one("laptop", &ok), &blocks()).is_ok(), "the base of every case below is good");
    let cases = [
        ("a hash that is too short", one("laptop", &ok.replace(H1, "abc123"))),
        ("a hash that is not hex", one("laptop", &ok.replace(H1, &"z".repeat(64)))),
        ("a key in place of its hash", one("laptop", &ok.replace(H1, "wlk_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"))),
        ("a hash used twice", format!("{}{}", one("desktop", &ok), one("laptop", &ok))),
        ("no allow", one("laptop", &format!("kind = \"host\"\nsha256 = \"{H1}\""))),
        ("a block that does not exist", one("laptop", &ok.replace("device-a", "device-x"))),
        ("a field we do not know", one("laptop", &format!("{ok}\nfulll = true"))),
        ("a kind we do not know", one("laptop", &ok.replace("host", "robot"))),
        ("a limit of zero", one("laptop", &format!("{ok}\nmax_requests = 0"))),
        ("a page key with a device", one("laptop", &format!("{ok}\npage = true"))),
        ("a page key with everything", one("laptop", &format!("{}\npage = true\nfull = true", ok.replace("\"device-a\"", "")))),
    ];
    for (what, text) in cases {
        let e = parse(&text, &blocks()).err().unwrap_or_else(|| panic!("accepted {what}"));
        assert!(e.contains("clients.toml") && e.contains("laptop"), "{what}: {e}");
        assert!(!e.contains("wlk_"), "{what}: the text shows a key: {e}");
    }
    for name in ["shared", "\"two words\"", "\"\"", &"n".repeat(33), "\"a=b\""] {
        assert!(parse(&one(name, &ok), &blocks()).is_err(), "accepted the name {name}");
    }
    let twice = format!("{}{}", one("laptop", &ok), one("laptop", &ok.replace(H1, H2)));
    assert!(parse(&twice, &blocks()).is_err(), "accepted a name used twice");
    assert!(parse("[client.laptop]\n", &blocks()).is_err(), "accepted a table we do not know");
}

#[test]
fn a_new_key_is_random_and_its_block_finds_it() {
    let (key, block) = new_key("laptop");
    let rest = key.strip_prefix("wlk_").expect("the prefix");
    assert_eq!(rest.len(), 43);
    assert!(rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'));
    assert_ne!(key, new_key("laptop").0);
    assert!(!block.contains(rest), "the block holds the key itself");

    let c = parse(&block.replace("allow  = []", "allow  = [\"device-a\"]"), &blocks()).unwrap();
    assert_eq!(c.find(&key).map(|c| c.name.as_str()), Some("laptop"));
    let last = if key.ends_with('A') { "B" } else { "A" };
    assert!(c.find(&format!("{}{last}", &key[..key.len() - 1])).is_none());
    assert!(c.find("").is_none());
    assert!(c.find(&c.file_sha256).is_none());
}

/// Run `woollamad <args>` with this config dir → (exit code, stdout, stderr).
fn woollamad(dir: &std::path::Path, args: &[&str]) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_woollamad"))
        .args(args)
        .env("WOOLLAMA_CONFIG_DIR", dir)
        .env("WOOLLAMA_EXAMPLES_DIR", "/nonexistent-for-test")
        .output()
        .unwrap();
    let s = |b: Vec<u8>| String::from_utf8_lossy(&b).to_string();
    (o.status.code().unwrap_or(-1), s(o.stdout), s(o.stderr))
}

#[test]
fn new_key_prints_the_key_alone_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let (code, out, err) = woollamad(dir.path(), &["new-key", "laptop"]);
    assert_eq!(code, 0, "{err}");
    let key = out.trim_end();
    assert!(key.starts_with("wlk_") && key.len() == 47 && !key.contains('\n'), "stdout is not only the key");
    assert!(err.contains("[clients.laptop]") && err.contains("sha256"));
    assert!(!err.contains(key), "the key is on stderr too");
    assert!(!dir.path().join("clients.toml").exists());
    for bad in [&["new-key"][..], &["new-key", "two words"], &["new-key", "shared"]] {
        let (code, out, _) = woollamad(dir.path(), bad);
        assert!(code != 0 && out.is_empty(), "{bad:?}");
    }
}

#[test]
fn check_config_reads_the_clients() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("mcp.json"), r#"{"mcpServers": {}}"#).unwrap();
    std::fs::write(dir.path().join("inferencers.toml"), "[inferencers.device-a]\nbase_url = \"http://127.0.0.1:9/v1\"\n").unwrap();
    let good = format!("[clients.laptop]\nkind = \"host\"\nsha256 = \"{H1}\"\nallow = [\"device-a\"]\n");
    std::fs::write(dir.path().join("clients.toml"), &good).unwrap();
    let (code, out, err) = woollamad(dir.path(), &["check-config"]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(out.contains("clients.toml: 1 key(s) (laptop)"), "{out}");

    std::fs::write(dir.path().join("clients.toml"), good.replace("device-a", "device-x")).unwrap();
    let (code, _, err) = woollamad(dir.path(), &["check-config"]);
    assert_eq!(code, 1);
    assert!(err.contains("clients.toml") && err.contains("device-x"), "{err}");
}

// --- the running daemon ---------------------------------------------------------
//
// These drive the real binary: which listener asks for a key, and what the access line says, is
// decided in `main`, and a test of the library alone would not see it.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use futures::StreamExt;
use serde_json::{json, Value};

const TOKEN: &str = "the-shared-token";

/// A device that writes down every request it gets.
#[derive(Clone)]
struct Device {
    seen: Arc<Mutex<Vec<String>>>,
    url: String,
}

impl Device {
    fn seen(&self) -> Vec<String> {
        self.seen.lock().unwrap().clone()
    }
}

async fn answer(State(seen): State<Arc<Mutex<Vec<String>>>>, req: Request) -> Response {
    let path = req.uri().path().to_string();
    seen.lock().unwrap().push(path.clone());
    let bytes = axum::body::to_bytes(req.into_body(), 1 << 20).await.unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let ids = ["vendor/chat-1", "vendor/embed-1", "vendor/image-1"];
    if path.ends_with("/running") {
        let rows = ids.map(|id| json!({"model_id": id, "status": "running"}));
        return Json(json!({"running": ids, "instances": {"running": rows}})).into_response();
    }
    if path == "/api/v1/models/" {
        return Json(json!([{"model_id": ids[0], "type": "Text Generation"}, {"model_id": ids[1], "type": "Text Embedding"}, {"model_id": ids[2], "type": "Text-to-Image"}])).into_response();
    }
    if body["stream"] == true {
        // One event each 200 ms, until the client goes away or the prompt says "short".
        let n = if body["messages"][0]["content"] == "short" { 15 } else { 1000 };
        let events = futures::stream::iter(0..n).then(|i| async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            Ok::<_, std::io::Error>(format!("data: {{\"n\":{i}}}\n\n"))
        });
        return ([("content-type", "text/event-stream")], Body::from_stream(events)).into_response();
    }
    if body["messages"][0]["content"] == "slow" {
        tokio::time::sleep(Duration::from_millis(1500)).await;
    }
    Json(json!({"choices": [{"message": {"role": "assistant", "content": "ok"}}], "data": []})).into_response()
}

async fn device() -> Device {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new().fallback(answer).with_state(seen.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Device { seen, url }
}

struct Daemon {
    child: std::process::Child,
    dir: tempfile::TempDir,
    base: String,
    a: Device,
    b: Device,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Daemon {
    fn log(&self) -> String {
        std::fs::read_to_string(self.dir.path().join("log")).unwrap_or_default()
    }
    /// Wait for a line of the log that holds every one of `parts`. Only a whole line: the daemon
    /// writes one in pieces.
    async fn line(&self, parts: &[&str]) -> String {
        let end = Instant::now() + Duration::from_secs(5);
        loop {
            let log = self.log();
            let whole = log.rfind('\n').map_or("", |end| &log[..end]);
            if let Some(l) = whole.lines().find(|l| parts.iter().all(|p| l.contains(p))) {
                return l.to_string();
            }
            assert!(Instant::now() < end, "no line with {parts:?} in:\n{log}");
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
    }
    fn write_clients(&self, text: &str) {
        std::fs::write(self.dir.path().join("clients.toml"), text).unwrap();
    }
    async fn call(&self, key: &str, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
        let mut r = reqwest::Client::new().request(method.parse().unwrap(), format!("{}{path}", self.base));
        if !key.is_empty() {
            r = r.bearer_auth(key);
        }
        if let Some(b) = body {
            r = r.json(&b);
        }
        let r = r.send().await.unwrap();
        let status = r.status().as_u16();
        let text = r.text().await.unwrap();
        (status, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }
}

fn ask(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

fn config(dir: &std::path::Path, a: &Device, b: &Device, clients: Option<&str>) {
    let block = |n: &str, d: &Device| {
        format!("[inferencers.{n}]\nbase_url = \"{u}/v1\"\nanthropic_base_url = \"{u}/v1\"\nmanagement_url = \"{u}\"\nparallel = 4\nvirtual = {{ default = \"vendor/chat-1\" }}\n", u = d.url)
    };
    std::fs::write(dir.join("mcp.json"), r#"{"mcpServers": {}}"#).unwrap();
    std::fs::write(dir.join("recipes.toml"), "[recipes.tidy]\ninferencer = \"device-b/vendor/chat-1\"\nsystem = \"Tidy.\"\n[recipes.paid]\ninferencer = \"claude-code/x\"\nsystem = \"P.\"\n").unwrap();
    std::fs::write(dir.join("inferencers.toml"), block("device-a", a) + &block("device-b", b)).unwrap();
    if let Some(c) = clients {
        std::fs::write(dir.join("clients.toml"), c).unwrap();
    }
}

async fn daemon(clients: Option<&str>, token: bool) -> Daemon {
    let (a, b) = (device().await, device().await);
    let dir = tempfile::Builder::new().prefix("w").tempdir().unwrap();
    config(dir.path(), &a, &b, clients);
    std::fs::create_dir(dir.path().join("r")).unwrap();
    let log = std::fs::File::create(dir.path().join("log")).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_woollamad"));
    cmd.env("WOOLLAMA_CONFIG_DIR", dir.path())
        .env("XDG_RUNTIME_DIR", dir.path().join("r"))
        .env("WOOLLAMA_STATE_DIR", dir.path().join("r"))
        .env("WOOLLAMA_EXAMPLES_DIR", "/nonexistent-for-test")
        .env("WOOLLAMA_ADDRESS", "127.0.0.1:0")
        .env_remove("WOOLLAMA_TOKEN")
        // A hole in the checks must not start a real `claude` or spend real money.
        .env("PATH", "/nonexistent-for-test")
        .env_remove("ANTHROPIC_API_KEY")
        .stdout(std::process::Stdio::null())
        .stderr(log);
    if token {
        cmd.env("WOOLLAMA_TOKEN", TOKEN);
    }
    let mut d = Daemon { child: cmd.spawn().unwrap(), dir, base: String::new(), a, b };
    let line = d.line(&["HTTP loopback:"]).await;
    d.base = line.split_whitespace().last().unwrap().to_string();
    d
}

/// A key and its block, with `more` in place of the empty `allow`.
fn client(name: &str, more: &str) -> (String, String) {
    let (key, block) = new_key(name);
    (key, block.replace("allow  = []", more))
}

const ALLOW_A: &str = "allow = [\"device-a\"]";

#[tokio::test]
async fn a_key_is_checked_and_the_log_names_it() {
    let (key, block) = client("laptop", ALLOW_A);
    let d = daemon(Some(&block), true).await;
    let near = format!("{}{}", &key[..46], if key.ends_with('A') { "B" } else { "A" });
    for (k, want) in [(key.as_str(), 200), (TOKEN, 200), ("", 401), ("wrong", 401), (&near, 401), (&new_key("laptop").0, 401)] {
        let (status, body) = d.call(k, "GET", "/v1/models", None).await;
        assert_eq!(status, want, "{body}");
    }
    let (status, body) = d.call(&key, "POST", "/device-a/v1/chat/completions", Some(ask("vendor/chat-1"))).await;
    assert_eq!(status, 200, "{body}");
    let line = d.line(&["POST /device-a/v1/chat/completions 200", "route=device-a", "key=laptop"]).await;
    assert!(line.split_whitespace().last().unwrap().starts_with("caller="), "caller= stays last: {line}");
    d.call(TOKEN, "POST", "/v1/chat/completions", Some(ask("device-b/vendor/chat-1"))).await;
    d.line(&["POST /v1/chat/completions 200", "route=device-b", "key=shared"]).await;

    // A client that gives up leaves its name too.
    let slow = json!({"model": "device-a/vendor/chat-1", "messages": [{"role": "user", "content": "slow"}]});
    let r = reqwest::Client::new().post(format!("{}/v1/chat/completions", d.base)).bearer_auth(&key).json(&slow);
    assert!(r.timeout(Duration::from_millis(300)).send().await.is_err());
    d.line(&["499", "origin=cancelled", "key=laptop"]).await;

    let log = d.log();
    assert!(!log.contains(&key) && !log.contains(&near) && !log.contains(TOKEN), "a key is in the log");
}

#[tokio::test]
async fn the_unix_socket_needs_no_key_and_has_everything() {
    let (_, block) = client("laptop", ALLOW_A);
    let d = daemon(Some(&block), true).await;
    let text = tokio::task::spawn_blocking({
        let dir = d.dir.path().join("r");
        move || {
            let sock = find_socket(&dir).expect("no socket");
            let mut s = std::os::unix::net::UnixStream::connect(sock).unwrap();
            s.write_all(b"GET /v1/tools HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").unwrap();
            let mut t = String::new();
            s.read_to_string(&mut t).unwrap();
            t
        }
    })
    .await
    .unwrap();
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
}

fn find_socket(dir: &std::path::Path) -> Option<PathBuf> {
    use std::os::unix::fs::FileTypeExt;
    std::fs::read_dir(dir).ok()?.flatten().find_map(|e| {
        let t = e.file_type().ok()?;
        if t.is_dir() { find_socket(&e.path()) } else { t.is_socket().then(|| e.path()) }
    })
}

#[tokio::test]
async fn with_clients_and_no_token_a_local_caller_needs_a_key_too() {
    let (key, block) = client("laptop", ALLOW_A);
    let d = daemon(Some(&block), false).await;
    assert_eq!(d.call("", "GET", "/v1/models", None).await.0, 401);
    assert_eq!(d.call(&key, "GET", "/v1/models", None).await.0, 200);
}

#[tokio::test]
async fn an_address_on_the_network_needs_a_token_or_a_client() {
    let (_, block) = client("laptop", ALLOW_A);
    for (clients, starts) in [(None, false), (Some(block.as_str()), true)] {
        let (a, b) = (device().await, device().await);
        let dir = tempfile::Builder::new().prefix("w").tempdir().unwrap();
        config(dir.path(), &a, &b, clients);
        let log = std::fs::File::create(dir.path().join("log")).unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_woollamad"))
            .env("WOOLLAMA_CONFIG_DIR", dir.path())
            .env("XDG_RUNTIME_DIR", dir.path())
            .env("WOOLLAMA_EXAMPLES_DIR", "/nonexistent-for-test")
            .env("WOOLLAMA_ADDRESS", "0.0.0.0:0")
            .env_remove("WOOLLAMA_TOKEN")
            .stderr(log)
            .spawn()
            .unwrap();
        let end = Instant::now() + Duration::from_secs(5);
        let started = loop {
            let text = std::fs::read_to_string(dir.path().join("log")).unwrap();
            if text.contains("HTTP loopback: ") {
                break true;
            }
            if child.try_wait().unwrap().is_some() {
                break false;
            }
            assert!(Instant::now() < end, "neither started nor stopped: {text}");
            tokio::time::sleep(Duration::from_millis(30)).await;
        };
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(started, starts, "clients: {}", clients.is_some());
    }
}

#[tokio::test]
async fn a_key_without_full_reaches_a_fixed_list_of_paths() {
    let (key, block) = client("laptop", ALLOW_A);
    let (page, page_block) = client("status-page", "allow = []\npage = true");
    let (admin, admin_block) = client("admin", "allow = [\"device-a\"]\nfull = true");
    let d = daemon(Some(&format!("{block}{page_block}{admin_block}")), true).await;
    let closed = [
        ("POST", "/mcp"), ("GET", "/mcp"), ("GET", "/v1/tools"), ("POST", "/v1/responses"), ("GET", "/v1/conversations"),
        ("POST", "/v1/conversations"), ("GET", "/v1/conversations/x/items"), ("GET", "/w1/patterns"), ("POST", "/w1/patterns/tidy/run"),
        ("GET", "/w1/v1/x"), ("GET", "/tiiny/"), ("GET", "/tiiny/api/devices"), ("GET", "/some/new/path"), ("GET", "/"), ("GET", "//mcp"), ("GET", "/%6dcp"),
    ];
    for (method, path) in closed {
        let body = (method == "POST").then(|| json!({}));
        let (status, r) = d.call(&key, method, path, body.clone()).await;
        assert_eq!((status, r["error"]["code"].as_str()), (403, Some("needs_full")), "{method} {path}: {r}");
        let r = d.call(&admin, method, path, body).await.1;
        assert_ne!(r["error"]["code"], "needs_full", "full: {method} {path}");
    }
    d.line(&["GET /v1/tools 403", "key=laptop"]).await;

    assert_eq!(d.call(&page, "GET", "/tiiny/", None).await.0, 200);
    assert_eq!(d.call(&page, "GET", "/tiiny/api/devices", None).await.0, 200);
    for (method, path) in [("GET", "/v1/models"), ("POST", "/device-a/v1/chat/completions"), ("GET", "/device-a/v1/status"), ("POST", "/tiiny/"), ("GET", "/tiinyx"), ("GET", "/mcp")] {
        let body = (method == "POST").then(|| ask("vendor/chat-1"));
        assert_eq!(d.call(&page, method, path, body).await.0, 403, "page key: {method} {path}");
    }
}

/// Every way to name a model of `device-b`: (path, body).
fn ways_to_b() -> Vec<(&'static str, Value)> {
    let mut stream = ask("device-b/vendor/chat-1");
    stream["stream"] = json!(true);
    vec![
        ("/v1/chat/completions", ask("device-b/vendor/chat-1")),
        ("/v1/chat/completions", stream),
        ("/v1/chat/completions", ask("device-b/default")),
        ("/v1/messages", ask("device-b/vendor/chat-1")),
        ("/v1/embeddings", json!({"model": "device-b/vendor/embed-1", "input": "x"})),
        ("/v1/images/generations", json!({"model": "device-b/vendor/image-1", "prompt": "x"})),
        ("/device-b/v1/chat/completions", ask("vendor/chat-1")),
        ("/device-b/v1/messages", ask("vendor/chat-1")),
        ("/device-b/v1/embeddings", json!({"model": "vendor/embed-1", "input": "x"})),
        ("/device-b/v1/images/generations", json!({"model": "vendor/image-1", "prompt": "x"})),
        // The name in the body must not win over the address, nor the other way round.
        ("/device-a/v1/chat/completions", ask("../device-b/vendor/chat-1")),
    ]
}

#[tokio::test]
async fn allow_holds_on_every_path_that_takes_a_model() {
    let (key, block) = client("laptop", ALLOW_A);
    let d = daemon(Some(&block), true).await;
    for (path, body) in ways_to_b() {
        let (status, r) = d.call(&key, "POST", path, Some(body.clone())).await;
        if path.starts_with("/device-a") {
            assert_ne!(status, 200, "{r}");
            continue;
        }
        assert_eq!(status, 403, "{path} {body}: {r}");
        if path.ends_with("/messages") {
            assert_eq!((r["type"].as_str(), r["error"]["type"].as_str()), (Some("error"), Some("permission_error")), "{r}");
        } else {
            assert_eq!(r["error"]["code"], "not_allowed", "{path}: {r}");
        }
        assert_eq!(r["error"]["message"], "The key \"laptop\" may not use device-b. It may use: device-a.", "{path}");
    }
    for path in ["/device-b/v1/models", "/device-b/v1/status"] {
        assert_eq!(d.call(&key, "GET", path, None).await.0, 403, "{path}");
    }
    assert_eq!(d.call(&key, "POST", "/v1/chat/completions", Some(ask("openai/gpt-x"))).await.1["error"]["code"], "not_allowed");
    assert_eq!(d.call(&key, "POST", "/v1/chat/completions", Some(ask("woollama/tidy"))).await.1["error"]["code"], "needs_full");
    assert_eq!(d.b.seen(), Vec::<String>::new(), "device-b got a request");
    assert_eq!(d.a.seen().iter().filter(|p| p.contains("chat")).count(), 0);

    // And the same key works where it may.
    for (path, body) in [
        ("/v1/chat/completions", ask("device-a/default")),
        ("/v1/messages", ask("device-a/vendor/chat-1")),
        ("/v1/embeddings", json!({"model": "device-a/vendor/embed-1", "input": "x"})),
        ("/v1/images/generations", json!({"model": "device-a/vendor/image-1", "prompt": "x"})),
        ("/device-a/v1/messages", ask("vendor/chat-1")),
    ] {
        let (status, r) = d.call(&key, "POST", path, Some(body)).await;
        assert_eq!(status, 200, "{path}: {r}");
    }
}

#[tokio::test]
async fn full_opens_paths_and_not_devices() {
    let (key, block) = client("admin", "allow = [\"device-a\"]\nfull = true");
    let d = daemon(Some(&block), true).await;
    // The recipe `tidy` runs on device-b.
    for (path, body) in [
        ("/v1/chat/completions", ask("woollama/tidy")),
        ("/w1/patterns/tidy/run", json!({"input": "x"})),
        ("/w1/patterns/tidy/run", json!({"input": "x", "stream": true})),
        ("/v1/responses", json!({"model": "woollama/tidy", "input": "x"})),
        ("/v1/responses", json!({"model": "device-b/vendor/chat-1", "input": "x"})),
        ("/v1/responses", json!({"model": "claude-code/x", "input": "x"})),
        ("/v1/responses", json!({"model": "woollama/paid", "input": "x"})),
        ("/v1/responses", json!({"model": "woollama/paid", "input": "x", "stream": true})),
        ("/v1/chat/completions", ask("woollama/paid")),
    ] {
        let (status, r) = d.call(&key, "POST", path, Some(body.clone())).await;
        assert_eq!((status, r["error"]["code"].as_str()), (403, Some("not_allowed")), "{path} {body}: {r}");
    }
    assert_eq!(d.b.seen(), Vec::<String>::new());

    // The model of a stored conversation is checked too, though the request does not name it.
    let (status, conv) = d.call(TOKEN, "POST", "/v1/conversations", Some(json!({"model": "claude-code/x"}))).await;
    assert_eq!(status, 201, "{conv}");
    let (status, r) = d.call(&key, "POST", "/v1/responses", Some(json!({"conversation": conv["id"], "input": "x"}))).await;
    assert_eq!((status, r["error"]["code"].as_str()), (403, Some("not_allowed")), "{r}");

    // Its `backend` decides what runs, whatever its model says.
    for (backend, name) in [("claude-resume", "claude-code"), ("managed-agents", "claude-agent")] {
        let body = json!({"model": "device-a/vendor/chat-1", "backend": backend});
        let (status, conv) = d.call(&key, "POST", "/v1/conversations", Some(body)).await;
        assert_eq!(status, 201, "{conv}");
        let (status, r) = d.call(&key, "POST", "/v1/responses", Some(json!({"conversation": conv["id"], "input": "x"}))).await;
        assert_eq!((status, r["error"]["code"].as_str()), (403, Some("not_allowed")), "{backend}: {r}");
        assert!(r.to_string().contains(name), "{r}");
    }

    // The same recipe through the `chat` tool of /mcp, where another task runs the call.
    let c = reqwest::Client::new();
    let mcp = |session: Option<String>, body: Value| {
        let mut r = c.post(format!("{}/mcp", d.base)).bearer_auth(&key).header("accept", "application/json, text/event-stream").json(&body);
        if let Some(s) = session {
            r = r.header("mcp-session-id", s);
        }
        r.send()
    };
    let init = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}});
    let r = mcp(None, init).await.unwrap();
    assert_eq!(r.status(), 200);
    let session = r.headers()["mcp-session-id"].to_str().unwrap().to_string();
    let _ = r.text().await;
    mcp(Some(session.clone()), json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).await.unwrap();
    let call = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "chat", "arguments": {"recipe": "tidy", "messages": [{"role": "user", "content": "x"}]}}});
    let text = mcp(Some(session), call).await.unwrap().text().await.unwrap();
    assert!(text.contains("may not use device-b"), "{text}");
    assert_eq!(d.b.seen(), Vec::<String>::new());
}

#[tokio::test]
async fn lists_and_errors_do_not_name_what_a_key_may_not_use() {
    let (key, block) = client("laptop", ALLOW_A);
    let d = daemon(Some(&block), true).await;
    let (_, r) = d.call(&key, "GET", "/v1/models", None).await;
    let ids: Vec<&str> = r["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert!(!ids.is_empty() && ids.iter().all(|i| i.starts_with("device-a/")), "{ids:?}");

    let (status, r) = d.call(&key, "POST", "/device-a/v1/chat/completions", Some(ask("vendor/other"))).await;
    assert_eq!((status, r["error"]["code"].as_str()), (404, Some("model_not_installed")), "{r}");
    assert!(!r.to_string().contains("device-b"), "{r}");
    assert_eq!(d.b.seen(), Vec::<String>::new(), "device-b was asked");

    // No model at all is the old mistake, and its answer lists the names.
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/embeddings", "/v1/images/generations"] {
        let (status, r) = d.call(&key, "POST", path, Some(json!({"messages": []}))).await;
        assert_eq!(status, 400, "{path}: {r}");
        let text = r.to_string();
        assert!(text.contains("(device-a)"), "{path}: {text}");
    }

    // A refusal is the same for a device that exists and for one that does not.
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/embeddings", "/v1/images/generations"] {
        for name in ["device-b", "nosuch"] {
            let r = reqwest::Client::new().post(format!("{}{path}", d.base)).bearer_auth(&key).json(&ask(&format!("{name}/x")));
            let r = r.send().await.unwrap();
            assert_eq!(r.status(), 403);
            assert!(!r.headers().keys().any(|h| h.as_str().starts_with("x-woollama-")), "{path} {name}: {:?}", r.headers());
        }
    }
    let (_, r) = d.call(&key, "GET", "/device-x/v1/models", None).await;
    assert!(!r.to_string().contains("device-b"), "{r}");
    let (_, all) = d.call(TOKEN, "GET", "/v1/models", None).await;
    let text = all.to_string();
    assert!(text.contains("device-b/") && text.contains("woollama/tidy"), "the shared token sees everything: {text}");
}

#[tokio::test]
async fn an_allowed_name_without_an_address_does_not_list_the_devices() {
    let (key, block) = client("laptop", "allow = [\"device-a\", \"openai\"]");
    let d = daemon(Some(&block), true).await;
    let (status, r) = d.call(&key, "GET", "/openai/v1/models", None).await;
    assert_eq!((status, r["error"]["code"].as_str()), (404, Some("unknown_device")), "{r}");
    let text = r.to_string();
    assert!(text.contains("device-a") && !text.contains("device-b"), "{text}");
}

/// A listener that somebody adds without the key layer must not be open.
#[tokio::test]
async fn with_clients_a_router_without_the_key_layer_refuses() {
    let (a, b) = (device().await, device().await);
    let dir = tempfile::tempdir().unwrap();
    let (_, block) = client("laptop", ALLOW_A);
    config(dir.path(), &a, &b, Some(&block));
    std::env::set_var("WOOLLAMA_CONFIG_DIR", dir.path()); // the only in-process router of this file
    let state = Arc::new(woollama_server::build_state().await);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, woollama_server::router(state)).await.unwrap() });
    for (path, body) in ways_to_b() {
        let r = reqwest::Client::new().post(format!("{base}{path}")).json(&body).send().await.unwrap();
        assert_eq!(r.status(), 403, "{path}");
    }
    assert_eq!(reqwest::get(format!("{base}/v1/tools")).await.unwrap().status(), 403);
    assert!(a.seen().is_empty() && b.seen().is_empty());
}

fn say(prompt: &str, stream: bool) -> Value {
    json!({"model": "vendor/chat-1", "stream": stream, "messages": [{"role": "user", "content": prompt}]})
}

/// A stream that has begun: its first event has arrived.
async fn open_stream(d: &Daemon, key: &str, prompt: &str) -> reqwest::Response {
    let r = reqwest::Client::new().post(format!("{}/device-a/v1/chat/completions", d.base)).bearer_auth(key);
    let mut r = r.json(&say(prompt, true)).send().await.unwrap();
    assert_eq!(r.status(), 200);
    r.chunk().await.unwrap().unwrap();
    r
}

/// Poll until `status` comes back. The daemon sees a dropped client only at the next event.
async fn until(d: &Daemon, key: &str, status: u16, wait: Duration) {
    let end = Instant::now() + wait;
    loop {
        let (got, r) = d.call(key, "POST", "/device-a/v1/chat/completions", Some(say("hi", false))).await;
        if got == status {
            return;
        }
        assert!(Instant::now() < end, "still {got}, not {status}: {r}\n{}", d.log());
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn a_key_with_a_limit_holds_no_more_requests_than_that() {
    let (key, block) = client("web-app", "allow = [\"device-a\"]\nmax_requests = 2");
    let (other, other_block) = client("laptop", ALLOW_A);
    let d = daemon(Some(&(block + &other_block)), true).await;
    let path = "/device-a/v1/chat/completions";

    let short = open_stream(&d, &key, "short").await;
    let long = open_stream(&d, &key, "long").await;
    let r = reqwest::Client::new().post(format!("{}{path}", d.base)).bearer_auth(&key).json(&say("hi", false)).send().await.unwrap();
    assert_eq!(r.status(), 429);
    assert!(r.headers()["retry-after"].to_str().unwrap().parse::<u32>().unwrap() > 0);
    let r: Value = r.json().await.unwrap();
    assert_eq!(r["error"]["code"], "key_busy");
    assert_eq!(r["error"]["message"], "The key \"web-app\" already has 2 requests running or waiting.");
    d.line(&["POST", path, " 429 ", "key=web-app"]).await;
    let (status, r) = d.call(&key, "POST", "/device-a/v1/messages", Some(say("hi", false))).await;
    assert_eq!((status, r["type"].as_str(), r["error"]["type"].as_str()), (429, Some("error"), Some("rate_limit_error")), "{r}");

    assert_eq!(d.call(&key, "GET", "/v1/models", None).await.0, 200, "a list is not a request for a model");
    assert_eq!(d.call(&other, "POST", path, Some(say("hi", false))).await.0, 200, "another key has its own limit");

    // The stream's last byte frees its place, not its first.
    let text = short.text().await.unwrap();
    assert!(text.contains("\"n\":14"), "{text}");
    until(&d, &key, 200, Duration::from_secs(1)).await;
    let short = open_stream(&d, &key, "long").await;
    assert_eq!(d.call(&key, "POST", path, Some(say("hi", false))).await.0, 429);
    // So does a client that goes away.
    drop(long);
    until(&d, &key, 200, Duration::from_secs(2)).await;
    drop(short);
}

#[tokio::test]
async fn an_answer_to_a_key_with_a_limit_keeps_its_length() {
    let (key, block) = client("web-app", "allow = [\"device-a\"]\nmax_requests = 1");
    let d = daemon(Some(&block), true).await;
    let r = reqwest::Client::new().post(format!("{}/device-a/v1/chat/completions", d.base)).bearer_auth(&key).json(&say("hi", false));
    let r = r.send().await.unwrap();
    let length: usize = r.headers()["content-length"].to_str().unwrap().parse().unwrap();
    assert_eq!(r.bytes().await.unwrap().len(), length);
}

fn sha256(text: &str) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// The plan is a file that Ansible writes: nobody restarts the router for a new key.
const SOON: Duration = Duration::from_secs(5);

#[tokio::test]
async fn a_file_that_appears_is_read() {
    let d = daemon(None, true).await;
    let (key, block) = client("laptop", ALLOW_A);
    assert_eq!(d.call(&key, "GET", "/v1/models", None).await.0, 401);
    assert!(!d.log().contains("clients.toml"), "no file is no news:\n{}", d.log());
    d.write_clients(&block);
    until(&d, &key, 200, SOON).await;
    let line = d.line(&["clients.toml loaded"]).await;
    assert_eq!(line, format!("woollamad: clients.toml loaded sha256={} keys=1", sha256(&block)));
    assert_eq!(d.call(&key, "POST", "/device-b/v1/chat/completions", Some(say("hi", false))).await.0, 403);
    assert_eq!(d.call(TOKEN, "GET", "/v1/models", None).await.0, 200);
}

#[tokio::test]
async fn a_new_key_works_and_a_removed_key_stops() {
    let (old, old_block) = client("old", ALLOW_A);
    let (new, new_block) = client("new", ALLOW_A);
    let d = daemon(Some(&old_block), false).await;
    d.line(&["clients.toml loaded", &sha256(&old_block), "keys=1"]).await;
    let mut running = open_stream(&d, &old, "long").await;
    d.write_clients(&new_block);
    until(&d, &new, 200, SOON).await;
    assert_eq!(d.call(&old, "GET", "/v1/models", None).await.0, 401);
    // What already runs is not cut.
    for _ in 0..3 {
        running.chunk().await.unwrap().expect("the stream was cut");
    }
}

#[tokio::test]
async fn a_limit_counts_on_across_a_change_of_the_file() {
    let (key, block) = client("web-app", "allow = [\"device-a\"]\nmax_requests = 1");
    let (other, other_block) = client("laptop", ALLOW_A);
    let d = daemon(Some(&block), true).await;
    let _running = open_stream(&d, &key, "long").await;
    d.write_clients(&(block + &other_block));
    until(&d, &other, 200, SOON).await;
    assert_eq!(d.call(&key, "POST", "/device-a/v1/chat/completions", Some(say("hi", false))).await.0, 429);
}

#[tokio::test]
async fn a_file_that_cannot_be_used_keeps_the_old_keys() {
    let (key, block) = client("laptop", ALLOW_A);
    let d = daemon(Some(&block), true).await;
    let kept = "woollamad: clients.toml NOT loaded, the old keys stay in force: ";
    let mut before = 0;
    for bad in [Some("[clients.x"), Some(""), Some("[clients.x]\nkind = \"host\"\nsha256 = \"short\"\nallow = []\n"), None] {
        match bad {
            Some(text) => d.write_clients(text),
            None => std::fs::remove_file(d.dir.path().join("clients.toml")).unwrap(),
        }
        let end = Instant::now() + SOON;
        while d.log().matches(kept).count() == before {
            assert!(Instant::now() < end, "{bad:?}:\n{}", d.log());
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        before += 1;
        assert_eq!(d.call(&key, "GET", "/v1/models", None).await.0, 200, "{bad:?}");
        assert_eq!(d.call("", "GET", "/v1/models", None).await.0, 401, "{bad:?}");
    }
    tokio::time::sleep(Duration::from_millis(2500)).await;
    assert_eq!(d.log().matches(kept).count(), before, "said more than once:\n{}", d.log());

    // The good file again: it is in force already, and the log says that it is well again.
    d.write_clients(&block);
    let end = Instant::now() + SOON;
    while d.log().matches("clients.toml loaded").count() < 2 {
        assert!(Instant::now() < end, "{}", d.log());
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn a_broken_file_at_start_stops_the_daemon() {
    for bad in ["[clients.x", "", "[clients.x]\nkind = \"host\"\nsha256 = \"wlk_secret\"\nallow = []\n"] {
        let (a, b) = (device().await, device().await);
        let dir = tempfile::Builder::new().prefix("w").tempdir().unwrap();
        config(dir.path(), &a, &b, Some(bad));
        let out = Command::new("timeout")
            .args(["10", env!("CARGO_BIN_EXE_woollamad")])
            .env("WOOLLAMA_CONFIG_DIR", dir.path())
            .env("XDG_RUNTIME_DIR", dir.path())
            .env("WOOLLAMA_EXAMPLES_DIR", "/nonexistent-for-test")
            .env("WOOLLAMA_TOKEN", TOKEN)
            .env("WOOLLAMA_ADDRESS", "127.0.0.1:0")
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{bad:?}: {err}");
        assert!(err.contains("clients.toml") && !err.contains("wlk_secret"), "{err}");
    }
}

/// An editor or a copy writes in pieces, and a piece can be a good file with a key less.
#[tokio::test]
async fn a_file_that_is_still_being_written_is_not_read() {
    let (key, block) = client("laptop", ALLOW_A);
    let (other, other_block) = client("web-app", ALLOW_A);
    let whole = block.clone() + &other_block;
    let d = daemon(Some(&whole), true).await;
    for i in 0..30 {
        d.write_clients(&format!("{block}# {}\n", "x".repeat(i)));
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let last = whole + "# done\n";
    d.write_clients(&last);
    d.line(&["clients.toml loaded", &sha256(&last)]).await;
    assert_eq!(d.log().matches("clients.toml loaded").count(), 2, "{}", d.log());
    for k in [&key, &other] {
        assert_eq!(d.call(k, "GET", "/v1/models", None).await.0, 200);
    }
}

/// One deploy adds a device and stops a key. The new device must not keep the stopped key alive.
#[tokio::test]
async fn a_new_device_in_allow_does_not_block_the_reload() {
    let (old, old_block) = client("old", ALLOW_A);
    let (new, new_block) = client("new", "allow = [\"device-a\", \"device-c\"]");
    let d = daemon(Some(&old_block), true).await;
    let file = d.dir.path().join("inferencers.toml");
    let more = std::fs::read_to_string(&file).unwrap() + &format!("[inferencers.device-c]\nbase_url = \"{}/v1\"\n", d.a.url);
    std::fs::write(&file, more).unwrap();
    d.write_clients(&new_block);
    until(&d, &new, 200, SOON).await;
    assert_eq!(d.call(&old, "GET", "/v1/models", None).await.0, 401);
}

#[test]
fn the_key_of_an_unset_variable_is_refused() {
    let text = format!("[clients.x]\nkind = \"host\"\nsha256 = \"{}\"\nallow = []\n", sha256(""));
    let e = parse(&text, &[]).unwrap_err();
    assert!(e.contains("empty"), "{e}");
}

#[test]
fn a_key_in_the_wrong_place_is_not_repeated() {
    let (key, _) = new_key("x");
    let hash = sha256("x");
    for text in [
        format!("[clients.{key}]\nkind = \"host\"\nsha256 = \"{hash}\"\nallow = []\n"),
        format!("[clients.x]\nkind = \"{key}\"\nsha256 = \"{hash}\"\nallow = []\n"),
        format!("[clients.x]\nkind = \"host\"\nsha256 = \"{key}\"\nallow = []\n"),
        format!("[clients.x]\nkind = \"host\"\nsha256 = \"{hash}\"\nallow = [\"{key}\"]\n"),
        format!("[clients.x]\n{key} = 1\nkind = \"host\"\nsha256 = \"{hash}\"\nallow = []\n"),
        format!("[{key}]\n[clients.x]\nkind = \"host\"\nsha256 = \"{hash}\"\nallow = []\n"),
    ] {
        let e = parse(&text, &[]).unwrap_err();
        assert!(!e.contains(&key[4..]) && e.contains("clients.toml"), "{e}");
    }
}
