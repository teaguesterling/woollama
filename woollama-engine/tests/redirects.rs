//! A backend that redirects must not be able to send the request body (the user's prompt) to
//! another origin. Redirects within the backend's own origin still work.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use serde_json::{json, Value};
use woollama_engine as engine;

const OK: &str = r#"{"choices":[{"message":{"content":"ok"}}]}"#;

/// A loopback server. `/v1/chat/completions` answers 307 to `location`; any other path answers
/// 200. Returns its origin and the request lines it received.
fn serve(location: String) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut r = BufReader::new(stream.try_clone().unwrap());
            let mut first = String::new();
            r.read_line(&mut first).unwrap();
            let mut len = 0;
            loop {
                let mut h = String::new();
                r.read_line(&mut h).unwrap();
                if h.trim().is_empty() {
                    break;
                }
                if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
            }
            r.read_exact(&mut vec![0; len]).unwrap();
            log.lock().unwrap().push(first.trim().to_string());
            let reply = if first.contains(" /v1/chat/completions ") {
                format!("HTTP/1.1 307 Temporary Redirect\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            } else {
                format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{OK}", OK.len())
            };
            stream.write_all(reply.as_bytes()).unwrap();
        }
    });
    (origin, seen)
}

struct NoTools;

#[async_trait::async_trait]
impl engine::ToolProvider for NoTools {
    fn tool_schemas(&self, _: &[String]) -> Result<Vec<Value>, engine::EngineError> {
        Ok(Vec::new())
    }
    async fn dispatch(&self, _: &str, _: &Value) -> (String, bool) {
        (String::new(), false)
    }
}

fn request(origin: &str, stream: bool) -> engine::Request {
    let msgs = json!([{"role": "user", "content": "SECRET PROMPT"}]);
    engine::build_request("openai/m", msgs, None, None, Some("fake"), Some(format!("{origin}/v1")), stream).unwrap()
}

/// Run every engine path that POSTs a prompt, returning each one's outcome.
fn run_all(origin: &str) -> Vec<(&'static str, Result<(), engine::EngineError>)> {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut out = vec![
        ("run_complete", rt.block_on(engine::run_complete(request(origin, false))).map(drop)),
        ("run_complete_blocking", engine::run_complete_blocking(request(origin, false)).map(drop)),
    ];
    let streamed = rt.block_on(engine::complete_stream_events(request(origin, true)).collect::<Vec<_>>());
    out.push(("complete_stream_events", streamed.into_iter().collect::<Result<Vec<_>, _>>().map(drop)));
    for (name, stream_mode) in [("events_stream", false), ("events_stream(stream)", true)] {
        let setup = engine::build_setup(
            &json!({"inferencer": "openai/m"}),
            &json!([{"role": "user", "content": "SECRET PROMPT"}]),
            Arc::new(NoTools),
            Some("fake".into()),
            Some(format!("{origin}/v1")),
            None,
        )
        .unwrap();
        let events = rt.block_on(engine::events_stream(setup, stream_mode).collect::<Vec<_>>());
        out.push((name, events.into_iter().collect::<Result<Vec<_>, _>>().map(drop)));
    }
    out
}

#[test]
fn a_redirect_to_another_origin_is_not_followed() {
    let (target, target_saw) = serve(String::new());
    let (backend, backend_saw) = serve(format!("{target}/elsewhere"));

    let results = run_all(&backend);

    assert_eq!(*target_saw.lock().unwrap(), Vec::<String>::new(), "the other origin must get nothing");
    assert_eq!(backend_saw.lock().unwrap().len(), results.len());
    // The caller is told, rather than getting an empty answer.
    for (name, r) in results {
        assert_eq!(r.expect_err(name).status, Some(307), "{name}");
    }
}

#[test]
fn a_redirect_within_the_origin_is_followed() {
    let (backend, saw) = serve("/moved".to_string());

    let results = run_all(&backend);

    let moved = saw.lock().unwrap().iter().filter(|l| l.starts_with("POST /moved ")).count();
    assert_eq!(moved, results.len(), "every path follows, and keeps the POST");
    for (name, r) in results {
        assert!(r.is_ok(), "{name}: {}", r.unwrap_err());
    }
}
