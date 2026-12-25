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
