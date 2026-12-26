//! `clients.toml`: a key for each machine, app or person, and what that key may use.
//!
//! ```toml
//! [clients.laptop]
//! kind   = "host"                 # host, app or user: a label for the log
//! sha256 = "<hash of the key>"    # `woollamad new-key laptop` prints both
//! allow  = ["device-a"]           # blocks of inferencers.toml, or built-in providers
//! ```
//!
//! The file holds hashes, so it can live in a repository. A plain SHA-256 is enough because a key is
//! 32 random bytes: there is nothing to guess.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use base64::Engine as _;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub const FILE: &str = "clients.toml";
pub const KEY_PREFIX: &str = "wlk_";
/// What the log calls a request with `WOOLLAMA_TOKEN`, so no client can have this name.
pub const SHARED: &str = "shared";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Host,
    App,
    User,
}

#[derive(Clone, Debug)]
pub struct Client {
    pub name: String,
    pub kind: Kind,
    pub hash: [u8; 32],
    pub allow: Vec<String>,
    /// Also the paths that run local tools or show other callers' text.
    pub full: bool,
    /// Only the read-only device page.
    pub page: bool,
    /// How many requests may run or wait at the same time.
    pub max_requests: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct Clients {
    pub list: Vec<Client>,
    /// The hash of the file these came from, so a deploy can compare it with the file it wrote.
    pub file_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    kind: Kind,
    sha256: String,
    allow: Vec<String>,
    #[serde(default)]
    full: bool,
    #[serde(default)]
    page: bool,
    max_requests: Option<usize>,
}

impl Clients {
    /// The client this key belongs to. Each hash is compared in constant time, and the loop does not
    /// stop early.
    pub fn find(&self, key: &str) -> Option<&Client> {
        let hash: [u8; 32] = Sha256::digest(key.as_bytes()).into();
        self.list.iter().fold(None, |found, c| if crate::auth::ct_eq(&c.hash, &hash) { Some(c) } else { found })
    }
}

/// Not blocks, but `allow` can name them: both run models that cost money.
const EXECUTORS: &[&str] = &["claude-code", "claude-agent"];

/// The clients in force, and the places their requests hold.
pub struct ClientStore {
    path: PathBuf,
    blocks: Vec<String>,
    /// `None`: there is no file, and only `WOOLLAMA_TOKEN` and the loopback rule count.
    current: RwLock<Option<Arc<Clients>>>,
    /// For each client with a `max_requests`: that number, and its places.
    places: Mutex<HashMap<String, (usize, Arc<Semaphore>)>>,
}

impl ClientStore {
    /// Read the file. A broken one lets nobody in: `main` refuses to start on it before this.
    pub fn open(blocks: &[String]) -> Self {
        let current = load(blocks).unwrap_or_else(|e| {
            eprintln!("woollamad: {e}");
            Some(Clients { list: Vec::new(), file_sha256: String::new() })
        });
        let store = ClientStore {
            path: path(),
            blocks: blocks.to_vec(),
            current: RwLock::new(None),
            places: Mutex::default(),
        };
        if let Some(c) = current {
            store.set(c);
        }
        store
    }

    pub fn current(&self) -> Option<Arc<Clients>> {
        self.current.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn set(&self, clients: Clients) {
        eprintln!("woollamad: {FILE} loaded sha256={} keys={}", clients.file_sha256, clients.list.len());
        *self.current.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(clients));
    }

    /// A place for one more request of this client. `None`: it has `max` already.
    pub fn place(&self, name: &str, max: usize) -> Option<OwnedSemaphorePermit> {
        let mut places = self.places.lock().unwrap_or_else(|e| e.into_inner());
        let entry = places.entry(name.to_string()).or_insert_with(|| (max, Arc::new(Semaphore::new(max))));
        if entry.0 != max {
            *entry = (max, Arc::new(Semaphore::new(max)));
        }
        entry.1.clone().try_acquire_owned().ok()
    }
}

const EVERY: Duration = Duration::from_secs(2);
/// A changed file must stay the same for this long: half a file can be a good file with a key less.
const SETTLED: Duration = Duration::from_millis(500);

/// Read the file again when it changes, so that a new key or a stopped key needs no restart. A file
/// that cannot be used, or that is gone, changes nothing: it must not lock everybody out.
pub async fn watch(store: Arc<ClientStore>) {
    const GONE: &str = "the file is gone";
    let mut changed: Option<String> = None;
    let mut seen = store.current().map_or(GONE.to_string(), |c| c.file_sha256.clone());
    loop {
        tokio::time::sleep(if changed.is_some() { SETTLED } else { EVERY }).await;
        let read = std::fs::read(&store.path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => GONE.to_string(),
            _ => e.to_string(),
        });
        let now = match &read {
            Ok(bytes) => hex(&Sha256::digest(bytes)),
            Err(e) => e.clone(),
        };
        if now == seen {
            changed = None;
            continue;
        }
        if changed.as_ref() != Some(&now) {
            changed = Some(now);
            continue;
        }
        changed = None;
        seen = now;
        let text = read.and_then(|b| String::from_utf8(b).map_err(|_| "it is not text".to_string()));
        // The names as inferencers.toml has them now: a new device in `allow` must not keep a stopped
        // key alive. The device itself works after a restart.
        let blocks = crate::config::load_blocks().unwrap_or_else(|_| store.blocks.clone());
        match text.and_then(|t| parse(&t, &blocks)) {
            Ok(clients) => store.set(clients),
            Err(why) => eprintln!("woollamad: {FILE} NOT loaded, the old keys stay in force: {why}"),
        }
    }
}

fn path() -> PathBuf {
    woollama_engine::config_dir().join(FILE)
}

/// `None` when there is no file.
pub fn load(blocks: &[String]) -> Result<Option<Clients>, String> {
    match std::fs::read_to_string(path()) {
        Ok(text) => parse(&text, blocks).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{FILE}: {e}")),
    }
}

/// The error goes to the log, so it must not repeat a key that somebody put in the wrong place.
pub fn parse(text: &str, blocks: &[String]) -> Result<Clients, String> {
    parse_file(text, blocks).map_err(|e| match e.contains(KEY_PREFIX) {
        true => format!("{FILE}: a key ({KEY_PREFIX}…) stands in it. It holds only hashes: make a new key, this one is not secret now"),
        false => e,
    })
}

fn parse_file(text: &str, blocks: &[String]) -> Result<Clients, String> {
    // `message()`, not the whole error: that one quotes the line, and somebody may have put a key there.
    let mut doc: toml::Table = toml::from_str(text).map_err(|e| format!("{FILE}: {}", e.message()))?;
    let table = match doc.remove("clients") {
        Some(toml::Value::Table(t)) if !t.is_empty() => t,
        _ => return Err(format!("{FILE}: no [clients.<name>] in it")),
    };
    if let Some(other) = doc.keys().next() {
        return Err(format!("{FILE}: [{other}] is not known; a key is [clients.<name>]"));
    }
    let mut list: Vec<Client> = Vec::new();
    for (name, value) in table {
        let bad = |why: String| format!("{FILE}: [clients.{name}] {why}");
        check_name(&name).map_err(|why| format!("{FILE}: {why}"))?;
        let e: Entry = value.try_into().map_err(|e: toml::de::Error| bad(e.message().to_string()))?;
        let hash = unhex(&e.sha256).ok_or_else(|| bad("'sha256' must be 64 hex characters: the hash of the key, not the key".into()))?;
        if hash[..] == Sha256::digest(b"")[..] {
            return Err(bad("'sha256' is the hash of an empty key".into()));
        }
        if let Some(twin) = list.iter().find(|c| c.hash == hash) {
            return Err(bad(format!("has the same key as [clients.{}]", twin.name)));
        }
        if let Some(b) = e.allow.iter().find(|b| !blocks.contains(b) && !EXECUTORS.contains(&b.as_str()) && woollama_engine::get_inferencer(b).is_none()) {
            return Err(bad(format!("'allow' names {b:?}, which is not in inferencers.toml")));
        }
        if e.page && (e.full || !e.allow.is_empty()) {
            return Err(bad("'page' opens only the device page: it needs allow = [] and no 'full'".into()));
        }
        if e.max_requests == Some(0) {
            return Err(bad("'max_requests' must be 1 or more".into()));
        }
        list.push(Client { name, kind: e.kind, hash, allow: e.allow, full: e.full, page: e.page, max_requests: e.max_requests });
    }
    Ok(Clients { list, file_sha256: hex(&Sha256::digest(text.as_bytes())) })
}

/// The name goes into the log line, so it cannot hold a space or `=`.
pub fn check_name(name: &str) -> Result<(), String> {
    let good = (1..=32).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if !good {
        return Err(format!("{name:?} is not a good name: use 1 to 32 of A-Z a-z 0-9 - _"));
    }
    if name == SHARED {
        return Err(format!("the name {SHARED:?} is taken: the log uses it for WOOLLAMA_TOKEN"));
    }
    Ok(())
}

/// A new key, and the block for `clients.toml` that holds its hash.
pub fn new_key(name: &str) -> (String, String) {
    let mut raw = [0u8; 32];
    getrandom::fill(&mut raw).expect("the system gives random bytes");
    let key = format!("{KEY_PREFIX}{}", base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(raw));
    let hash = hex(&Sha256::digest(key.as_bytes()));
    (key, format!("[clients.{name}]\nkind   = \"host\"\nsha256 = \"{hash}\"\nallow  = []\n"))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}
