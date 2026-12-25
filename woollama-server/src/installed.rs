//! What each device has installed, read from the device and kept for a while.
//!
//! The pool knows what is LOADED. This is the other half: what could be loaded. It answers "which
//! models can I name here?" and lets a refusal say "not installed" before a request waits in a queue
//! for a load that cannot work.
//!
//! It is advice, never a gate that fails closed: with no list, a request goes to the device.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use woollama_engine as engine;

use crate::tiiny::{self, Failure};

/// This sits on the request path, so a device that does not answer may not cost much.
const READ_TIMEOUT: Duration = Duration::from_secs(2);
/// A list this young is believed when it says that a model is NOT there. An older one is read again
/// first, because somebody may have just installed the model.
pub(crate) const SURE_AGE: Duration = Duration::from_secs(5);
/// After a failed read, how long nobody asks again. A device that is switched off costs a full
/// timeout, and each request would pay it.
const RETRY_AGE: Duration = Duration::from_secs(10);
/// `WOOLLAMA_INSTALLED_TTL_MS`: how long a list is good enough to show.
const DEFAULT_TTL: Duration = Duration::from_secs(60);

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Model {
    pub id: String,
    /// The device's own word for it (`Text Generation`), when it gives one.
    pub kind: Option<String>,
}

#[derive(Clone)]
pub(crate) struct List {
    pub models: Vec<Model>,
    /// False when the device did not answer and this is an older list.
    pub current: bool,
}

impl List {
    pub fn find(&self, id: &str) -> Option<&Model> {
        self.models.iter().find(|m| m.id == id)
    }
}

/// Can a model of this kind serve `capability` (`chat`, `embedding`, `image`)? `None`: the kind does
/// not say. `Image-to-Text` is one of those: some of them answer a chat request, so it is not refused.
pub(crate) fn kind_serves(kind: &str, capability: &str) -> Option<bool> {
    let does = match kind {
        "Text Generation" | "Image-Text-to-Text" => "chat",
        "Text Embedding" => "embedding",
        "Text-to-Image" => "image",
        "Text Reranking" | "Text Classification" | "ASR" | "Text-to-Speech" | "Music Generation" | "Image-to-3D" => "",
        _ => return None,
    };
    Some(does == capability)
}

#[derive(Default)]
struct Entry {
    models: Option<Vec<Model>>,
    read_at: Option<Instant>,
    failed: Option<(Instant, Failure)>,
}

pub struct InstalledCache {
    ttl: Duration,
    /// By management address: two blocks for one device share one list. The async lock makes the
    /// requests that arrive during a read wait for that read, and not start their own.
    devices: Mutex<HashMap<String, Arc<tokio::sync::Mutex<Entry>>>>,
}

impl InstalledCache {
    pub(crate) fn from_env() -> Self {
        let ttl = std::env::var("WOOLLAMA_INSTALLED_TTL_MS").ok().and_then(|v| v.parse().ok()).map(Duration::from_millis);
        InstalledCache { ttl: ttl.unwrap_or(DEFAULT_TTL), devices: Mutex::default() }
    }

    /// The list for showing. `None`: this inferencer is no device, or no list was ever read.
    pub(crate) async fn get(&self, inf: &engine::Inferencer) -> Option<List> {
        self.read(inf, self.ttl).await.ok()
    }

    /// As `get`, with the reason when there is no list.
    pub(crate) async fn get_or_why(&self, inf: &engine::Inferencer) -> Result<List, Failure> {
        self.read(inf, self.ttl).await
    }

    /// The list, read again if it is older than `max_age` (or than the TTL, if that is shorter).
    pub(crate) async fn read(&self, inf: &engine::Inferencer, max_age: Duration) -> Result<List, Failure> {
        if !tiiny::is_device(inf) {
            return Err(format!("'{}' is not a device", inf.name).into());
        }
        let key = inf.management_url.as_deref().unwrap_or_default().trim().trim_end_matches('/').to_ascii_lowercase();
        let cell = self.devices.lock().unwrap().entry(key).or_default().clone();
        let mut e = cell.lock().await;
        let within = |at: Option<Instant>, age: Duration| at.is_some_and(|t| t.elapsed() < age);
        if !within(e.read_at, max_age.min(self.ttl)) && !within(e.failed.as_ref().map(|f| f.0), RETRY_AGE) {
            let read = tokio::time::timeout(READ_TIMEOUT, tiiny::installed(inf)).await;
            match read.unwrap_or_else(|_| Err(Failure::silent("no answer in time"))) {
                Ok(models) => *e = Entry { models: Some(models), read_at: Some(Instant::now()), failed: None },
                Err(why) => {
                    eprintln!("woollamad: could not read the installed models of '{}': {why}", inf.name);
                    e.failed = Some((Instant::now(), why));
                }
            }
        }
        match (&e.models, &e.failed) {
            (Some(models), failed) => Ok(List { models: models.clone(), current: failed.is_none() }),
            (None, Some((_, why))) => Err(why.clone()),
            (None, None) => Err(Failure::silent("not read yet")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::kind_serves;

    #[test]
    fn only_a_kind_that_is_clear_says_yes_or_no() {
        let row = |k| ["chat", "embedding", "image"].map(|c| kind_serves(k, c));
        assert_eq!(row("Text Generation"), [Some(true), Some(false), Some(false)]);
        assert_eq!(row("Image-Text-to-Text"), [Some(true), Some(false), Some(false)]);
        assert_eq!(row("Text Embedding"), [Some(false), Some(true), Some(false)]);
        assert_eq!(row("Text-to-Image"), [Some(false), Some(false), Some(true)]);
        for k in ["Text Reranking", "Text Classification", "ASR", "Text-to-Speech", "Music Generation", "Image-to-3D"] {
            assert_eq!(row(k), [Some(false); 3], "{k}");
        }
        for k in ["Image-to-Text", "Something New", ""] {
            assert_eq!(row(k), [None; 3], "{k}");
        }
    }
}
