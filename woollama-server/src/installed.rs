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
/// The least time between two reads. A refusal needs a list that is younger than the request, so a
/// client that repeats a wrong name would otherwise make the device read its list each time.
const SPACING: Duration = Duration::from_secs(1);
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
    /// When the read that gave `models` began. What changed later may be missing.
    read_at: Option<Instant>,
    failed: Option<(Instant, Failure)>,
}

#[derive(Default)]
struct Device {
    last: Mutex<Entry>,
    /// Held during a read. The requests that arrive meanwhile wait for that read, and start no other.
    reading: Arc<tokio::sync::Mutex<()>>,
}

impl Device {
    /// Is a read needed for a list that began at `since` or later (`None`: any list will do)? Not
    /// for a while after a failure, whatever the age.
    fn due(&self, since: Option<Instant>) -> bool {
        let e = self.last.lock().unwrap();
        let old = e.read_at.is_none_or(|at| since.is_some_and(|s| at < s));
        old && e.failed.as_ref().is_none_or(|(at, _)| at.elapsed() >= RETRY_AGE)
    }

    /// Only with `reading` held.
    async fn refresh(&self, inf: &engine::Inferencer) {
        let began = Instant::now();
        let read = tokio::time::timeout(READ_TIMEOUT, tiiny::installed(inf)).await;
        let read = read.unwrap_or_else(|_| Err(Failure::silent("no answer in time")));
        let mut e = self.last.lock().unwrap();
        match read {
            Ok(models) => *e = Entry { models: Some(models), read_at: Some(began), failed: None },
            Err(why) => {
                eprintln!("woollamad: could not read the installed models of '{}': {why}", inf.name);
                e.failed = Some((Instant::now(), why));
            }
        }
    }

    fn list(&self) -> Result<List, Failure> {
        let e = self.last.lock().unwrap();
        match (&e.models, &e.failed) {
            (Some(models), failed) => Ok(List { models: models.clone(), current: failed.is_none() }),
            (None, Some((_, why))) => Err(why.clone()),
            (None, None) => Err(Failure::silent("not read yet")),
        }
    }
}

pub struct InstalledCache {
    ttl: Duration,
    /// By management address: two blocks for one device share one list.
    devices: Mutex<HashMap<String, Arc<Device>>>,
}

impl InstalledCache {
    pub(crate) fn from_env() -> Self {
        let ttl = std::env::var("WOOLLAMA_INSTALLED_TTL_MS").ok().and_then(|v| v.parse().ok()).map(Duration::from_millis);
        InstalledCache { ttl: ttl.unwrap_or(DEFAULT_TTL), devices: Mutex::default() }
    }

    fn device(&self, inf: &engine::Inferencer) -> Result<Arc<Device>, Failure> {
        if !tiiny::is_device(inf) {
            return Err(format!("'{}' is not a device", inf.name).into());
        }
        let key = inf.management_url.as_deref().unwrap_or_default().trim().trim_end_matches('/').to_ascii_lowercase();
        Ok(self.devices.lock().unwrap().entry(key).or_default().clone())
    }

    fn oldest_good(&self) -> Option<Instant> {
        Instant::now().checked_sub(self.ttl)
    }

    /// The list for showing, or why there is none.
    pub(crate) async fn get(&self, inf: &engine::Inferencer) -> Result<List, Failure> {
        self.read(inf, self.oldest_good()).await
    }

    /// The list we have, without a wait. An old one is read again behind the caller's back. Only the
    /// first read of a device is waited for.
    pub(crate) async fn known(&self, inf: &engine::Inferencer) -> Option<List> {
        let dev = self.device(inf).ok()?;
        let first = {
            let e = dev.last.lock().unwrap();
            e.models.is_none() && e.failed.is_none()
        };
        if first {
            return self.get(inf).await.ok();
        }
        if dev.due(self.oldest_good()) {
            if let Ok(one) = dev.reading.clone().try_lock_owned() {
                let (dev, inf) = (dev.clone(), inf.clone());
                tokio::spawn(async move {
                    dev.refresh(&inf).await;
                    drop(one);
                });
            }
        }
        dev.list().ok()
    }

    /// A list whose read began at `since` or later. After a failed read, the last one, not `current`.
    pub(crate) async fn read(&self, inf: &engine::Inferencer, since: Option<Instant>) -> Result<List, Failure> {
        let dev = self.device(inf)?;
        if dev.due(since) {
            let _one = dev.reading.lock().await;
            // Another request may have read it while this one waited.
            if dev.due(since) {
                let last = dev.last.lock().unwrap().read_at;
                if let Some(rest) = last.and_then(|at| SPACING.min(self.ttl).checked_sub(at.elapsed())) {
                    tokio::time::sleep(rest).await;
                }
                dev.refresh(inf).await;
            }
        }
        dev.list()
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
