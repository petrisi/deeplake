//! `notify`: one-shot wake-ups for the primary agent (agents idle, reports in, timer).

use dl_provider::ToolDef;
use serde_json::json;
use std::time::{Duration, Instant};

pub const MAX_PENDING: usize = 5;
pub const MAX_MINUTES: u64 = 240;

#[derive(Debug, Clone)]
pub enum Kind {
    /// Fires when the agents end a turn (all of them, or the first).
    Idle { agents: Vec<String>, all: bool, done: Vec<(String, String)> },
    /// Messages from the agents are held without waking; fires when each has sent one.
    Reports { agents: Vec<String>, got: Vec<String> },
    /// Fires at `at`; skipped if the owner was woken after it was set and `skip_if_woken`.
    Timer { at: Instant, minutes: u64, skip_if_woken: bool },
}

#[derive(Debug, Clone)]
pub struct Sub {
    pub id: u32,
    pub kind: Kind,
    pub note: String,
    /// The owner's wake count when the sub was made.
    pub wakes_at_start: u64,
}

impl Sub {
    pub fn label(&self) -> String {
        match &self.kind {
            Kind::Idle { agents, all, done } => {
                let left: Vec<&str> = agents.iter().filter(|a| !done.iter().any(|(d, _)| d == *a)).map(String::as_str).collect();
                format!("#{} idle{}: {}", self.id, if *all { "" } else { " (any)" }, left.join(", "))
            }
            Kind::Reports { agents, got } => {
                let left: Vec<&str> = agents.iter().filter(|a| !got.contains(a)).map(String::as_str).collect();
                format!("#{} reports {}/{}: waiting for {}", self.id, got.len(), agents.len(), left.join(", "))
            }
            Kind::Timer { at, .. } => {
                let left = at.saturating_duration_since(Instant::now()).as_secs().div_ceil(60);
                format!("#{} timer {left} min", self.id)
            }
        }
    }
}

pub fn definition() -> ToolDef {
    ToolDef {
        name: "notify".into(),
        description: "Wake-ups for you (one-shot, at most 5 pending; end your turn after setting one). \
                      `idle`: wake me when these agents have each finished a turn after this call (`all`: false = the \
                      first one); the notice includes their last replies. \
                      `reports`: messages to me from these agents are held without waking me; wake me once when each \
                      has sent one, then read them together. Use it after handing out tasks that end with a report. \
                      `timer`: wake me after `minutes` (1-240) with my note, e.g. to check on the team; by default it is \
                      skipped if something else woke me before it fired (`skip_if_woken`: false keeps it). \
                      `list` and `cancel` (by id) manage pending ones. Pending wake-ups end when deeplake stops."
            .into(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["idle", "reports", "timer", "list", "cancel"]},
                "agents": {"type": "array", "items": {"type": "string"}, "description": "idle, reports"},
                "all": {"type": "boolean", "description": "idle: wait for all (default true)"},
                "minutes": {"type": "integer", "description": "timer"},
                "skip_if_woken": {"type": "boolean", "description": "timer (default true)"},
                "note": {"type": "string", "description": "Reminder shown to you when it fires."},
                "id": {"type": "integer", "description": "cancel"}
            },
            "required": ["action"]
        }),
    }
}

pub fn minutes(v: &serde_json::Value) -> Result<u64, String> {
    match v.as_u64() {
        Some(m) if (1..=MAX_MINUTES).contains(&m) => Ok(m),
        _ => Err(format!("`minutes` must be 1-{MAX_MINUTES}")),
    }
}

/// One timer minute; `DL_TEST_MINUTE_MS` shortens it for tests.
pub fn minute() -> Duration {
    std::env::var("DL_TEST_MINUTE_MS").ok().and_then(|v| v.parse().ok()).map(Duration::from_millis).unwrap_or(Duration::from_secs(60))
}

pub fn deadline(minutes: u64) -> Instant {
    Instant::now() + minute() * minutes as u32
}

/// Last reply of an agent for a notice, shortened.
pub fn excerpt(text: &str) -> String {
    let t = text.trim();
    let n = t.chars().count();
    if n > 1500 { format!("…{}", t.chars().skip(n - 1500).collect::<String>()) } else { t.to_string() }
}
