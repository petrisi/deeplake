//! Model registry: built-in TOML snapshot merged with a user override file.

use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const BUILTIN: &str = include_str!("../registry.toml");

#[derive(Debug, Clone, Deserialize, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Thinking {
    #[default]
    Toggle,
    Always,
    None,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ModelInfo {
    pub id: String,
    /// Name of the endpoint (config `[endpoints]`) that serves this model.
    #[serde(default = "default_endpoint")]
    pub endpoint: String,
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub context: u64,
    #[serde(default)]
    pub thinking: Thinking,
    /// Extra request fields sent when thinking is enabled.
    #[serde(default)]
    pub thinking_params: Map<String, Value>,
    #[serde(default)]
    pub efforts: Vec<String>,
    /// Effort sent when none is configured (main agent, subagents, compaction, digests).
    #[serde(default)]
    pub default_effort: Option<String>,
    #[serde(default = "yes")]
    pub replay_reasoning: bool,
    /// Accepts images inside tool results (role=tool content parts). When false, deeplake sends
    /// them in one labelled notice after the batch of results instead.
    #[serde(default = "yes")]
    pub tool_images: bool,
    #[serde(default)]
    pub notes: String,
    /// Peak prices, USD per 1M tokens.
    #[serde(default)]
    pub price: Option<Price>,
}

#[derive(Debug, Clone, Copy, Deserialize, Default, PartialEq)]
pub struct Price {
    /// Input tokens served from the prompt cache.
    pub hit: f64,
    pub miss: f64,
    pub output: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Pricing {
    #[serde(default = "usd")]
    pub currency: String,
    #[serde(default = "half")]
    pub offpeak_factor: f64,
    /// `[start, end)` UTC hours, Monday to Friday.
    #[serde(default)]
    pub peak_hours_utc: Vec<[u32; 2]>,
}

fn usd() -> String {
    "USD".into()
}

fn half() -> f64 {
    0.5
}

impl Default for Pricing {
    fn default() -> Self {
        Self { currency: usd(), offpeak_factor: 1.0, peak_hours_utc: vec![] }
    }
}

impl Pricing {
    pub fn is_peak(&self, at: chrono::DateTime<chrono::Utc>) -> bool {
        use chrono::{Datelike, Timelike};
        let weekday = at.weekday().num_days_from_monday() < 5;
        weekday && self.peak_hours_utc.iter().any(|[a, b]| (*a..*b).contains(&at.hour()))
    }

    /// Price factor at a time: 1 at peak, `offpeak_factor` otherwise.
    pub fn factor(&self, at: chrono::DateTime<chrono::Utc>) -> f64 {
        if self.is_peak(at) { 1.0 } else { self.offpeak_factor }
    }
}

fn yes() -> bool {
    true
}

fn default_endpoint() -> String {
    "deepseek".into()
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct Meta {
    #[serde(default)]
    pub verified_at: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct RegistryFile {
    #[serde(default)]
    meta: Option<Meta>,
    #[serde(default)]
    pricing: Option<Pricing>,
    #[serde(default)]
    model: Vec<toml::Table>,
    #[serde(default)]
    roles: Option<toml::Table>,
}

#[derive(Debug, Clone, Default)]
pub struct Registry {
    pub meta: Meta,
    pub pricing: Pricing,
    pub models: Vec<ModelInfo>,
    /// role -> model id
    pub roles: BTreeMap<String, String>,
}

impl Registry {
    /// Parse the built-in snapshot, then merge each override TOML (entries merge field-by-field by id).
    pub fn load(overrides: &[&str]) -> Result<Self, String> {
        let mut meta = Meta::default();
        let mut pricing = Pricing::default();
        let mut tables: Vec<toml::Table> = vec![];
        let mut roles = toml::Table::new();
        for (i, src) in std::iter::once(BUILTIN).chain(overrides.iter().copied()).enumerate() {
            let f: RegistryFile = toml::from_str(src).map_err(|e| format!("registry source {i}: {e}"))?;
            if let Some(m) = f.meta {
                meta = m;
            }
            if let Some(p) = f.pricing {
                pricing = p;
            }
            for t in f.model {
                let id = t.get("id").and_then(|v| v.as_str()).ok_or(format!("registry source {i}: model without id"))?.to_string();
                match tables.iter_mut().find(|x| x.get("id").and_then(|v| v.as_str()) == Some(&id)) {
                    Some(existing) => existing.extend(t),
                    None => tables.push(t),
                }
            }
            if let Some(r) = f.roles {
                merge_deep(&mut roles, r);
            }
        }
        let models = tables
            .into_iter()
            .map(|t| toml::Value::Table(t).try_into::<ModelInfo>().map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let roles = roles.iter().filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string()))).collect();
        Ok(Self { meta, pricing, models, roles })
    }

    pub fn lookup(&self, id: &str) -> Option<&ModelInfo> {
        self.models.iter().find(|m| m.id == id)
    }

    /// Cost in USD of one request's usage at a time; 0 for models without a price.
    pub fn cost(&self, model: &str, u: &crate::Usage, at: chrono::DateTime<chrono::Utc>) -> f64 {
        let Some(p) = self.lookup(model).and_then(|m| m.price) else { return 0.0 };
        let miss = u.prompt_tokens.saturating_sub(u.cached_tokens) as f64;
        (u.cached_tokens as f64 * p.hit + miss * p.miss + u.completion_tokens as f64 * p.output) / 1e6 * self.pricing.factor(at)
    }

    /// Model for a role.
    pub fn role(&self, role: &str) -> Option<&str> {
        self.roles.get(role).map(String::as_str)
    }

    /// Request extras for enabling thinking with optional effort (else the model's `default_effort`).
    pub fn thinking_extra(&self, id: &str, effort: Option<&str>) -> Map<String, Value> {
        let mut m = self.lookup(id).map(|i| i.thinking_params.clone()).unwrap_or_default();
        let effort = effort.or_else(|| self.lookup(id).and_then(|i| i.default_effort.as_deref()));
        if let (Some(e), Some(info)) = (effort, self.lookup(id)) {
            if info.efforts.iter().any(|x| x == e) {
                m.insert("reasoning_effort".into(), Value::String(e.into()));
            }
        }
        m
    }
}

fn merge_deep(dst: &mut toml::Table, src: toml::Table) {
    for (k, v) in src {
        match (dst.get_mut(&k), v) {
            (Some(toml::Value::Table(d)), toml::Value::Table(s)) => merge_deep(d, s),
            (_, v) => {
                dst.insert(k, v);
            }
        }
    }
}

static GLOBAL: OnceLock<Registry> = OnceLock::new();

/// Install the process-wide registry (call once at startup). Falls back to the built-in snapshot.
pub fn init(reg: Registry) {
    let _ = GLOBAL.set(reg);
}

pub fn registry() -> &'static Registry {
    GLOBAL.get_or_init(|| Registry::load(&[]).expect("built-in registry must parse"))
}

pub fn lookup(id: &str) -> Option<&'static ModelInfo> {
    registry().lookup(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_parses_and_roles_resolve() {
        let r = Registry::load(&[]).unwrap();
        let main = r.role("main").unwrap();
        assert_eq!(r.lookup(main).unwrap().endpoint, "deepseek");
        for m in r.roles.values() {
            assert!(r.lookup(m).is_some(), "role model {m} is in the registry");
        }
    }

    #[test]
    fn overrides_merge_by_id() {
        let user = r#"
            [[model]]
            id = "deepseek-flash"
            context = 131072
            [[model]]
            id = "my-new-model"
            endpoint = "other"
            [roles]
            utility = "my-new-model"
        "#;
        let r = Registry::load(&[user]).unwrap();
        let q = r.lookup("deepseek-flash").unwrap();
        assert_eq!(q.context, 131072);
        assert!(q.vision, "unspecified fields keep built-in values");
        assert_eq!(r.lookup("my-new-model").unwrap().endpoint, "other");
        assert_eq!(r.role("utility"), Some("my-new-model"));
        assert_eq!(r.role("main"), Some("deepseek-v4-pro"));
    }

    #[test]
    fn cost_follows_cache_and_peak_hours() {
        let r = Registry::load(&[]).unwrap();
        let u = crate::Usage { prompt_tokens: 1_000_000, cached_tokens: 500_000, completion_tokens: 100_000, reasoning_tokens: 0 };
        let mon_peak: chrono::DateTime<chrono::Utc> = "2026-12-14T07:30:00Z".parse().unwrap();
        let mon_off: chrono::DateTime<chrono::Utc> = "2026-12-14T11:00:00Z".parse().unwrap();
        let sat_peak_hour: chrono::DateTime<chrono::Utc> = "2026-12-19T07:30:00Z".parse().unwrap();
        assert!(r.pricing.is_peak(mon_peak) && !r.pricing.is_peak(mon_off) && !r.pricing.is_peak(sat_peak_hour));
        // pro at peak: 0.5M hit × 0.044 + 0.5M miss × 1.32 + 0.1M out × 3.96
        let c = r.cost("deepseek-v4-pro", &u, mon_peak);
        assert!((c - (0.022 + 0.66 + 0.396)).abs() < 1e-9, "{c}");
        assert!((r.cost("deepseek-v4-pro", &u, mon_off) - c / 2.0).abs() < 1e-9);
        assert_eq!(r.cost("unknown", &u, mon_peak), 0.0);
    }

    #[test]
    fn effort_only_when_supported() {
        let r = Registry::load(&[]).unwrap();
        let m = "deepseek-flash";
        assert!(r.thinking_extra(m, Some("max")).contains_key("reasoning_effort"));
        assert!(!r.thinking_extra(m, Some("xhigh")).contains_key("reasoning_effort"));
        assert!(r.thinking_extra(m, None).contains_key("thinking"));
        // no effort given: the model's default_effort
        assert_eq!(r.thinking_extra(m, None).get("reasoning_effort").and_then(|v| v.as_str()), Some("high"));
        assert_eq!(r.thinking_extra(m, Some("low")).get("reasoning_effort").and_then(|v| v.as_str()), Some("low"));
    }
}
