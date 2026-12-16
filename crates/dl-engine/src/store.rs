//! Project files: `<data>/deeplake/workspace/projects/<id>.json`, written atomically.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Primary,
    Worker,
    /// A standalone session (the Sessions list), outside any project.
    Solo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRecord {
    pub name: String,
    pub role: Role,
    pub task: String,
    /// Session log, once the core has started.
    #[serde(default)]
    pub session: Option<PathBuf>,
    pub created: String,
    #[serde(default)]
    pub dismissed: bool,
    /// Working folder when it is not the project root (e.g. a git worktree).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<PathBuf>,
    /// Model when it is not the default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Reasoning effort when it is not the default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Final token totals and cost, saved once a dismissed agent has stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<SavedUsage>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SavedUsage {
    #[serde(flatten)]
    pub tokens: dl_provider::Usage,
    /// USD.
    pub cost: f64,
}

impl SavedUsage {
    /// Totals from a session log's usage records; `None` if the log cannot be read.
    pub fn from_log(path: &Path) -> Option<SavedUsage> {
        let text = std::fs::read_to_string(path).ok()?;
        let reg = dl_provider::models::registry();
        let mut u = SavedUsage::default();
        for line in text.lines().filter(|l| l.starts_with(r#"{"type":"usage""#)) {
            if let Ok(dl_core::log::Entry::Usage { model, usage, ts, .. }) = serde_json::from_str(line) {
                u.tokens.add(&usage);
                u.cost += reg.cost(&model, &usage, ts.unwrap_or_else(chrono::Utc::now));
            }
        }
        Some(u)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectFile {
    pub id: String,
    pub name: String,
    pub root: PathBuf,
    pub created: String,
    pub agents: Vec<AgentRecord>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkspaceFile {
    /// Base folder last used for a new project.
    #[serde(default)]
    pub last_base: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct Store {
    pub dir: PathBuf,
}

impl Store {
    /// `<data>/deeplake/workspace`.
    pub fn default_dir() -> Option<PathBuf> {
        dl_dirs::data_local_dir().map(|d| d.join("deeplake").join("workspace"))
    }

    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    fn projects_dir(&self) -> PathBuf {
        self.dir.join("projects")
    }

    /// All project files, oldest first. Unreadable files are skipped.
    pub fn load_projects(&self) -> Vec<ProjectFile> {
        let Ok(rd) = std::fs::read_dir(self.projects_dir()) else { return vec![] };
        let mut v: Vec<ProjectFile> = rd
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| std::fs::read_to_string(e.path()).ok())
            .filter_map(|s| serde_json::from_str(&s).ok())
            .collect();
        v.sort_by(|a, b| a.created.cmp(&b.created));
        v
    }

    pub fn save_project(&self, p: &ProjectFile) -> std::io::Result<()> {
        write_atomic(&self.projects_dir().join(format!("{}.json", p.id)), &serde_json::to_string_pretty(p)?)
    }

    pub fn delete_project(&self, id: &str) -> std::io::Result<()> {
        match std::fs::remove_file(self.projects_dir().join(format!("{id}.json"))) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }

    pub fn load_workspace(&self) -> WorkspaceFile {
        std::fs::read_to_string(self.dir.join("workspace.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
    }

    pub fn save_workspace(&self, w: &WorkspaceFile) -> std::io::Result<()> {
        write_atomic(&self.dir.join("workspace.json"), &serde_json::to_string_pretty(w)?)
    }
}

fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

/// Project id: name slug plus a short random suffix.
pub fn project_id(name: &str) -> String {
    let mut slug = String::new();
    for c in name.to_lowercase().chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c);
        } else if !slug.is_empty() && !slug.ends_with('-') {
            slug.push('-');
        }
        if slug.len() >= 24 {
            break;
        }
    }
    let slug = slug.trim_end_matches('-');
    let suffix = &uuid::Uuid::new_v4().simple().to_string()[..6];
    if slug.is_empty() { format!("project-{suffix}") } else { format!("{slug}-{suffix}") }
}

/// Agent names: 1-32 chars of a-z, 0-9 and '-', starting with a letter.
pub fn valid_agent_name(n: &str) -> bool {
    (1..=32).contains(&n.len())
        && n.starts_with(|c: char| c.is_ascii_lowercase())
        && n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_roundtrip() {
        let d = std::env::temp_dir().join(format!("dl-store-{}", uuid::Uuid::new_v4().simple()));
        let s = Store::new(d.clone());
        let p = ProjectFile {
            id: project_id("My Report!"),
            name: "My Report!".into(),
            root: d.join("r"),
            created: "2026-12-15T10:00:00Z".into(),
            agents: vec![AgentRecord { name: "primary".into(), role: Role::Primary, task: "t".into(), session: None, created: "x".into(), dismissed: false, folder: None, model: None, effort: None, usage: None }],
        };
        assert!(p.id.starts_with("my-report-"), "{}", p.id);
        s.save_project(&p).unwrap();
        let got = s.load_projects();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].agents[0].role, Role::Primary);
        s.save_workspace(&WorkspaceFile { last_base: Some(d.join("b")) }).unwrap();
        assert_eq!(s.load_workspace().last_base, Some(d.join("b")));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn agent_names() {
        assert!(valid_agent_name("accounting-agent"));
        assert!(valid_agent_name("w2"));
        assert!(!valid_agent_name("Accounting"));
        assert!(!valid_agent_name("2w"));
        assert!(!valid_agent_name("a b"));
        assert!(!valid_agent_name(""));
    }
}
