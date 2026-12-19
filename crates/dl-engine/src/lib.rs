//! Projects and their agent pools: spawning, routing, persistence and pause.
//!
//! One actor task owns all state. The UI and the agents' project tools talk to it through
//! `EngineHandle`; everything agents do reaches the UI as tagged `EngineEvent`s.

pub mod notify;
pub mod store;
pub mod team;

pub use store::Role;
use dl_core::log::UserSource;
use dl_core::safety::{AllowSet, ApprovalRequest, Approvals};
use dl_core::{AgentState, Command, CoreConfig, Event};
use dl_provider::Provider;
use dl_provider::gate::{Gate, GateControl};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
pub use store::SavedUsage;
use store::{AgentRecord, ProjectFile, Store};
use tokio::sync::{mpsc, oneshot};

pub const PRIMARY: &str = "primary";
/// Reserved group holding standalone sessions; never saved as a project.
pub const SESSIONS: &str = "_sessions";

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AgentKey {
    pub project: String,
    pub agent: String,
}

impl AgentKey {
    pub fn new(project: &str, agent: &str) -> Self {
        Self { project: project.into(), agent: agent.into() }
    }
}

pub enum EngineEvent {
    Core(AgentKey, Event),
    Approval(AgentKey, ApprovalRequest),
    /// `ask` from a primary or session agent; answer through the request.
    Question(AgentKey, dl_core::ask::QuestionRequest),
    /// Projects or agents were added, dismissed or restored.
    Changed(Snapshot),
    Paused(bool),
    Notice(String),
    /// All agents stopped after `shutdown`.
    Stopped,
}

#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub projects: Vec<ProjectView>,
}

#[derive(Debug, Clone)]
pub struct ProjectView {
    pub id: String,
    pub name: String,
    pub root: PathBuf,
    pub agents: Vec<AgentView>,
}

#[derive(Debug, Clone)]
pub struct AgentView {
    pub name: String,
    pub role: Role,
    pub task: String,
    pub dismissed: bool,
    pub folder: Option<PathBuf>,
    pub model: Option<String>,
    pub effort: Option<String>,
    /// Session log, once started.
    pub session: Option<PathBuf>,
    /// Pending wake-ups (primary): labels like "#2 timer 9 min".
    pub notify: Vec<String>,
    /// Saved totals of a dismissed agent (no live core after a restart).
    pub usage: Option<SavedUsage>,
}

/// What the application needs to build an agent's core.
#[derive(Debug, Clone)]
pub struct AgentSpec {
    pub project: String,
    pub project_name: String,
    pub root: PathBuf,
    pub name: String,
    pub role: Role,
    pub resume: Option<PathBuf>,
    /// The first agent with memory (primary or session) of this process: it may run memory
    /// catch-up and knowledge sync.
    pub first_primary: bool,
    /// Working folder (project root unless the primary gave another).
    pub folder: PathBuf,
    /// Model chosen at spawn; None: the application's default for the role.
    pub model: Option<String>,
    /// Reasoning effort chosen at spawn; None: the application's default.
    pub effort: Option<String>,
}

/// Builds an agent's base `CoreConfig`; the engine adds pool, approvals, prompt and metadata.
pub type ConfigFactory = Arc<dyn Fn(&AgentSpec) -> CoreConfig + Send + Sync>;

pub(crate) enum Req {
    CreateProject { name: String, root: PathBuf, task: String, model: Option<String>, effort: Option<String>, reply: oneshot::Sender<Result<String, String>> },
    Spawn { project: String, name: String, task: String, folder: Option<String>, model: Option<String>, effort: Option<String>, reply: oneshot::Sender<Result<String, String>> },
    Dismiss { project: String, name: String, reply: oneshot::Sender<Result<String, String>> },
    Message { from: AgentKey, to: Vec<String>, text: String, reply: oneshot::Sender<Result<String, String>> },
    List { project: String, reply: oneshot::Sender<Result<String, String>> },
    Rename { project: String, name: String, reply: oneshot::Sender<Result<String, String>> },
    /// A standalone session in `folder`, new or resumed from a log; replies with its agent name.
    StartSession { folder: PathBuf, resume: Option<PathBuf>, reply: oneshot::Sender<Result<String, String>> },
    CloseSession { name: String },
    Delete { project: String, reply: oneshot::Sender<Result<String, String>> },
    OwnerInput { key: AgentKey, text: String, images: Vec<String> },
    Core { key: AgentKey, cmd: Command },
    SetPaused(bool),
    Shutdown,
    /// Internal: running steps are done; stop every core.
    StopAll,
    /// From a forwarder: the agent's session log.
    Started { key: AgentKey, path: PathBuf },
    /// From a forwarder: the core ended.
    Ended { key: AgentKey },
    /// From a forwarder: the agent finished a turn; its last reply.
    TurnEnded { key: AgentKey, last: String },
    TurnStarted { key: AgentKey },
    Notify { key: AgentKey, args: serde_json::Value, reply: oneshot::Sender<Result<String, String>> },
    /// A timer is due.
    Timer { key: AgentKey, id: u32 },
}

#[derive(Clone)]
pub struct EngineHandle {
    tx: mpsc::UnboundedSender<Req>,
    gate: GateControl,
    states: States,
}

impl std::fmt::Debug for EngineHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EngineHandle")
    }
}

type States = Arc<Mutex<BTreeMap<AgentKey, AgentState>>>;

impl EngineHandle {
    pub(crate) async fn ask(&self, f: impl FnOnce(oneshot::Sender<Result<String, String>>) -> Req) -> Result<String, String> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(f(tx)).map_err(|_| "deeplake is shutting down".to_string())?;
        rx.await.map_err(|_| "deeplake is shutting down".to_string())?
    }

    /// Create a project folder (if missing) and start its primary agent with `task`.
    pub async fn create_project(&self, name: &str, root: PathBuf, task: &str) -> Result<String, String> {
        self.create_project_with(name, root, task, None, None).await
    }

    /// A new project whose primary runs on `model` / `effort` (None: the defaults).
    pub async fn create_project_with(&self, name: &str, root: PathBuf, task: &str, model: Option<String>, effort: Option<String>) -> Result<String, String> {
        self.ask(|reply| Req::CreateProject { name: name.into(), root, task: task.into(), model, effort, reply }).await
    }

    /// The owner typed to an agent: it gets the message; the project's other agents get a notice.
    pub fn owner_input(&self, key: &AgentKey, text: String, images: Vec<String>) {
        let _ = self.tx.send(Req::OwnerInput { key: key.clone(), text, images });
    }

    /// Any other core command (cancel, queue edits, compaction, …).
    pub fn command(&self, key: &AgentKey, cmd: Command) {
        let _ = self.tx.send(Req::Core { key: key.clone(), cmd });
    }

    /// Start a standalone session in `folder` (new, or resumed from `resume`); returns its key.
    pub async fn start_session(&self, folder: PathBuf, resume: Option<PathBuf>) -> Result<AgentKey, String> {
        self.ask(|reply| Req::StartSession { folder, resume, reply }).await.map(|n| AgentKey::new(SESSIONS, &n))
    }

    /// Stop a standalone session; its log stays in the session list.
    pub fn close_session(&self, key: &AgentKey) {
        let _ = self.tx.send(Req::CloseSession { name: key.agent.clone() });
    }

    pub async fn rename_project(&self, project: &str, name: &str) -> Result<String, String> {
        self.ask(|reply| Req::Rename { project: project.into(), name: name.into(), reply }).await
    }

    /// Stop the project's agents and forget the project. Its folder and session logs are kept.
    pub async fn delete_project(&self, project: &str) -> Result<String, String> {
        self.ask(|reply| Req::Delete { project: project.into(), reply }).await
    }

    pub fn set_paused(&self, p: bool) {
        let _ = self.tx.send(Req::SetPaused(p));
    }

    pub fn is_paused(&self) -> bool {
        self.gate.is_paused()
    }

    /// Let running steps finish, stop every agent, then send `EngineEvent::Stopped`.
    pub fn shutdown(&self) {
        let _ = self.tx.send(Req::Shutdown);
    }

    /// Agents that are not idle (working or holding at the pause).
    pub fn busy(&self) -> Vec<AgentKey> {
        self.states.lock().unwrap().iter().filter(|(_, s)| **s != AgentState::Idle).map(|(k, _)| k.clone()).collect()
    }

    pub fn state(&self, key: &AgentKey) -> Option<AgentState> {
        self.states.lock().unwrap().get(key).cloned()
    }

    /// Model requests streaming now, and held by the pause.
    pub fn requests(&self) -> (usize, usize) {
        (self.gate.active(), self.gate.waiting())
    }
}

struct Live {
    commands: mpsc::UnboundedSender<Command>,
}

struct Project {
    file: ProjectFile,
    allow: AllowSet,
    live: BTreeMap<String, Live>,
    /// Pending wake-ups per agent.
    subs: BTreeMap<String, Vec<notify::Sub>>,
    /// Times each agent was woken (messages, owner input, wake-ups).
    wakes: BTreeMap<String, u64>,
    /// When each agent's current or last turn started.
    turn_start: BTreeMap<String, std::time::Instant>,
    /// Each agent's last turn end and reply.
    last_end: BTreeMap<String, (std::time::Instant, String)>,
    /// Last message time per (recipient, sender).
    last_msg: BTreeMap<(String, String), std::time::Instant>,
}

struct Engine {
    store: Store,
    factory: ConfigFactory,
    provider: Arc<dyn Provider>,
    gate: GateControl,
    events: mpsc::UnboundedSender<EngineEvent>,
    handle: EngineHandle,
    projects: BTreeMap<String, Project>,
    primaries_started: usize,
    next_sub: u32,
    /// Wake-up notices to send after the current request (after the messages they follow).
    pending_wake: Vec<(AgentKey, String)>,
    stopping: bool,
    /// `StopAll` has been sent to the cores.
    stop_sent: bool,
}

/// Start the engine: restore saved projects (paused) and run the actor.
pub fn start(provider: Arc<dyn Provider>, factory: ConfigFactory, store: Store) -> (EngineHandle, mpsc::UnboundedReceiver<EngineEvent>) {
    let (gated, gate) = Gate::new(provider, true);
    let (tx, rx) = mpsc::unbounded_channel();
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();
    let handle = EngineHandle { tx, gate: gate.clone(), states: Default::default() };
    let mut e = Engine {
        store,
        factory,
        provider: Arc::new(gated),
        gate,
        events: ev_tx,
        handle: handle.clone(),
        projects: BTreeMap::new(),
        primaries_started: 0,
        next_sub: 1,
        pending_wake: vec![],
        stopping: false,
        stop_sent: false,
    };
    e.restore();
    let _ = e.events.send(EngineEvent::Paused(true));
    tokio::spawn(e.run(rx));
    (handle, ev_rx)
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

impl Engine {
    async fn run(mut self, mut rx: mpsc::UnboundedReceiver<Req>) {
        while let Some(req) = rx.recv().await {
            self.handle_req(req);
            for (k, t) in std::mem::take(&mut self.pending_wake) {
                self.deliver(&k, UserSource::Notice, t, true);
            }
            if self.stopping && self.stop_sent && self.projects.values().all(|p| p.live.is_empty()) {
                let _ = self.events.send(EngineEvent::Stopped);
                self.stopping = false;
            }
        }
    }

    fn handle_req(&mut self, req: Req) {
        match req {
            Req::CreateProject { name, root, task, model, effort, reply } => {
                let _ = reply.send(self.create_project(name, root, task, model, effort));
            }
            Req::Spawn { project, name, task, folder, model, effort, reply } => {
                let _ = reply.send(self.spawn_worker(&project, name, task, folder, model, effort));
            }
            Req::Dismiss { project, name, reply } => {
                let _ = reply.send(self.dismiss(&project, &name));
            }
            Req::Message { from, to, text, reply } => {
                let _ = reply.send(self.message(&from, to, &text));
            }
            Req::List { project, reply } => {
                let _ = reply.send(self.list(&project));
            }
            Req::StartSession { folder, resume, reply } => {
                let _ = reply.send(self.start_session(folder, resume));
            }
            Req::CloseSession { name } => {
                if let Some(p) = self.projects.get_mut(SESSIONS) {
                    p.file.agents.retain(|a| a.name != name);
                    if let Some(l) = p.live.get(&name) {
                        let _ = l.commands.send(Command::Shutdown);
                    }
                }
                self.changed();
            }
            Req::Rename { project, name, reply } => {
                let _ = reply.send(self.rename(&project, name));
            }
            Req::Delete { project, reply } => {
                let _ = reply.send(self.delete(&project));
            }
            Req::OwnerInput { key, text, images } => self.owner_input(&key, text, images),
            Req::Core { key, cmd } => self.send(&key, cmd),
            Req::SetPaused(p) => {
                self.gate.set_paused(p);
                let _ = self.events.send(EngineEvent::Paused(p));
            }
            Req::Shutdown => self.shutdown(),
            Req::StopAll => {
                for p in self.projects.values() {
                    for l in p.live.values() {
                        let _ = l.commands.send(Command::Shutdown);
                    }
                }
                // Exit digests need the model.
                self.gate.set_paused(false);
                self.stop_sent = true;
            }
            Req::Started { key, path } => {
                if let Some(p) = self.projects.get_mut(&key.project) {
                    if let Some(a) = p.file.agents.iter_mut().find(|a| a.name == key.agent && !a.dismissed) {
                        if a.session.as_ref() != Some(&path) {
                            a.session = Some(path);
                            if key.project != SESSIONS {
                                let _ = self.store.save_project(&p.file);
                            }
                        }
                    }
                }
            }
            Req::TurnEnded { key, last } => {
                if let Some(p) = self.projects.get_mut(&key.project) {
                    p.last_end.insert(key.agent.clone(), (std::time::Instant::now(), last.clone()));
                }
                self.turn_ended(&key, last)
            }
            Req::TurnStarted { key } => {
                if let Some(p) = self.projects.get_mut(&key.project) {
                    p.turn_start.insert(key.agent.clone(), std::time::Instant::now());
                }
            }
            Req::Notify { key, args, reply } => {
                let r = self.notify(&key, &args);
                let _ = reply.send(r);
                self.changed();
            }
            Req::Timer { key, id } => self.timer_due(&key, id),
            Req::Ended { key } => {
                if let Some(p) = self.projects.get_mut(&key.project) {
                    p.live.remove(&key.agent);
                    if key.project != SESSIONS && save_dismissed_usage(&mut p.file, Some(&key.agent)) {
                        let _ = self.store.save_project(&p.file);
                        self.changed();
                    }
                }
                self.handle.states.lock().unwrap().remove(&key);
            }
        }
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            projects: self
                .projects
                .values()
                .map(|p| ProjectView {
                    id: p.file.id.clone(),
                    name: p.file.name.clone(),
                    root: p.file.root.clone(),
                    agents: p
                        .file
                        .agents
                        .iter()
                        .map(|a| AgentView {
                            name: a.name.clone(),
                            role: a.role,
                            task: a.task.clone(),
                            dismissed: a.dismissed,
                            folder: a.folder.clone(),
                            model: a.model.clone(),
                            effort: a.effort.clone(),
                            session: a.session.clone(),
                            notify: p.subs.get(&a.name).map(|v| v.iter().map(|s| s.label()).collect()).unwrap_or_default(),
                            usage: a.usage.clone(),
                        })
                        .collect(),
                })
                .collect(),
        }
    }

    fn changed(&self) {
        let _ = self.events.send(EngineEvent::Changed(self.snapshot()));
    }

    fn restore(&mut self) {
        let sessions = ProjectFile { id: SESSIONS.into(), name: "Sessions".into(), root: PathBuf::new(), created: now(), agents: vec![] };
        self.projects.insert(SESSIONS.into(), Project { file: sessions, allow: Default::default(), live: BTreeMap::new(), subs: BTreeMap::new(), wakes: BTreeMap::new(), turn_start: BTreeMap::new(), last_end: BTreeMap::new(), last_msg: BTreeMap::new() });
        for mut file in self.store.load_projects().into_iter().filter(|f| f.id != SESSIONS) {
            if save_dismissed_usage(&mut file, None) {
                let _ = self.store.save_project(&file);
            }
            let id = file.id.clone();
            let agents: Vec<AgentRecord> = file.agents.iter().filter(|a| !a.dismissed).cloned().collect();
            self.projects.insert(id.clone(), Project { file, allow: Default::default(), live: BTreeMap::new(), subs: BTreeMap::new(), wakes: BTreeMap::new(), turn_start: BTreeMap::new(), last_end: BTreeMap::new(), last_msg: BTreeMap::new() });
            // Primary first: it is the one that may run memory catch-up.
            let mut agents = agents;
            agents.sort_by_key(|a| a.role != Role::Primary);
            // Agents come back idle: the owner decides what continues.
            for a in agents {
                let resume = a.session.clone().filter(|p| p.exists());
                self.start_core(&id, &a.name, a.role, resume, None);
            }
        }
        self.changed();
    }

    fn create_project(&mut self, name: String, root: PathBuf, task: String, model: Option<String>, effort: Option<String>) -> Result<String, String> {
        let name = name.trim().to_string();
        if name.is_empty() {
            return Err("a project needs a name".into());
        }
        if task.trim().is_empty() {
            return Err("a project needs a first task for its primary agent".into());
        }
        let model = match model.map(|m| m.trim().to_string()).filter(|m| !m.is_empty()) {
            None => None,
            Some(m) => Some(resolve_model(&m)?),
        };
        let effort = match effort.map(|e| e.trim().to_lowercase()).filter(|e| !e.is_empty()) {
            None => None,
            Some(e) => Some(check_effort(&e, model.as_deref())?),
        };
        std::fs::create_dir_all(&root).map_err(|e| format!("{}: {e}", root.display()))?;
        let root = std::fs::canonicalize(&root).map(plain_path).unwrap_or(root);
        let id = store::project_id(&name);
        let file = ProjectFile {
            id: id.clone(),
            name,
            root: root.clone(),
            created: now(),
            agents: vec![AgentRecord { name: PRIMARY.into(), role: Role::Primary, task: task.clone(), session: None, created: now(), dismissed: false, folder: None, model, effort, usage: None }],
        };
        self.store.save_project(&file).map_err(|e| e.to_string())?;
        if let Some(base) = root.parent() {
            let mut w = self.store.load_workspace();
            w.last_base = Some(base.to_path_buf());
            let _ = self.store.save_workspace(&w);
        }
        self.projects.insert(id.clone(), Project { file, allow: Default::default(), live: BTreeMap::new(), subs: BTreeMap::new(), wakes: BTreeMap::new(), turn_start: BTreeMap::new(), last_end: BTreeMap::new(), last_msg: BTreeMap::new() });
        self.start_core(&id, PRIMARY, Role::Primary, None, Some(task));
        self.changed();
        Ok(id)
    }

    fn spawn_worker(&mut self, project: &str, name: String, task: String, folder: Option<String>, model: Option<String>, effort: Option<String>) -> Result<String, String> {
        let p = self.projects.get_mut(project).ok_or("no such project")?;
        // A folder relative to the project root; it must exist (create the worktree first).
        let folder = match folder.map(|f| f.trim().to_string()).filter(|f| !f.is_empty()) {
            None => None,
            Some(f) => {
                let path = PathBuf::from(&f);
                let path = if path.is_absolute() { path } else { p.file.root.join(path) };
                if !path.is_dir() {
                    return Err(format!("folder {} does not exist: create it (e.g. the git worktree) before spawning", path.display()));
                }
                Some(std::fs::canonicalize(&path).map(plain_path).unwrap_or(path))
            }
        };
        let model = match model.map(|m| m.trim().to_string()).filter(|m| !m.is_empty()) {
            None => None,
            Some(m) => Some(resolve_model(&m)?),
        };
        let effort = match effort.map(|e| e.trim().to_lowercase()).filter(|e| !e.is_empty()) {
            None => None,
            Some(e) => Some(check_effort(&e, model.as_deref())?),
        };
        if !store::valid_agent_name(&name) {
            return Err(format!("invalid name `{name}`: use 1-32 lowercase letters, digits and '-', starting with a letter"));
        }
        if p.file.agents.iter().any(|a| a.name == name) {
            return Err(format!("the name `{name}` is already used in this project (names are not reused): pick another"));
        }
        if task.trim().is_empty() {
            return Err("`task` is required".into());
        }
        let detail = [folder.as_ref().map(|f| format!("in {}", f.display())), model.as_ref().map(|m| format!("on {m}")), effort.as_ref().map(|e| format!("effort {e}"))].into_iter().flatten().collect::<Vec<_>>().join(", ");
        p.file.agents.push(AgentRecord { name: name.clone(), role: Role::Worker, task: task.clone(), session: None, created: now(), dismissed: false, folder, model, effort, usage: None });
        self.store.save_project(&p.file).map_err(|e| e.to_string())?;
        self.start_core(project, &name, Role::Worker, None, Some(task));
        self.changed();
        let detail = if detail.is_empty() { String::new() } else { format!(" ({detail})") };
        Ok(format!("spawned `{name}`{detail}; it starts on its task now and will report with a message"))
    }

    fn dismiss(&mut self, project: &str, name: &str) -> Result<String, String> {
        if name == PRIMARY {
            return Err("the primary agent cannot be dismissed".into());
        }
        let p = self.projects.get_mut(project).ok_or("no such project")?;
        let a = p.file.agents.iter_mut().find(|a| a.name == name && !a.dismissed).ok_or_else(|| format!("no active agent `{name}`"))?;
        a.dismissed = true;
        // A running core finishes its current step, then stops and saves its totals (Req::Ended).
        let running = p.live.contains_key(name);
        match p.live.get(name) {
            Some(l) => {
                let _ = l.commands.send(Command::Finish("dismissed: stopping after the current step".into()));
            }
            None => {
                save_dismissed_usage(&mut p.file, Some(name));
            }
        }
        self.store.save_project(&p.file).map_err(|e| e.to_string())?;
        // Wake-ups waiting for it stop waiting.
        for subs in p.subs.values_mut() {
            for s in subs.iter_mut() {
                match &mut s.kind {
                    notify::Kind::Idle { agents, .. } | notify::Kind::Reports { agents, .. } => agents.retain(|a| a != name),
                    _ => {}
                }
            }
            subs.retain(|s| !matches!(&s.kind, notify::Kind::Idle { agents, .. } | notify::Kind::Reports { agents, .. } if agents.is_empty()));
        }
        p.subs.remove(name);
        self.changed();
        Ok(if running { format!("dismissed `{name}`; it finishes its current step, then stops") } else { format!("dismissed `{name}`") })
    }

    /// A standalone session (new, or resumed from its log) in `folder`.
    fn start_session(&mut self, folder: PathBuf, resume: Option<PathBuf>) -> Result<String, String> {
        if !folder.is_dir() {
            return Err(format!("{} is not a folder", folder.display()));
        }
        let p = self.projects.get_mut(SESSIONS).ok_or("no sessions group")?;
        // An already running session is not started twice.
        if let Some(r) = &resume {
            if let Some(a) = p.file.agents.iter().find(|a| a.session.as_ref() == Some(r)) {
                return Ok(a.name.clone());
            }
        }
        let n = (1..).map(|i| format!("s{i}")).find(|n| !p.file.agents.iter().any(|a| &a.name == n)).unwrap();
        p.file.agents.push(AgentRecord { name: n.clone(), role: Role::Solo, task: String::new(), session: resume.clone(), created: now(), dismissed: false, folder: Some(folder), model: None, effort: None, usage: None });
        self.start_core(SESSIONS, &n, Role::Solo, resume, None);
        self.changed();
        Ok(n)
    }

    fn rename(&mut self, project: &str, name: String) -> Result<String, String> {
        if project == SESSIONS {
            return Err("Sessions is not a project".into());
        }
        let name = name.trim().to_string();
        if name.is_empty() {
            return Err("a project needs a name".into());
        }
        let p = self.projects.get_mut(project).ok_or("no such project")?;
        p.file.name = name.clone();
        self.store.save_project(&p.file).map_err(|e| e.to_string())?;
        self.changed();
        Ok(name)
    }

    /// Remove a project from deeplake: its agents stop; its folder and session logs stay.
    fn delete(&mut self, project: &str) -> Result<String, String> {
        if project == SESSIONS {
            return Err("Sessions is not a project".into());
        }
        let p = self.projects.remove(project).ok_or("no such project")?;
        for l in p.live.values() {
            let _ = l.commands.send(Command::Shutdown);
        }
        self.store.delete_project(project).map_err(|e| e.to_string())?;
        self.changed();
        Ok(p.file.name)
    }

    fn active_names(&self, project: &str) -> Vec<String> {
        self.projects.get(project).map(|p| p.file.agents.iter().filter(|a| !a.dismissed).map(|a| a.name.clone()).collect()).unwrap_or_default()
    }

    fn message(&mut self, from: &AgentKey, to: Vec<String>, text: &str) -> Result<String, String> {
        let names = self.active_names(&from.project);
        let to: Vec<String> = if to.iter().any(|t| t == "all") {
            names.iter().filter(|n| **n != from.agent).cloned().collect()
        } else {
            let mut v = vec![];
            for t in to {
                if t == from.agent {
                    return Err("you cannot message yourself".into());
                }
                if !names.contains(&t) {
                    return Err(format!("no active agent `{t}`; agents: {}", names.join(", ")));
                }
                if !v.contains(&t) {
                    v.push(t);
                }
            }
            v
        };
        if to.is_empty() {
            return Err("no other agents in this project".into());
        }
        let body = format!("[deeplake message from {} to {}]\n{text}", from.agent, to.join(", "));
        let mut changed = false;
        for t in &to {
            let key = AgentKey::new(&from.project, t);
            if let Some(p) = self.projects.get_mut(&from.project) {
                p.last_msg.insert((t.clone(), from.agent.clone()), std::time::Instant::now());
            }
            // Held for a `reports` wake-up: delivered now, wakes when the set is complete.
            let held = self.hold_report(&key, &from.agent);
            changed |= held;
            self.deliver(&key, UserSource::Peer, body.clone(), !held);
        }
        if changed {
            self.changed();
        }
        Ok(format!("delivered to {}", to.join(", ")))
    }

    fn list(&self, project: &str) -> Result<String, String> {
        let p = self.projects.get(project).ok_or("no such project")?;
        let states = self.handle.states.lock().unwrap();
        let mut out = format!("Project \"{}\" ({})\n", p.file.name, p.file.root.display());
        for a in p.file.agents.iter().filter(|a| !a.dismissed) {
            let st = states.get(&AgentKey::new(project, &a.name)).map(state_label).unwrap_or("stopped");
            let role = if a.role == Role::Primary { "primary" } else { "agent" };
            let mut extra = String::new();
            if let Some(m) = &a.model {
                extra.push_str(&format!(", {m}"));
            }
            if let Some(e) = &a.effort {
                extra.push_str(&format!(", effort {e}"));
            }
            if let Some(f) = &a.folder {
                extra.push_str(&format!(", in {}", f.display()));
            }
            out.push_str(&format!("- {} ({role}, {st}{extra}): {}\n", a.name, one_line(&a.task, 160)));
        }
        for (owner, subs) in &p.subs {
            for s in subs {
                out.push_str(&format!("  wake-up for {owner}: {}\n", s.label()));
            }
        }
        let gone: Vec<&str> = p.file.agents.iter().filter(|a| a.dismissed).map(|a| a.name.as_str()).collect();
        if !gone.is_empty() {
            out.push_str(&format!("Dismissed: {}\n", gone.join(", ")));
        }
        Ok(out)
    }

    fn owner_input(&mut self, key: &AgentKey, text: String, images: Vec<String>) {
        let notice = format!("{} The owner told {}: \"{}\"", dl_core::log::NOTICE, key.agent, one_line(&text, 2000));
        // Standalone sessions are not a team: nothing is relayed.
        for n in self.active_names(&key.project).into_iter().filter(|_| key.project != SESSIONS) {
            if n != key.agent {
                self.send(&AgentKey::new(&key.project, &n), Command::Deliver { source: UserSource::Notice, text: notice.clone(), wake: false });
            }
        }
        let cmd = if images.is_empty() { Command::Submit(text) } else { Command::SubmitWithImages(text, images) };
        if let Some(p) = self.projects.get_mut(&key.project) {
            *p.wakes.entry(key.agent.clone()).or_default() += 1;
        }
        self.send(key, cmd);
    }

    /// Deliver to an agent; waking deliveries are counted (timers skip after a wake).
    fn deliver(&mut self, key: &AgentKey, source: UserSource, text: String, wake: bool) {
        if wake {
            if let Some(p) = self.projects.get_mut(&key.project) {
                *p.wakes.entry(key.agent.clone()).or_default() += 1;
            }
        }
        self.send(key, Command::Deliver { source, text, wake });
    }

    fn wakes(&self, key: &AgentKey) -> u64 {
        self.projects.get(&key.project).and_then(|p| p.wakes.get(&key.agent)).copied().unwrap_or(0)
    }

    /// A message from `from` to `key` completes part of a `reports` wake-up. Fires it when complete.
    fn hold_report(&mut self, key: &AgentKey, from: &str) -> bool {
        let Some(subs) = self.projects.get_mut(&key.project).and_then(|p| p.subs.get_mut(&key.agent)) else { return false };
        let Some(i) = subs.iter().position(|s| matches!(&s.kind, notify::Kind::Reports { agents, got } if agents.iter().any(|a| a == from) && !got.iter().any(|g| g == from)))
        else {
            return false;
        };
        let complete = match &mut subs[i].kind {
            notify::Kind::Reports { agents, got } => {
                got.push(from.to_string());
                got.len() == agents.len()
            }
            _ => false,
        };
        if complete {
            let sub = subs.remove(i);
            let names = match &sub.kind {
                notify::Kind::Reports { agents, .. } => agents.join(", "),
                _ => String::new(),
            };
            let key = key.clone();
            // After the message itself, so the notice comes last.
            let text = format!("{} Wake-up #{}: all reports are in ({names}); they are in the messages above.{}", dl_core::log::NOTICE, sub.id, note(&sub.note));
            self.pending_wake.push((key, text));
        }
        true
    }

    fn notify(&mut self, key: &AgentKey, a: &serde_json::Value) -> Result<String, String> {
        let names = self.active_names(&key.project);
        let wakes = self.wakes(key);
        let states = self.handle.states.lock().unwrap().clone();
        let p = self.projects.get_mut(&key.project).ok_or("no such project")?;
        // What already happened during the caller's current turn counts (a fast agent may finish
        // between the caller's `message` and this call).
        let since = p.turn_start.get(&key.agent).copied();
        let ended: Vec<(String, String)> = p
            .last_end
            .iter()
            .filter(|(n, (t, _))| since.is_some_and(|s| *t > s) && states.get(&AgentKey::new(&key.project, n)) == Some(&AgentState::Idle))
            .map(|(n, (_, l))| (n.clone(), l.clone()))
            .collect();
        let reported: Vec<String> = p
            .last_msg
            .iter()
            .filter(|((to, _), t)| *to == key.agent && since.is_some_and(|s| **t > s))
            .map(|((_, from), _)| from.clone())
            .collect();
        let subs = p.subs.entry(key.agent.clone()).or_default();
        let action = a["action"].as_str().unwrap_or("");
        let note_text = a["note"].as_str().unwrap_or("").trim().to_string();
        let agents = || -> Result<Vec<String>, String> {
            let v: Vec<String> = a["agents"].as_array().map(|x| x.iter().filter_map(|v| v.as_str().map(|s| s.trim().to_string())).collect()).unwrap_or_default();
            if v.is_empty() {
                return Err("`agents` is required".into());
            }
            for n in &v {
                if !names.contains(n) || *n == key.agent {
                    return Err(format!("no other active agent `{n}`; agents: {}", names.join(", ")));
                }
            }
            Ok(v)
        };
        match action {
            "list" => Ok(if subs.is_empty() { "no pending wake-ups".into() } else { subs.iter().map(|s| format!("{}{}", s.label(), note(&s.note))).collect::<Vec<_>>().join("\n") }),
            "cancel" => {
                let id = a["id"].as_u64().ok_or("`id` is required")? as u32;
                let n = subs.len();
                subs.retain(|s| s.id != id);
                if subs.len() < n { Ok(format!("cancelled #{id}")) } else { Err(format!("no pending wake-up #{id}")) }
            }
            "idle" | "reports" | "timer" => {
                if subs.len() >= notify::MAX_PENDING {
                    return Err(format!("at most {} pending wake-ups; cancel one first", notify::MAX_PENDING));
                }
                let kind = match action {
                    "idle" => {
                        let ag = agents()?;
                        let done = ended.iter().filter(|(n, _)| ag.contains(n)).cloned().collect();
                        notify::Kind::Idle { agents: ag, all: a["all"].as_bool().unwrap_or(true), done }
                    }
                    "reports" => {
                        let ag = agents()?;
                        let got = reported.iter().filter(|n| ag.contains(n)).cloned().collect();
                        notify::Kind::Reports { agents: ag, got }
                    }
                    _ => {
                        let m = notify::minutes(&a["minutes"])?;
                        notify::Kind::Timer { at: notify::deadline(m), minutes: m, skip_if_woken: a["skip_if_woken"].as_bool().unwrap_or(true) }
                    }
                };
                let id = self.next_sub;
                self.next_sub += 1;
                if let notify::Kind::Timer { minutes, .. } = &kind {
                    let (tx, k, m) = (self.handle.tx.clone(), key.clone(), *minutes);
                    tokio::spawn(async move {
                        tokio::time::sleep(notify::minute() * m as u32).await;
                        let _ = tx.send(Req::Timer { key: k, id });
                    });
                }
                let sub = notify::Sub { id, kind, note: note_text, wakes_at_start: wakes };
                let label = sub.label();
                let complete = match &sub.kind {
                    notify::Kind::Idle { agents, all, done } => !done.is_empty() && (!*all || done.len() == agents.len()),
                    notify::Kind::Reports { agents, got } => got.len() == agents.len(),
                    _ => false,
                };
                if complete {
                    return Ok(format!("#{id}: already done during this turn (see the messages and notices you have); nothing to wait for"));
                }
                subs.push(sub);
                Ok(format!("set {label}. End your turn now; you will be woken."))
            }
            other => Err(format!("unknown action `{other}`: use idle, reports, timer, list or cancel")),
        }
    }

    fn turn_ended(&mut self, key: &AgentKey, last: String) {
        let Some(p) = self.projects.get_mut(&key.project) else { return };
        let mut fired = vec![];
        for (owner, subs) in p.subs.iter_mut() {
            let mut i = 0;
            while i < subs.len() {
                let complete = match &mut subs[i].kind {
                    notify::Kind::Idle { agents, all, done } if agents.iter().any(|a| *a == key.agent) && !done.iter().any(|(d, _)| *d == key.agent) => {
                        done.push((key.agent.clone(), last.clone()));
                        !*all || done.len() == agents.len()
                    }
                    _ => false,
                };
                if complete {
                    let sub = subs.remove(i);
                    if let notify::Kind::Idle { done, .. } = &sub.kind {
                        let mut text = format!("{} Wake-up #{}: {} finished {}.{}", dl_core::log::NOTICE, sub.id, done.iter().map(|(d, _)| d.as_str()).collect::<Vec<_>>().join(", "), if done.len() == 1 { "its turn" } else { "their turns" }, note(&sub.note));
                        for (d, t) in done {
                            text.push_str(&format!("\n--- last reply of {d} ---\n{}", notify::excerpt(t)));
                        }
                        fired.push((AgentKey::new(&key.project, owner), text));
                    }
                } else {
                    i += 1;
                }
            }
        }
        for (k, t) in fired {
            self.deliver(&k, UserSource::Notice, t, true);
        }
        self.changed();
    }

    fn timer_due(&mut self, key: &AgentKey, id: u32) {
        let wakes = self.wakes(key);
        let Some(subs) = self.projects.get_mut(&key.project).and_then(|p| p.subs.get_mut(&key.agent)) else { return };
        let Some(i) = subs.iter().position(|s| s.id == id) else { return };
        let sub = subs.remove(i);
        if let notify::Kind::Timer { minutes, skip_if_woken, .. } = sub.kind {
            if !(skip_if_woken && wakes > sub.wakes_at_start) {
                let text = format!("{} Wake-up #{id}: your {minutes}-minute timer.{}", dl_core::log::NOTICE, note(&sub.note));
                self.deliver(key, UserSource::Notice, text, true);
            }
        }
        self.changed();
    }

    fn send(&self, key: &AgentKey, cmd: Command) {
        if let Some(l) = self.projects.get(&key.project).and_then(|p| p.live.get(&key.agent)) {
            let _ = l.commands.send(cmd);
        }
    }

    fn shutdown(&mut self) {
        self.stopping = true;
        self.gate.set_paused(true);
        let _ = self.events.send(EngineEvent::Paused(true));
        let (handle, gate) = (self.handle.clone(), self.gate.clone());
        // Wait for running steps (requests and their tools) to finish, then stop every core and
        // open the gate so exit digests can run.
        tokio::spawn(async move {
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(600);
            loop {
                let working = handle.states.lock().unwrap().values().any(|s| !matches!(s, AgentState::Idle | AgentState::Waiting | AgentState::Digesting));
                if (!working && gate.active() == 0) || tokio::time::Instant::now() > deadline {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
            let _ = handle.tx.send(Req::StopAll);
        });
    }

    /// Spawn a core and its forwarder. `task`: first message for a new agent.
    fn start_core(&mut self, project: &str, name: &str, role: Role, resume: Option<PathBuf>, task: Option<String>) {
        let Some(p) = self.projects.get(project) else { return };
        let rec = p.file.agents.iter().find(|a| a.name == name && !a.dismissed);
        let spec = AgentSpec {
            project: project.into(),
            project_name: p.file.name.clone(),
            root: p.file.root.clone(),
            name: name.into(),
            role,
            resume,
            first_primary: role != Role::Worker && self.primaries_started == 0,
            folder: rec.and_then(|a| a.folder.clone()).filter(|f| f.is_dir()).unwrap_or_else(|| p.file.root.clone()),
            model: rec.and_then(|a| a.model.clone()),
            effort: rec.and_then(|a| a.effort.clone()),
        };
        if role != Role::Worker {
            self.primaries_started += 1;
        }
        let key = AgentKey::new(project, name);
        let mut cfg = (self.factory)(&spec);
        let (approvals, approvals_rx) = Approvals::new();
        // A session's "always" is its own; in a project it can be shared by the team.
        let allow = if role == Role::Solo { AllowSet::default() } else { p.allow.clone() };
        let approvals = approvals.with_project(allow, None);
        // Primaries and sessions ask the owner; workers ask their primary.
        let (approvals, questions_rx) = if role == Role::Worker {
            (approvals, None)
        } else {
            let (a, rx) = approvals.with_questions();
            (a, Some(rx))
        };
        cfg.approvals = Some(approvals);
        if role != Role::Solo {
            cfg.pool = Some(Arc::new(team::TeamPort { engine: self.handle.clone(), key: key.clone(), role }));
            cfg.subagent = None;
        }
        cfg.cwd = spec.folder.clone();
        if let Some(m) = &spec.model {
            cfg.model = m.clone();
        }
        if spec.effort.is_some() {
            cfg.effort = spec.effort.clone();
        }
        cfg.resume = spec.resume.clone();
        let mut prompt = team::role_prompt(role, name, &spec.project_name, &spec.root);
        if spec.folder != spec.root && role != Role::Solo {
            prompt.push_str(&format!(" Your working folder is {}: your shell starts there and relative paths resolve there.", spec.folder.display()));
        }
        if !prompt.is_empty() {
            cfg.role_prompt = Some(cfg.role_prompt.unwrap_or_default() + &prompt);
        }
        if role == Role::Solo {
            cfg.metadata.insert("role".into(), serde_json::json!("session"));
        } else {
            cfg.metadata.insert("project".into(), serde_json::json!(project));
            cfg.metadata.insert("project_name".into(), serde_json::json!(spec.project_name));
            cfg.metadata.insert("agent_name".into(), serde_json::json!(name));
            cfg.metadata.insert("role".into(), serde_json::json!(if role == Role::Primary { "primary" } else { "worker" }));
        }
        let core = dl_core::spawn(self.provider.clone(), cfg);
        if let Some(t) = task {
            let _ = core.commands.send(Command::Submit(t));
        }
        self.handle.states.lock().unwrap().insert(key.clone(), AgentState::Idle);
        let live = Live { commands: core.commands.clone() };
        if let Some(p) = self.projects.get_mut(project) {
            p.live.insert(name.into(), live);
        }
        tokio::spawn(forward(key, core, approvals_rx, questions_rx, self.events.clone(), self.handle.clone()));
    }
}

/// Tag a core's events and approval requests with its key.
async fn forward(
    key: AgentKey,
    mut core: dl_core::CoreHandle,
    mut approvals: mpsc::UnboundedReceiver<ApprovalRequest>,
    questions: Option<mpsc::UnboundedReceiver<dl_core::ask::QuestionRequest>>,
    events: mpsc::UnboundedSender<EngineEvent>,
    engine: EngineHandle,
) {
    let mut approvals_open = true;
    let mut questions_open = questions.is_some();
    let (_qtx, idle_q) = mpsc::unbounded_channel();
    let mut questions = questions.unwrap_or(idle_q);
    let (mut text, mut last, mut busy) = (String::new(), String::new(), false);
    loop {
        tokio::select! {
            ev = core.events.recv() => match ev {
                Some(ev) => {
                    match &ev {
                        Event::TextDelta(d) => text.push_str(d),
                        Event::AssistantDone { .. } => {
                            if !text.trim().is_empty() {
                                last = std::mem::take(&mut text);
                            }
                            text.clear();
                        }
                        Event::State(s) => {
                            engine.states.lock().unwrap().insert(key.clone(), s.clone());
                            match s {
                                AgentState::Idle if busy => {
                                    busy = false;
                                    let _ = engine.tx.send(Req::TurnEnded { key: key.clone(), last: std::mem::take(&mut last) });
                                }
                                AgentState::Idle => {}
                                _ if !busy => {
                                    busy = true;
                                    let _ = engine.tx.send(Req::TurnStarted { key: key.clone() });
                                }
                                _ => {}
                            }
                        }
                        Event::SessionStarted { path: Some(p), .. } => {
                            let _ = engine.tx.send(Req::Started { key: key.clone(), path: p.clone() });
                        }
                        _ => {}
                    }
                    let _ = events.send(EngineEvent::Core(key.clone(), ev));
                }
                None => break,
            },
            r = approvals.recv(), if approvals_open => match r {
                Some(r) => { let _ = events.send(EngineEvent::Approval(key.clone(), r)); }
                None => approvals_open = false,
            },
            q = questions.recv(), if questions_open => match q {
                Some(q) => { let _ = events.send(EngineEvent::Question(key.clone(), q)); }
                None => questions_open = false,
            },
        }
    }
    let _ = (&mut core.task).await;
    let _ = engine.tx.send(Req::Ended { key });
}

/// Saves totals for dismissed agents that have none yet (only `name` when given). True if any changed.
fn save_dismissed_usage(file: &mut ProjectFile, name: Option<&str>) -> bool {
    let mut changed = false;
    for a in file.agents.iter_mut().filter(|a| a.dismissed && a.usage.is_none() && name.is_none_or(|n| a.name == n)) {
        if let Some(u) = a.session.as_deref().and_then(SavedUsage::from_log) {
            a.usage = Some(u);
            changed = true;
        }
    }
    changed
}

/// Model ids for `team spawn`: a registry id, or `flash` / `pro`.
fn resolve_model(m: &str) -> Result<String, String> {
    let reg = dl_provider::models::registry();
    let id = match m {
        "flash" => "deepseek-flash",
        "pro" => "deepseek-v4-pro",
        other => other,
    };
    match reg.lookup(id) {
        Some(_) => Ok(id.to_string()),
        None => Err(format!("unknown model `{m}`: use flash, pro or one of {}", reg.models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", "))),
    }
}

/// Effort for `team spawn`: a value the model (or, without one, any model) accepts.
fn check_effort(e: &str, model: Option<&str>) -> Result<String, String> {
    let reg = dl_provider::models::registry();
    let ok = match model.and_then(|m| reg.lookup(m)) {
        Some(info) => info.efforts.iter().any(|x| x == e),
        None => reg.models.iter().any(|m| m.efforts.iter().any(|x| x == e)),
    };
    if ok { Ok(e.to_string()) } else { Err(format!("unknown effort `{e}`: use low, high or max")) }
}

fn note(n: &str) -> String {
    if n.is_empty() { String::new() } else { format!(" Your note: {n}") }
}

fn state_label(s: &AgentState) -> &'static str {
    match s {
        AgentState::Idle => "idle",
        AgentState::Waiting => "waiting",
        AgentState::Thinking | AgentState::Responding => "working",
        AgentState::RunningTool(_) => "running a tool",
        AgentState::Compacting => "compacting",
        AgentState::Digesting => "writing its digest",
    }
}

fn one_line(s: &str, max: usize) -> String {
    let t = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.chars().count() > max { t.chars().take(max).collect::<String>() + "…" } else { t }
}

/// Windows: drop the `\\?\` prefix `canonicalize` adds.
fn plain_path(p: PathBuf) -> PathBuf {
    let s = p.display().to_string();
    match s.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC") => PathBuf::from(rest),
        _ => p,
    }
}
