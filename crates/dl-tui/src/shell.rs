//! Project mode: projects → agent pool → agent session, over one engine.

use crate::editor::Editor;
use crate::app::{ACCENT, App, DIM, ERR, OK, SPINNER, WARN, fmt_cost, price_tag};
use crossterm::event::{Event as TermEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use dl_core::AgentState;
use dl_engine::{AgentKey, EngineEvent, EngineHandle, PRIMARY, Role, SESSIONS, Snapshot};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Wrap};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct ShellOpts {
    pub model: String,
    pub provider: String,
    /// Default base folder for new projects.
    pub base_dir: PathBuf,
    pub paths: Option<crate::MemPaths>,
    /// Account balance text, refreshed by the caller.
    pub balance: Option<tokio::sync::watch::Receiver<Option<String>>>,
    /// Folder deeplake was started in: new sessions run there.
    pub launch_dir: PathBuf,
    /// Where session logs are, for the Sessions list.
    pub sessions_dir: Option<PathBuf>,
    /// Open this session at start: (folder, log).
    pub resume: Option<(PathBuf, PathBuf)>,
    /// Configured reasoning effort (None: the model's default).
    pub effort: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Screen {
    Projects,
    /// Standalone sessions: running ones and the history.
    Sessions,
    Pool(String),
    Agent(AgentKey),
}

/// A fixed list of values; `value` is None while the default is chosen.
struct Choice {
    items: Vec<String>,
    sel: usize,
    default: usize,
}

impl Choice {
    fn new(items: Vec<String>, default: &str) -> Self {
        let mut items = items;
        let d = match items.iter().position(|i| i == default) {
            Some(d) => d,
            None => {
                items.insert(0, default.to_string());
                0
            }
        };
        Self { items, sel: d, default: d }
    }

    fn step(&mut self, back: bool) {
        let n = self.items.len();
        self.sel = if back { (self.sel + n - 1) % n } else { (self.sel + 1) % n };
    }

    fn value(&self) -> Option<String> {
        (self.sel != self.default).then(|| self.items[self.sel].clone())
    }
}

const F_NAME: usize = 0;
const F_FOLDER: usize = 1;
const F_MODEL: usize = 2;
const F_EFFORT: usize = 3;
const F_TASK: usize = 4;
const FIELDS: usize = 5;

struct Form {
    name: Editor,
    folder: Editor,
    folder_edited: bool,
    model: Choice,
    effort: Choice,
    task: Editor,
    field: usize,
    error: Option<String>,
    busy: bool,
}

enum Quit {
    No,
    /// Agents are working or waiting for approval: ask first.
    Confirm,
    Stopping(Instant),
}

#[derive(Clone)]
enum SessionRow {
    /// A running session: key, folder, log.
    Running(AgentKey, PathBuf, Option<PathBuf>),
    /// Index into the history.
    Past(usize),
}

pub enum UiMsg {
    Created(Result<String, String>),
    Session(Result<AgentKey, String>),
    Done(Result<String, String>),
}

pub struct Shell {
    engine: EngineHandle,
    opts: ShellOpts,
    /// Projects only; standalone sessions are in `sessions`.
    snapshot: Snapshot,
    sessions: Option<dl_engine::ProjectView>,
    /// Past standalone sessions, loaded when the Sessions screen opens.
    history: Vec<dl_core::sessions::SessionSummary>,
    sel_session: usize,
    views: HashMap<AgentKey, App>,
    pub screen: Screen,
    sel_project: usize,
    sel_agent: usize,
    paused: bool,
    form: Option<Form>,
    /// Renaming a project: (id, new name being typed).
    rename: Option<(String, Editor)>,
    /// Asking before deleting this project.
    confirm_delete: Option<String>,
    /// Deleted projects: late events from their stopping agents are ignored.
    deleted: HashSet<String>,
    quit: Quit,
    /// Agents that finished a turn while not shown.
    unseen: HashSet<AgentKey>,
    flash: Option<(String, Instant)>,
    tick: usize,
    pub picker: Option<ratatui_image::picker::Picker>,
    pub done: bool,
    ui_tx: mpsc::UnboundedSender<UiMsg>,
}

fn slug(name: &str) -> String {
    let mut s = String::new();
    for c in name.trim().chars() {
        if c.is_alphanumeric() || c == '-' || c == '_' {
            s.extend(c.to_lowercase());
        } else if !s.ends_with('-') && !s.is_empty() {
            s.push('-');
        }
    }
    s.trim_end_matches('-').to_string()
}

fn fmt_tokens(n: u64) -> String {
    match n {
        n if n >= 1_000_000 => format!("{:.1}M", n as f64 / 1e6),
        n if n >= 1000 => format!("{:.1}k", n as f64 / 1e3),
        n => n.to_string(),
    }
}

fn state_label(s: &AgentState) -> (&'static str, Color) {
    match s {
        AgentState::Idle => ("idle", DIM),
        AgentState::Waiting => ("waiting", WARN),
        AgentState::Thinking => ("thinking", ACCENT),
        AgentState::Responding => ("writing", ACCENT),
        AgentState::RunningTool(_) => ("running tool", ACCENT),
        AgentState::Compacting => ("compacting", ACCENT),
        AgentState::Digesting => ("digest", ACCENT),
    }
}

fn one_line(s: &str, max: usize) -> String {
    let t = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.chars().count() > max { t.chars().take(max.saturating_sub(1)).collect::<String>() + "…" } else { t }
}

impl Shell {
    pub fn new(engine: EngineHandle, opts: ShellOpts, ui_tx: mpsc::UnboundedSender<UiMsg>) -> Self {
        Self {
            engine,
            opts,
            snapshot: Snapshot::default(),
            sessions: None,
            history: vec![],
            sel_session: 0,
            views: HashMap::new(),
            screen: Screen::Projects,
            sel_project: 0,
            sel_agent: 0,
            paused: true,
            form: None,
            rename: None,
            confirm_delete: None,
            deleted: HashSet::new(),
            quit: Quit::No,
            unseen: HashSet::new(),
            flash: None,
            tick: 0,
            picker: None,
            done: false,
            ui_tx,
        }
    }

    fn view(&mut self, k: &AgentKey) -> &mut App {
        if !self.views.contains_key(k) {
            let mut a = if k.project == SESSIONS {
                App::for_session(self.engine.clone(), k.clone(), self.opts.model.clone(), self.opts.provider.clone())
            } else {
                App::for_agent(self.engine.clone(), k.clone(), self.opts.model.clone(), self.opts.provider.clone())
            };
            a.picker = self.picker.clone();
            a.paths = self.opts.paths.clone();
            self.views.insert(k.clone(), a);
        }
        self.views.get_mut(k).unwrap()
    }

    fn say(&mut self, s: impl Into<String>) {
        self.flash = Some((s.into(), Instant::now()));
    }

    pub fn on_engine(&mut self, ev: EngineEvent) {
        match ev {
            EngineEvent::Core(k, _) | EngineEvent::Approval(k, _) | EngineEvent::Question(k, _) if self.deleted.contains(&k.project) => {}
            EngineEvent::Core(k, ev) => {
                if matches!(ev, dl_core::Event::AssistantDone { .. }) && self.screen != Screen::Agent(k.clone()) {
                    self.unseen.insert(k.clone());
                }
                self.view(&k).on_core(ev);
            }
            EngineEvent::Approval(k, req) => {
                if self.screen != Screen::Agent(k.clone()) {
                    let p = self.project_name(&k.project);
                    self.say(format!("⚠ {} in {p} is waiting for your approval — F9 to go there", k.agent));
                }
                self.view(&k).push_approval(req);
            }
            EngineEvent::Question(k, req) => {
                if self.screen != Screen::Agent(k.clone()) {
                    let p = self.project_name(&k.project);
                    let n = req.questions.len();
                    self.say(format!("? {} in {p} asks you {n} question{} — F9 to go there", k.agent, if n == 1 { "" } else { "s" }));
                }
                self.view(&k).push_question(req);
            }
            EngineEvent::Changed(mut s) => {
                self.sessions = s.projects.iter().position(|p| p.id == SESSIONS).map(|i| s.projects.remove(i));
                self.snapshot = s;
                if let Some(sv) = &self.sessions {
                    let keys: Vec<AgentKey> = sv.agents.iter().map(|a| AgentKey::new(SESSIONS, &a.name)).collect();
                    // Closed sessions leave; their logs stay in the history.
                    self.views.retain(|k, _| k.project != SESSIONS || keys.contains(k));
                    for k in keys {
                        self.view(&k);
                    }
                }
                let ids: HashSet<String> = self.snapshot.projects.iter().map(|p| p.id.clone()).collect();
                self.views.retain(|k, _| k.project == SESSIONS || ids.contains(&k.project) || !self.deleted.contains(&k.project));
                let keys: Vec<AgentKey> = self.snapshot.projects.iter().flat_map(|p| p.agents.iter().map(|a| AgentKey::new(&p.id, &a.name))).collect();
                for k in keys {
                    self.view(&k);
                }
                // Row 0 is Sessions; projects follow.
                self.sel_project = self.sel_project.min(self.snapshot.projects.len());
            }
            EngineEvent::Paused(p) => self.paused = p,
            EngineEvent::Notice(s) => self.say(s),
            EngineEvent::Stopped => self.done = true,
        }
    }

    pub fn on_ui(&mut self, m: UiMsg) {
        match m {
            UiMsg::Created(Ok(id)) => {
                self.form = None;
                self.screen = Screen::Agent(AgentKey::new(&id, PRIMARY));
                if self.paused {
                    self.say("Project created. deeplake is paused: press F10 to start the agents.");
                }
            }
            UiMsg::Created(Err(e)) => {
                if let Some(f) = self.form.as_mut() {
                    f.error = Some(e);
                    f.busy = false;
                }
            }
            UiMsg::Session(Ok(k)) => {
                self.view(&k);
                self.open_agent(k);
            }
            UiMsg::Session(Err(e)) => self.say(format!("error: {e}")),
            UiMsg::Done(r) => match r {
                Ok(m) => self.say(m),
                Err(e) => self.say(format!("error: {e}")),
            },
        }
    }

    pub fn on_tick(&mut self) {
        self.tick += 1;
        for v in self.views.values_mut() {
            v.on_tick();
        }
        if self.flash.as_ref().is_some_and(|(_, t)| t.elapsed().as_secs() > 8) {
            self.flash = None;
        }
    }

    fn project_name(&self, id: &str) -> String {
        if id == SESSIONS {
            return "Sessions".into();
        }
        self.snapshot.projects.iter().find(|p| p.id == id).map(|p| p.name.clone()).unwrap_or_else(|| id.to_string())
    }

    fn current_project(&self) -> Option<String> {
        match &self.screen {
            Screen::Pool(p) => Some(p.clone()),
            Screen::Agent(k) => Some(k.project.clone()),
            Screen::Projects => self.sel_project.checked_sub(1).and_then(|i| self.snapshot.projects.get(i)).map(|p| p.id.clone()),
            Screen::Sessions => Some(SESSIONS.into()),
        }
    }

    /// Open the Sessions screen; reloads the history from disk.
    pub fn open_sessions(&mut self) {
        self.history = match &self.opts.sessions_dir {
            Some(d) => dl_core::sessions::list(d).into_iter().filter(|s| s.is_standalone()).take(200).collect(),
            None => vec![],
        };
        if let Screen::Agent(k) = &self.screen {
            if let Some(i) = self.agents_of(SESSIONS).iter().position(|x| x == k) {
                self.sel_session = i;
            }
        }
        self.sel_project = 0;
        self.screen = Screen::Sessions;
    }

    /// Sessions screen rows: running sessions, then past ones that are not running.
    fn session_rows(&self) -> Vec<SessionRow> {
        let mut rows = vec![];
        let mut running_logs = vec![];
        if let Some(sv) = &self.sessions {
            for a in &sv.agents {
                running_logs.extend(a.session.clone());
                rows.push(SessionRow::Running(AgentKey::new(SESSIONS, &a.name), a.folder.clone().unwrap_or_default(), a.session.clone()));
            }
        }
        for (i, h) in self.history.iter().enumerate() {
            if !running_logs.contains(&h.path) {
                rows.push(SessionRow::Past(i));
            }
        }
        rows
    }

    fn start_session(&mut self, folder: PathBuf, resume: Option<PathBuf>) {
        let (engine, tx) = (self.engine.clone(), self.ui_tx.clone());
        tokio::spawn(async move {
            let _ = tx.send(UiMsg::Session(engine.start_session(folder, resume).await));
        });
    }

    /// Agents of a project in display order: active first, then dismissed.
    fn agents_of(&self, project: &str) -> Vec<AgentKey> {
        let Some(p) = self.snapshot.projects.iter().chain(self.sessions.iter()).find(|p| p.id == project) else { return vec![] };
        let mut v: Vec<&dl_engine::AgentView> = p.agents.iter().collect();
        v.sort_by_key(|a| a.dismissed);
        v.into_iter().map(|a| AgentKey::new(&p.id, &a.name)).collect()
    }

    /// Approvals and question forms waiting for the owner.
    fn pending(&self, k: &AgentKey) -> usize {
        self.views.get(k).map(|v| v.pending_approvals() + v.pending_questions()).unwrap_or(0)
    }

    fn approvals_of(&self, k: &AgentKey) -> usize {
        self.views.get(k).map(|v| v.pending_approvals()).unwrap_or(0)
    }

    /// Status label for agents waiting for the owner: approvals first, then questions.
    fn waiting_label<'a>(&self, keys: impl Iterator<Item = &'a AgentKey>) -> Option<(String, Color)> {
        let (mut a, mut q) = (0, 0);
        for k in keys {
            a += self.approvals_of(k);
            q += self.pending(k) - self.approvals_of(k);
        }
        let plural = |n: usize| if n == 1 { "" } else { "s" };
        match (a, q) {
            (0, 0) => None,
            (0, q) => Some((format!("? {q} question{}", plural(q)), WARN)),
            (a, _) => Some((format!("⚠ {a} approval{}", plural(a)), ERR)),
        }
    }

    fn open_agent(&mut self, k: AgentKey) {
        self.unseen.remove(&k);
        if let Some(i) = self.agents_of(&k.project).iter().position(|x| *x == k) {
            self.sel_agent = i;
        }
        if let Some(i) = self.snapshot.projects.iter().position(|p| p.id == k.project) {
            self.sel_project = i + 1;
        }
        self.screen = Screen::Agent(k);
    }

    fn open_pool(&mut self, project: String) {
        if project == SESSIONS {
            return self.open_sessions();
        }
        if let Some(i) = self.snapshot.projects.iter().position(|p| p.id == project) {
            self.sel_project = i + 1;
        }
        if let Screen::Agent(k) = &self.screen {
            if let Some(i) = self.agents_of(&project).iter().position(|x| x == k) {
                self.sel_agent = i;
            }
        } else {
            self.sel_agent = 0;
        }
        self.screen = Screen::Pool(project);
    }

    fn cycle_agent(&mut self, d: isize) {
        let Some(p) = self.current_project() else { return };
        let agents = self.agents_of(&p);
        if agents.is_empty() {
            return;
        }
        let cur = match &self.screen {
            Screen::Agent(k) => agents.iter().position(|x| x == k).unwrap_or(0) as isize,
            _ => self.sel_agent as isize - d,
        };
        let n = agents.len() as isize;
        let next = agents[((cur + d) % n + n) as usize % agents.len()].clone();
        self.open_agent(next);
    }

    /// The next agent (after the shown one) that waits for an approval.
    fn next_attention(&mut self) {
        let all: Vec<AgentKey> = self.agents_of(SESSIONS).into_iter().chain(self.snapshot.projects.iter().flat_map(|p| self.agents_of(&p.id))).collect();
        let start = match &self.screen {
            Screen::Agent(k) => all.iter().position(|x| x == k).map(|i| i + 1).unwrap_or(0),
            _ => 0,
        };
        let found = (0..all.len()).map(|i| &all[(start + i) % all.len().max(1)]).find(|k| self.pending(k) > 0).cloned();
        match found {
            Some(k) => self.open_agent(k),
            None => self.say("nothing is waiting for you"),
        }
    }

    fn total_pending(&self) -> usize {
        self.views.values().map(|v| v.pending_approvals() + v.pending_questions()).sum()
    }

    fn toggle_pause(&mut self) {
        let p = !self.paused;
        self.engine.set_paused(p);
        self.paused = p;
        self.say(if p { "Paused: running steps finish, nothing new starts. F10 resumes." } else { "Resumed." });
    }

    pub fn request_quit(&mut self) {
        if matches!(self.quit, Quit::Stopping(_)) {
            return;
        }
        let busy = !self.engine.busy().is_empty() || self.total_pending() > 0;
        if busy && matches!(self.quit, Quit::No) {
            self.quit = Quit::Confirm;
        } else {
            self.stop();
        }
    }

    fn stop(&mut self) {
        self.quit = Quit::Stopping(Instant::now());
        self.engine.shutdown();
    }

    fn open_form(&mut self, name: &str) {
        let field = |t: &str| {
            let mut e = Editor::new();
            e.set_text(t);
            e
        };
        let folder = self.opts.base_dir.join(slug(name)).display().to_string();
        let reg = dl_provider::models::registry();
        let model = Choice::new(reg.models.iter().map(|m| m.id.clone()).collect(), &self.opts.model);
        let mut efforts: Vec<String> = vec![];
        for e in reg.models.iter().flat_map(|m| m.efforts.iter()) {
            if !efforts.contains(e) {
                efforts.push(e.clone());
            }
        }
        let default_effort = self.opts.effort.clone().or_else(|| reg.lookup(&self.opts.model).and_then(|m| m.default_effort.clone())).unwrap_or_else(|| "high".into());
        let effort = Choice::new(efforts, &default_effort);
        self.form = Some(Form { name: field(name), folder: field(&folder), folder_edited: false, model, effort, task: Editor::new(), field: if name.is_empty() { F_NAME } else { F_TASK }, error: None, busy: false });
    }

    fn start_rename(&mut self) {
        if let Some(id) = self.current_project() {
            let name = self.project_name(&id);
            let mut e = Editor::new();
            e.set_text(&name);
            self.rename = Some((id, e));
        }
    }

    fn do_rename(&mut self, id: String, name: String) {
        let (engine, tx) = (self.engine.clone(), self.ui_tx.clone());
        tokio::spawn(async move {
            let r = engine.rename_project(&id, &name).await.map(|n| format!("renamed to {n}"));
            let _ = tx.send(UiMsg::Done(r));
        });
    }

    /// Stop a standalone session (only when idle); its log stays in the history.
    fn close_session(&mut self, key: &AgentKey) {
        if self.engine.state(key).is_some_and(|s| s != AgentState::Idle) {
            self.say("the session is busy: Esc in it first, then close");
            return;
        }
        self.engine.close_session(key);
        self.views.remove(key);
        self.unseen.remove(key);
        self.open_sessions();
    }

    fn do_delete(&mut self, id: String) {
        self.deleted.insert(id.clone());
        self.views.retain(|k, _| k.project != id);
        self.unseen.retain(|k| k.project != id);
        self.screen = Screen::Projects;
        self.sel_project = 0;
        let (engine, tx) = (self.engine.clone(), self.ui_tx.clone());
        tokio::spawn(async move {
            let r = engine.delete_project(&id).await.map(|n| format!("deleted project {n} (its folder is kept)"));
            let _ = tx.send(UiMsg::Done(r));
        });
    }

    fn run_shell_cmd(&mut self, cmd: &str) {
        let mut parts = cmd.split_whitespace();
        match parts.next().unwrap_or("") {
            "projects" => self.screen = Screen::Projects,
            "sessions" => self.open_sessions(),
            "new" => self.start_session(self.opts.launch_dir.clone(), None),
            "close" => match &self.screen {
                Screen::Agent(k) if k.project == SESSIONS => {
                    let k = k.clone();
                    self.close_session(&k);
                }
                _ => self.say("/close ends a standalone session (Sessions)"),
            },
            "pool" => {
                if let Some(p) = self.current_project() {
                    self.open_pool(p);
                }
            }
            "pause" => {
                if !self.paused {
                    self.toggle_pause();
                }
            }
            "resume" => {
                if self.paused {
                    self.toggle_pause();
                }
            }
            "project" => match parts.next() {
                Some("new") => {
                    let name: Vec<&str> = parts.collect();
                    self.open_form(&name.join(" "));
                }
                Some("rename") => {
                    let name: Vec<&str> = parts.collect();
                    match self.current_project() {
                        Some(id) if !name.is_empty() => self.do_rename(id, name.join(" ")),
                        Some(_) => self.start_rename(),
                        None => self.say("no project selected"),
                    }
                }
                Some("delete") => self.confirm_delete = self.current_project(),
                _ => self.say("usage: /project new [name] · /project rename [name] · /project delete"),
            },
            "agent" => match (parts.next(), self.current_project()) {
                (Some(n), Some(p)) if self.agents_of(&p).iter().any(|k| k.agent == n) => self.open_agent(AgentKey::new(&p, n)),
                (Some(n), _) => self.say(format!("no agent `{n}` in this project")),
                _ => self.say("usage: /agent <name>"),
            },
            "quit" | "exit" | "q" => self.request_quit(),
            other => self.say(format!("unknown command /{other}")),
        }
    }

    pub fn on_term(&mut self, ev: TermEvent) {
        match ev {
            TermEvent::Key(k) if k.kind != KeyEventKind::Release => self.on_key(k),
            TermEvent::Paste(s) => {
                let one_line = s.trim_end_matches(['\r', '\n']).replace("\r\n", " ").replace(['\r', '\n'], " ");
                if let Some(f) = self.form.as_mut() {
                    match f.field {
                        F_NAME => f.name.insert_str(&one_line),
                        F_FOLDER => {
                            f.folder.insert_str(&one_line);
                            f.folder_edited = true;
                        }
                        F_TASK => f.task.insert_str(&s),
                        _ => {}
                    }
                    if f.field == F_NAME && !f.folder_edited {
                        f.folder.set_text(&self.opts.base_dir.join(slug(&f.name.text())).display().to_string());
                    }
                } else if let Some((_, e)) = self.rename.as_mut() {
                    e.insert_str(&one_line);
                } else if let Screen::Agent(k) = self.screen.clone() {
                    self.view(&k).on_term(TermEvent::Paste(s));
                }
            }
            other => {
                if let Screen::Agent(k) = self.screen.clone() {
                    self.view(&k).on_term(other);
                }
            }
        }
    }

    fn on_key(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        match self.quit {
            Quit::Stopping(_) => {
                // A second request leaves at once.
                if ctrl && k.code == KeyCode::Char('c') {
                    self.done = true;
                }
                return;
            }
            Quit::Confirm => {
                match k.code {
                    KeyCode::Char('y') | KeyCode::Char('Y') => self.stop(),
                    KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => self.quit = Quit::No,
                    _ => {}
                }
                return;
            }
            Quit::No => {}
        }
        if self.form.is_some() {
            self.form_key(k);
            return;
        }
        if let Some(id) = self.confirm_delete.clone() {
            match k.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    self.confirm_delete = None;
                    self.do_delete(id);
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => self.confirm_delete = None,
                _ => {}
            }
            return;
        }
        if let Some((id, text)) = self.rename.as_mut() {
            match k.code {
                KeyCode::Enter if !text.text().trim().is_empty() => {
                    let (id, name) = (id.clone(), text.text().trim().to_string());
                    self.rename = None;
                    self.do_rename(id, name);
                }
                KeyCode::Esc => self.rename = None,
                _ => {
                    text.edit_key(k, false);
                }
            }
            return;
        }
        match k.code {
            KeyCode::F(5) => {
                self.screen = Screen::Projects;
                return;
            }
            KeyCode::F(6) => {
                if let Some(p) = self.current_project() {
                    self.open_pool(p);
                }
                return;
            }
            KeyCode::F(7) => return self.cycle_agent(-1),
            KeyCode::F(8) => return self.cycle_agent(1),
            KeyCode::F(9) => return self.next_attention(),
            KeyCode::F(10) => return self.toggle_pause(),
            _ => {}
        }
        match self.screen.clone() {
            Screen::Agent(key) => {
                let v = self.view(&key);
                v.on_term(TermEvent::Key(k));
                let quit = std::mem::take(&mut v.quit);
                let cmd = v.shell_cmd.take();
                if quit {
                    self.request_quit();
                }
                if let Some(c) = cmd {
                    self.run_shell_cmd(&c);
                }
            }
            Screen::Projects => {
                let n = self.snapshot.projects.len();
                let on_project = self.sel_project > 0;
                match k.code {
                    KeyCode::Up => self.sel_project = self.sel_project.saturating_sub(1),
                    KeyCode::Down => self.sel_project = (self.sel_project + 1).min(n),
                    KeyCode::Enter if !on_project => self.open_sessions(),
                    KeyCode::Enter => {
                        let id = self.snapshot.projects[self.sel_project - 1].id.clone();
                        self.open_pool(id);
                    }
                    KeyCode::Char('n') if !ctrl => self.open_form(""),
                    KeyCode::Char('r') if !ctrl && on_project => self.start_rename(),
                    KeyCode::Char('d') if !ctrl && on_project => self.confirm_delete = self.current_project(),
                    KeyCode::Char('q') if !ctrl => self.request_quit(),
                    KeyCode::Char('c') | KeyCode::Char('d') if ctrl => self.request_quit(),
                    _ => {}
                }
            }
            Screen::Sessions => {
                let rows = self.session_rows();
                let n = rows.len();
                match k.code {
                    KeyCode::Up => self.sel_session = self.sel_session.saturating_sub(1),
                    KeyCode::Down if n > 0 => self.sel_session = (self.sel_session + 1).min(n - 1),
                    KeyCode::Enter if n > 0 => match rows[self.sel_session.min(n - 1)].clone() {
                        SessionRow::Running(key, _, _) => self.open_agent(key),
                        SessionRow::Past(i) => {
                            let h = &self.history[i];
                            let folder = PathBuf::from(&h.cwd);
                            if folder.is_dir() {
                                self.start_session(folder, Some(h.path.clone()));
                            } else {
                                self.say(format!("its folder {} no longer exists", h.cwd));
                            }
                        }
                    },
                    KeyCode::Char('n') if !ctrl => self.start_session(self.opts.launch_dir.clone(), None),
                    KeyCode::Char('c') if !ctrl && n > 0 => {
                        if let SessionRow::Running(key, _, _) = rows[self.sel_session.min(n - 1)].clone() {
                            self.close_session(&key);
                        }
                    }
                    KeyCode::Esc | KeyCode::Backspace => self.screen = Screen::Projects,
                    KeyCode::Char('q') if !ctrl => self.request_quit(),
                    KeyCode::Char('c') | KeyCode::Char('d') if ctrl => self.request_quit(),
                    _ => {}
                }
            }
            Screen::Pool(p) => {
                let n = self.agents_of(&p).len();
                match k.code {
                    KeyCode::Up => self.sel_agent = self.sel_agent.saturating_sub(1),
                    KeyCode::Down if n > 0 => self.sel_agent = (self.sel_agent + 1).min(n - 1),
                    KeyCode::Enter if n > 0 => {
                        let a = self.agents_of(&p)[self.sel_agent.min(n - 1)].clone();
                        self.open_agent(a);
                    }
                    KeyCode::Esc | KeyCode::Backspace => self.screen = Screen::Projects,
                    KeyCode::Char('q') if !ctrl => self.request_quit(),
                    KeyCode::Char('c') | KeyCode::Char('d') if ctrl => self.request_quit(),
                    _ => {}
                }
            }
        }
    }

    fn form_key(&mut self, k: KeyEvent) {
        let base = self.opts.base_dir.clone();
        let Some(f) = self.form.as_mut() else { return };
        if f.busy {
            return;
        }
        let field = f.field;
        if field == F_MODEL || field == F_EFFORT {
            let c = if field == F_MODEL { &mut f.model } else { &mut f.effort };
            match k.code {
                KeyCode::Left => return c.step(true),
                KeyCode::Right | KeyCode::Char(' ') => return c.step(false),
                _ => {}
            }
        } else {
            let ed = match field {
                F_NAME => &mut f.name,
                F_FOLDER => &mut f.folder,
                _ => &mut f.task,
            };
            let before = ed.text();
            if ed.edit_key(k, field == F_TASK) {
                if ed.text() != before {
                    match field {
                        F_NAME if !f.folder_edited => f.folder.set_text(&base.join(slug(&f.name.text())).display().to_string()),
                        F_FOLDER => f.folder_edited = true,
                        _ => {}
                    }
                }
                return;
            }
        }
        match k.code {
            KeyCode::Esc => self.form = None,
            KeyCode::Tab | KeyCode::Down => f.field = (f.field + 1) % FIELDS,
            KeyCode::BackTab | KeyCode::Up => f.field = (f.field + FIELDS - 1) % FIELDS,
            KeyCode::Enter if f.field < F_TASK => f.field += 1,
            KeyCode::Enter => {
                let folder_text = f.folder.text();
                let folder = PathBuf::from(folder_text.trim());
                let folder = if folder.is_absolute() { folder } else { base.join(folder) };
                let (name, task) = (f.name.text().trim().to_string(), f.task.text().trim().to_string());
                if name.is_empty() || task.is_empty() || folder_text.trim().is_empty() {
                    f.error = Some("name, folder and first task are all needed".into());
                    return;
                }
                f.busy = true;
                f.error = None;
                let (model, effort) = (f.model.value(), f.effort.value());
                let (engine, tx) = (self.engine.clone(), self.ui_tx.clone());
                tokio::spawn(async move {
                    let r = engine.create_project_with(&name, folder, &task, model, effort).await;
                    let _ = tx.send(UiMsg::Created(r));
                });
            }
            _ => {}
        }
    }

    // ------------------------------------------------------------------ rendering

    pub fn draw(&mut self, f: &mut Frame) {
        let area = f.area();
        let rows = Layout::default().direction(Direction::Vertical).constraints([Constraint::Length(1), Constraint::Min(3)]).split(area);
        self.draw_top(f, rows[0]);
        match self.screen.clone() {
            Screen::Projects => self.draw_projects(f, rows[1]),
            Screen::Sessions => self.draw_sessions(f, rows[1]),
            Screen::Pool(p) => self.draw_pool(f, rows[1], &p),
            Screen::Agent(k) => self.view(&k).draw_in(f, rows[1]),
        }
        if self.form.is_some() {
            self.draw_form(f, area);
        }
        if let Some((_, text)) = &self.rename {
            let r = Self::centered(area, 70, 4);
            f.render_widget(Clear, r);
            let block = Block::default().borders(Borders::ALL).border_type(BorderType::Double).border_style(Style::default().fg(ACCENT)).title(" Rename project ");
            let inner = block.inner(r);
            f.render_widget(block, r);
            let (shown, cx) = text.view_line(inner.width.saturating_sub(1) as usize);
            f.render_widget(Paragraph::new(vec![Line::raw(shown), Line::styled("Enter rename · Esc cancel", Style::default().fg(DIM))]), inner);
            f.set_cursor_position((inner.x + cx as u16, inner.y));
        }
        if let Some(id) = &self.confirm_delete {
            let name = self.project_name(id);
            let root = self.snapshot.projects.iter().find(|p| &p.id == id).map(|p| p.root.display().to_string()).unwrap_or_default();
            let lines = vec![
                Line::raw(format!("Delete project \"{name}\" from deeplake?")),
                Line::raw("Its agents stop now. The folder and its files are kept:"),
                Line::styled(format!("  {root}"), Style::default().fg(DIM)),
                Line::from(vec![
                    Span::styled(" y ", Style::default().fg(Color::Black).bg(ERR)),
                    Span::raw(" delete   "),
                    Span::styled(" n ", Style::default().fg(Color::Black).bg(OK)),
                    Span::raw(" keep (Esc)"),
                ]),
            ];
            let r = Self::centered(area, 76, 6);
            f.render_widget(Clear, r);
            let block = Block::default().borders(Borders::ALL).border_type(BorderType::Double).border_style(Style::default().fg(ERR)).title(" Delete project ");
            let inner = block.inner(r);
            f.render_widget(block, r);
            f.render_widget(Paragraph::new(lines), inner);
        }
        match self.quit {
            Quit::Confirm => self.draw_quit_confirm(f, area),
            Quit::Stopping(t) => self.draw_stopping(f, area, t),
            Quit::No => {}
        }
    }

    fn draw_top(&self, f: &mut Frame, area: Rect) {
        let mut spans = vec![Span::styled(" deeplake ", Style::default().fg(Color::Black).bg(ACCENT).add_modifier(Modifier::BOLD))];
        let crumb = match &self.screen {
            Screen::Projects => " projects".to_string(),
            Screen::Sessions => " sessions".to_string(),
            Screen::Agent(k) if k.project == SESSIONS => {
                let folder = self.sessions.as_ref().and_then(|p| p.agents.iter().find(|a| a.name == k.agent)).and_then(|a| a.folder.clone()).unwrap_or_default();
                format!(" sessions › {} ({})", folder.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| folder.display().to_string()), k.agent)
            }
            Screen::Pool(p) => format!(" {} › agents", self.project_name(p)),
            Screen::Agent(k) => format!(" {} › {}", self.project_name(&k.project), k.agent),
        };
        spans.push(Span::styled(crumb, Style::default().add_modifier(Modifier::BOLD)));
        if self.paused {
            spans.push(Span::raw("  "));
            spans.push(Span::styled(" PAUSED · F10 resumes ", Style::default().fg(Color::Black).bg(WARN)));
        }
        let pending = self.total_pending();
        let here = match &self.screen {
            Screen::Agent(k) => self.pending(k),
            _ => 0,
        };
        if pending > here {
            spans.push(Span::raw("  "));
            spans.push(Span::styled(format!(" ⚠ {} waiting for you · F9 ", pending - here), Style::default().fg(Color::Black).bg(ERR)));
        }
        spans.push(Span::raw(" "));
        spans.push(price_tag());
        if let Some(b) = self.opts.balance.as_ref().and_then(|b| b.borrow().clone()) {
            spans.push(Span::styled(format!(" balance {b} "), Style::default().fg(DIM)));
        }
        let working = self.engine.busy().len();
        if working > 0 && !self.paused {
            spans.push(Span::styled(format!("  {} {working} working", SPINNER[self.tick % SPINNER.len()]), Style::default().fg(ACCENT)));
        }
        if let Some((m, _)) = &self.flash {
            spans.push(Span::styled(format!("  {m}"), Style::default().fg(WARN)));
        }
        f.render_widget(Paragraph::new(Line::from(spans)), area);
    }

    /// (cost USD, tokens in+out, cached share %)
    fn agent_usage(&self, k: &AgentKey) -> (f64, u64, u64) {
        let saved = self.snapshot.projects.iter().find(|p| p.id == k.project).and_then(|p| p.agents.iter().find(|a| a.name == k.agent && a.usage.is_some())).and_then(|a| a.usage.as_ref());
        usage_row(self.views.get(k).map(|v| (v.cost(), v.usage_total())), saved)
    }

    fn draw_projects(&self, f: &mut Frame, area: Rect) {
        let block = Block::default().borders(Borders::ALL).border_type(BorderType::Rounded).border_style(Style::default().fg(DIM)).title(" Projects ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        let mut lines = vec![Line::styled(format!("  {:<28} {:>7} {:<16} {:>9}  {}", "name", "agents", "status", "cost", "folder"), Style::default().fg(DIM))];
        // Row 0: standalone sessions.
        {
            let keys = self.agents_of(SESSIONS);
            let working = keys.iter().filter(|k| self.engine.state(k).is_some_and(|s| s != AgentState::Idle)).count();
            let waiting = self.waiting_label(keys.iter());
            let cost: f64 = keys.iter().map(|k| self.agent_usage(k).0).sum();
            let (status, color) = if let Some(w) = waiting {
                w
            } else if working > 0 {
                (format!("{working} working"), ACCENT)
            } else {
                (if keys.is_empty() { "—".to_string() } else { "idle".to_string() }, DIM)
            };
            let sel = self.sel_project == 0;
            let style = if sel { Style::default().bg(Color::Rgb(40, 44, 52)).add_modifier(Modifier::BOLD) } else { Style::default() };
            lines.push(Line::from(vec![
                Span::styled(if sel { "▶ " } else { "  " }, style.fg(ACCENT)),
                Span::styled(format!("{:<28}", "Sessions"), style.fg(ACCENT)),
                Span::styled(format!(" {:>7} ", keys.len()), style),
                Span::styled(format!("{:<16}", status), style.fg(color)),
                Span::styled(format!(" {:>9}", fmt_cost(cost)), style),
                Span::styled(if keys.iter().any(|k| self.unseen.contains(k)) { " ●" } else { "  " }, style.fg(OK)),
                Span::styled(format!("standalone sessions · new ones run in {}", self.opts.launch_dir.display()), style.fg(DIM)),
            ]));
        }
        if self.snapshot.projects.is_empty() {
            lines.push(Line::raw(""));
            lines.push(Line::styled("  No projects yet. Press n to create one.", Style::default().fg(DIM)));
        }
        for (i, p) in self.snapshot.projects.iter().enumerate() {
            let i = i + 1;
            let keys = self.agents_of(&p.id);
            let active = p.agents.iter().filter(|a| !a.dismissed).count();
            let working = keys.iter().filter(|k| self.engine.state(k).is_some_and(|s| s != AgentState::Idle)).count();
            let waiting = self.waiting_label(keys.iter());
            let cost: f64 = keys.iter().map(|k| self.agent_usage(k).0).sum();
            let unseen = keys.iter().any(|k| self.unseen.contains(k));
            let (status, color) = if let Some(w) = waiting {
                w
            } else if working > 0 {
                (format!("{working} working"), ACCENT)
            } else {
                ("idle".to_string(), DIM)
            };
            let sel = i == self.sel_project;
            let style = if sel { Style::default().bg(Color::Rgb(40, 44, 52)).add_modifier(Modifier::BOLD) } else { Style::default() };
            lines.push(Line::from(vec![
                Span::styled(if sel { "▶ " } else { "  " }, style.fg(ACCENT)),
                Span::styled(format!("{:<28}", one_line(&p.name, 28)), style),
                Span::styled(format!(" {active:>7} "), style),
                Span::styled(format!("{:<16}", status), style.fg(color)),
                Span::styled(format!(" {:>9}", fmt_cost(cost)), style),
                Span::styled(if unseen { " ●" } else { "  " }, style.fg(OK)),
                Span::styled(format!("{}", p.root.display()), style.fg(DIM)),
            ]));
        }
        let rows = Layout::default().direction(Direction::Vertical).constraints([Constraint::Min(1), Constraint::Length(1)]).split(inner);
        f.render_widget(Paragraph::new(lines), rows[0]);
        f.render_widget(
            Paragraph::new(Line::styled("↑↓ select · Enter open · n new · r rename · d delete · F9 next waiting · F10 pause/resume · q quit", Style::default().fg(DIM))),
            rows[1],
        );
    }

    fn draw_sessions(&self, f: &mut Frame, area: Rect) {
        let block = Block::default().borders(Borders::ALL).border_type(BorderType::Rounded).border_style(Style::default().fg(DIM)).title(" Sessions ");
        let inner = block.inner(area);
        f.render_widget(block, area);
        let rows = self.session_rows();
        let w = inner.width as usize;
        let mut lines = vec![Line::styled(format!("  {:<18} {:<24} {:<14} {:>8}  {}", "when", "folder", "state", "cost", "first message"), Style::default().fg(DIM))];
        if rows.is_empty() {
            lines.push(Line::styled("  No sessions yet. Press n to start one here.", Style::default().fg(DIM)));
        }
        let folder_name = |p: &std::path::Path| p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.display().to_string());
        for (i, r) in rows.iter().enumerate() {
            let sel = i == self.sel_session;
            let base = if sel { Style::default().bg(Color::Rgb(40, 44, 52)).add_modifier(Modifier::BOLD) } else { Style::default() };
            let (when, folder, state, color, cost, first) = match r {
                SessionRow::Running(k, folder, log) => {
                    let s = self.engine.state(k).unwrap_or(AgentState::Idle);
                    let (l, c) = if self.approvals_of(k) > 0 { ("⚠ approval", ERR) } else if self.pending(k) > 0 { ("? question", WARN) } else { state_label(&s) };
                    let h = log.as_ref().and_then(|p| self.history.iter().find(|h| &h.path == p));
                    (
                        format!("● running ({})", k.agent),
                        folder_name(folder),
                        l.to_string(),
                        c,
                        fmt_cost(self.agent_usage(k).0),
                        h.map(|h| h.first_user.clone()).unwrap_or_default(),
                    )
                }
                SessionRow::Past(i) => {
                    let h = &self.history[*i];
                    (h.created.clone(), folder_name(std::path::Path::new(&h.cwd)), format!("{} turns", h.turns), DIM, String::new(), h.first_user.clone())
                }
            };
            lines.push(Line::from(vec![
                Span::styled(if sel { "▶ " } else { "  " }, base.fg(ACCENT)),
                Span::styled(format!("{:<18} ", one_line(&when, 18)), base.fg(if matches!(r, SessionRow::Running(..)) { OK } else { DIM })),
                Span::styled(format!("{:<24} ", one_line(&folder, 24)), base),
                Span::styled(format!("{:<14}", state), base.fg(color)),
                Span::styled(format!(" {:>8}  ", cost), base),
                Span::styled(one_line(&first, w.saturating_sub(72)), base.fg(DIM)),
            ]));
        }
        let parts = Layout::default().direction(Direction::Vertical).constraints([Constraint::Min(1), Constraint::Length(1)]).split(inner);
        let skip = self.sel_session.saturating_sub(parts[0].height.saturating_sub(2) as usize);
        let lines: Vec<Line> = lines.into_iter().enumerate().filter(|(i, _)| *i == 0 || *i > skip).map(|(_, l)| l).collect();
        f.render_widget(Paragraph::new(lines), parts[0]);
        f.render_widget(
            Paragraph::new(Line::styled(
                format!("↑↓ select · Enter open / resume · n new session in {} · c close · Esc projects · F7/F8 running sessions", self.opts.launch_dir.display()),
                Style::default().fg(DIM),
            )),
            parts[1],
        );
    }

    fn draw_pool(&self, f: &mut Frame, area: Rect, project: &str) {
        let Some(p) = self.snapshot.projects.iter().find(|p| p.id == project) else { return };
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(DIM))
            .title(format!(" {} · {} ", p.name, p.root.display()));
        let inner = block.inner(area);
        f.render_widget(block, area);
        let mut lines = vec![Line::styled(format!("  {:<20} {:<15} {:<14} {:>8} {:>9} {:>6} {:>6}  {}", "agent", "role", "state", "cost", "tokens", "cached", "ctx", "task"), Style::default().fg(DIM))];
        for (i, k) in self.agents_of(project).iter().enumerate() {
            let a = p.agents.iter().find(|a| a.name == k.agent).unwrap();
            let sel = i == self.sel_agent;
            let base = if sel { Style::default().bg(Color::Rgb(40, 44, 52)).add_modifier(Modifier::BOLD) } else { Style::default() };
            let base = if a.dismissed { base.fg(DIM) } else { base };
            let pending = self.pending(k);
            let (st, color) = if a.dismissed {
                ("dismissed".to_string(), DIM)
            } else if pending > 0 {
                self.waiting_label(std::iter::once(k)).unwrap_or((String::new(), ERR))
            } else {
                let s = self.engine.state(k).unwrap_or(AgentState::Idle);
                let (l, c) = state_label(&s);
                let spin = if s != AgentState::Idle && !self.paused { format!("{} ", SPINNER[self.tick % SPINNER.len()]) } else { String::new() };
                (format!("{spin}{l}"), c)
            };
            let (cost, tok, cached) = self.agent_usage(k);
            let ctx = self.views.get(k).map(|v| v.context()).filter(|(_, l)| *l > 0).map(|(u, l)| format!("{}%", u * 100 / l)).unwrap_or_default();
            // Model and effort only when chosen at creation or spawn.
            let who = if a.role == Role::Primary { "primary" } else { "agent" };
            let m = match a.model.as_deref() {
                Some("deepseek-flash") => "·fl",
                Some("deepseek-v4-pro") => "·pro",
                _ => "",
            };
            let e = match a.effort.as_deref() {
                Some("low") => "·lo",
                Some("high") => "·hi",
                Some("max") => "·max",
                _ => "",
            };
            let role = format!("{who}{m}{e}");
            let unseen = if self.unseen.contains(k) { "●" } else { " " };
            lines.push(Line::from(vec![
                Span::styled(if sel { "▶" } else { " " }, base.fg(ACCENT)),
                Span::styled(unseen, base.fg(OK)),
                Span::styled(format!("{:<20} {:<15} ", one_line(&a.name, 20), role), base),
                Span::styled(format!("{:<14}", st), base.fg(color)),
                Span::styled(format!(" {:>8} {:>9} {:>5}% {:>6}  ", fmt_cost(cost), fmt_tokens(tok), cached, ctx), base),
                Span::styled(if a.notify.is_empty() { String::new() } else { format!("⏳ {} · ", a.notify.join(" · ")) }, base.fg(WARN)),
                Span::styled(one_line(&a.task, inner.width.saturating_sub(82) as usize), base.fg(DIM)),
            ]));
        }
        let total: f64 = self.agents_of(project).iter().map(|k| self.agent_usage(k).0).sum();
        lines.push(Line::raw(""));
        lines.push(Line::styled(format!("  project total {}", fmt_cost(total)), Style::default().fg(DIM)));
        let rows = Layout::default().direction(Direction::Vertical).constraints([Constraint::Min(1), Constraint::Length(1)]).split(inner);
        f.render_widget(Paragraph::new(lines), rows[0]);
        f.render_widget(
            Paragraph::new(Line::styled("↑↓ select · Enter open session · Esc projects · F7/F8 previous/next agent · F9 next waiting · F10 pause/resume", Style::default().fg(DIM))),
            rows[1],
        );
    }

    fn centered(area: Rect, w: u16, h: u16) -> Rect {
        let w = w.min(area.width);
        let h = h.min(area.height);
        Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h }
    }

    fn draw_form(&self, f: &mut Frame, area: Rect) {
        let Some(form) = &self.form else { return };
        let w = (area.width * 4 / 5).max(60).min(area.width);
        let inner_w = w.saturating_sub(2) as usize;
        let (task_lines, task_cur) = form.task.layout(inner_w.max(1));
        let mut tail = vec![];
        if let Some(e) = &form.error {
            tail.push(Line::styled(e.clone(), Style::default().fg(ERR)));
        }
        tail.push(Line::styled(
            if form.busy {
                "creating…".to_string()
            } else {
                format!("Tab/↑↓ field · ←→ move, or change model and effort · Enter next / create · {} newline in the task · Esc cancel · the folder is created if missing", crate::app::NEWLINE_KEYS)
            },
            Style::default().fg(DIM),
        ));
        let tail_h = tail.iter().map(|l| l.width().div_ceil(inner_w.max(1)).max(1)).sum::<usize>() as u16;
        // The popup takes about half the screen (3 task lines at 80x25); typed text grows it to
        // the screen height, then the task box scrolls.
        let fixed = 8 + tail_h;
        let max_h = area.height.saturating_sub(fixed + 2).max(1);
        let task_h = (area.height / 2).saturating_sub(fixed).max(task_lines.len() as u16).clamp(3, max_h.max(3)).min(area.height.saturating_sub(fixed).max(1));
        let r = Self::centered(area, w, fixed + task_h);
        f.render_widget(Clear, r);
        let block = Block::default().borders(Borders::ALL).border_type(BorderType::Double).border_style(Style::default().fg(ACCENT)).title(" New project ");
        let inner = block.inner(r);
        f.render_widget(block, r);
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Min(1),
                Constraint::Length(tail_h),
            ])
            .split(inner);
        const LABEL: u16 = 8;
        let label_style = |i: usize| Style::default().fg(if form.field == i { ACCENT } else { DIM }).add_modifier(Modifier::BOLD);
        for (i, label, ed) in [(F_NAME, "Name", &form.name), (F_FOLDER, "Folder", &form.folder)] {
            let active = form.field == i;
            let (text, cx) = ed.view_line(inner_w.saturating_sub(LABEL as usize + 1));
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(format!("{label:<8}"), label_style(i)),
                    Span::styled(text, if active { Style::default().add_modifier(Modifier::BOLD) } else { Style::default() }),
                ])),
                rows[i],
            );
            if active && !form.busy {
                f.set_cursor_position((rows[i].x + LABEL + cx as u16, rows[i].y));
            }
        }
        for (i, label, c) in [(F_MODEL, "Model", &form.model), (F_EFFORT, "Effort", &form.effort)] {
            let active = form.field == i;
            let mut spans = vec![Span::styled(format!("{label:<8}"), label_style(i))];
            for (j, item) in c.items.iter().enumerate() {
                let st = match (j == c.sel, active) {
                    (true, true) => Style::default().fg(Color::Black).bg(ACCENT),
                    (true, false) => Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                    _ => Style::default().fg(DIM),
                };
                spans.push(Span::styled(format!(" {item} "), st));
                if j == c.default {
                    spans.push(Span::styled("(default)", Style::default().fg(DIM)));
                }
                spans.push(Span::raw(" "));
            }
            f.render_widget(Paragraph::new(Line::from(spans)), rows[i]);
        }
        f.render_widget(Paragraph::new(Line::styled("First task for the primary agent:", label_style(F_TASK))), rows[5]);
        let h = rows[6].height as usize;
        let top = task_cur.0.saturating_sub(h.saturating_sub(1));
        let visible: Vec<Line> = task_lines.iter().skip(top).take(h).map(|l| Line::raw(l.clone())).collect();
        f.render_widget(Paragraph::new(visible), rows[6]);
        if form.field == F_TASK && !form.busy {
            f.set_cursor_position((rows[6].x + task_cur.1 as u16, rows[6].y + (task_cur.0 - top) as u16));
        }
        f.render_widget(Paragraph::new(tail).wrap(Wrap { trim: false }), rows[7]);
    }

    fn draw_quit_confirm(&self, f: &mut Frame, area: Rect) {
        let busy = self.engine.busy();
        let pending = self.total_pending();
        let mut lines = vec![];
        if !busy.is_empty() {
            lines.push(Line::raw(format!("{} agent{} still working:", busy.len(), if busy.len() == 1 { " is" } else { "s are" })));
            for k in busy.iter().take(8) {
                lines.push(Line::styled(format!("  • {} › {}", self.project_name(&k.project), k.agent), Style::default().fg(ACCENT)));
            }
        }
        if pending > 0 {
            let a: usize = self.views.values().map(|v| v.pending_approvals()).sum();
            let q = pending - a;
            if a > 0 {
                lines.push(Line::styled(format!("{a} approval{} waiting for you.", if a == 1 { " is" } else { "s are" }), Style::default().fg(ERR)));
            }
            if q > 0 {
                lines.push(Line::styled(format!("{q} question form{} waiting for you (the agent is told it was not answered).", if q == 1 { " is" } else { "s are" }), Style::default().fg(WARN)));
            }
        }
        lines.push(Line::raw(""));
        lines.push(Line::raw("Quit anyway? Running steps finish first; work continues on the next start."));
        lines.push(Line::from(vec![
            Span::styled(" y ", Style::default().fg(Color::Black).bg(ERR)),
            Span::raw(" quit   "),
            Span::styled(" n ", Style::default().fg(Color::Black).bg(OK)),
            Span::raw(" stay (Esc)"),
        ]));
        let r = Self::centered(area, 72, lines.len() as u16 + 2);
        f.render_widget(Clear, r);
        let block = Block::default().borders(Borders::ALL).border_type(BorderType::Double).border_style(Style::default().fg(WARN)).title(" Quit deeplake ");
        let inner = block.inner(r);
        f.render_widget(block, r);
        f.render_widget(Paragraph::new(lines), inner);
    }

    fn draw_stopping(&self, f: &mut Frame, area: Rect, since: Instant) {
        let (active, held) = self.engine.requests();
        let busy = self.engine.busy().len();
        let lines = vec![
            Line::raw(format!("Stopping: letting running steps finish ({busy} agent(s) busy, {active} request(s) streaming, {held} held)…")),
            Line::styled(format!("{}s · Ctrl+C leaves now", since.elapsed().as_secs()), Style::default().fg(DIM)),
        ];
        let r = Self::centered(area, 80, 4);
        f.render_widget(Clear, r);
        let block = Block::default().borders(Borders::ALL).border_style(Style::default().fg(WARN));
        let inner = block.inner(r);
        f.render_widget(block, r);
        f.render_widget(Paragraph::new(lines), inner);
    }
}

/// (cost USD, tokens in+out, cached share %): saved totals of a dismissed agent win over its
/// view, which is empty after a restart.
fn usage_row(live: Option<(f64, &dl_provider::Usage)>, saved: Option<&dl_engine::SavedUsage>) -> (f64, u64, u64) {
    let (cost, u) = match (saved, live) {
        (Some(s), _) => (s.cost, &s.tokens),
        (None, Some((c, u))) => (c, u),
        (None, None) => return (0.0, 0, 0),
    };
    (cost, u.prompt_tokens + u.completion_tokens, u.cached_tokens * 100 / u.prompt_tokens.max(1))
}

#[cfg(test)]
mod tests {
    #[test]
    fn dismissed_usage_comes_from_saved_totals() {
        let empty = dl_provider::Usage::default();
        let saved = dl_engine::SavedUsage { tokens: dl_provider::Usage { prompt_tokens: 1000, completion_tokens: 200, cached_tokens: 500, reasoning_tokens: 0 }, cost: 0.65 };
        assert_eq!(super::usage_row(Some((0.0, &empty)), Some(&saved)), (0.65, 1200, 50));
        assert_eq!(super::usage_row(None, Some(&saved)), (0.65, 1200, 50));
        let live = dl_provider::Usage { prompt_tokens: 100, completion_tokens: 10, cached_tokens: 0, reasoning_tokens: 0 };
        assert_eq!(super::usage_row(Some((0.1, &live)), None), (0.1, 110, 0));
        assert_eq!(super::usage_row(None, None), (0.0, 0, 0));
    }

    use super::*;
    use crossterm::event::KeyEventState;
    use dl_core::CoreConfig;
    use dl_core::tools::ShellKind;
    use ratatui::{Terminal, backend::TestBackend};
    use std::sync::Arc;
    use std::time::Duration;

    fn key(code: KeyCode) -> TermEvent {
        TermEvent::Key(KeyEvent { code, modifiers: KeyModifiers::NONE, kind: KeyEventKind::Press, state: KeyEventState::NONE })
    }

    fn ctrl(c: char) -> TermEvent {
        TermEvent::Key(KeyEvent { code: KeyCode::Char(c), modifiers: KeyModifiers::CONTROL, kind: KeyEventKind::Press, state: KeyEventState::NONE })
    }

    fn typ(sh: &mut Shell, s: &str) {
        for c in s.chars() {
            sh.on_term(key(KeyCode::Char(c)));
        }
    }

    /// Height of the New project popup at a terminal size.
    fn form_height(sh: &mut Shell, w: u16, h: u16) -> usize {
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        term.draw(|f| sh.draw(f)).unwrap();
        let buf = term.backend().buffer();
        let rows: Vec<String> = (0..h).map(|y| (0..w).map(|x| buf[(x, y)].symbol().to_string()).collect()).collect();
        let top = rows.iter().position(|r| r.contains("New project")).unwrap();
        let bottom = rows.iter().rposition(|r| r.contains('╚')).unwrap();
        bottom - top + 1
    }

    #[tokio::test]
    async fn new_project_popup_grows_with_the_terminal() {
        let dir = std::env::temp_dir().join(format!("dl-shell-{}", dl_core::log::new_id()));
        let p = Arc::new(dl_provider::mock::MockProvider { delay: Duration::from_millis(1) });
        let (engine, _ev) = dl_engine::start(p, factory(), dl_engine::store::Store::new(dir.join("ws")));
        let (ui_tx, _ui) = mpsc::unbounded_channel();
        let opts = ShellOpts { model: "mock".into(), provider: "mock".into(), base_dir: dir.join("projects"), paths: None, balance: None, launch_dir: dir.clone(), sessions_dir: None, resume: None, effort: None };
        let mut sh = Shell::new(engine, opts, ui_tx);
        sh.on_term(key(KeyCode::Char('n')));
        let small = form_height(&mut sh, 80, 25);
        let big = form_height(&mut sh, 80, 50);
        assert!(small <= 15, "{small}");
        assert!(big >= small + 10, "{small} {big}");
        // Long text grows the box up to the screen, never past it.
        for _ in 0..4 {
            sh.on_term(key(KeyCode::Tab));
        }
        for _ in 0..40 {
            typ(&mut sh, "line");
            sh.on_term(TermEvent::Key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT)));
        }
        let full = form_height(&mut sh, 80, 25);
        assert!(full > small && full <= 24, "{full}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn screen(sh: &mut Shell) -> String {
        let mut term = Terminal::new(TestBackend::new(140, 30)).unwrap();
        term.draw(|f| sh.draw(f)).unwrap();
        let buf = term.backend().buffer();
        let mut s = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                s.push_str(buf[(x, y)].symbol());
            }
            s.push('\n');
        }
        s
    }

    fn factory() -> dl_engine::ConfigFactory {
        Arc::new(|_s: &dl_engine::AgentSpec| CoreConfig {
            model: "mock".into(),
            shell: ShellKind::platform_default(),
            cwd: std::env::temp_dir(),
            sessions_dir: None,
            resume: None,
            effort: None,
            compact_at: 160_000,
            keep_recent_tokens: 20_000,
            cache_ttl_secs: 300,
            parallel_tools: true,
            skills: None,
            skill_hint_min_score: None,
            memory: None,
            embeddings: None,
            subagent: None,
            max_steps: None,
            role_prompt: None,
            shared_embedder: None,
            mcp_pool: None,
            safety: None,
            approvals: None,
            pool: None,
            metadata: Default::default(),
        })
    }

    /// Feed engine and UI messages into the shell until `done` holds (20 s at most).
    async fn pump(
        sh: &mut Shell,
        ev: &mut mpsc::UnboundedReceiver<EngineEvent>,
        ui: &mut mpsc::UnboundedReceiver<UiMsg>,
        what: &str,
        done: impl Fn(&mut Shell) -> bool,
    ) {
        let end = Instant::now() + Duration::from_secs(20);
        while !done(sh) {
            assert!(Instant::now() < end, "timed out: {what}\n{}", screen(sh));
            tokio::select! {
                Some(e) = ev.recv() => sh.on_engine(e),
                Some(m) = ui.recv() => sh.on_ui(m),
                _ = tokio::time::sleep(Duration::from_millis(50)) => {}
            }
        }
    }

    #[tokio::test]
    async fn create_project_navigate_and_quit() {
        let dir = std::env::temp_dir().join(format!("dl-shell-{}", dl_core::log::new_id()));
        let p = Arc::new(dl_provider::mock::MockProvider { delay: Duration::from_millis(1) });
        let (engine, mut ev) = dl_engine::start(p, factory(), dl_engine::store::Store::new(dir.join("ws")));
        let (ui_tx, mut ui) = mpsc::unbounded_channel();
        let opts = ShellOpts { model: "mock".into(), provider: "mock".into(), base_dir: dir.join("projects"), paths: None, balance: None, launch_dir: dir.clone(), sessions_dir: None, resume: None, effort: None };
        let mut sh = Shell::new(engine, opts, ui_tx);
        pump(&mut sh, &mut ev, &mut ui, "snapshot", |s| s.paused).await;
        assert!(screen(&mut sh).contains("No projects yet"));

        // New project form: the folder follows the name.
        sh.on_term(key(KeyCode::Char('n')));
        typ(&mut sh, "Demo Rport");
        // Edit in the middle: the cursor moves, the folder follows.
        for _ in 0..4 {
            sh.on_term(key(KeyCode::Left));
        }
        typ(&mut sh, "e");
        let sc = screen(&mut sh);
        assert!(sc.contains("New project") && sc.contains("Demo Report") && sc.contains("demo-report"), "{sc}");
        assert!(sc.contains("Model") && sc.contains("Effort") && sc.contains("(default)"), "{sc}");
        sh.on_term(key(KeyCode::Enter));
        sh.on_term(key(KeyCode::Enter));
        // Model stays the default; effort high -> max.
        sh.on_term(key(KeyCode::Enter));
        sh.on_term(key(KeyCode::Right));
        sh.on_term(key(KeyCode::Enter));
        typ(&mut sh, "hello");
        sh.on_term(TermEvent::Key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT)));
        typ(&mut sh, "there");
        sh.on_term(key(KeyCode::Up));
        sh.on_term(key(KeyCode::Home));
        typ(&mut sh, "> ");
        let sc = screen(&mut sh);
        assert!(sc.contains("> hello") && sc.contains("there"), "{sc}");
        sh.on_term(key(KeyCode::Enter));
        pump(&mut sh, &mut ev, &mut ui, "created", |s| matches!(s.screen, Screen::Agent(_)) && !s.snapshot.projects.is_empty()).await;
        assert!(dir.join("projects").join("demo-report").is_dir());
        let saved = dl_engine::store::Store::new(dir.join("ws")).load_projects();
        let primary = saved[0].agents.iter().find(|a| a.name == PRIMARY).unwrap();
        assert_eq!((primary.model.as_deref(), primary.effort.as_deref()), (None, Some("max")));
        let sc = screen(&mut sh);
        assert!(sc.contains("Demo Report › primary") && sc.contains("PAUSED"), "{sc}");

        // Resume: the primary answers in its session view.
        sh.on_term(key(KeyCode::F(10)));
        pump(&mut sh, &mut ev, &mut ui, "reply", |s| screen(s).contains("Mock reply")).await;

        // Pool and projects screens.
        sh.on_term(key(KeyCode::F(6)));
        let sc = screen(&mut sh);
        assert!(sc.contains("primary") && sc.contains("> hello"), "{sc}");
        sh.on_term(key(KeyCode::Esc));
        let sc = screen(&mut sh);
        assert!(sc.contains("Demo Report"), "{sc}");
        assert!(sh.snapshot.projects[0].root.ends_with("demo-report"));
        sh.on_term(key(KeyCode::Enter));
        sh.on_term(key(KeyCode::Enter));
        assert!(matches!(sh.screen, Screen::Agent(_)));

        // Rename and delete from the projects screen.
        sh.on_term(key(KeyCode::F(5)));
        sh.on_term(key(KeyCode::Char('r')));
        typ(&mut sh, " 2");
        sh.on_term(key(KeyCode::Enter));
        pump(&mut sh, &mut ev, &mut ui, "renamed", |s| s.snapshot.projects.first().is_some_and(|p| p.name == "Demo Report 2")).await;
        sh.on_term(key(KeyCode::Char('d')));
        let sc = screen(&mut sh);
        assert!(sc.contains("Delete project \"Demo Report 2\"") && sc.contains("folder and its files are kept"), "{sc}");
        sh.on_term(key(KeyCode::Char('y')));
        pump(&mut sh, &mut ev, &mut ui, "deleted", |s| s.snapshot.projects.is_empty() && s.engine.busy().is_empty()).await;
        assert!(dir.join("projects").join("demo-report").is_dir(), "the folder stays");
        assert!(screen(&mut sh).contains("No projects yet"));

        // Quit from an idle workspace: no question, steps finish, everything stops.
        pump(&mut sh, &mut ev, &mut ui, "idle", |s| s.engine.busy().is_empty()).await;
        sh.on_term(ctrl('c'));
        sh.on_term(ctrl('c'));
        pump(&mut sh, &mut ev, &mut ui, "stopped", |s| s.done).await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn sessions_row_new_session_and_close() {
        let dir = std::env::temp_dir().join(format!("dl-shell-{}", dl_core::log::new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = Arc::new(dl_provider::mock::MockProvider { delay: Duration::from_millis(1) });
        let (engine, mut ev) = dl_engine::start(p, factory(), dl_engine::store::Store::new(dir.join("ws")));
        let (ui_tx, mut ui) = mpsc::unbounded_channel();
        let opts = ShellOpts { model: "mock".into(), provider: "mock".into(), base_dir: dir.join("projects"), paths: None, balance: None, launch_dir: dir.clone(), sessions_dir: None, resume: None, effort: None };
        let mut sh = Shell::new(engine, opts, ui_tx);
        pump(&mut sh, &mut ev, &mut ui, "snapshot", |s| s.sessions.is_some()).await;
        let sc = screen(&mut sh);
        assert!(sc.contains("Sessions") && sc.contains("standalone sessions"), "{sc}");
        // Row 0 is Sessions: Enter opens the list, n starts a session in the launch folder.
        sh.on_term(key(KeyCode::Enter));
        assert!(screen(&mut sh).contains("No sessions yet"));
        sh.on_term(key(KeyCode::Char('n')));
        pump(&mut sh, &mut ev, &mut ui, "session", |s| matches!(&s.screen, Screen::Agent(k) if k.project == SESSIONS)).await;
        sh.on_term(key(KeyCode::F(10)));
        typ(&mut sh, "hello");
        sh.on_term(key(KeyCode::Enter));
        pump(&mut sh, &mut ev, &mut ui, "reply", |s| screen(s).contains("Mock reply")).await;
        let sc = screen(&mut sh);
        assert!(sc.contains("sessions ›") && sc.contains("(s1)"), "{sc}");
        // F6 shows the running session in the list; /close ends it.
        pump(&mut sh, &mut ev, &mut ui, "idle", |s| s.engine.busy().is_empty()).await;
        sh.on_term(key(KeyCode::F(6)));
        assert!(screen(&mut sh).contains("● running (s1)"));
        sh.on_term(key(KeyCode::Enter));
        typ(&mut sh, "/close");
        sh.on_term(key(KeyCode::Enter));
        pump(&mut sh, &mut ev, &mut ui, "closed", |s| s.sessions.as_ref().is_some_and(|p| p.agents.is_empty())).await;
        assert!(matches!(sh.screen, Screen::Sessions));
        sh.on_term(ctrl('c'));
        pump(&mut sh, &mut ev, &mut ui, "stopped", |s| s.done).await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn quit_asks_while_agents_work() {
        let dir = std::env::temp_dir().join(format!("dl-shell-{}", dl_core::log::new_id()));
        let p = Arc::new(dl_provider::mock::MockProvider { delay: Duration::from_millis(1) });
        let (engine, mut ev) = dl_engine::start(p, factory(), dl_engine::store::Store::new(dir.join("ws")));
        let (ui_tx, mut ui) = mpsc::unbounded_channel();
        let opts = ShellOpts { model: "mock".into(), provider: "mock".into(), base_dir: dir.join("projects"), paths: None, balance: None, launch_dir: dir.clone(), sessions_dir: None, resume: None, effort: None };
        let mut sh = Shell::new(engine.clone(), opts, ui_tx);
        // Paused: the primary's first request is held, so it counts as busy.
        engine.create_project("Busy", dir.join("projects").join("busy"), "hello").await.unwrap();
        pump(&mut sh, &mut ev, &mut ui, "busy", |s| !s.engine.busy().is_empty()).await;
        sh.on_term(key(KeyCode::Char('q')));
        let sc = screen(&mut sh);
        assert!(sc.contains("Quit deeplake") && sc.contains("Busy › primary"), "{sc}");
        sh.on_term(key(KeyCode::Char('n')));
        assert!(!screen(&mut sh).contains("Quit deeplake"));
        sh.on_term(key(KeyCode::Char('q')));
        sh.on_term(key(KeyCode::Char('y')));
        pump(&mut sh, &mut ev, &mut ui, "stopped", |s| s.done).await;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
