//! Engine scenarios on the mock model.

use dl_core::log::UserSource;
use dl_core::tools::ShellKind;
use dl_core::{CoreConfig, Event};
use dl_engine::store::Store;
use dl_engine::{AgentKey, EngineEvent, EngineHandle, PRIMARY};
use dl_provider::mock::MockProvider;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc::UnboundedReceiver;

fn factory(sessions: PathBuf) -> dl_engine::ConfigFactory {
    Arc::new(move |_spec: &dl_engine::AgentSpec| CoreConfig {
        model: "mock".into(),
        shell: ShellKind::platform_default(),
        cwd: std::env::temp_dir(),
        sessions_dir: Some(sessions.clone()),
        resume: None,
        effort: None,
        compact_at: 160_000,
        keep_recent_tokens: 20_000,
        cache_ttl_secs: 300,
        parallel_tools: true,
        tool_concurrency: 3,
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

fn start(dir: &Path) -> (EngineHandle, UnboundedReceiver<EngineEvent>) {
    let p = Arc::new(MockProvider { delay: Duration::from_millis(1) });
    dl_engine::start(p, factory(dir.join("sessions")), Store::new(dir.join("ws")))
}

/// Wait for an event matching `f`; panics after 20 s.
async fn wait_for(rx: &mut UnboundedReceiver<EngineEvent>, what: &str, mut f: impl FnMut(&EngineEvent) -> bool) -> EngineEvent {
    loop {
        match tokio::time::timeout(Duration::from_secs(20), rx.recv()).await {
            Ok(Some(e)) if f(&e) => return e,
            Ok(Some(_)) => {}
            _ => panic!("timed out waiting for {what}"),
        }
    }
}

fn tool_ok(e: &EngineEvent, agent: &str, needle: &str) -> bool {
    matches!(e, EngineEvent::Core(k, Event::ToolFinished { output, is_error: false, .. }) if k.agent == agent && output.contains(needle))
}

/// Quitting while a dismissed agent's digest waits at the pause gate: the digest is written, then deeplake stops.
#[tokio::test]
async fn quit_lets_a_dismissed_agent_write_its_digest() {
    let dir = std::env::temp_dir().join(format!("dl-engine-{}", dl_core::log::new_id()));
    let (base, k, s) = (factory(dir.join("sessions")), dir.join("knowledge"), dir.join("sessions"));
    let f: dl_engine::ConfigFactory = Arc::new(move |spec: &dl_engine::AgentSpec| {
        let mut c = base(spec);
        if spec.role == dl_engine::Role::Worker {
            let paths = dl_memory::Paths::new(Some(k.clone()), Some(s.clone()));
            c.memory = Some(dl_core::MemoryConfig { paths, sync: false, digests: dl_core::Digests::Finish, index: false, hint_min_score: None });
        }
        c
    });
    let (eng, mut rx) = dl_engine::start(Arc::new(MockProvider { delay: Duration::from_millis(1) }), f, Store::new(dir.join("ws")));
    eng.set_paused(false);
    let id = eng.create_project("Demo", dir.join("demo"), r#"call-tool team {"action":"spawn","name":"w1","task":"hello"}"#).await.unwrap();
    wait_for(&mut rx, "w1 replies", |e| matches!(e, EngineEvent::Core(k, Event::AssistantDone { .. }) if k.agent == "w1")).await;
    eng.set_paused(true);
    eng.command(&AgentKey::new(&id, "w1"), dl_core::Command::Finish("dismissed".into()));
    wait_for(&mut rx, "digest started", |e| matches!(e, EngineEvent::Core(k, Event::State(dl_core::AgentState::Digesting)) if k.agent == "w1")).await;
    eng.shutdown();
    wait_for(&mut rx, "stopped", |e| matches!(e, EngineEvent::Stopped)).await;
    assert_eq!(dl_memory::files::digest_files(&dir.join("knowledge")).len(), 1);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn project_lifecycle() {
    let dir = std::env::temp_dir().join(format!("dl-engine-{}", dl_core::log::new_id()));
    let (eng, mut rx) = start(&dir);
    assert!(matches!(wait_for(&mut rx, "initial snapshot", |e| matches!(e, EngineEvent::Changed(_))).await, EngineEvent::Changed(s) if s.projects.iter().all(|p| p.id == dl_engine::SESSIONS)));
    eng.set_paused(false);
    let task = r#"call-tool team {"action":"spawn","name":"w1","task":"call-tool message {\"to\":\"primary\",\"text\":\"done w1\"}"}"#;
    let id = eng.create_project("Demo Project", dir.join("projects").join("demo"), task).await.unwrap();
    assert!(dir.join("projects").join("demo").is_dir());

    // The primary spawns w1; w1 reports to the primary, which wakes up with the message.
    wait_for(&mut rx, "spawn", |e| tool_ok(e, PRIMARY, "spawned `w1`")).await;
    wait_for(&mut rx, "w1 message", |e| tool_ok(e, "w1", "delivered to primary")).await;
    wait_for(&mut rx, "primary gets the report", |e| {
        matches!(e, EngineEvent::Core(k, Event::UserMessage { source: UserSource::Peer, text, .. }) if k.agent == PRIMARY && text.contains("done w1") && text.contains("from w1"))
    })
    .await;
    wait_for(&mut rx, "primary idle", |e| matches!(e, EngineEvent::Core(k, Event::AssistantDone { .. }) if k.agent == PRIMARY)).await;

    // The owner talks to w1: w1 runs a turn, the primary only gets a notice for its next turn.
    let w1 = AgentKey::new(&id, "w1");
    eng.owner_input(&w1, "use floats, not integers".into(), vec![]);
    wait_for(&mut rx, "w1 replies", |e| matches!(e, EngineEvent::Core(k, Event::AssistantDone { .. }) if k.agent == "w1")).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let mut primary_woke = false;
    while let Ok(e) = rx.try_recv() {
        primary_woke |= matches!(e, EngineEvent::Core(k, Event::UserMessage { .. }) if k.agent == PRIMARY);
    }
    assert!(!primary_woke, "the owner notice must not wake the primary");

    // Next primary turn: the notice comes first, then the owner's message; list, then dismiss w1.
    let primary = AgentKey::new(&id, PRIMARY);
    eng.owner_input(&primary, r#"call-tool team {"action":"list"}"#.into(), vec![]);
    let mut sources = vec![];
    wait_for(&mut rx, "list", |e| {
        if let EngineEvent::Core(k, Event::UserMessage { source, text, .. }) = e {
            if k.agent == PRIMARY {
                sources.push((source.clone(), text.clone()));
            }
        }
        tool_ok(e, PRIMARY, "- w1 (agent")
    })
    .await;
    assert_eq!(sources[0].0, UserSource::Notice);
    assert!(sources[0].1.contains("The owner told w1: \"use floats, not integers\""), "{sources:?}");
    eng.owner_input(&primary, r#"call-tool team {"action":"dismiss","name":"w1"}"#.into(), vec![]);
    let (mut dismissed, mut exited) = (false, false);
    wait_for(&mut rx, "dismiss and exit", |e| {
        dismissed |= tool_ok(e, PRIMARY, "dismissed `w1`");
        exited |= matches!(e, EngineEvent::Core(k, Event::Exited) if k.agent == "w1");
        dismissed && exited
    })
    .await;

    // Worker tools are limited; names are not reused.
    eng.owner_input(&primary, r#"call-tool team {"action":"spawn","name":"w1","task":"x"}"#.into(), vec![]);
    wait_for(&mut rx, "reuse refused", |e| matches!(e, EngineEvent::Core(k, Event::ToolFinished { is_error: true, output, .. }) if k.agent == PRIMARY && output.contains("not reused"))).await;

    eng.shutdown();
    wait_for(&mut rx, "stopped", |e| matches!(e, EngineEvent::Stopped)).await;

    // w1's totals were saved when its core stopped. Drop them, as in a project from before
    // they were saved: the restart scans the log once and stores them again.
    let store = Store::new(dir.join("ws"));
    let mut file = store.load_projects().into_iter().find(|p| p.id == id).unwrap();
    let w1_rec = file.agents.iter_mut().find(|a| a.name == "w1").unwrap();
    let saved = w1_rec.usage.take().expect("usage saved at dismissal");
    assert!(saved.tokens.prompt_tokens > 0 && saved.cost >= 0.0, "{saved:?}");
    assert_eq!(dl_engine::SavedUsage::from_log(w1_rec.session.as_ref().unwrap()).as_ref(), Some(&saved));
    store.save_project(&file).unwrap();

    // Restart: the project comes back paused, with the primary resumed and w1 dismissed.
    let (eng2, mut rx2) = start(&dir);
    let snap = match wait_for(&mut rx2, "restored snapshot", |e| matches!(e, EngineEvent::Changed(_))).await {
        EngineEvent::Changed(s) => s,
        _ => unreachable!(),
    };
    let snap: Vec<_> = snap.projects.into_iter().filter(|p| p.id != dl_engine::SESSIONS).collect();
    assert_eq!(snap.len(), 1);
    let agents: Vec<(String, bool)> = snap[0].agents.iter().map(|a| (a.name.clone(), a.dismissed)).collect();
    assert_eq!(agents, vec![("primary".to_string(), false), ("w1".to_string(), true)]);
    assert_eq!(snap[0].agents[1].usage.as_ref(), Some(&saved), "dismissed totals in the snapshot");
    let file = store.load_projects().into_iter().find(|p| p.id == id).unwrap();
    assert_eq!(file.agents.iter().find(|a| a.name == "w1").unwrap().usage.as_ref(), Some(&saved), "scan result stored");
    assert!(eng2.is_paused());
    wait_for(&mut rx2, "primary history", |e| matches!(e, EngineEvent::Core(k, Event::History(h)) if k.agent == PRIMARY && !h.is_empty())).await;
    // Restored agents stay idle: nothing continues by itself.
    eng2.set_paused(false);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(eng2.busy().is_empty(), "{:?}", eng2.busy());
    // Delete forgets the project; its folder stays.
    eng2.delete_project(&id).await.unwrap();
    assert!(Store::new(dir.join("ws")).load_projects().is_empty());
    assert!(dir.join("projects").join("demo").is_dir());
    eng2.shutdown();
    wait_for(&mut rx2, "stopped again", |e| matches!(e, EngineEvent::Stopped)).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn pause_holds_new_steps() {
    let dir = std::env::temp_dir().join(format!("dl-engine-{}", dl_core::log::new_id()));
    let (eng, mut rx) = start(&dir);
    // Paused at start: the primary's first request waits at the gate.
    let id = eng.create_project("P", dir.join("p"), "hello").await.unwrap();
    tokio::time::sleep(Duration::from_millis(400)).await;
    let mut replied = false;
    while let Ok(e) = rx.try_recv() {
        replied |= matches!(e, EngineEvent::Core(_, Event::TextDelta(_)));
    }
    assert!(!replied, "no reply while paused");
    assert_eq!(eng.requests().1, 1, "one request held");
    assert_eq!(eng.busy(), vec![AgentKey::new(&id, PRIMARY)]);
    eng.set_paused(false);
    wait_for(&mut rx, "reply after resume", |e| matches!(e, EngineEvent::Core(_, Event::AssistantDone { .. }))).await;
    eng.shutdown();
    wait_for(&mut rx, "stopped", |e| matches!(e, EngineEvent::Stopped)).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn spawn_with_folder_model_and_effort() {
    let dir = std::env::temp_dir().join(format!("dl-engine-{}", dl_core::log::new_id()));
    let (eng, mut rx) = start(&dir);
    eng.set_paused(false);
    let root = dir.join("p");
    std::fs::create_dir_all(root.join(".worktrees").join("w1")).unwrap();
    let id = eng.create_project("F", root.clone(), r#"call-tool team {"action":"spawn","name":"w1","task":"hello","folder":".worktrees/w1","model":"flash"}"#).await.unwrap();
    wait_for(&mut rx, "spawn", |e| tool_ok(e, PRIMARY, "spawned `w1` (in ")).await;
    let p = AgentKey::new(&id, PRIMARY);
    eng.owner_input(&p, r#"call-tool team {"action":"list"}"#.into(), vec![]);
    wait_for(&mut rx, "list", |e| tool_ok(e, PRIMARY, "- w1 (agent") && matches!(e, EngineEvent::Core(_, Event::ToolFinished { output, .. }) if output.contains("deepseek-flash, in ") && output.contains("w1)") || output.contains(".worktrees"))).await;
    eng.owner_input(&p, r#"call-tool team {"action":"spawn","name":"w2","task":"x","folder":"missing"}"#.into(), vec![]);
    wait_for(&mut rx, "missing folder", |e| matches!(e, EngineEvent::Core(k, Event::ToolFinished { is_error: true, output, .. }) if k.agent == PRIMARY && output.contains("does not exist"))).await;
    eng.owner_input(&p, r#"call-tool team {"action":"spawn","name":"w3","task":"x","model":"gpt"}"#.into(), vec![]);
    wait_for(&mut rx, "unknown model", |e| matches!(e, EngineEvent::Core(k, Event::ToolFinished { is_error: true, output, .. }) if k.agent == PRIMARY && output.contains("unknown model"))).await;
    eng.owner_input(&p, r#"call-tool team {"action":"spawn","name":"w4","task":"x","model":"pro","effort":"Low"}"#.into(), vec![]);
    wait_for(&mut rx, "spawn with effort", |e| tool_ok(e, PRIMARY, "spawned `w4` (on deepseek-v4-pro, effort low)")).await;
    eng.owner_input(&p, r#"call-tool team {"action":"spawn","name":"w5","task":"x","effort":"xhigh"}"#.into(), vec![]);
    wait_for(&mut rx, "unknown effort", |e| matches!(e, EngineEvent::Core(k, Event::ToolFinished { is_error: true, output, .. }) if k.agent == PRIMARY && output.contains("unknown effort"))).await;
    eng.owner_input(&p, r#"call-tool team {"action":"list"}"#.into(), vec![]);
    wait_for(&mut rx, "list effort", |e| tool_ok(e, PRIMARY, "deepseek-v4-pro, effort low")).await;
    // Persisted for restarts.
    let saved = Store::new(dir.join("ws")).load_projects();
    let w1 = saved[0].agents.iter().find(|a| a.name == "w1").unwrap();
    assert_eq!(w1.model.as_deref(), Some("deepseek-flash"));
    assert_eq!(w1.effort, None);
    assert!(w1.folder.as_ref().unwrap().ends_with("w1"));
    let w4 = saved[0].agents.iter().find(|a| a.name == "w4").unwrap();
    assert_eq!(w4.effort.as_deref(), Some("low"));
    assert!(!saved[0].agents.iter().any(|a| a.name == "w5"));
    eng.shutdown();
    wait_for(&mut rx, "stopped", |e| matches!(e, EngineEvent::Stopped)).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn primary_model_and_effort_at_creation() {
    let dir = std::env::temp_dir().join(format!("dl-engine-{}", dl_core::log::new_id()));
    let (eng, mut rx) = start(&dir);
    let err = eng.create_project_with("G", dir.join("g"), "hi", None, Some("xhigh".into())).await.unwrap_err();
    assert!(err.contains("unknown effort"), "{err}");
    let id = eng.create_project_with("F", dir.join("p"), "hi", Some("flash".into()), Some("low".into())).await.unwrap();
    let saved = Store::new(dir.join("ws")).load_projects();
    let p = saved.iter().find(|p| p.id == id).unwrap();
    assert!(!saved.iter().any(|p| p.name == "G"));
    let primary = p.agents.iter().find(|a| a.name == PRIMARY).unwrap();
    assert_eq!((primary.model.as_deref(), primary.effort.as_deref()), (Some("deepseek-flash"), Some("low")));
    eng.shutdown();
    wait_for(&mut rx, "stopped", |e| matches!(e, EngineEvent::Stopped)).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn standalone_sessions() {
    let dir = std::env::temp_dir().join(format!("dl-engine-{}", dl_core::log::new_id()));
    let (eng, mut rx) = start(&dir);
    eng.set_paused(false);
    let id = eng.create_project("P", dir.join("p"), "hello").await.unwrap();
    wait_for(&mut rx, "primary replies", |e| matches!(e, EngineEvent::Core(k, Event::AssistantDone { .. }) if k.agent == PRIMARY)).await;
    // A session in some folder: no team tools, nothing relayed to the project.
    let work = dir.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let s = eng.start_session(work.clone(), None).await.unwrap();
    assert_eq!(s.project, dl_engine::SESSIONS);
    eng.owner_input(&s, r#"call-tool team {"action":"list"}"#.into(), vec![]);
    wait_for(&mut rx, "no team tool", |e| matches!(e, EngineEvent::Core(k, Event::ToolFinished { is_error: true, .. }) if *k == s)).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let mut relayed = false;
    while let Ok(e) = rx.try_recv() {
        relayed |= matches!(e, EngineEvent::Core(k, Event::UserMessage { .. }) if k.project == id);
    }
    assert!(!relayed, "session input is not relayed to projects");
    // Sessions are never saved as projects; a second session gets its own name.
    assert_eq!(Store::new(dir.join("ws")).load_projects().len(), 1);
    let s2 = eng.start_session(work.clone(), None).await.unwrap();
    assert_ne!(s, s2);
    eng.close_session(&s2);
    wait_for(&mut rx, "closed", |e| matches!(e, EngineEvent::Core(k, Event::Exited) if *k == s2)).await;
    eng.shutdown();
    wait_for(&mut rx, "stopped", |e| matches!(e, EngineEvent::Stopped)).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn primary_asks_the_owner_workers_cannot() {
    let dir = std::env::temp_dir().join(format!("dl-engine-ask-{}", dl_core::log::new_id()));
    let (eng, mut rx) = start(&dir);
    eng.set_paused(false);
    let ask = r#"call-tool ask {\"questions\":[{\"question\":\"Which?\",\"type\":\"confirm\"}]}"#;
    let task = format!(r#"call-tool team {{"action":"spawn","name":"w1","task":"{ask}"}}"#);
    let id = eng.create_project("Ask", dir.join("projects").join("ask"), &task).await.unwrap();
    // The worker has no `ask` tool.
    wait_for(&mut rx, "worker ask fails", |e| matches!(e, EngineEvent::Core(k, Event::ToolFinished { is_error: true, .. }) if k.agent == "w1")).await;
    let primary = AgentKey::new(&id, PRIMARY);
    eng.owner_input(&primary, r#"call-tool ask {"questions":[{"header":"Fit","question":"Which fit?","type":"single","options":["Snug","Loose"]}]}"#.into(), vec![]);
    let EngineEvent::Question(k, req) = wait_for(&mut rx, "question", |e| matches!(e, EngineEvent::Question(..))).await else { unreachable!() };
    assert_eq!((k.agent.as_str(), req.agent.as_str()), (PRIMARY, PRIMARY));
    req.respond.send(vec![dl_core::ask::Answer { value: dl_core::ask::Reply::Chosen(vec!["Loose".into()]), note: String::new() }]).unwrap();
    wait_for(&mut rx, "answer reaches the primary", |e| tool_ok(e, PRIMARY, "q1 Fit: \"Loose\"")).await;
    eng.shutdown();
}
