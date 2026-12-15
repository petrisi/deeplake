//! `notify` wake-ups on the mock model.

use dl_core::log::UserSource;
use dl_core::tools::ShellKind;
use dl_core::{CoreConfig, Event};
use dl_engine::store::Store;
use dl_engine::{AgentKey, EngineEvent, EngineHandle, PRIMARY};
use dl_provider::mock::MockProvider;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc::UnboundedReceiver;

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

/// A project with idle workers w1 and w2.
async fn setup() -> (EngineHandle, UnboundedReceiver<EngineEvent>, String, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("dl-notify-{}", dl_core::log::new_id()));
    let (eng, mut rx) = dl_engine::start(Arc::new(MockProvider { delay: Duration::from_millis(1) }), factory(), Store::new(dir.join("ws")));
    eng.set_paused(false);
    let id = eng.create_project("N", dir.join("p"), r#"call-tool team {"action":"spawn","name":"w1","task":"hello"}"#).await.unwrap();
    let p = AgentKey::new(&id, PRIMARY);
    wait(&mut rx, "w1", |e| tool(e, PRIMARY, "spawned `w1`")).await;
    eng.owner_input(&p, r#"call-tool team {"action":"spawn","name":"w2","task":"hello"}"#.into(), vec![]);
    wait(&mut rx, "w2", |e| tool(e, PRIMARY, "spawned `w2`")).await;
    idle(&eng, &mut rx).await;
    (eng, rx, id, dir)
}

async fn wait(rx: &mut UnboundedReceiver<EngineEvent>, what: &str, mut f: impl FnMut(&EngineEvent) -> bool) {
    loop {
        match tokio::time::timeout(Duration::from_secs(20), rx.recv()).await {
            Ok(Some(e)) if f(&e) => return,
            Ok(Some(_)) => {}
            _ => panic!("timed out waiting for {what}"),
        }
    }
}

/// Drain events until every agent is idle for a moment; returns the primary's user messages.
async fn idle(eng: &EngineHandle, rx: &mut UnboundedReceiver<EngineEvent>) -> Vec<(UserSource, String)> {
    let mut msgs = vec![];
    let mut quiet = 0;
    while quiet < 4 {
        match tokio::time::timeout(Duration::from_millis(100), rx.recv()).await {
            Ok(Some(EngineEvent::Core(k, Event::UserMessage { source, text, .. }))) if k.agent == PRIMARY => msgs.push((source, text)),
            Ok(Some(_)) => quiet = 0,
            _ if eng.busy().is_empty() => quiet += 1,
            _ => quiet = 0,
        }
    }
    msgs
}

fn tool(e: &EngineEvent, agent: &str, needle: &str) -> bool {
    matches!(e, EngineEvent::Core(k, Event::ToolFinished { output, .. }) if k.agent == agent && output.contains(needle))
}

#[tokio::test]
async fn reports_wake_once_when_all_are_in() {
    let (eng, mut rx, id, dir) = setup().await;
    let p = AgentKey::new(&id, PRIMARY);
    eng.owner_input(&p, r#"call-tool notify {"action":"reports","agents":["w1","w2"],"note":"merge them"}"#.into(), vec![]);
    wait(&mut rx, "set", |e| tool(e, PRIMARY, "set #")).await;
    idle(&eng, &mut rx).await;
    eng.owner_input(&AgentKey::new(&id, "w1"), r#"call-tool message {"to":["primary"],"text":"r1"}"#.into(), vec![]);
    let msgs = idle(&eng, &mut rx).await;
    assert!(msgs.is_empty(), "held, primary not woken: {msgs:?}");
    eng.owner_input(&AgentKey::new(&id, "w2"), r#"call-tool message {"to":["primary"],"text":"r2"}"#.into(), vec![]);
    let msgs = idle(&eng, &mut rx).await;
    let srcs: Vec<&UserSource> = msgs.iter().map(|(s, _)| s).collect();
    // Owner notices about w1/w2, both reports, then the wake-up notice: one turn.
    assert!(msgs.iter().any(|(s, t)| *s == UserSource::Peer && t.ends_with("r1")), "{msgs:?}");
    assert!(msgs.iter().any(|(s, t)| *s == UserSource::Peer && t.ends_with("r2")), "{msgs:?}");
    let last = msgs.last().unwrap();
    assert!(last.1.contains("all reports are in (w1, w2)") && last.1.contains("merge them"), "{srcs:?} {msgs:?}");
    eng.shutdown();
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn idle_wakes_with_last_replies() {
    let (eng, mut rx, id, dir) = setup().await;
    let p = AgentKey::new(&id, PRIMARY);
    eng.owner_input(&p, r#"call-tool notify {"action":"idle","agents":["w1"]}"#.into(), vec![]);
    wait(&mut rx, "set", |e| tool(e, PRIMARY, "set #")).await;
    idle(&eng, &mut rx).await;
    eng.owner_input(&AgentKey::new(&id, "w1"), "hello again".into(), vec![]);
    let msgs = idle(&eng, &mut rx).await;
    let last = msgs.last().expect("primary woken");
    assert!(last.1.contains("w1 finished its turn") && last.1.contains("last reply of w1") && last.1.contains("Mock reply"), "{msgs:?}");
    eng.shutdown();
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn timers_fire_or_are_skipped_after_a_wake() {
    // SAFETY: only this test binary reads it; set before any timer starts.
    unsafe { std::env::set_var("DL_TEST_MINUTE_MS", "300") };
    let (eng, mut rx, id, dir) = setup().await;
    let p = AgentKey::new(&id, PRIMARY);
    eng.owner_input(&p, r#"call-tool notify {"action":"timer","minutes":1,"note":"check the team"}"#.into(), vec![]);
    wait(&mut rx, "set", |e| tool(e, PRIMARY, "set #")).await;
    let msgs = idle(&eng, &mut rx).await;
    let msgs = if msgs.iter().any(|(_, t)| t.contains("timer")) { msgs } else { idle(&eng, &mut rx).await };
    assert!(msgs.iter().any(|(_, t)| t.contains("1-minute timer") && t.contains("check the team")), "{msgs:?}");
    // Woken by a message before it fires: skipped.
    eng.owner_input(&p, r#"call-tool notify {"action":"timer","minutes":2}"#.into(), vec![]);
    wait(&mut rx, "set 2", |e| tool(e, PRIMARY, "set #")).await;
    idle(&eng, &mut rx).await;
    eng.owner_input(&AgentKey::new(&id, "w1"), r#"call-tool message {"to":["primary"],"text":"progress"}"#.into(), vec![]);
    idle(&eng, &mut rx).await;
    tokio::time::sleep(Duration::from_millis(800)).await;
    let msgs = idle(&eng, &mut rx).await;
    assert!(!msgs.iter().any(|(_, t)| t.contains("timer")), "{msgs:?}");
    eng.shutdown();
    let _ = std::fs::remove_dir_all(dir);
}
