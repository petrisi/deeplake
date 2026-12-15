//! Live engine scenario on the DeepSeek API. Opt-in (spends tokens):
//!   DEEPLAKE_API_KEY=sk-... cargo test -p dl-engine --test live -- --ignored --nocapture
//! DL_LIVE_MODEL overrides the model (default: deepseek-flash).

use dl_core::log::UserSource;
use dl_core::tools::ShellKind;
use dl_core::{CoreConfig, Event};
use dl_engine::store::Store;
use dl_engine::{EngineEvent, PRIMARY};
use std::sync::Arc;
use std::time::Duration;

fn provider() -> Arc<dyn dl_provider::Provider> {
    let key = std::env::var("DEEPLAKE_API_KEY").expect("DEEPLAKE_API_KEY");
    Arc::new(dl_provider::openai::OpenAiProvider::new("deepseek", "https://api.deepseek.com", key).unwrap())
}

#[tokio::test]
#[ignore]
async fn live_primary_delegates_to_a_worker() {
    let model = std::env::var("DL_LIVE_MODEL").unwrap_or_else(|_| "deepseek-flash".into());
    let dir = std::env::temp_dir().join(format!("dl-live-engine-{}", dl_core::log::new_id()));
    let sessions = dir.join("sessions");
    let m = model.clone();
    let factory: dl_engine::ConfigFactory = Arc::new(move |_s: &dl_engine::AgentSpec| CoreConfig {
        model: m.clone(),
        shell: ShellKind::platform_default(),
        cwd: std::env::temp_dir(),
        sessions_dir: Some(sessions.clone()),
        resume: None,
        effort: Some("low".into()),
        compact_at: 160_000,
        keep_recent_tokens: 20_000,
        cache_ttl_secs: 1200,
        parallel_tools: true,
        tool_concurrency: 3,
        skills: None,
        skill_hint_min_score: None,
        memory: None,
        embeddings: None,
        subagent: None,
        max_steps: Some(30),
        role_prompt: None,
        shared_embedder: None,
        mcp_pool: None,
        safety: Some(dl_core::safety::SafetyConfig { mode: dl_core::safety::Mode::Standard, allow: vec![], confirm: vec![] }),
        approvals: None,
        pool: None,
        metadata: Default::default(),
    });
    let (eng, mut rx) = dl_engine::start(provider(), factory, Store::new(dir.join("ws")));
    eng.set_paused(false);
    let root = dir.join("haiku");
    let task = "Delegate this to a worker agent named `poet`: write a three-line haiku about a lake into the file \
                haiku.txt in the project folder, then report back. When poet has reported, check that haiku.txt \
                exists, dismiss poet, and tell me the haiku.";
    eng.create_project("Haiku", root.clone(), task).await.unwrap();
    let (mut spawned, mut reported, mut dismissed, mut final_text) = (false, false, false, String::new());
    let mut primary_text = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(300);
    while tokio::time::Instant::now() < deadline {
        let Ok(Some(e)) = tokio::time::timeout(Duration::from_secs(120), rx.recv()).await else { break };
        match e {
            EngineEvent::Core(k, Event::ToolFinished { output, is_error, .. }) => {
                eprintln!("[{}] tool → {}{}", k.agent, if is_error { "ERROR " } else { "" }, output.lines().next().unwrap_or(""));
                spawned |= k.agent == PRIMARY && output.contains("spawned `poet`");
                dismissed |= k.agent == PRIMARY && output.contains("dismissed `poet`");
            }
            EngineEvent::Core(k, Event::UserMessage { source: UserSource::Peer, text, .. }) if k.agent == PRIMARY => {
                eprintln!("[primary] ← {}", text.replace('\n', " / "));
                reported = true;
            }
            EngineEvent::Core(k, Event::TextDelta(d)) if k.agent == PRIMARY => primary_text.push_str(&d),
            EngineEvent::Core(k, Event::AssistantDone { .. }) if k.agent == PRIMARY => {
                if !primary_text.trim().is_empty() {
                    final_text = std::mem::take(&mut primary_text);
                }
                if dismissed {
                    break;
                }
            }
            EngineEvent::Approval(k, r) => panic!("unexpected approval for {}: {}", k.agent, r.command),
            _ => {}
        }
    }
    eprintln!("final: {final_text}");
    assert!(spawned, "primary spawned poet");
    assert!(reported, "poet reported to primary");
    assert!(root.join("haiku.txt").is_file(), "haiku.txt written");
    assert!(dismissed, "primary dismissed poet");
    eng.shutdown();
    let _ = tokio::time::timeout(Duration::from_secs(60), async { while let Some(e) = rx.recv().await { if matches!(e, EngineEvent::Stopped) { break } } }).await;
    let _ = std::fs::remove_dir_all(&dir);
}
