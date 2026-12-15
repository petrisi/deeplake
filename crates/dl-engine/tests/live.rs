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

fn live_factory(model: &str, sessions: &std::path::Path) -> dl_engine::ConfigFactory {
    live_factory_mode(model, sessions, dl_core::safety::Mode::Standard)
}

/// `Strict` also asks before package installs (the test answers approvals itself).
fn live_factory_mode(model: &str, sessions: &std::path::Path, mode: dl_core::safety::Mode) -> dl_engine::ConfigFactory {
    let (m, sessions) = (model.to_string(), sessions.to_path_buf());
    Arc::new(move |_s: &dl_engine::AgentSpec| CoreConfig {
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
        safety: Some(dl_core::safety::SafetyConfig { mode, allow: vec![], confirm: vec![] }),
        approvals: None,
        pool: None,
        metadata: Default::default(),
    })
}

#[tokio::test]
#[ignore]
async fn live_primary_delegates_to_a_worker() {
    let model = std::env::var("DL_LIVE_MODEL").unwrap_or_else(|_| "deepseek-flash".into());
    let dir = std::env::temp_dir().join(format!("dl-live-engine-{}", dl_core::log::new_id()));
    let sessions = dir.join("sessions");
    let factory = live_factory(&model, &sessions);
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

/// Does the primary use `notify` on its own when it fans work out? Prints what it did.
#[tokio::test]
#[ignore]
async fn live_primary_fans_out_and_collects() {
    let model = std::env::var("DL_LIVE_MODEL").unwrap_or_else(|_| "deepseek-flash".into());
    let dir = std::env::temp_dir().join(format!("dl-live-fan-{}", dl_core::log::new_id()));
    let factory = live_factory(&model, &dir.join("sessions"));
    let (eng, mut rx) = dl_engine::start(provider(), factory, Store::new(dir.join("ws")));
    eng.set_paused(false);
    let root = dir.join("countries");
    let task = "Spawn two agents: `alpha` writes three facts about Finland into finland.txt, `beta` writes three facts \
                about Estonia into estonia.txt; each reports to you when done. When both have reported, write \
                summary.txt combining the two files, dismiss both agents and tell me you are done. Keep your own \
                model calls to a minimum while they work.";
    eng.create_project("Countries", root.clone(), task).await.unwrap();
    let (mut wakes, mut notify_calls, mut dismissed) = (0, vec![], 0);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(400);
    while tokio::time::Instant::now() < deadline && dismissed < 2 {
        let Ok(Some(e)) = tokio::time::timeout(Duration::from_secs(180), rx.recv()).await else { break };
        match e {
            EngineEvent::Core(k, Event::ToolStarted { name, arguments, .. }) if k.agent == PRIMARY && name == "notify" => {
                eprintln!("[primary] notify {arguments}");
                notify_calls.push(arguments);
            }
            EngineEvent::Core(k, Event::ToolFinished { output, .. }) => {
                eprintln!("[{}] → {}", k.agent, output.lines().next().unwrap_or(""));
                dismissed += (k.agent == PRIMARY && output.starts_with("dismissed")) as usize;
            }
            EngineEvent::Core(k, Event::UserMessage { source, text, .. }) if k.agent == PRIMARY => {
                if source != UserSource::Typed {
                    wakes += 1;
                    eprintln!("[primary] ← {:?} {}", source, text.lines().next().unwrap_or(""));
                }
            }
            EngineEvent::Approval(k, r) => panic!("unexpected approval for {}: {}", k.agent, r.command),
            EngineEvent::Core(k, Event::State(st)) if std::env::var("DL_LIVE_TRACE").is_ok() => eprintln!("[{}] state {st:?} t={:?}", k.agent, std::time::SystemTime::now()),
            EngineEvent::Core(k, Event::Error(e)) => eprintln!("[{}] ERROR {e}", k.agent),
            EngineEvent::Core(k, Event::Notice(e)) => eprintln!("[{}] notice {e}", k.agent),
            _ => {}
        }
    }
    // Let the final reply finish.
    let _ = tokio::time::timeout(Duration::from_secs(60), async {
        while let Some(e) = rx.recv().await {
            if matches!(e, EngineEvent::Core(ref k, Event::AssistantDone { .. }) if k.agent == PRIMARY) {
                break;
            }
        }
    })
    .await;
    eprintln!("model={model} notify calls={} primary messages/notices={wakes}", notify_calls.len());
    assert!(root.join("summary.txt").is_file(), "summary.txt written");
    assert_eq!(dismissed, 2, "both dismissed");
    eng.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A code team with the team-coordination skill (DL_SKILL_DIR = the pack's skills folder).
#[tokio::test]
#[ignore]
async fn live_code_team_with_worktrees() {
    let Ok(skill_dir) = std::env::var("DL_SKILL_DIR") else { panic!("set DL_SKILL_DIR to deeplake-skills/skills") };
    let model = std::env::var("DL_LIVE_MODEL").unwrap_or_else(|_| "deepseek-v4-pro".into());
    let dir = std::env::temp_dir().join(format!("dl-live-team-{}", dl_core::log::new_id()));
    let base = live_factory(&model, &dir.join("sessions"));
    let lib = Arc::new(dl_skills::Library::load(dl_skills::builtin::BUILTIN, &[(dl_skills::Layer::Pack, std::path::PathBuf::from(skill_dir))]));
    let factory: dl_engine::ConfigFactory = Arc::new(move |s: &dl_engine::AgentSpec| {
        let mut c = base(s);
        c.skills = Some(lib.clone());
        c.effort = None;
        c.max_steps = Some(60);
        c
    });
    let (eng, mut rx) = dl_engine::start(provider(), factory, Store::new(dir.join("ws")));
    eng.set_paused(false);
    let root = dir.join("textkit");
    let task = "Create a small Python package `textkit` in this folder with two modules, each written by its own agent \
                working in parallel: `textkit/case.py` with `snake(s: str) -> str` (\"Hello World\" -> \"hello_world\") \
                and `textkit/count.py` with `words(s: str) -> int`. Each module comes with pytest tests. Merge \
                everything, run all tests, and leave the repository clean.";
    eng.create_project("Textkit", root.clone(), task).await.unwrap();
    let (mut skill, mut folders, mut dismissed) = (false, vec![], 0);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(900);
    while tokio::time::Instant::now() < deadline {
        let Ok(Some(e)) = tokio::time::timeout(Duration::from_secs(240), rx.recv()).await else { break };
        match e {
            EngineEvent::Core(k, Event::ToolStarted { name, arguments, .. }) if k.agent == PRIMARY => {
                if name == "team" && arguments.contains("spawn") {
                    let a: serde_json::Value = serde_json::from_str(&arguments).unwrap_or_default();
                    eprintln!("[primary] spawn {} folder={} model={}", a["name"], a["folder"], a["model"]);
                    folders.push(a["folder"].as_str().unwrap_or("").to_string());
                }
                if name == "skill" {
                    eprintln!("[primary] skill {arguments}");
                    skill |= arguments.contains("team-coordination");
                }
                if name == "notify" {
                    eprintln!("[primary] notify {arguments}");
                }
            }
            EngineEvent::Core(k, Event::ToolFinished { output, is_error, .. }) => {
                if is_error {
                    eprintln!("[{}] ERROR {}", k.agent, output.lines().next().unwrap_or(""));
                }
                dismissed += (k.agent == PRIMARY && output.starts_with("dismissed")) as usize;
            }
            EngineEvent::Core(k, Event::UserMessage { source: UserSource::Peer, text, .. }) if k.agent == PRIMARY => {
                eprintln!("[primary] ← {}", text.lines().next().unwrap_or(""));
            }
            EngineEvent::Core(k, Event::AssistantDone { .. }) if k.agent == PRIMARY && dismissed >= 2 => break,
            EngineEvent::Approval(k, r) => {
                eprintln!("[{}] APPROVAL {} — {}", k.agent, r.command, r.reason);
                let _ = r.respond.send(dl_core::safety::Decision::Once);
            }
            _ => {}
        }
    }
    let git = |args: &[&str]| String::from_utf8_lossy(&std::process::Command::new("git").args(args).current_dir(&root).output().unwrap().stdout).to_string();
    let worktrees = git(&["worktree", "list"]);
    let branches = git(&["branch", "--list"]);
    let local_email = git(&["config", "--local", "--get", "user.email"]);
    eprintln!("worktrees:\n{worktrees}branches:\n{branches}local email: {local_email:?}");
    eprintln!("files: {:?}", std::fs::read_dir(root.join("textkit")).map(|d| d.filter_map(|e| e.ok()).map(|e| e.file_name()).collect::<Vec<_>>()));
    assert!(skill, "primary loaded team-coordination");
    assert!(folders.iter().filter(|f| f.contains(".worktrees")).count() >= 2, "{folders:?}");
    assert!(root.join("textkit").join("case.py").is_file() && root.join("textkit").join("count.py").is_file());
    assert_eq!(worktrees.lines().count(), 1, "worktrees removed");
    assert!(!local_email.contains("localhost"), "no invented identity");
    eng.shutdown();
}

/// Given an ambiguous brief, does the primary ask the owner with `ask` before spawning? Answers
/// with the recommendation (or the first option) and stops at the first spawn.
#[tokio::test]
#[ignore]
async fn live_primary_asks_before_spawning() {
    let model = std::env::var("DL_LIVE_MODEL").unwrap_or_else(|_| "deepseek-v4-pro".into());
    let dir = std::env::temp_dir().join(format!("dl-live-ask-{}", dl_core::log::new_id()));
    // Strict: an agent that tries to install software (it did: winget) gets an approval, denied below.
    let factory = live_factory_mode(&model, &dir.join("sessions"), dl_core::safety::Mode::Strict);
    let (eng, mut rx) = dl_engine::start(provider(), factory, Store::new(dir.join("ws")));
    eng.set_paused(false);
    let task = "Design a 3D-printable holder for my battery cells for spot welding and write welding instructions \
                with diagrams. Divide the work between agents as you see fit.";
    eng.create_project("Holder", dir.join("holder"), task).await.unwrap();
    let (mut asked, mut spawned_first) = (0, false);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(400);
    while tokio::time::Instant::now() < deadline {
        let Ok(Some(e)) = tokio::time::timeout(Duration::from_secs(240), rx.recv()).await else { break };
        match e {
            EngineEvent::Question(_, req) => {
                asked += 1;
                let mut answers = vec![];
                for q in &req.questions {
                    eprintln!("[ask] {} ({:?}) {} options={:?} recommended={:?} why={}", q.id, q.kind, q.question, q.options.iter().map(|o| &o.label).collect::<Vec<_>>(), q.recommended, q.why);
                    use dl_core::ask::{Kind, Reply};
                    let value = match q.kind {
                        Kind::Single | Kind::Confirm => Reply::Chosen(vec![q.recommended.first().cloned().unwrap_or_else(|| q.options[0].label.clone())]),
                        Kind::Multi => Reply::Chosen(if q.recommended.is_empty() { vec![q.options[0].label.clone()] } else { q.recommended.clone() }),
                        Kind::Text => Reply::Text(if q.default.is_empty() { "your call".into() } else { q.default.clone() }),
                        Kind::Number => Reply::Number(q.default.parse().unwrap_or(q.min.unwrap_or(1.0))),
                    };
                    answers.push(dl_core::ask::Answer { value, note: String::new() });
                }
                let _ = req.respond.send(answers);
            }
            EngineEvent::Core(k, Event::ToolStarted { name, arguments, .. }) if k.agent == PRIMARY => {
                eprintln!("[primary] {name} {}", arguments.chars().take(160).collect::<String>());
                if name == "team" && arguments.contains("spawn") {
                    spawned_first = asked == 0;
                    break;
                }
            }
            EngineEvent::Approval(_, r) => {
                eprintln!("[approval] {} → deny", r.command);
                let _ = r.respond.send(dl_core::safety::Decision::Deny);
            }
            _ => {}
        }
    }
    eng.shutdown();
    let _ = tokio::time::timeout(Duration::from_secs(60), async { while let Some(e) = rx.recv().await { if matches!(e, EngineEvent::Stopped) { break } } }).await;
    let _ = std::fs::remove_dir_all(&dir);
    assert!(asked > 0, "the primary asked the owner");
    assert!(!spawned_first, "it asked before spawning");
}
