mod artifacts;
mod config;
mod doctor;
mod embedcfg;
mod historycmd;
mod mcpcmd;
mod skillcmd;
mod webcmd;

use clap::{Parser, Subcommand};
use dl_core::{CoreConfig, tools::ShellKind};
use dl_provider::mock::MockProvider;
use dl_provider::models::{self, Registry};
use dl_provider::openai::OpenAiProvider;
use dl_provider::Provider;
use std::sync::Arc;

#[derive(Parser)]
#[command(
    name = "deeplake",
    version = env!("DEEPLAKE_VERSION"),
    long_version = concat!(env!("DEEPLAKE_VERSION"), "\ntarget:  ", env!("DEEPLAKE_TARGET"), "\nprofile: ", env!("DEEPLAKE_PROFILE")),
    about = "Agent harness for the DeepSeek API"
)]
struct Cli {
    /// Model id (default: config `model`, else registry role "main").
    #[arg(long, short, global = true)]
    model: Option<String>,
    /// Reasoning effort: low, high (default) or max.
    #[arg(long, global = true)]
    effort: Option<String>,
    /// Use the offline mock provider instead of the API.
    #[arg(long)]
    mock: bool,
    /// Do not write a session log file.
    #[arg(long)]
    no_save: bool,
    /// Continue the most recent session started in this directory.
    #[arg(long, short = 'c')]
    r#continue: bool,
    /// Resume a session by id (prefix is enough; see `deeplake sessions`).
    #[arg(long, short = 'r', value_name = "ID")]
    resume: Option<String>,
    /// Optional agent name stored in the session metadata (single-session mode).
    #[arg(long)]
    name: Option<String>,
    /// One session in the current folder, without projects (implied by --continue and --resume).
    #[arg(long)]
    single: bool,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// Download the local embedding model (and optionally the reranker), verified by SHA-256.
    Install {
        #[arg(long)]
        reranker: bool,
    },
    /// Show local search models and whether they are installed.
    Status,
}

#[derive(Subcommand)]
enum Cmd {
    /// Check connectivity; with --probe, test every registry model's capabilities.
    Doctor {
        /// Probe streaming, reasoning, tool calls and effort for each model.
        #[arg(long)]
        probe: bool,
        /// Comma-separated model ids to probe (default: all text models in the registry).
        #[arg(long, value_delimiter = ',')]
        models: Option<Vec<String>>,
    },
    /// List saved sessions (most recent first).
    Sessions {
        /// Only sessions started in the current directory.
        #[arg(long)]
        here: bool,
        /// Also subagents' own session logs (hidden by default).
        #[arg(long)]
        all: bool,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Skill library: list, search, show, validate, paths, eject.
    Skill {
        #[command(subcommand)]
        action: skillcmd::SkillCmd,
    },
    /// Past sessions: search, show, digest, reindex.
    History {
        #[command(subcommand)]
        action: historycmd::HistoryCmd,
    },
    /// Learnings (durable facts): add, search, list, verify, rm.
    Learn {
        #[command(subcommand)]
        action: historycmd::LearnCmd,
    },
    /// Use an MCP server for a task: list its tools, call one, disconnect (servers in mcp.json).
    Mcp {
        /// Another mcp.json (default: the one in deeplake's config folder).
        #[arg(long, global = true)]
        config: Option<std::path::PathBuf>,
        #[command(subcommand)]
        what: mcpcmd::McpCmd,
    },
    /// Web search, page scraping and image search (serper.dev; key in SERPER_API_KEY).
    Web {
        #[command(subcommand)]
        what: webcmd::WebCmd,
    },
    /// Retrieval evaluation: measure skill search quality on a query set.
    Eval {
        #[command(subcommand)]
        what: skillcmd::EvalCmd,
    },
    /// Print the effective model registry, endpoints and roles; install local search models.
    Models {
        #[command(subcommand)]
        action: Option<ModelsCmd>,
    },
    /// Write a sample config file if none exists and print its path.
    Config,
}

struct Settings {
    cfg: config::Config,
}

impl Settings {
    /// One client per configured endpoint (each capped at its slots), routed by model id.
    fn provider(&self) -> anyhow::Result<dl_provider::router::Router> {
        let mut eps: std::collections::BTreeMap<String, Arc<dyn Provider>> = std::collections::BTreeMap::new();
        for (name, e) in config::endpoints(&self.cfg) {
            // A missing key is not fatal here: a server that needs one answers 401 when used.
            let key = e.api_key_env.as_ref().and_then(|var| std::env::var(var).ok()).unwrap_or_default();
            let client: Arc<dyn Provider> = Arc::new(OpenAiProvider::new(name.clone(), e.url, key)?);
            eps.insert(name, Arc::new(dl_provider::limit::LimitedProvider::new(client, e.slots.unwrap_or(1))));
        }
        Ok(dl_provider::router::Router::new(eps, "deepseek"))
    }

    /// Client for account calls (balance) on the `deepseek` endpoint.
    fn balance_client(&self) -> Option<OpenAiProvider> {
        let e = config::endpoints(&self.cfg).remove("deepseek")?;
        let key = std::env::var(e.api_key_env.as_deref()?).ok()?;
        OpenAiProvider::new("deepseek", e.url, key).ok()
    }
}

/// Subagents that may run at once: the slots of the subagent model's endpoint. The parent waits
/// inside its `agent` call meanwhile, and the endpoint's limit caps everyone together anyway.
/// Settings shared by single-session agents and project agents.
fn base_core_config(cfg: &config::Config, model: &str, effort: Option<String>, cwd: std::path::PathBuf, sessions_dir: Option<std::path::PathBuf>) -> CoreConfig {
    let shell = match cfg.shell.as_deref() {
        Some("pwsh") | Some("powershell") => ShellKind::Pwsh,
        Some("bash") => ShellKind::Bash,
        _ => ShellKind::platform_default(),
    };
    let library = dl_skills::Library::load(dl_skills::builtin::BUILTIN, &config::skill_roots(cfg, &cwd));
    let mut metadata = std::collections::BTreeMap::new();
    metadata.insert("deeplake_version".into(), serde_json::json!(env!("DEEPLAKE_VERSION")));
    CoreConfig {
        model: model.to_string(),
        shell,
        cwd,
        sessions_dir,
        resume: None,
        effort,
        compact_at: cfg.compact_at.unwrap_or(160_000),
        keep_recent_tokens: cfg.keep_recent_tokens.unwrap_or(20_000),
        cache_ttl_secs: cfg.cache_ttl_secs.unwrap_or(1200),
        parallel_tools: cfg.parallel_tools.unwrap_or(true),
        tool_concurrency: cfg.tool_concurrency.unwrap_or(3),
        skills: Some(Arc::new(library)),
        skill_hint_min_score: if cfg.skill_hints.unwrap_or(true) { Some(cfg.skill_hint_min_score.unwrap_or(skillcmd::DEFAULT_HINT_SCORE)) } else { None },
        embeddings: embedcfg::config(cfg),
        subagent: None,
        max_steps: None,
        role_prompt: None,
        shared_embedder: None,
        mcp_pool: None,
        safety: Some(dl_core::safety::SafetyConfig {
            mode: dl_core::safety::Mode::parse(cfg.safety.as_deref().unwrap_or("standard")),
            allow: cfg.safety_allow.clone().unwrap_or_default(),
            confirm: cfg.safety_confirm.clone().unwrap_or_default(),
        }),
        approvals: None,
        pool: None,
        memory: None,
        metadata,
    }
}

fn memory_config(cfg: &config::Config, mock: bool) -> dl_core::MemoryConfig {
    let paths = historycmd::paths(cfg);
    dl_core::MemoryConfig {
        sync: historycmd::sync_enabled(cfg, &paths),
        paths,
        digests: cfg.digests.unwrap_or(true) && !mock,
        idle_minutes: cfg.digest_idle_minutes.unwrap_or(10),
        catch_up: cfg.digest_catch_up.unwrap_or(3),
        hint_min_score: if cfg.history_hints.unwrap_or(true) { Some(cfg.history_hint_min_score.unwrap_or(dl_core::HISTORY_HINT_BM25)) } else { None },
    }
}

/// Core settings for a project agent: the primary keeps memory (digests); workers don't.
fn project_factory(cfg: Arc<config::Config>, model: String, effort: Option<String>, mock: bool, sessions_dir: Option<std::path::PathBuf>) -> dl_engine::ConfigFactory {
    Arc::new(move |spec: &dl_engine::AgentSpec| {
        let reg = models::registry();
        let m = spec.model.clone().unwrap_or_else(|| match spec.role {
            dl_engine::Role::Primary => model.clone(),
            dl_engine::Role::Worker => reg.role("worker").map(String::from).unwrap_or_else(|| model.clone()),
        });
        // Skills from the project root (its .deeplake/skills), whatever folder the agent works in.
        let mut c = base_core_config(&cfg, &m, effort.clone(), spec.root.clone(), sessions_dir.clone());
        if spec.role == dl_engine::Role::Primary && sessions_dir.is_some() {
            let mut mc = memory_config(&cfg, mock);
            if !spec.first_primary {
                // One catch-up and knowledge sync per process.
                mc.catch_up = 0;
                mc.sync = false;
            }
            c.memory = Some(mc);
        }
        c
    })
}

fn subagent_parallel(cfg: &config::Config, sub: &str) -> usize {
    let ep = models::lookup(sub).map(|i| i.endpoint.clone()).unwrap_or_else(|| "deepseek".into());
    config::endpoints(cfg).get(&ep).and_then(|e| e.slots).unwrap_or(1)
}

/// Session logs keep everything verbatim (commands, output, anything a command printed), so
/// deeplake's data and cache folders are kept private to the user on Unix: `0700` on the
/// `deeplake` folder itself makes everything below it (sessions, artifacts, knowledge, history
/// index) unreachable for other local users, whatever the umask made the files. A missing folder
/// is created 0700; Windows' per-user folders are private already.
fn private_data_dirs() {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::fs::DirBuilderExt;
        for base in [dl_dirs::data_local_dir(), dl_dirs::cache_dir()].into_iter().flatten() {
            let d = base.join("deeplake");
            if !d.exists() {
                // First run: create it private (its parents with the usual mode), so nothing
                // written before the next start is readable by others.
                if let Some(parent) = d.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::DirBuilder::new().mode(0o700).create(&d);
                continue;
            }
            // Only the owner may change the mode: a folder that isn't ours fails quietly.
            if let Ok(m) = std::fs::metadata(&d)
                && m.is_dir()
                && m.permissions().mode() & 0o077 != 0
            {
                let _ = std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o700));
            }
        }
    }
}

fn main() -> anyhow::Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let res = rt.block_on(real_main());
    // Dropping the runtime waits for every spawn_blocking task. A blocking task that never ends
    // (e.g. a read on a pipe that stays open) would keep the process alive after the UI closed.
    let t = std::time::Instant::now();
    rt.shutdown_timeout(std::time::Duration::from_secs(1));
    if std::env::var_os("DEEPLAKE_DEBUG_SHUTDOWN").is_some() {
        eprintln!("runtime shutdown took {:?}", t.elapsed());
    }
    res
}

async fn real_main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    private_data_dirs();
    let (cfg, overrides) = config::load()?;
    let refs: Vec<&str> = overrides.iter().map(String::as_str).collect();
    models::init(Registry::load(&refs).map_err(|e| anyhow::anyhow!("model registry: {e}"))?);
    let reg = models::registry();
    let model = cli
        .model
        .clone()
        .or_else(|| cfg.model.clone())
        .or_else(|| reg.role("main").map(String::from))
        .ok_or_else(|| anyhow::anyhow!("no model: set `model` in config.toml or a `main` role in models.toml"))?;
    let effort = cli.effort.clone().or_else(|| cfg.effort.clone());
    let s = Settings { cfg };

    match cli.cmd {
        Some(Cmd::Doctor { probe, models }) => {
            let p = s.provider()?;
            println!("deeplake: {}", env!("DEEPLAKE_VERSION"));
            println!("system:   {}", dl_core::platform_summary());
            for (name, e) in config::endpoints(&s.cfg) {
                println!("endpoint: {name:<8} {} (slots {})", e.url, e.slots.unwrap_or(1));
            }
            println!(
                "web:      {}",
                if std::env::var(webcmd::KEY_VAR).is_ok_and(|k| !k.trim().is_empty()) { format!("{} set (deeplake web …)", webcmd::KEY_VAR) } else { format!("{} not set (web search unavailable)", webcmd::KEY_VAR) }
            );
            if let Some(c) = s.balance_client() {
                println!("balance:  {}", c.balance().await.unwrap_or_else(|e| format!("unavailable ({e})")));
            }
            if probe {
                doctor::probe(Arc::new(p), models, 1).await
            } else {
                println!("model:    {model}");
                doctor::quick(&p, &model).await
            }
        }
        Some(Cmd::Models { action: Some(ModelsCmd::Install { reranker }) }) => {
            let ec = embedcfg::config(&s.cfg).ok_or_else(|| anyhow::anyhow!("embeddings are disabled in config"))?;
            embedcfg::load_embedder(&ec.model, true)?;
            if reranker {
                embedcfg::load_reranker(true)?;
            }
            println!("installed in {}", dl_embed::models::models_dir().display());
            Ok(())
        }
        Some(Cmd::Models { action: Some(ModelsCmd::Status) }) => {
            for m in [dl_embed::models::GRANITE, dl_embed::models::GTE, dl_embed::models::reranker()] {
                let st = if m.is_installed() { "installed" } else { "not installed" };
                println!("{:<16} {:<14} {:>4} MB  {}  {}@{}", m.name, st, m.total_size() / 1_000_000, m.license, m.repo, &m.revision[..10]);
            }
            Ok(())
        }
        Some(Cmd::Models { action: None }) => {
            println!("registry verified_at {}", reg.meta.verified_at);
            for m in &reg.models {
                println!(
                    "{:<28} {:<7} ctx={:<7} vision={:<5} thinking={:<7} {}",
                    m.id,
                    m.endpoint,
                    m.context,
                    m.vision,
                    format!("{:?}", m.thinking).to_lowercase(),
                    m.notes
                );
            }
            println!("\nroles:");
            for (r, m) in &reg.roles {
                println!("  {r:<11} {m}");
            }
            Ok(())
        }
        Some(Cmd::Sessions { here, all, limit }) => {
            let Some(dir) = s.cfg.sessions_dir.clone().or_else(dl_core::default_sessions_dir) else { return Ok(()) };
            let cwd = std::env::current_dir()?.display().to_string();
            for x in dl_core::sessions::list(&dir).into_iter().filter(|x| (!here || x.cwd == cwd) && (all || !x.is_subagent())).take(limit) {
                let first: String = x.first_user.chars().take(60).collect();
                let name = x.agent_name.map(|n| format!(" [{n}]")).unwrap_or_default();
                println!("{}  {}  {:>3} msgs  {:<18} {}{}  — {}", &x.id, x.created, x.turns, x.model, x.cwd, name, first);
            }
            Ok(())
        }
        Some(Cmd::Skill { action }) => skillcmd::run(action, &s.cfg),
        Some(Cmd::History { action }) => {
            historycmd::history(action, &s.cfg, || Ok(Arc::new(s.provider()?) as Arc<dyn Provider>)).await
        }
        Some(Cmd::Learn { action }) => historycmd::learn(action, &s.cfg),
        Some(Cmd::Web { what }) => webcmd::run(what).await,
        Some(Cmd::Mcp { config, what }) => {
            let code = mcpcmd::run(what, mcpcmd::Opts { config }).await?;
            if code != 0 {
                use std::io::Write;
                let _ = std::io::stdout().flush();
                std::process::exit(code);
            }
            Ok(())
        }
        Some(Cmd::Eval { what }) => skillcmd::eval(what, &s.cfg),
        Some(Cmd::Config) => {
            match config::ensure_sample() {
                Some(p) => println!("created {}", p.display()),
                None => println!("{}", config::config_dir().map(|d| d.join("config.toml").display().to_string()).unwrap_or_default()),
            }
            Ok(())
        }
        None if !(cli.single || cli.resume.is_some() || cli.r#continue) => {
            let provider: Arc<dyn Provider> = if cli.mock { Arc::new(MockProvider::default()) } else { Arc::new(s.provider()?) };
            let name = provider.name().to_string();
            let sessions_dir = if cli.no_save { None } else { s.cfg.sessions_dir.clone().or_else(dl_core::default_sessions_dir) };
            let store_dir = dl_engine::store::Store::default_dir().ok_or_else(|| anyhow::anyhow!("no data folder"))?;
            let store = dl_engine::store::Store::new(store_dir);
            let base_dir = store.load_workspace().last_base.unwrap_or(std::env::current_dir()?);
            let paths = sessions_dir.clone().map(|d| {
                let p = historycmd::paths(&s.cfg);
                let sync = historycmd::sync_enabled(&s.cfg, &p);
                dl_tui::MemPaths { sessions: d, knowledge: p.knowledge, sync }
            });
            // Balance on the top bar, refreshed every 5 minutes.
            let (btx, brx) = tokio::sync::watch::channel(None);
            if !cli.mock {
                if let Some(c) = s.balance_client() {
                    tokio::spawn(async move {
                        loop {
                            if let Ok(b) = c.balance().await {
                                let _ = btx.send(Some(b));
                            }
                            tokio::time::sleep(std::time::Duration::from_secs(300)).await;
                        }
                    });
                }
            }
            let cfg = Arc::new(s.cfg);
            let factory = project_factory(cfg, model.clone(), effort, cli.mock, sessions_dir);
            let (engine, events) = dl_engine::start(provider, factory, store);
            dl_tui::run_projects(engine, events, dl_tui::shell::ShellOpts { model, provider: name, base_dir, paths, balance: Some(brx) }).await
        }
        None => {
            // Each endpoint caps its own in-flight requests (its slots), shared by the agent and its subagents.
            let provider: Arc<dyn Provider> = if cli.mock { Arc::new(MockProvider::default()) } else { Arc::new(s.provider()?) };
            let sessions_dir = if cli.no_save { None } else { s.cfg.sessions_dir.clone().or_else(dl_core::default_sessions_dir) };
            let cwd = std::env::current_dir()?;
            let (approvals, approvals_rx) = dl_core::safety::Approvals::new();
            let resume = match (&cli.resume, cli.r#continue, &sessions_dir) {
                (Some(id), _, Some(dir)) => Some(dl_core::sessions::find(dir, id).map_err(|e| anyhow::anyhow!(e))?.path),
                (None, true, Some(dir)) => Some(
                    dl_core::sessions::latest_for_cwd(dir, &cwd)
                        .ok_or_else(|| anyhow::anyhow!("no previous session in {}", cwd.display()))?
                        .path,
                ),
                (Some(_), _, None) | (None, true, None) => anyhow::bail!("sessions are not saved (--no-save)"),
                _ => None,
            };
            let mut cfg = base_core_config(&s.cfg, &model, effort, cwd, sessions_dir);
            if let Some(l) = &cfg.skills {
                for (p, e) in &l.errors {
                    eprintln!("skill library: {}: {e}", p.display());
                }
            }
            cfg.resume = resume;
            if let Some(n) = cli.name {
                cfg.metadata.insert("agent_name".into(), serde_json::json!(n));
            }
            cfg.subagent = s.cfg.subagents.unwrap_or(true).then(|| {
                let sub = reg.role("subagent").unwrap_or(&model).to_string();
                dl_core::subagent::SubagentConfig { max_parallel: subagent_parallel(&s.cfg, &sub), model: sub, max_steps: s.cfg.subagent_max_steps.unwrap_or(40) }
            });
            cfg.approvals = Some(approvals.clone());
            cfg.memory = (!cli.no_save).then(|| memory_config(&s.cfg, cli.mock));
            let name = provider.name().to_string();
            let picker_paths = cfg.sessions_dir.clone().map(|d| {
                let p = historycmd::paths(&s.cfg);
                let sync = historycmd::sync_enabled(&s.cfg, &p);
                dl_tui::MemPaths { sessions: d, knowledge: p.knowledge, sync }
            });
            let (mut cfg, mut approvals_rx) = (cfg, approvals_rx);
            loop {
                let core = dl_core::spawn(provider.clone(), cfg.clone());
                let next = dl_tui::run(core, model.clone(), name.clone(), Some(approvals_rx), picker_paths.clone()).await?;
                // `/sessions` → Enter: resume the chosen session in a fresh core.
                let Some(path) = next else { return Ok(()) };
                let (a, rx) = dl_core::safety::Approvals::new();
                cfg.approvals = Some(a);
                cfg.resume = Some(path);
                approvals_rx = rx;
            }
        }
    }
}
