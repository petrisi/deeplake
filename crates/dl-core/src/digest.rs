//! Session digests: a structured, searchable summary of each session, written to the knowledge folder.

use dl_memory::{SessionInfo, files, redact::redact};
use dl_provider::{ChatRequest, Message, Provider, StreamEvent, Usage, models};
use std::path::{Path, PathBuf};

const INTRO: &str = "You write the archival digest of one session of a coding and system-maintenance agent. \
Future sessions search these digests to avoid redoing work, so capture what would save time later.";

const FORMAT: &str = "Output exactly this format:

TITLE: <specific one-line title, max 80 chars, e.g. \"Fix NFS stale handles on nas01 after export change\">
TAGS: <5-10 lowercase comma-separated keywords: technologies, hosts, components, problem types>

## Goal
What the user wanted.
## Outcome
What was achieved and the final state; say clearly if unfinished and what remains.
## Learned
Durable facts worth knowing next time (system layout, root causes, gotchas, versions): one bullet per \
self-contained fact, starting with its subjects in brackets, e.g. \
`- [nas01, nfs] Exports on nas01 live in /etc/exports.d, not /etc/exports.` Session-specific details, and facts about the agent's own tools or \
anything obvious from the environment, do not belong here; write \"none\" if nothing qualifies.
## Commands that worked
Exact commands, file edits or procedures that solved things (fenced blocks).
## Dead ends
What was tried and failed, and why.
## Files and hosts
Files, directories, services, hosts and URLs that were involved.

Rules: be specific and factual; keep exact identifiers, paths, commands and error messages; never invent; \
omit pleasantries; write \"none\" for empty sections; under about 600 words. Never include secrets.";

pub struct DigestResult {
    pub path: PathBuf,
    pub title: String,
    pub model: String,
    pub usage: Option<Usage>,
    /// Written from the condensed log: the full context gave no usable reply.
    pub condensed: bool,
}

/// The last message of a session's own context, asking for its digest.
pub fn context_prompt() -> String {
    format!(
        "{} This session is ending. Do not continue the work and do not call tools: your whole reply is the archival \
         digest of this session, from its first message to its last, including what earlier summaries cover. Future \
         sessions search these digests to avoid redoing work, so capture what would save time later.\n\n{FORMAT}",
        crate::log::NOTICE
    )
}

/// Request for the digest of a session that is not running: its context rebuilt from the log.
pub fn log_request(info: &SessionInfo) -> Result<ChatRequest, String> {
    let reg = models::registry();
    let model = reg.role("digest").ok_or("no `digest` role in the model registry")?.to_string();
    let entries = crate::sessions::load_entries(&info.path).map_err(|e| format!("cannot read {}: {e}", info.path.display()))?;
    let m = models::lookup(&model);
    let mut messages = crate::log::project(&entries, INTRO);
    crate::vision::prepare(&mut messages, m.map(|i| i.vision).unwrap_or(false), m.map(|i| i.tool_images).unwrap_or(true));
    messages.push(Message::user(context_prompt()));
    Ok(ChatRequest {
        messages,
        tools: vec![],
        extra: reg.thinking_extra(&model, None),
        replay_reasoning: m.map(|i| i.replay_reasoning).unwrap_or(true),
        model,
    })
}

/// Request for a digest written from the condensed log, without the session's context.
pub fn transcript_request(info: &SessionInfo) -> Result<ChatRequest, String> {
    let reg = models::registry();
    let model = reg.role("digest").ok_or("no `digest` role in the model registry")?.to_string();
    let transcript = dl_memory::render_transcript(info, 160_000);
    Ok(ChatRequest {
        messages: vec![
            Message::system(format!("{INTRO}\n\n{FORMAT}")),
            Message::user(format!(
                "Session {} in project {} (cwd {}), started {}.\n<transcript>\n{transcript}\n</transcript>\n\nWrite the digest now.",
                info.id, info.project, info.cwd, info.started
            )),
        ],
        tools: vec![],
        extra: reg.thinking_extra(&model, None),
        replay_reasoning: false,
        model,
    })
}

/// Reply text and token usage (also when the request failed part-way). Tool calls are ignored.
pub async fn run(provider: &dyn Provider, req: ChatRequest) -> (Result<String, String>, Option<Usage>) {
    let mut rx = provider.stream_chat(req);
    let (mut text, mut usage, mut finished) = (String::new(), None, false);
    while let Some(ev) = rx.recv().await {
        match ev {
            Ok(StreamEvent::TextDelta(d)) => text.push_str(&d),
            Ok(StreamEvent::Usage(u)) => usage = Some(u),
            Ok(StreamEvent::Finish(_)) => finished = true,
            Ok(_) => {}
            Err(e) => return (Err(e.to_string()), usage),
        }
    }
    if !finished {
        return (Err(dl_provider::ProviderError::incomplete().to_string()), usage);
    }
    (Ok(text), usage)
}

/// "44k tokens in (99% cached), 1.2k out, $0.002"
pub fn describe_usage(model: &str, u: &Usage) -> String {
    let k = |n: u64| if n < 1000 { n.to_string() } else if n < 10_000 { format!("{:.1}k", n as f64 / 1000.0) } else { format!("{}k", n / 1000) };
    let cost = models::registry().cost(model, u, chrono::Utc::now());
    format!("{} tokens in ({}% cached), {} out, ${cost:.3}", k(u.prompt_tokens), u.cached_tokens * 100 / u.prompt_tokens.max(1), k(u.completion_tokens))
}

/// Parse model output into (title, tags, body). Body must contain the required sections.
pub fn parse(out: &str) -> Option<(String, Vec<String>, String)> {
    let mut title = None;
    let mut tags = vec![];
    for line in out.lines().take(10) {
        let l = line.trim().trim_start_matches(['*', '#', ' ']);
        if let Some(t) = l.strip_prefix("TITLE:") {
            title = Some(t.trim().trim_matches(['"', '*']).trim().to_string());
        } else if let Some(t) = l.strip_prefix("TAGS:") {
            tags = t.trim().trim_start_matches('*').split(',').map(|s| s.trim().trim_matches('*').to_lowercase()).filter(|s| !s.is_empty()).take(12).collect();
        }
    }
    let body_start = out.find("## Goal")?;
    let body = out[body_start..].trim().to_string();
    if !body.contains("## Outcome") {
        return None;
    }
    let title = title.filter(|t| !t.is_empty())?;
    Some((title.chars().take(100).collect(), tags, body))
}

/// Parse a reply and write `<knowledge>/digests/…`. Returns the path and title.
pub fn save(text: &str, model: &str, info: &SessionInfo, knowledge: &Path) -> Result<(PathBuf, String), String> {
    let (title, tags, body) = parse(text).ok_or("the reply was not in the digest format")?;
    let meta = files::DigestMeta {
        session: info.id.clone(),
        title: redact(&title),
        tags,
        project: info.project.clone(),
        cwd: info.cwd.clone(),
        host: info.host.clone(),
        started: info.started.clone(),
        written: chrono::Utc::now().to_rfc3339(),
        model: model.to_string(),
        covered: info.turns,
        agent_name: info.agent_name.clone(),
    };
    let path = files::write_digest(knowledge, &meta, &redact(&body)).map_err(|e| e.to_string())?;
    Ok((path, meta.title))
}

/// Digest a session from its log with the `digest` role model: its full context, or once the
/// condensed log if that gives no usable reply.
pub async fn write(provider: &dyn Provider, info: &SessionInfo, knowledge: &Path) -> Result<DigestResult, String> {
    let mut total: Option<Usage> = None;
    let mut error = String::new();
    for (req, condensed) in [(log_request(info)?, false), (transcript_request(info)?, true)] {
        let model = req.model.clone();
        let (text, usage) = run(provider, req).await;
        if let Some(u) = &usage {
            total.get_or_insert_with(Usage::default).add(u);
        }
        match text.and_then(|t| save(&t, &model, info, knowledge)) {
            Ok((path, title)) => return Ok(DigestResult { path, title, model, usage: total, condensed }),
            Err(e) => error = e,
        }
    }
    Err(error)
}

#[cfg(test)]
mod tests {
    #[test]
    fn parses_digest_output() {
        let out = "**TITLE:** Fix NFS stale handles\nTAGS: nfs, NAS01 , mount\n\n## Goal\nfix\n## Outcome\nfixed\n## Learned\nx";
        let (t, tags, body) = super::parse(out).unwrap();
        assert_eq!(t, "Fix NFS stale handles");
        assert_eq!(tags, vec!["nfs", "nas01", "mount"]);
        assert!(body.starts_with("## Goal"));
        assert!(super::parse("## Goal\nx").is_none());
    }
}
