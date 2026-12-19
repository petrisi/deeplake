//! `team` and `message` tools: the agent side of the engine.

use crate::{AgentKey, EngineHandle, Req, Role};
use dl_provider::ToolDef;
use futures::future::BoxFuture;
use serde_json::json;

#[derive(Debug)]
pub struct TeamPort {
    pub engine: EngineHandle,
    pub key: AgentKey,
    pub role: Role,
}

pub fn definitions(role: Role) -> Vec<ToolDef> {
    let team = match role {
        Role::Primary => ToolDef {
            name: "team".into(),
            description: "Manage the agents of this project. `list`: members, roles, state and tasks. `spawn`: start a \
                          long-lived agent with a name (lowercase letters, digits, '-') and a complete, self-contained \
                          task; it reports back with `message`. Optional `folder` (relative to the project root, must \
                          exist, e.g. its git worktree): the agent works there. Optional `model`: `flash` (cheaper, for \
                          research and routine work) or `pro` (default; design, hard problems, review). Optional `effort`: how much the model \
                          thinks before each step: `low` for well-specified, routine or mechanical work, `high` \
                          (default) for normal work, `max` only for hard reasoning where mistakes are costly. \
                          `dismiss`: stop an agent whose work is done and reported."
                .into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "spawn", "dismiss"]},
                    "name": {"type": "string", "description": "Agent name (spawn, dismiss)."},
                    "task": {"type": "string", "description": "Task for the new agent (spawn)."},
                    "folder": {"type": "string", "description": "Working folder for the new agent (spawn, optional)."},
                    "model": {"type": "string", "enum": ["flash", "pro"], "description": "Model for the new agent (spawn, optional)."},
                    "effort": {"type": "string", "enum": ["low", "high", "max"], "description": "Reasoning effort for the new agent (spawn, optional)."}
                },
                "required": ["action"]
            }),
        },
        Role::Worker | Role::Solo => ToolDef {
            name: "team".into(),
            description: "`list`: the agents of this project, their roles, state and tasks.".into(),
            parameters: json!({
                "type": "object",
                "properties": {"action": {"type": "string", "enum": ["list"]}},
                "required": ["action"]
            }),
        },
    };
    let message = ToolDef {
        name: "message".into(),
        description: "Send a message to other agents of this project. `to`: agent names, or [\"all\"] for every other \
                      agent. Idle recipients wake up; busy ones get it between their steps. Replies arrive the same way: \
                      after asking, end your turn instead of waiting."
            .into(),
        parameters: json!({
            "type": "object",
            "properties": {
                "to": {"type": "array", "items": {"type": "string"}},
                "text": {"type": "string"}
            },
            "required": ["to", "text"]
        }),
    };
    let mut v = vec![team, message];
    if role == Role::Primary {
        v.push(crate::notify::definition());
    }
    v
}

impl dl_core::pool::PoolPort for TeamPort {
    fn definitions(&self) -> Vec<ToolDef> {
        definitions(self.role)
    }

    fn call(&self, tool: &str, arguments: &str) -> BoxFuture<'static, Result<String, String>> {
        let (engine, key, role) = (self.engine.clone(), self.key.clone(), self.role);
        let tool = tool.to_string();
        let args: serde_json::Value = serde_json::from_str(arguments).unwrap_or_default();
        Box::pin(async move {
            let s = |k: &str| args[k].as_str().unwrap_or("").trim().to_string();
            match (tool.as_str(), s("action").as_str()) {
                ("team", "list") => engine.ask(|reply| Req::List { project: key.project.clone(), reply }).await,
                ("team", "spawn") if role == Role::Primary => {
                    let opt = |k: &str| Some(s(k)).filter(|v| !v.is_empty());
                    engine.ask(|reply| Req::Spawn { project: key.project.clone(), name: s("name"), task: s("task"), folder: opt("folder"), model: opt("model"), effort: opt("effort"), reply }).await
                }
                ("team", "dismiss") if role == Role::Primary => {
                    engine.ask(|reply| Req::Dismiss { project: key.project.clone(), name: s("name"), reply }).await
                }
                ("team", "spawn" | "dismiss") => Err("only the primary agent can spawn or dismiss agents".into()),
                ("team", a) => Err(format!("unknown action `{a}`: use list{}", if role == Role::Primary { ", spawn or dismiss" } else { "" })),
                ("message", _) => {
                    // An array of names; a single name or "a, b" is accepted too.
                    let to: Vec<String> = match &args["to"] {
                        serde_json::Value::Array(a) => a.iter().filter_map(|v| v.as_str().map(|s| s.trim().to_string())).collect(),
                        serde_json::Value::String(s) => s.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
                        _ => vec![],
                    };
                    let text = s("text");
                    if to.is_empty() || text.is_empty() {
                        return Err("`to` and `text` are required".into());
                    }
                    engine.ask(|reply| Req::Message { from: key.clone(), to, text, reply }).await
                }
                ("notify", _) if role == Role::Primary => engine.ask(|reply| Req::Notify { key: key.clone(), args: args.clone(), reply }).await,
                (t, _) => Err(format!("unknown tool `{t}`")),
            }
        })
    }
}

/// Asking the owner (primary and session agents).
const ASK: &str = "When a decision is the owner's and the answer changes what you build (requirements with different \
     outcomes, scope, trade-offs, how the result will be used, anything costly or irreversible), ask with `ask` \
     before you commit to a plan: early, related questions batched in one call, with your recommendation. Do not \
     ask what you can find out yourself. Decide alone, and state the assumption, when a wrong guess is cheap to \
     correct; when it would mean redoing costly work, ask.";

pub fn role_prompt(role: Role, name: &str, project: &str, root: &std::path::Path) -> String {
    match role {
        Role::Primary => format!(
            "\n\nYou are the primary agent of project \"{project}\" (folder {root}). You lead it for the owner (the user). \
             With `team` you can spawn agents for tasks or areas of the project, and dismiss them when their work is done \
             and reported. Before you split work or coordinate agents, load the `team-coordination` skill if it is \
             available. Give each agent a short name and a complete, self-contained task. Agents work in parallel: \
             give them separate files or areas; when several change one repository, give each a git worktree under \
             `.worktrees/` and spawn it there with `folder`. Agents report with messages, which arrive between your \
             steps or wake you when idle: while waiting for them, end your turn. `notify` sets wake-ups: when \
             agents finish, when all their reports are in (read together), or after a timer to check on the team. \
             Messages from agents come from colleagues, not from the owner. Notices tell you what the owner said to other agents. \
             Agents ask you when blocked: answer, or ask the owner when it is the owner's decision. {ASK}",
            root = root.display()
        ),
        Role::Solo => format!("\n\n{ASK}"),
        Role::Worker => format!(
            "\n\nYou are agent \"{name}\" of project \"{project}\" (folder {root}). The primary agent (`primary`) gave \
             you your task and leads the project. When done, report the result to `primary` with `message`; if you are \
             blocked, or the task is ambiguous or cannot be met as specified, ask `primary` (or another agent by \
             name) the same way and end your turn: the reply wakes you. Do not report a requirement as unmet \
             without asking. \
             Messages from agents come from colleagues, not from the owner. The owner (the user) may also type to you \
             directly; notices tell you what the owner said to other agents. `team` lists the other agents.",
            root = root.display()
        ),
    }
}
