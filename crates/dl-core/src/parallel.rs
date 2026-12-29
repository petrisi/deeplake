//! Which tool calls of one reply may run at the same time.
//!
//! Only calls that cannot affect each other: `read`. Every other call keeps its place and runs
//! alone.

use dl_provider::ToolCall;

/// How a call runs within its reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// May run together with neighbouring `Parallel` calls.
    Parallel,
    /// `agent` calls: run together with neighbouring agent calls (their own limit).
    Agents,
    /// Runs alone, in its place.
    InOrder,
}

pub fn kind(call: &ToolCall, subagents: bool) -> Kind {
    match call.name.as_str() {
        "read" => Kind::Parallel,
        "agent" if subagents => Kind::Agents,
        _ => Kind::InOrder,
    }
}

/// Split a reply's calls into consecutive runs: `Parallel` and `Agents` calls in a row form one
/// run; each `InOrder` call is a run of its own. Order is kept.
pub fn segments(calls: Vec<ToolCall>, subagents: bool) -> Vec<(Kind, Vec<ToolCall>)> {
    let mut out: Vec<(Kind, Vec<ToolCall>)> = vec![];
    for c in calls {
        let k = kind(&c, subagents);
        match out.last_mut() {
            Some((last, run)) if *last == k && k != Kind::InOrder => run.push(c),
            _ => out.push((k, vec![c])),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_are_grouped_in_order() {
        let call = |id: &str, name: &str| ToolCall { id: id.into(), name: name.into(), arguments: "{}".into() };
        let calls = vec![
            call("r1", "read"),
            call("r2", "read"),
            call("e", "edit"),
            call("r3", "read"),
            call("s", "shell"),
            call("a1", "agent"),
            call("a2", "agent"),
            call("r4", "read"),
        ];
        let got: Vec<(Kind, Vec<String>)> = segments(calls.clone(), true).into_iter().map(|(k, cs)| (k, cs.into_iter().map(|c| c.id).collect())).collect();
        let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            got,
            vec![
                (Kind::Parallel, ids(&["r1", "r2"])),
                (Kind::InOrder, ids(&["e"])),
                (Kind::Parallel, ids(&["r3"])),
                (Kind::InOrder, ids(&["s"])),
                (Kind::Agents, ids(&["a1", "a2"])),
                (Kind::Parallel, ids(&["r4"])),
            ]
        );
        // without subagents, agent calls are ordinary in-order calls
        assert!(segments(calls, false).iter().any(|(k, cs)| *k == Kind::InOrder && cs[0].id == "a1"));
    }
}
