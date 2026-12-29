# [deeplake](https://www.simol.in/deeplake/)

A terminal agent harness for the DeepSeek API. Derived from
[qwenlake](https://github.com/petrisi/qwenlake). Built-in tools: `shell`, `read`, `edit`, `write`,
`skill`, `agent`.

Status: early development.

## Sessions

The first row of the projects screen is **Sessions**: standalone sessions for small tasks, as
in qwenlake. A new session runs in the folder deeplake was started from; past sessions can be
resumed (in their own folder). Sessions have one-shot subagents (`agent` tool) but no team
tools. Several can run at once.

```sh
deeplake -c                        # open the last session started in this folder
deeplake -r <id>                   # open a session by id (see `deeplake sessions`)
```

In the Sessions list: Enter opens or resumes, `n` starts a session, `c` closes a running one
(its log stays). In a session: `/close`, `/new`, `/sessions`.

## Projects and agents

`deeplake` opens the projects screen. Each project has a folder and a primary agent; the primary
can start more agents (`team` tool; per agent a model, `flash` or `pro`, and a reasoning effort,
`low`, `high` or `max`) and agents talk to each other (`message` tool). All projects
keep running in the background while another one is shown. State is saved; deeplake starts paused with every agent idle.

| Key | Action |
|---|---|
| n / r / d | new / rename / delete project (projects screen; delete keeps the folder; new sets the primary's model and effort) |
| Enter / Esc | open / back |
| F5 / F6 | projects / agents of this project (in a session: the session list) |
| F7 / F8 | previous / next agent (or running session) |
| F9 | next agent waiting for you (approval or question) |
| F10 | pause / resume all agents (running steps finish) |

Approvals: `y` once, `a` always for this agent (or session), `p` always for this project, `n`
deny, `d` deny with a note.

Questions: primary and session agents ask with the `ask` tool (up to 4 questions per form: single
or multiple choice, yes/no, text, number); the agent waits for the answers. Workers ask their
primary. In the form: ↑↓ move, Enter choose, Space toggle (multiple choice), 1-9 pick an option,
Tab / Shift+Tab switch questions; every question also offers Other (your own answer), a note,
and skip (the agent decides). The agent's recommendation is marked ★. The last page reviews the
answers; Enter sends them. Waiting agents show `? question` in the lists.

## Quick start

```sh
cargo build --release              # binary: target/release/deeplake
export DEEPLAKE_API_KEY=sk-...     # DeepSeek API key
deeplake models                    # registry, endpoints and roles
deeplake doctor                    # endpoint check and a test request
deeplake                           # projects screen; Sessions for quick tasks in this folder
deeplake --mock                    # scripted offline model, no API key needed
```

`deeplake config` writes a commented sample config and prints its path.

## Models

| Role | Model |
|---|---|
| main | `deepseek-v4-pro` |
| compact, subagent, digest | `deepseek-flash` |

`deepseek-v4-pro` has no image input; use `deepseek-flash` for images.
Override models and roles in `<config dir>/models.toml` (entries merge by `id`).

## Other commands

```sh
deeplake skill sync                # skill packs (skill_packs in config.toml)
deeplake web search "query"        # web search (serper.dev, key in SERPER_API_KEY)
deeplake sessions                  # past sessions
```

## Tests

```sh
cargo test --workspace
DEEPLAKE_API_KEY=sk-... cargo test -p dl-core --test live -- --ignored --nocapture   # live API tests
```

## License

Apache-2.0 (see LICENSE).
