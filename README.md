# deeplake

A terminal agent harness for the DeepSeek API. Derived from
[qwenlake](https://github.com/petrisi/qwenlake). Built-in tools: `shell`, `read`, `edit`, `write`,
`skill`, `agent`.

Status: early development.

## Projects and agents

`deeplake` opens the projects screen. Each project has a folder and a primary agent; the primary
can start more agents (`team` tool) and agents talk to each other (`message` tool). All projects
keep running in the background while another one is shown. State is saved; deeplake starts paused with every agent idle.

| Key | Action |
|---|---|
| n / r / d | new / rename / delete project (projects screen; delete keeps the folder) |
| Enter / Esc | open / back |
| F5 / F6 | projects / agents of this project |
| F7 / F8 | previous / next agent |
| F9 | next agent waiting for an approval |
| F10 | pause / resume all agents (running steps finish) |

Approvals: `y` once, `a` always for this agent, `p` always for this project, `n` deny, `d` deny
with a note. `deeplake --single` runs one session in the current folder without projects.

## Quick start

```sh
cargo build --release              # binary: target/release/deeplake
export DEEPLAKE_API_KEY=sk-...     # DeepSeek API key
deeplake models                    # registry, endpoints and roles
deeplake doctor                    # endpoint check and a test request
deeplake                           # projects screen (deeplake --single: one session here)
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
