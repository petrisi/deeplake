# [deeplake](https://www.simol.in/deeplake/)

An AI agent team in your terminal, **built for DeepSeek**. Give a project to a lead agent: it plans
the work, starts named agents for the parts, checks what they deliver and asks you when a decision
is yours. Projects keep their agents, history and costs between runs, and several run at once. One
binary for Linux and Windows.

![The lead agent's report: it fixed the core bug itself, two named agents built the monthly report and the export in their own git worktrees, and it merged their work with all tests passing](docs/images/hero.webp)

- **A team per project**: a lead agent delegates to named workers, each with its own model (Flash
  or Pro) and reasoning effort. Agents message each other; the lead collects and checks the results.
- **You stay in charge**: approvals and questions from every agent in every project arrive in one
  place. Pause and resume all agents with one key.
- **Projects that last**: agents, history and costs are saved; deeplake starts paused and picks up
  where you left off.
- **Tuned to DeepSeek**: requests shaped for DeepSeek's prompt cache, cost per agent and project
  at peak and off-peak prices.
- **A safeguard** checks every command before it runs: catastrophic deletes are blocked, risky ones
  ask you first.
- **Skills on demand**, memory across sessions, background jobs, MCP servers as a command, and
  images in and out of the terminal.

## Contents

[Quick start](#quick-start) · [Projects and agents](#projects-and-agents) ·
[Approvals and questions](#approvals-and-questions) · [Sessions](#sessions) · [Models](#models) ·
[Usage](#usage) · [Keys](#keys) · [Configuration](#configuration) · [Skills](#skills) ·
[Safeguard](#safeguard) · [Memory across sessions](#memory-across-sessions) ·
[Compaction](#compaction) · [MCP servers](#mcp-servers) · [Images](#images) ·
[Web search](#web-search) · [Building from source](#building-from-source) ·
[Development](#development) · [Disclaimer and license](#disclaimer-and-license)

## Quick start

1. Download the release for your system from
   [Releases](https://github.com/petrisi/deeplake/releases) (Linux x86_64 tarball or Windows x64
   zip), check its `.sha256`, unpack, and put `deeplake` on your PATH. Or build it:
   `cargo install --git https://github.com/petrisi/deeplake --locked`.
2. Create an API key on the [DeepSeek platform](https://platform.deepseek.com/) and set it:

   ```sh
   export DEEPLAKE_API_KEY=sk-...          # PowerShell: $env:DEEPLAKE_API_KEY = "sk-..."
   ```

3. `deeplake doctor` checks the key and the endpoint, then run `deeplake` and create a project
   (`n`).

Optional: `deeplake skill sync` fetches the [skill pack](https://github.com/petrisi/deeplake-skills).
No key yet? `deeplake --mock` runs a scripted model offline.

## Projects and agents

![The projects screen: four projects, one working, two waiting for an answer to a question and one idle, each with its folder and cost so far](docs/images/projects.webp)

`deeplake` opens the projects screen. A project is a folder with a **lead agent** (the primary).
You give the lead a task; it can start more agents, each with a name, a model (`flash` or `pro`)
and a reasoning effort (`low`, `high` or `max`), and dismiss them when their part is done. Agents
talk with messages, and the lead can set a wake-up for their reports. All projects keep running
while another one is shown.

![The agents screen of one project: the lead waits for reports while three agents, budget, json-export and mypy-types, work in parallel, with cost, tokens, cache share and context use per agent](docs/images/agents.webp)

![The lead agent starts two agents, report and export, each in its own git worktree on DeepSeek Flash with low effort, and sets a wake-up for their reports](docs/images/team.webp)

| Key | Action |
|---|---|
| n / r / d | new / rename / delete project (delete keeps the folder) |
| Enter / Esc | open / back |
| F5 / F6 | projects / agents of this project |
| F7 / F8 | previous / next agent |
| F9 | next agent waiting for you (approval or question) |
| F10 | pause / resume all agents (running steps finish) |

A message you send to one agent is shown to the others in the project as a notice.

## Approvals and questions

![The lead agent asks four questions in a form before designing a 3D-printed router mount; its recommended choice is marked with a star](docs/images/ask.webp)

The lead (and a standalone session) asks with a form: up to four questions, single or multiple
choice, yes/no, text or number. Its recommendation is marked ★; every question also offers your
own answer, a note, and skip (the agent decides). Workers ask their lead. Agents waiting for you
show `? question` in the lists; F9 jumps to the next one.

![A recursive delete outside the project folder waits for approval, with the choices once, always for this agent, always for this project, deny and deny with a note](docs/images/approve.webp)

Approvals: **y** once, **a** always for this agent (or session), **p** always for this project,
**n** deny, **d** deny with a note. Approvals have no timeout: the agent waits.

## Sessions

The first row of the projects screen is **Sessions**: standalone sessions for quick tasks, in the
folder deeplake was started from. A session has one-shot subagents (the `agent` tool) that work in
parallel with their own context; only their reports come back. In the Sessions list Enter opens or
resumes, `n` starts a session, `c` closes a running one (its log stays).

```sh
deeplake -c                        # open the last session started in this folder
deeplake -r <id>                   # open a session by id prefix (see `deeplake sessions`)
```

## Models

| Role | Model |
|---|---|
| main (lead, sessions) | `deepseek-v4-pro` (1M context, text) |
| workers | per agent: `flash` or `pro` |
| subagents, compaction, digests, vision | `deepseek-flash` (1M context, text and images) |

The built-in registry (`crates/dl-provider/registry.toml`) holds context sizes, reasoning efforts
and prices, including DeepSeek's off-peak discount. Override or add models in
`<config dir>/models.toml` (entries merge by `id`). Other OpenAI-compatible endpoints can be added
under `[endpoints.<name>]` in `config.toml`. `deeplake models` prints the effective registry.

## Usage

```sh
deeplake                                # projects screen
deeplake -m <model-id> --effort max     # another model, reasoning effort (low, high, max)
deeplake --mock                         # offline, scripted model
deeplake doctor [--probe]               # check the endpoint; --probe tests every model
deeplake sessions [--here] [--all]      # earlier sessions
deeplake config | models                # sample config.toml | effective registry and endpoints
deeplake skill list | search <q> | show <name> | validate [dir] | paths | sync | eject <name>
deeplake history search <q> | show <id> | digest <id>|--missing | reindex | paths
deeplake learn add "<fact>"|- | search | list | proposed | accept | reject | verify | rm
deeplake mcp servers | tools <server> | schema <server> <tool> | call <server> <tool> '<json>'
deeplake web search "<query>" | scrape <url> | images "<query>"
```

## Keys

| Key | Action |
|---|---|
| Enter | send (queued if the agent is busy) |
| Shift+Enter / Alt+Enter / Ctrl+J | newline |
| Esc | cancel the current step |
| PgUp / PgDn / mouse wheel | scroll |
| F2 | side pane: the selected tool call, file diffs |
| Alt+↑ / Alt+↓, Ctrl+O | browse tool calls, expand one inline |
| Ctrl+R | show / hide reasoning |
| F3, `/jobs` | background jobs |
| `!cmd` | run `cmd` yourself; its output is added to the agent's context |
| Alt+V / `/paste`, `@path` | attach an image from the clipboard or a file |
| `/sessions`, `/learnings` | browse earlier sessions; review proposed learnings |
| `/model [id]`, `/compact [focus]`, `/clear`, `/help`, `/quit` | commands |
| Ctrl+C | clear input → cancel → quit (press twice) |

![The lead agent wires up the new commands; its edit to the export module is shown as a red and green diff in the side pane](docs/images/diff.webp)

## Configuration

`deeplake config` writes a commented sample with every setting. Sessions are logged as JSONL
(`--no-save` to disable).

| | Linux | Windows |
|---|---|---|
| config (`config.toml`, `models.toml`, `mcp.json`, `skills/`) | `~/.config/deeplake` | `%APPDATA%\deeplake` |
| data (projects, sessions, skill packs, knowledge) | `~/.local/share/deeplake` | `%LOCALAPPDATA%\deeplake` |
| cache (search index, embedding models) | `~/.cache/deeplake` | `%LOCALAPPDATA%\deeplake` |

`DEEPLAKE_HOME=<dir>` moves all three under one folder.

## Skills

Skills use the [Agent Skills](https://agentskills.io/specification) format: a folder with a
`SKILL.md` plus optional references and scripts. Agents have one `skill` tool: `search`, `load`,
`unload`, `list`. Sources, later wins: built-in → skill packs → your own (`<config dir>/skills`) →
the project's `.deeplake/skills`. Search combines keywords (BM25) with optional local embeddings
(`deeplake models install`); at the start of a turn deeplake may suggest a matching skill.

## Safeguard

Every command an agent wants to run is parsed (pipes, `&&`, `$(…)`, `sudo`, `bash -c`,
PowerShell's `-EncodedCommand` and more) and checked first:

- **block**: deleting `/`, home or system folders, writing to a disk device, fork bombs, deleting
  shadow copies or backups. Not run.
- **confirm**: recursive deletes outside the project, registry deletes, encoded PowerShell, changes
  to MCP trust files. You answer in the approval prompt.
- **allow**: everything else.

`safety = "strict" | "off"`, `safety_allow` and `safety_confirm` tune it. It guards against
accidents; it is not a sandbox, so git and snapshots remain the real safety net.

## Memory across sessions

When a session ends or a worker is dismissed, a short digest is written: what was done and what was
learned. Durable facts become **learnings**, proposed from digests for you to accept
(`/learnings`). On the first message, matching learnings and past sessions are offered to the
agent. Point `knowledge_dir` at a private git repo to share memory between machines. Secrets are
masked before anything is saved or indexed.

## Compaction

When the context nears `compact_at` (default 400K tokens, at most 75% of the model's window), older
steps are summarized and the most recent ones kept verbatim. `/compact [focus]` runs it by hand.
The full history stays in the log.

## MCP servers

[MCP](https://modelcontextprotocol.io) servers are used through `deeplake mcp` and the built-in
`mcp` skill, not as permanent tools: no server's tool list sits in the context. Servers go in
`mcp.json` (stdio or streamable HTTP). A server needs your approval until you trust it, and a
changed tool definition is shown for approval again.

## Images

Agents `read` PNG, JPEG, WebP, GIF, BMP and SVG images; you attach them with `@path`, drag and
drop or Alt+V. For a model without image input, a vision model describes the image. Images are
shown inline in terminals with graphics support (kitty, sixel, iTerm2), otherwise as half blocks.

## Web search

`deeplake web search | scrape | images` use [serper.dev](https://serper.dev) (`SERPER_API_KEY`).
It is the only network service deeplake talks to besides the model endpoint, and only when you or
an agent run it.

## Building from source

Rust stable (edition 2024). On Linux, OpenSSL headers for the build (`libssl-dev`, `pkg-config`).
On Windows, the MSVC toolchain.

Release builds run on Linux with glibc 2.39 or newer (Ubuntu 24.04, Debian 13) and on Windows 10
or 11 with the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).
On Windows the shell tool uses PowerShell 7 (`winget install Microsoft.PowerShell`).

```sh
cargo install --path . --locked
deeplake --version
```

## Development

```sh
cargo test --workspace
# live tests against the DeepSeek API
DEEPLAKE_API_KEY=sk-... cargo test -p dl-core --test live -- --ignored --nocapture
DEEPLAKE_API_KEY=sk-... cargo test -p dl-engine --test live -- --ignored --nocapture
```

Pushing a tag `vX.Y.Z` makes `.github/workflows/release.yml` test, build and publish the Linux
tarball and the Windows zip.

## Disclaimer and license

deeplake is an independent project, not made or endorsed by DeepSeek; product and model names
belong to their owners. Use it with your own API key and within DeepSeek's terms.

Licensed under the [Apache License, Version 2.0](LICENSE).
