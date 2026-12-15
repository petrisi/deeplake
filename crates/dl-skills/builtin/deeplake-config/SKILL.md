---
name: deeplake-config
description: Inspect and change deeplake's own configuration - API endpoint, default model, reasoning effort, compaction thresholds, shell, skill library paths, model registry and role choices. Use when the user wants deeplake to behave differently, add or adjust a model, or check its setup.
metadata:
  tags: deeplake, config, settings, models, registry, roles, endpoints, deepseek, compaction
  pinned: "true"
---

# Configuring deeplake

## Files

| File | Purpose |
|---|---|
| `<config dir>/config.toml` | main settings (create a commented sample with `deeplake config`) |
| `<config dir>/models.toml` | model registry overrides and additions (wins over the built-in registry) |
| `<config dir>/skills/` | default user skill library |

`<config dir>` is `~/.config/deeplake` on Linux and `%APPDATA%\deeplake` on Windows.
`deeplake config` prints the config path. Changes apply to new sessions (restart deeplake).

## config.toml keys

```toml
model = "deepseek-v4-pro"     # default model (else registry role "main")
effort = "high"              # low | high | max; sent only if the model supports it
shell = "bash"               # bash | pwsh
sessions_dir = "/path"       # session logs
compact_at = 160000          # auto-compaction threshold (tokens)
keep_recent_tokens = 20000   # recent context kept verbatim after compaction
skill_dirs = ["~/src/my-skills"]   # extra user skill libraries
skill_hints = true           # suggest matching skills when a turn starts

[endpoints.deepseek]         # OpenAI-compatible API; models name one by `endpoint`
url = "https://api.deepseek.com"
api_key_env = "DEEPLAKE_API_KEY"
slots = 8                    # requests in flight at once
```

Unknown keys are rejected, so check spelling after editing. Edit with the `edit` tool; keep
comments intact.

## Model registry

`deeplake models` prints the effective registry (built-in < `models.toml`) and roles.
Entries in `models.toml` merge field by field with the built-in entry of the same `id`:

```toml
[[model]]
id = "deepseek-flash"
default_effort = "low"     # changes one field of the built-in entry

[roles]
main = "deepseek-flash"    # use Flash for the main agent
```

Roles: `main`, `compact`, `subagent`, `digest`, `embed` (none built in; an OpenAI-compatible
`/v1/embeddings` model on another endpoint enables semantic search).
`deepseek-v4-pro` has no vision: images reach the model only on `deepseek-flash`.

## Verifying changes

```sh
deeplake models                    # registry and roles parse and look right
deeplake doctor                    # endpoints and a quick request to the default model
deeplake doctor --probe --models some-model   # streaming, reasoning, tools, effort
```
