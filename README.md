# deeplake

A terminal agent harness for the DeepSeek API. Derived from
[qwenlake](https://github.com/petrisi/qwenlake). Built-in tools: `shell`, `read`, `edit`, `write`,
`skill`, `agent`.

Status: early development. Multi-project agent pools are not implemented yet.

## Quick start

```sh
cargo build --release              # binary: target/release/deeplake
export DEEPLAKE_API_KEY=sk-...     # DeepSeek API key
deeplake models                    # registry, endpoints and roles
deeplake doctor                    # endpoint check and a test request
deeplake                           # start a session in the current folder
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
