# oms-provider-openai

OpenAI provider for [OMS](https://github.com/Oh-My-Soup/oms-next). It supports the Responses API and Chat Completions, including compatible endpoints listed in an OMS model catalog.

## Use

```bash
oms-next module enable openai --apply
```

Select it with `--provider openai`. Without a catalog, the default model is `gpt-5.4`.

Set `OPENAI_API_KEY`, or list providers and models in a catalog at `~/.oms/agent/models.yml`. When that file exists, it is used unless you select a provider. `--provider openai` uses `OPENAI_API_KEY`, and `--provider oms-catalog` uses the catalog.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | API key. Also the fallback for catalog providers without an `apiKey` |
| `OPENAI_BASE_URL` | Optional. Base URL when not using the catalog. A URL ending in `/chat/completions` selects Chat Completions |
| `OMS_AGENT_DIR` | Optional. Catalog directory, instead of `~/.oms/agent` |
| `OMS_MODEL` | Optional. Catalog model, used if neither `--model` nor `config.yml` picks one |

The catalog is read by `oms-model-catalog` in [oms-engine](https://github.com/Oh-My-Soup/oms-engine), not by this crate. In `models.yml`, each provider needs a `baseUrl` and a `models` list. An `apiKey` can be a literal value or an environment reference such as `${MY_API_KEY}`. A `config.yml` in the same directory can set the default model with `modelRoles.default`.

## Permissions

- Network: `https://api.openai.com`, `https://chatgpt.com`
- Secret: `openai-api-key`, for `https://api.openai.com`
- Secret: `openai-codex-oauth`, for `https://chatgpt.com`. Not used by `oms-next`

These are the manifest defaults. `oms-next` connects to the configured endpoint, including a custom one, and sends the credential there.

## Development

Requires Rust 1.100.1. Clone `oms-contracts` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
