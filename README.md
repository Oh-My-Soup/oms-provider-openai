# oms-provider-openai

OpenAI provider for [OMS](https://github.com/Oh-My-Soup/oms-next). It supports the Responses API, Chat Completions (including compatible endpoints listed in an OMS model catalog), and the `OpenAI` Codex (`ChatGPT` OAuth) Responses backend.

## Use

```bash
oms-next module enable openai --apply
```

Select it with `--provider openai`. Without a catalog, the default model is `gpt-5.4`.

Set `OPENAI_API_KEY`, log in with a Codex (`ChatGPT` OAuth) credential stored in `oms-auth`, or list providers and models in a catalog at `~/.oms/agent/models.yml`. When that file exists, it is used unless you select a provider. `--provider openai` uses `OPENAI_API_KEY` (or a stored `openai-codex` credential when no API key is set), and `--provider oms-catalog` uses the catalog.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | API key. Also the fallback for catalog providers targeting `https://api.openai.com` without an `apiKey` |
| `OPENAI_BASE_URL` | Optional. Base URL when not using the catalog. A URL ending in `/chat/completions` selects Chat Completions; `https://chatgpt.com/backend-api` or a URL ending in `/codex` or `/codex/responses` selects Codex Responses |
| `OMS_AGENT_DIR` | Optional. Catalog directory, instead of `~/.oms/agent` |
| `OMS_MODEL` | Optional. Catalog model, used if neither `--model` nor `config.yml` picks one |

The catalog is read by `oms-model-catalog` in [oms-engine](https://github.com/Oh-My-Soup/oms-engine), not by this crate. In `models.yml`, each provider needs a `baseUrl` and a `models` list. An `apiKey` can be a literal value or an environment reference such as `${MY_API_KEY}`. A `config.yml` in the same directory can set the default model with `modelRoles.default`.

## Requests

- Replies are shown as they arrive. The timeout applies to the start of the reply and to each pause in it, not to the whole reply.
- Transient HTTP failures (`408`, `424`, `429`, `500`, `502`, `503`, `504`, `529`), pre-response connection drops, and benign empty completions are retried up to the configured `RetryPolicy` before the first observable output delta (`R9`, `R13`). One retry budget covers the whole turn. Timeouts, post-response transport errors, context overflows and exhausted quotas are never retried automatically. Exhausted HTTP errors and in-stream provider failures convert to structured `SdkError::ProviderRejected` (including `retry_after` and `context_overflow`) for runtime fallback and auto-compaction.
- The Responses API continues the last response, so only new messages and new memory are sent. If the server no longer has that response, or if an earlier image can now be sent instead of its placeholder text, the full history is sent once instead.
- The Codex (`ChatGPT` OAuth) backend runs stateless (`store: false`, `stream: true`) against `https://chatgpt.com/backend-api/codex/responses`, supports `/responses/compact` remote compaction, and forwards optional `chatgpt-account-id`, `x-oai-attestation`, and `x-codex-routing-hint` headers.
- With a reasoning effort set, the Responses and Codex APIs return encrypted reasoning. It is kept with the session and sent back unchanged, but only to the same endpoint, account and model family. If the server refuses it, the request is sent once more without it.
- Canonical `ImageRef` blocks are sent as inline base64 images when an `ImagePayloadResolver` is attached and the blob is available; otherwise they fall back to `[image_ref: ...]` placeholder text.
- Memory and other context from modules is sent in the user role. Only system instructions get the system or developer role.
- History from a provider without tool call IDs gets derived IDs (`oms_call_<number>`), only in the request.

## Permissions

- Network: `https://api.openai.com`, `https://chatgpt.com`
- Secret: `openai-api-key`, for `https://api.openai.com`
- Secret: `openai-codex-oauth`, for `https://chatgpt.com` (used by `oms-next` for Codex Responses)

These are the manifest defaults. `oms-next` connects to the configured endpoint, including a custom one, and sends the credential there.

## Development

Requires Rust 1.100.1. Clone `oms-contracts` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
