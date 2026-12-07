# zinferlm-serve

HTTP server exposing OpenAI-compatible `POST /v1/chat/completions` and
`POST /v1/completions` endpoints on top of the ZInferLM engine.

```
cmake --build build --target zinferlm-serve -j4
./build/bin/zinferlm-serve path/to/model.gguf
```

The chat UI is a React + Vite + Tailwind app in `tools/serve/web`. Build it
before starting the server:

```
cd tools/serve/web
npm install
npm run build
```

Then run the server from the repository root: it serves the built app from
`tools/serve/web/dist` (index at `/`, bundles under `/assets/`).

### UI development

Run the C++ server and the Vite dev server side by side:

```
# terminal 1
./build/bin/zinferlm-serve path/to/model.gguf

# terminal 2
cd tools/serve/web
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/v1`, `/health` and `/metrics` to
`http://127.0.0.1:8080` (override with `ZINFERLM_BACKEND`), so the browser sees
a single origin.

A missing `tools/serve/web/dist` makes `/` return a short "UI not built" page
instead of the app.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Bundled chat UI |
| `GET` | `/health` | `{"status":"healthy"}` |
| `GET` | `/metrics` | Prometheus text exposition |
| `GET` | `/benchmarks/` | List `*.json` files in the repository's `benchmarks/` directory |
| `GET` | `/benchmarks/{file}` | Raw guidellm JSON, read directly from `benchmarks/` |
| `GET` | `/v1/models` | OpenAI/vLLM-compatible model list |
| `GET` | `/v1/models/{model}` | Single model object, or `404` |
| `POST` | `/v1/chat/completions` | Chat completion (streaming or not) |
| `POST` | `/v1/completions` | Legacy text completion (streaming or not) |

Everything else returns a `404` with an OpenAI-shaped error body.

The bundled UI has three tabs: **Chat** drives `/v1/chat/completions`,
**Completions** is a raw-prompt playground for `/v1/completions` with controls
for `max_tokens`, `temperature`, `top_p`, `top_k`, `stop`, `seed`, `echo` and
streaming, and **Benchmarks** visualises the guidellm JSON outputs in
`benchmarks/`.

The Benchmarks tab reads the files from the repository's `benchmarks/`
directory at request time. Nothing is copied into the UI bundle, so a new JSON
output only needs a page refresh. Run the server from the repository root, as
in the commands above. During `npm run dev` a Vite middleware serves the same
directory, so the tab works without the C++ server running.

### Benchmark data check

Validate every JSON file with the same parser the UI uses:

```
cd tools/serve/web
npm run benchmarks:check
```

## Models

The server advertises a single fixed model id, `Qwen/Qwen2.5-3B-Instruct`, in the
OpenAI/vLLM-compatible shape. `GET /v1/models` returns:

```json
{
  "object": "list",
  "data": [{
    "id": "Qwen/Qwen2.5-3B-Instruct",
    "object": "model",
    "created": 1733000000,
    "owned_by": "vllm",
    "root": "Qwen/Qwen2.5-3B-Instruct",
    "parent": null,
    "max_model_len": 1024
  }]
}
```

`GET /v1/models/Qwen/Qwen2.5-3B-Instruct` returns that same object directly. Any other id
returns `404` with `"type":"NotFoundError"`.

The request `model` field on the completion endpoints is accepted (and must be
a string when present) but is not echoed: every completion response and SSE
chunk carries `"model":"Qwen/Qwen2.5-3B-Instruct"`.

## Request

```json
{
  "model": "Qwen/Qwen2.5-3B-Instruct",
  "messages": [{"role": "user", "content": "hello"}],
  "stream": false
}
```

`messages[].content` accepts either a string or an array of
`{"type":"text","text":"..."}` parts. `developer` is treated as `system`.

### Supported fields

| Field | Notes |
|---|---|
| `messages` | required, non-empty |
| `model` | optional; accepted but not echoed — responses always use `Qwen/Qwen2.5-3B-Instruct` |
| `stream` | default `false` |
| `stream_options.include_usage` | adds a final usage frame when streaming |
| `max_tokens` / `max_completion_tokens` | clamped to `config.max_tokens` |
| `temperature` | `[0,2]`; `0` is greedy |
| `top_p` | `[0,1]` |
| `top_k` | non-OpenAI extension |
| `stop` | up to 4 strings; the match is removed from the output |
| `seed` | reproducible sampling for that request |
| `n` | only `1` |

### Rejected with `400` (rather than silently ignored)

Parameters that change semantics but are not implemented:
`tools` / `functions`, `tool_choice` (other than `none`), `logprobs: true`,
`top_logprobs > 0`, non-empty `logit_bias`, non-zero
`frequency_penalty` / `presence_penalty`, `response_format.type` other than
`text` / `json_object`, and `n > 1`.

Unknown fields are ignored, matching the reference behaviour.

## Response

Non-streaming:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1733000000,
  "model": "Qwen/Qwen2.5-3B-Instruct",
  "system_fingerprint": "fp_zinferlm",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "...", "refusal": null},
    "logprobs": null,
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 34,
    "total_tokens": 46,
    "prompt_tokens_details": {"cached_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 0}
  }
}
```

Streaming (`text/event-stream`):

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

With `stream_options.include_usage` an extra frame with `"choices":[]` and a
`usage` object precedes `[DONE]`.

`finish_reason` is `stop` (EOS, stop sequence, or cancellation) or `length`
(`max_tokens` or context limit).

## Text completions

`POST /v1/completions` takes a raw `prompt` and returns `choices[].text`. The
prompt is fed to the model verbatim (no chat template), with the tokenizer's
BOS token prepended when it is not already present.

```json
{
  "model": "Qwen/Qwen2.5-3B-Instruct",
  "prompt": "The capital of France is",
  "max_tokens": 16,
  "temperature": 1.0,
  "echo": false,
  "stream": false
}
```

`prompt` is currently a single non-empty string. Token-id arrays and arrays of
prompts are rejected with `400 unsupported_parameter`. `echo: true` includes
the prompt in `choices[].text`. `max_tokens` defaults to OpenAI's legacy value
of `16`, and is clamped to `config.max_tokens`.

Non-streaming response:

```json
{
  "id": "cmpl-...",
  "object": "text_completion",
  "created": 1733000000,
  "model": "Qwen/Qwen2.5-3B-Instruct",
  "system_fingerprint": "fp_zinferlm",
  "choices": [{
    "text": " Paris",
    "index": 0,
    "logprobs": null,
    "finish_reason": "length"
  }],
  "usage": {"prompt_tokens": 5, "completion_tokens": 16, "total_tokens": 21}
}
```

Streaming uses `text/event-stream` frames with the same `text_completion`
object and a `choices[].text` delta, followed by `data: [DONE]`. With
`stream_options.include_usage`, a final frame with `"choices":[]` and `usage`
is emitted before `[DONE]`.

`n`, `best_of`, `suffix`, `logprobs > 0`, `logit_bias`, and non-zero
`frequency_penalty` / `presence_penalty` are rejected as unsupported.

## Errors

```json
{"error": {"message": "...", "type": "invalid_request_error",
           "param": "messages", "code": null}}
```

| Status | When |
|---|---|
| `400` | malformed JSON, invalid/missing fields, unsupported parameters |
| `404` | unknown route |
| `405` | wrong HTTP method |
| `415` | `Content-Type` is not `application/json` |
| `500` | unexpected server failure |
| `503` | engine shutting down / inference cancelled |

## Smoke test

```
BASE_URL=http://127.0.0.1:8080 ./tools/serve/smoke_test.sh
```

It exercises non-streaming, streaming, usage reporting, and the error shapes.
Requires `curl` and `python3`.

## Known limitations

- A client disconnect does not cancel the running generation; the scheduler
  has no per-sequence cancel API yet.
- `logprobs` are not exposed by the sampler.
- Tool calling / function calling is not implemented.
