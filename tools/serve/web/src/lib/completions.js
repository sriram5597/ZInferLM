// Client for the OpenAI-compatible legacy /v1/completions endpoint.

import { streamEvents } from "./sse";

const ENDPOINT = "/v1/completions";

function requestBody({ model, prompt, params = {}, stream }) {
  const { max_tokens, temperature, top_p, top_k, stop, seed, echo } = params;

  const body = { model, prompt, stream };
  if (max_tokens !== undefined) body.max_tokens = max_tokens;
  if (temperature !== undefined) body.temperature = temperature;
  if (top_p !== undefined) body.top_p = top_p;
  if (top_k !== undefined && top_k > 0) body.top_k = top_k;
  if (Array.isArray(stop) && stop.length) body.stop = stop;
  if (seed !== undefined && seed !== null && seed !== "") body.seed = Number(seed);
  if (echo !== undefined) body.echo = echo;
  if (stream) body.stream_options = { include_usage: true };
  return body;
}

export async function streamCompletion({
  model,
  prompt,
  params,
  signal,
  onDelta,
  onFinish,
  onUsage,
}) {
  await streamEvents({
    url: ENDPOINT,
    body: requestBody({ model, prompt, params, stream: true }),
    signal,
    onEvent: (event) => {
      if (event.usage) {
        onUsage?.(event.usage);
      }

      const choice =
        Array.isArray(event.choices) && event.choices.length
          ? event.choices[0]
          : null;
      if (!choice) return;

      if (choice.text) {
        onDelta?.(choice.text);
      }

      if (choice.finish_reason) {
        onFinish?.(choice.finish_reason);
      }
    },
  });
}

export async function completeText({ model, prompt, params, signal }) {
  const response = await fetch(ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(requestBody({ model, prompt, params, stream: false })),
    signal,
  });

  const raw = await response.text();
  let data = null;
  try {
    data = raw ? JSON.parse(raw) : null;
  } catch {
    // Keep data null so the error path below can surface the raw body.
  }

  if (!response.ok) {
    throw new Error(data?.error?.message || raw || `Request failed with status ${response.status}`);
  }

  const choice = data?.choices?.[0];
  return {
    text: choice?.text ?? "",
    finishReason: choice?.finish_reason ?? null,
    usage: data?.usage ?? null,
  };
}
