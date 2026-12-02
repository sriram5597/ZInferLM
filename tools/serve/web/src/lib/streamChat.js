// Streaming client for the OpenAI-compatible /v1/chat/completions endpoint.

import { streamEvents } from "./sse";

const ENDPOINT = "/v1/chat/completions";

export async function streamChat({
  model,
  messages,
  signal,
  onDelta,
  onRole,
  onFinish,
  onUsage,
  params = {},
}) {
  await streamEvents({
    url: ENDPOINT,
    body: { model, messages, stream: true, ...params },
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

      if (choice.delta?.role) {
        onRole?.(choice.delta.role);
      }

      const delta = choice.delta?.content;
      if (delta) {
        onDelta?.(delta);
      }

      if (choice.finish_reason) {
        onFinish?.(choice.finish_reason);
      }
    },
  });
}
