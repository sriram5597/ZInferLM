// Streaming client for the OpenAI-compatible /v1/chat/completions endpoint.
//
// The server emits Server-Sent Events separated by a blank line:
//   data: {"..."}\n\n
// and terminates with `data: [DONE]\n\n`. A single network read may contain
// several events or only part of one, so bytes are buffered until a full event
// boundary is available.

const ENDPOINT = "/v1/chat/completions";

export async function streamChat({
  model,
  messages,
  signal,
  onDelta,
  onRole,
  onFinish,
  onUsage,
}) {
  const response = await fetch(ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, messages, stream: true }),
    signal,
  });

  if (!response.ok) {
    let detail = "";
    try {
      detail = await response.text();
    } catch {
      // Ignore a body we cannot read; the status code is still useful.
    }
    throw new Error(
      `Request failed with status ${response.status}${detail ? `: ${detail}` : ""}`
    );
  }

  if (!response.body) {
    throw new Error("Response body is not readable");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;

  try {
    while (!finished) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // Handle both LF and CRLF separators.
      let boundary = buffer.match(/\r?\n\r?\n/);
      while (boundary) {
        const rawEvent = buffer.slice(0, boundary.index);
        buffer = buffer.slice(boundary.index + boundary[0].length);

        for (const line of rawEvent.split(/\r?\n/)) {
          if (!line.startsWith("data:")) continue;
          const payload = line.slice("data:".length).trim();
          if (!payload) continue;

          if (payload === "[DONE]") {
            finished = true;
            break;
          }

          let event;
          try {
            event = JSON.parse(payload);
          } catch {
            // A malformed frame is skipped rather than killing the stream.
            continue;
          }

          if (event.error) {
            throw new Error(event.error.message || "Stream error");
          }

          if (event.usage) {
            onUsage?.(event.usage);
          }

          const choice =
            Array.isArray(event.choices) && event.choices.length
              ? event.choices[0]
              : null;
          if (!choice) continue;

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
        }

        if (finished) break;
        boundary = buffer.match(/\r?\n\r?\n/);
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}
