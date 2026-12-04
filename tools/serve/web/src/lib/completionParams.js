// Pure helpers for the completion form: defaults, validation, and the
// mapping from form state to a /v1/completions request body. Kept out of
// the component so the rules can be reasoned about (and tested) alone.

export const DEFAULT_PARAMS = {
  maxTokens: "16",
  temperature: "1",
  topP: "1",
  topK: "0",
  stop: "",
  seed: "",
  echo: false,
  stream: true,
};

// Returns { ok: true, request, stream } or { ok: false, error }.
export function buildCompletionRequest(params) {
  const maxTokens = Number(params.maxTokens);
  const temperature = Number(params.temperature);
  const topP = Number(params.topP);
  const topK = Number(params.topK);
  const seed = params.seed.trim() === "" ? undefined : Number(params.seed);

  if (!Number.isInteger(maxTokens) || maxTokens <= 0) {
    return { ok: false, error: "max_tokens must be a positive integer." };
  }
  if (!Number.isFinite(temperature) || temperature < 0 || temperature > 2) {
    return { ok: false, error: "temperature must be between 0 and 2." };
  }
  if (!Number.isFinite(topP) || topP < 0 || topP > 1) {
    return { ok: false, error: "top_p must be between 0 and 1." };
  }
  if (!Number.isInteger(topK) || topK < 0) {
    return { ok: false, error: "top_k must be a non-negative integer." };
  }
  if (seed !== undefined && (!Number.isInteger(seed) || seed < 0)) {
    return { ok: false, error: "seed must be a non-negative integer." };
  }

  const stop = params.stop
    .split(/[\n,]/)
    .map((sequence) => sequence.trim())
    .filter(Boolean);

  return {
    ok: true,
    stream: params.stream,
    request: {
      max_tokens: maxTokens,
      temperature,
      top_p: topP,
      top_k: topK,
      stop,
      seed,
      echo: params.echo,
    },
  };
}
