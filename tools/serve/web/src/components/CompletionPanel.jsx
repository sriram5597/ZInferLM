import {
  forwardRef,
  useCallback,
  useImperativeHandle,
  useRef,
  useState,
} from "react";

import { completeText, streamCompletion } from "../lib/completions";

const BUTTON =
  "h-11 shrink-0 rounded-xl border px-4 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50";

const INPUT =
  "rounded-lg border border-line bg-panel px-3 py-2 text-sm text-foreground outline-none placeholder:text-muted focus:border-accent";

const DEFAULT_PARAMS = {
  maxTokens: "16",
  temperature: "1",
  topP: "1",
  topK: "0",
  stop: "",
  seed: "",
  echo: false,
  stream: true,
};

function NumberField({ label, value, onChange, min, max, step, placeholder }) {
  return (
    <label className="flex flex-col gap-1 text-xs text-muted">
      {label}
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={step}
        placeholder={placeholder}
        onChange={(event) => onChange(event.target.value)}
        className={INPUT}
      />
    </label>
  );
}

const CompletionPanel = forwardRef(function CompletionPanel({ model }, ref) {
  const [prompt, setPrompt] = useState("");
  const [params, setParams] = useState(DEFAULT_PARAMS);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [output, setOutput] = useState("");
  const [meta, setMeta] = useState(null);
  const [error, setError] = useState(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef(null);

  const update = useCallback((key, value) => {
    setParams((previous) => ({ ...previous, [key]: value }));
  }, []);

  const generate = useCallback(async () => {
    if (isStreaming) return;

    if (!prompt.trim()) {
      setError("Enter a prompt first.");
      return;
    }

    const maxTokens = Number(params.maxTokens);
    const temperature = Number(params.temperature);
    const topP = Number(params.topP);
    const topK = Number(params.topK);
    const seed =
      params.seed.trim() === "" ? undefined : Number(params.seed);

    if (!Number.isInteger(maxTokens) || maxTokens <= 0) {
      setError("max_tokens must be a positive integer.");
      return;
    }
    if (!Number.isFinite(temperature) || temperature < 0 || temperature > 2) {
      setError("temperature must be between 0 and 2.");
      return;
    }
    if (!Number.isFinite(topP) || topP < 0 || topP > 1) {
      setError("top_p must be between 0 and 1.");
      return;
    }
    if (!Number.isInteger(topK) || topK < 0) {
      setError("top_k must be a non-negative integer.");
      return;
    }
    if (seed !== undefined && (!Number.isInteger(seed) || seed < 0)) {
      setError("seed must be a non-negative integer.");
      return;
    }

    const stop = params.stop
      .split(/[\n,]/)
      .map((sequence) => sequence.trim())
      .filter(Boolean);

    const request = {
      max_tokens: maxTokens,
      temperature,
      top_p: topP,
      top_k: topK,
      stop,
      seed,
      echo: params.echo,
    };

    setOutput("");
    setMeta(null);
    setError(null);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      if (params.stream) {
        let finishReason = null;
        let usage = null;
        await streamCompletion({
          model,
          prompt,
          params: request,
          signal: controller.signal,
          onDelta: (delta) => setOutput((previous) => previous + delta),
          onFinish: (reason) => {
            finishReason = reason;
          },
          onUsage: (value) => {
            usage = value;
          },
        });
        setMeta({ finishReason, usage });
      } else {
        const result = await completeText({
          model,
          prompt,
          params: request,
          signal: controller.signal,
        });
        setOutput(result.text);
        setMeta({ finishReason: result.finishReason, usage: result.usage });
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        setError(err.message || String(err));
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  }, [isStreaming, model, params, prompt]);

  const stop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const clearOutput = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setOutput("");
    setMeta(null);
    setError(null);
    setIsStreaming(false);
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setPrompt("");
    setOutput("");
    setMeta(null);
    setError(null);
    setIsStreaming(false);
  }, []);

  useImperativeHandle(ref, () => ({ reset }), [reset]);

  const metaBits = [];
  if (meta?.finishReason) {
    metaBits.push(`finish: ${meta.finishReason}`);
  }
  if (meta?.usage) {
    metaBits.push(
      `tokens ${meta.usage.prompt_tokens} + ${meta.usage.completion_tokens} = ${meta.usage.total_tokens}`
    );
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      <label className="flex flex-col gap-1 text-xs text-muted">
        Prompt
        <textarea
          rows={3}
          value={prompt}
          placeholder="The capital of France is"
          onChange={(event) => setPrompt(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
              event.preventDefault();
              generate();
            }
          }}
          className="max-h-48 min-h-20 resize-none rounded-xl border border-line bg-panel px-3.5 py-3 text-sm leading-5 text-foreground outline-none placeholder:text-muted focus:border-accent"
        />
      </label>

      <div className="grid grid-cols-3 gap-3">
        <NumberField
          label="max_tokens"
          value={params.maxTokens}
          onChange={(value) => update("maxTokens", value)}
          min={1}
          step={1}
        />
        <NumberField
          label="temperature"
          value={params.temperature}
          onChange={(value) => update("temperature", value)}
          min={0}
          max={2}
          step={0.1}
        />
        <NumberField
          label="top_p"
          value={params.topP}
          onChange={(value) => update("topP", value)}
          min={0}
          max={1}
          step={0.05}
        />
      </div>

      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={() => setShowAdvanced((value) => !value)}
          className="text-xs text-muted transition-colors hover:text-foreground"
        >
          {showAdvanced ? "Hide advanced" : "Advanced options"}
        </button>
        <span className="text-[11px] text-muted">Ctrl/⌘+Enter to generate</span>
      </div>

      {showAdvanced ? (
        <div className="grid grid-cols-2 gap-3 rounded-xl border border-line bg-panel-2/40 p-3">
          <NumberField
            label="top_k"
            value={params.topK}
            onChange={(value) => update("topK", value)}
            min={0}
            step={1}
          />
          <NumberField
            label="seed"
            value={params.seed}
            onChange={(value) => update("seed", value)}
            min={0}
            step={1}
            placeholder="random"
          />
          <label className="col-span-2 flex flex-col gap-1 text-xs text-muted">
            stop
            <textarea
              rows={2}
              value={params.stop}
              placeholder="One sequence per line, or comma-separated"
              onChange={(event) => update("stop", event.target.value)}
              className="resize-none rounded-lg border border-line bg-panel px-3 py-2 text-sm text-foreground outline-none placeholder:text-muted focus:border-accent"
            />
          </label>
          <label className="flex items-center gap-2 text-sm text-foreground">
            <input
              type="checkbox"
              checked={params.echo}
              onChange={(event) => update("echo", event.target.checked)}
              className="h-4 w-4 accent-[var(--color-accent)]"
            />
            Echo prompt
          </label>
          <label className="flex items-center gap-2 text-sm text-foreground">
            <input
              type="checkbox"
              checked={params.stream}
              onChange={(event) => update("stream", event.target.checked)}
              className="h-4 w-4 accent-[var(--color-accent)]"
            />
            Stream
          </label>
        </div>
      ) : null}

      <div className="flex items-center gap-2.5">
        {isStreaming ? (
          <button
            type="button"
            onClick={stop}
            className={`${BUTTON} border-line bg-panel-2 text-foreground hover:bg-[#262c38]`}
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            onClick={generate}
            disabled={!prompt.trim()}
            className={`${BUTTON} border-accent bg-accent text-white hover:bg-accent-2`}
          >
            Generate
          </button>
        )}
        <button
          type="button"
          onClick={clearOutput}
          disabled={!output && !meta && !error}
          className={`${BUTTON} border-line bg-panel-2 text-foreground hover:bg-[#262c38]`}
        >
          Clear output
        </button>
      </div>

      <div className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-xl border border-line bg-panel">
        <div className="flex items-center justify-between gap-3 border-b border-line px-4 py-2 text-[11px] uppercase tracking-wider text-muted">
          <span>Completion</span>
          {metaBits.length ? (
            <span className="normal-case tracking-normal">
              {metaBits.join(" · ")}
            </span>
          ) : null}
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3 text-sm leading-6">
          {error ? (
            <span className="whitespace-pre-wrap break-words text-danger">
              {error}
            </span>
          ) : output ? (
            <span className="whitespace-pre-wrap break-words">
              {output}
              {isStreaming ? <span className="streaming-caret" /> : null}
            </span>
          ) : (
            <span className="text-muted">
              {isStreaming
                ? "Waiting for tokens…"
                : "Generated text will appear here."}
            </span>
          )}
        </div>
      </div>
    </div>
  );
});

export default CompletionPanel;
