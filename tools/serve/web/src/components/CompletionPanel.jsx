import { useCallback, useImperativeHandle, useState } from "react";

import { completeText, streamCompletion } from "../lib/completions";
import {
  buildCompletionRequest,
  DEFAULT_PARAMS,
} from "../lib/completionParams";
import { useStreamController } from "../lib/useStreamController";
import AdvancedOptions from "./completion/AdvancedOptions";
import OutputPanel from "./completion/OutputPanel";
import Button from "./ui/Button";
import { NumberField, TEXTAREA } from "./ui/fields";

// React 19: `ref` is a plain prop, no forwardRef wrapper needed.
export default function CompletionPanel({ model, ref }) {
  const [prompt, setPrompt] = useState("");
  const [params, setParams] = useState(DEFAULT_PARAMS);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [output, setOutput] = useState("");
  const [meta, setMeta] = useState(null);
  const [error, setError] = useState(null);
  const { isStreaming, run, stop, reset: abortStream } = useStreamController();

  const update = useCallback((key, value) => {
    setParams((previous) => ({ ...previous, [key]: value }));
  }, []);

  const generate = useCallback(async () => {
    if (isStreaming) return;

    if (!prompt.trim()) {
      setError("Enter a prompt first.");
      return;
    }

    const built = buildCompletionRequest(params);
    if (!built.ok) {
      setError(built.error);
      return;
    }

    setOutput("");
    setMeta(null);
    setError(null);

    const failure = await run(async (signal) => {
      if (built.stream) {
        let finishReason = null;
        let usage = null;
        await streamCompletion({
          model,
          prompt,
          params: built.request,
          signal,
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
          params: built.request,
          signal,
        });
        setOutput(result.text);
        setMeta({ finishReason: result.finishReason, usage: result.usage });
      }
    });

    if (failure) {
      setError(failure.message || String(failure));
    }
  }, [isStreaming, model, params, prompt, run]);

  const clearOutput = useCallback(() => {
    abortStream();
    setOutput("");
    setMeta(null);
    setError(null);
  }, [abortStream]);

  const reset = useCallback(() => {
    abortStream();
    setPrompt("");
    setOutput("");
    setMeta(null);
    setError(null);
  }, [abortStream]);

  useImperativeHandle(ref, () => ({ reset }), [reset]);

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        generate();
      }}
      className="flex min-h-0 flex-1 flex-col gap-4"
    >
      <label
        htmlFor="completion-prompt"
        className="flex flex-col gap-1.5 text-xs font-medium text-muted"
      >
        Prompt
        <textarea
          id="completion-prompt"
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
          className={`${TEXTAREA} max-h-48 min-h-20`}
        />
      </label>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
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

      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <button
          type="button"
          onClick={() => setShowAdvanced((value) => !value)}
          aria-expanded={showAdvanced}
          aria-controls="advanced-options"
          className="focus-ring rounded-md text-xs font-medium text-muted transition-colors hover:text-foreground"
        >
          <span aria-hidden="true">{showAdvanced ? "▾" : "▸"}</span>{" "}
          {showAdvanced ? "Hide advanced" : "Advanced options"}
        </button>
        <span className="text-[11px] text-muted">Ctrl/⌘+Enter to generate</span>
      </div>

      <div hidden={!showAdvanced}>
        <AdvancedOptions params={params} update={update} />
      </div>

      <div className="flex items-center gap-2.5">
        {isStreaming ? (
          <Button onClick={stop}>Stop</Button>
        ) : (
          <Button variant="primary" onClick={generate} disabled={!prompt.trim()}>
            Generate
          </Button>
        )}
        <Button onClick={clearOutput} disabled={!output && !meta && !error}>
          Clear output
        </Button>
      </div>

      <OutputPanel
        output={output}
        error={error}
        meta={meta}
        isStreaming={isStreaming}
      />
    </form>
  );
}
