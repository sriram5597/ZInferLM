import { NumberField, TEXTAREA } from "../ui/fields";

export default function AdvancedOptions({ params, update }) {
  return (
    <div
      id="advanced-options"
      className="grid grid-cols-1 gap-3 rounded-2xl border border-line bg-surface p-3.5 sm:grid-cols-2"
    >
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
      <label className="flex flex-col gap-1.5 text-xs font-medium text-muted sm:col-span-2">
        stop
        <textarea
          rows={2}
          value={params.stop}
          placeholder="One sequence per line, or comma-separated"
          onChange={(event) => update("stop", event.target.value)}
          className={TEXTAREA}
        />
      </label>
      <label className="flex items-center gap-2.5 text-sm text-foreground">
        <input
          type="checkbox"
          checked={params.echo}
          onChange={(event) => update("echo", event.target.checked)}
          className="h-4 w-4 accent-accent"
        />
        Echo prompt
      </label>
      <label className="flex items-center gap-2.5 text-sm text-foreground">
        <input
          type="checkbox"
          checked={params.stream}
          onChange={(event) => update("stream", event.target.checked)}
          className="h-4 w-4 accent-accent"
        />
        Stream
      </label>
    </div>
  );
}
