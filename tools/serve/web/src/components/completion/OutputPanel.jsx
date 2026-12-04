export default function OutputPanel({ output, error, meta, isStreaming }) {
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
    <section
      aria-label="Completion output"
      className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-2xl border border-line bg-surface"
    >
      <header className="flex items-center justify-between gap-3 border-b border-line px-4 py-2.5 text-[11px] font-medium uppercase tracking-wider text-muted">
        <span>Completion</span>
        {metaBits.length ? (
          <span className="normal-case tracking-normal">
            {metaBits.join(" · ")}
          </span>
        ) : null}
      </header>
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto px-4 py-3 text-sm leading-6">
        {error ? (
          <p role="alert" className="whitespace-pre-wrap break-words text-danger">
            {error}
          </p>
        ) : output ? (
          <p className="whitespace-pre-wrap break-words">
            {output}
            {isStreaming ? (
              <span className="streaming-caret" aria-hidden="true" />
            ) : null}
          </p>
        ) : (
          <p role="status" className="text-muted">
            {isStreaming
              ? "Waiting for tokens…"
              : "Generated text will appear here."}
          </p>
        )}
      </div>
    </section>
  );
}
