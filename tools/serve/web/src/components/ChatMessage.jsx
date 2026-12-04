export default function ChatMessage({ message, showCaret }) {
  if (message.error) {
    return (
      <div className="flex justify-start">
        <div
          role="alert"
          className="max-w-[85%] rounded-2xl rounded-bl-md border border-danger/40 bg-danger/10 px-4 py-2.5 text-sm"
        >
          <span className="mb-1 block text-[11px] font-semibold uppercase tracking-wide text-danger">
            Error
          </span>
          <p className="whitespace-pre-wrap break-words text-danger/90">
            {message.error}
          </p>
          {message.content ? (
            <p className="mt-2 whitespace-pre-wrap break-words text-muted">
              {message.content}
            </p>
          ) : null}
        </div>
      </div>
    );
  }

  const isUser = message.role === "user";
  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
      <div
        className={`max-w-[85%] whitespace-pre-wrap break-words rounded-2xl px-4 py-2.5 text-sm leading-6 ${
          isUser
            ? "rounded-br-md bg-user text-foreground"
            : "rounded-bl-md bg-surface-2 text-foreground"
        }`}
      >
        {message.content}
        {showCaret ? (
          <span className="streaming-caret" aria-hidden="true" />
        ) : null}
      </div>
    </div>
  );
}
