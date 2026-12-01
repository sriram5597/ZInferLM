export default function ChatMessage({ message, showCaret }) {
  const isUser = message.role === "user";

  if (message.error) {
    return (
      <div className="flex justify-start">
        <div className="max-w-[78%] rounded-2xl rounded-bl-sm border border-danger/40 bg-danger/10 px-4 py-2.5 text-sm text-danger">
          <span className="mb-1 block text-[10px] uppercase tracking-wider opacity-70">
            error
          </span>
          <span className="whitespace-pre-wrap break-words">{message.error}</span>
          {message.content ? (
            <span className="mt-2 block whitespace-pre-wrap break-words text-danger/80">
              {message.content}
            </span>
          ) : null}
        </div>
      </div>
    );
  }

  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
      <div
        className={`max-w-[78%] whitespace-pre-wrap break-words rounded-2xl px-4 py-2.5 text-sm leading-6 ${
          isUser
            ? "rounded-br-sm bg-user text-foreground"
            : "rounded-bl-sm bg-assistant text-foreground"
        }`}
      >
        <span className="mb-1 block text-[10px] uppercase tracking-wider opacity-60">
          {message.role}
        </span>
        <span>{message.content}</span>
        {showCaret ? <span className="streaming-caret" /> : null}
      </div>
    </div>
  );
}
