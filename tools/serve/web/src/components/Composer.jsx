import { useLayoutEffect, useRef, useState } from "react";

const BUTTON =
  "h-11 shrink-0 rounded-xl border px-4 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50";

export default function Composer({ onSend, onStop, isStreaming }) {
  const [text, setText] = useState("");
  const inputRef = useRef(null);

  useLayoutEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [text]);

  const submit = () => {
    const value = text.trim();
    if (!value || isStreaming) return;
    setText("");
    onSend(value);
  };

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-end gap-2.5">
        <textarea
          ref={inputRef}
          rows={1}
          value={text}
          placeholder="Type your message…"
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              submit();
            }
          }}
          className="min-h-11 max-h-40 flex-1 resize-none rounded-xl border border-line bg-panel px-3.5 py-3 text-sm leading-5 text-foreground outline-none placeholder:text-muted focus:border-accent"
        />
        {isStreaming ? (
          <button
            type="button"
            onClick={onStop}
            className={`${BUTTON} border-line bg-panel-2 text-foreground hover:bg-[#262c38]`}
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            onClick={submit}
            disabled={!text.trim()}
            className={`${BUTTON} border-accent bg-accent text-white hover:bg-accent-2`}
          >
            Send
          </button>
        )}
      </div>
      <div className="text-[11px] text-muted">
        Enter to send · Shift+Enter for a new line
      </div>
    </div>
  );
}
