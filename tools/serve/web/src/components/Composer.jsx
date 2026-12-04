import { useEffect, useLayoutEffect, useRef, useState } from "react";

import Button from "./ui/Button";

export default function Composer({ onSend, onStop, isStreaming }) {
  const [text, setText] = useState("");
  const inputRef = useRef(null);

  useLayoutEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [text]);

  // Focus on load, and hand focus back after a reply finishes or is stopped
  // so the reader can keep typing without reaching for the mouse.
  useEffect(() => {
    if (!isStreaming) {
      inputRef.current?.focus();
    }
  }, [isStreaming]);

  const submit = () => {
    const value = text.trim();
    if (!value || isStreaming) return;
    setText("");
    onSend(value);
  };

  return (
    <div className="rounded-2xl border border-line bg-surface p-2.5 shadow-lg shadow-black/20 transition-colors focus-within:border-accent">
      <textarea
        ref={inputRef}
        rows={1}
        value={text}
        placeholder="Type your message…"
        aria-label="Message"
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            submit();
          }
        }}
        className="max-h-40 w-full resize-none rounded-xl bg-transparent px-1.5 pt-1 text-sm leading-6 text-foreground outline-none transition-shadow placeholder:text-muted focus:ring-2 focus:ring-accent/25"
      />
      <div className="mt-2 flex items-center justify-between gap-3">
        <span className="hidden px-1.5 text-[11px] text-muted sm:block">
          Enter to send · Shift+Enter for a new line
        </span>
        {isStreaming ? (
          <Button onClick={onStop} className="ml-auto">
            Stop
          </Button>
        ) : (
          <Button
            variant="primary"
            onClick={submit}
            disabled={!text.trim()}
            className="ml-auto"
          >
            Send
          </Button>
        )}
      </div>
    </div>
  );
}
