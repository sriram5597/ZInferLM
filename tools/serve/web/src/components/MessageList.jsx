import { useEffect, useRef } from "react";

import ChatMessage from "./ChatMessage";

const STICK_THRESHOLD_PX = 48;

export default function MessageList({ messages, isStreaming }) {
  const scrollRef = useRef(null);
  const stickToBottomRef = useRef(true);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    stickToBottomRef.current =
      el.scrollHeight - el.scrollTop - el.clientHeight < STICK_THRESHOLD_PX;
  };

  // Follow the stream only while the reader is at (or near) the bottom;
  // scrolling up mid-stream no longer gets yanked back down.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickToBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages, isStreaming]);

  return (
    <div
      ref={scrollRef}
      onScroll={handleScroll}
      className="scroll-thin flex-1 overflow-y-auto px-1 py-2"
    >
      <p role="status" className="sr-only">
        {isStreaming ? "Assistant is responding" : ""}
      </p>
      {messages.length === 0 ? (
        <div className="flex h-full flex-col items-center justify-center gap-3 text-center">
          <span
            aria-hidden="true"
            className="flex h-11 w-11 items-center justify-center rounded-2xl border border-line bg-surface-2 text-muted"
          >
            <svg
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
            </svg>
          </span>
          <div>
            <p className="text-sm font-medium text-foreground">
              No messages yet
            </p>
            <p className="mx-auto mt-1 max-w-xs text-xs leading-5 text-muted">
              Start the conversation below. Enter sends, Shift+Enter adds a new
              line.
            </p>
          </div>
        </div>
      ) : (
        <div className="flex flex-col gap-3">
          {messages.map((message, index) => (
            <ChatMessage
              key={message.id}
              message={message}
              showCaret={
                isStreaming &&
                index === messages.length - 1 &&
                message.role === "assistant" &&
                !message.error
              }
            />
          ))}
        </div>
      )}
    </div>
  );
}
