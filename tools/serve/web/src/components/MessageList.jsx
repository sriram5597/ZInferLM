import { useEffect, useRef } from "react";

import ChatMessage from "./ChatMessage";

export default function MessageList({ messages, isStreaming }) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ block: "end" });
  }, [messages, isStreaming]);

  return (
    <div className="flex-1 overflow-y-auto px-1 py-2">
      {messages.length === 0 ? (
        <div className="mt-12 text-center text-sm text-muted">
          Start a conversation by typing a message below.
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
      <div ref={bottomRef} />
    </div>
  );
}
