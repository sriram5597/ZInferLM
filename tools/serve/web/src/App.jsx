import { useCallback, useRef, useState } from "react";

import Composer from "./components/Composer";
import MessageList from "./components/MessageList";
import { streamChat } from "./lib/streamChat";

// The server echoes this value back; any non-empty string is accepted.
const MODEL = "zinferlm";

let nextMessageId = 0;
const makeId = () => `m${++nextMessageId}`;

export default function App() {
  const [messages, setMessages] = useState([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef(null);

  const send = useCallback(
    async (text) => {
      if (isStreaming) return;

      const userMessage = { id: makeId(), role: "user", content: text };
      const assistantId = makeId();

      // History excludes error bubbles, empty placeholders and the system
      // message (the UI does not expose one for now).
      const history = [...messages, userMessage]
        .filter((message) => !message.error && message.content.trim() !== "")
        .map(({ role, content }) => ({ role, content }));

      setMessages((previous) => [
        ...previous,
        userMessage,
        { id: assistantId, role: "assistant", content: "", error: null },
      ]);
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        await streamChat({
          model: MODEL,
          messages: history,
          signal: controller.signal,
          onDelta: (delta) => {
            setMessages((previous) =>
              previous.map((message) =>
                message.id === assistantId
                  ? { ...message, content: message.content + delta }
                  : message
              )
            );
          },
        });
      } catch (error) {
        if (error.name !== "AbortError") {
          setMessages((previous) =>
            previous.map((message) =>
              message.id === assistantId
                ? { ...message, error: error.message || String(error) }
                : message
            )
          );
        }
      } finally {
        abortRef.current = null;
        setIsStreaming(false);
      }
    },
    [isStreaming, messages]
  );

  const stop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const clear = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setMessages([]);
    setIsStreaming(false);
  }, []);

  return (
    <div className="mx-auto flex h-full w-full max-w-3xl flex-col gap-3 p-4">
      <header className="flex items-center justify-between">
        <h1 className="text-lg font-semibold">ZInferLM Chat</h1>
        <button
          type="button"
          onClick={clear}
          className="rounded-lg border border-line bg-panel-2 px-3.5 py-2 text-sm text-foreground transition-colors hover:bg-[#262c38]"
        >
          Clear conversation
        </button>
      </header>

      <MessageList messages={messages} isStreaming={isStreaming} />
      <Composer onSend={send} onStop={stop} isStreaming={isStreaming} />
    </div>
  );
}
