import { useCallback, useRef, useState } from "react";

import CompletionPanel from "./components/CompletionPanel";
import Composer from "./components/Composer";
import MessageList from "./components/MessageList";
import { streamChat } from "./lib/streamChat";

// The server echoes this value back; any non-empty string is accepted.
const MODEL = "zinferlm";

const TABS = [
  { id: "chat", label: "Chat" },
  { id: "completion", label: "Completions" },
];

let nextMessageId = 0;
const makeId = () => `m${++nextMessageId}`;

export default function App() {
  const [mode, setMode] = useState("chat");
  const [messages, setMessages] = useState([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef(null);
  const completionRef = useRef(null);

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
    if (mode === "completion") {
      completionRef.current?.reset();
      return;
    }
    abortRef.current?.abort();
    abortRef.current = null;
    setMessages([]);
    setIsStreaming(false);
  }, [mode]);

  return (
    <div className="mx-auto flex h-full w-full max-w-3xl flex-col gap-3 p-4">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h1 className="text-lg font-semibold">ZInferLM</h1>
          <div className="flex rounded-lg border border-line bg-panel-2 p-0.5 text-sm">
            {TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setMode(tab.id)}
                className={`rounded-md px-3 py-1.5 transition-colors ${
                  mode === tab.id
                    ? "bg-accent text-white"
                    : "text-muted hover:text-foreground"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
        <button
          type="button"
          onClick={clear}
          className="rounded-lg border border-line bg-panel-2 px-3.5 py-2 text-sm text-foreground transition-colors hover:bg-[#262c38]"
        >
          {mode === "chat" ? "Clear conversation" : "Clear completion"}
        </button>
      </header>

      <div
        className={
          mode === "chat" ? "flex min-h-0 flex-1 flex-col gap-3" : "hidden"
        }
      >
        <MessageList messages={messages} isStreaming={isStreaming} />
        <Composer onSend={send} onStop={stop} isStreaming={isStreaming} />
      </div>

      <div
        className={
          mode === "completion" ? "flex min-h-0 flex-1 flex-col" : "hidden"
        }
      >
        <CompletionPanel ref={completionRef} model={MODEL} />
      </div>
    </div>
  );
}
