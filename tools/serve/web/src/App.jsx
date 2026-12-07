import { useCallback, useEffect, useRef, useState } from "react";

import BenchmarksPanel from "./components/benchmarks/BenchmarksPanel";
import CompletionPanel from "./components/CompletionPanel";
import Composer from "./components/Composer";
import MessageList from "./components/MessageList";
import Button from "./components/ui/Button";
import { streamChat } from "./lib/streamChat";
import { useStreamController } from "./lib/useStreamController";

// The server echoes this value back; any non-empty string is accepted.
const MODEL = "zinferlm";

const TABS = [
  { id: "chat", label: "Chat" },
  { id: "completion", label: "Completions" },
  { id: "benchmarks", label: "Benchmarks" },
];

let nextMessageId = 0;
const makeId = () => `m${++nextMessageId}`;

export default function App() {
  const [mode, setMode] = useState("chat");
  const [messages, setMessages] = useState([]);
  const [confirmClear, setConfirmClear] = useState(false);
  const { isStreaming, run, stop, reset: resetStream } = useStreamController();

  const completionRef = useRef(null);
  const tabRefs = useRef({});
  const clearButtonRef = useRef(null);
  const confirmRef = useRef(null);
  const cancelClearRef = useRef(null);

  const changeMode = useCallback((nextMode) => {
    setMode(nextMode);
    if (nextMode === "benchmarks") {
      setConfirmClear(false);
    }
  }, []);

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

      const failure = await run((signal) =>
        streamChat({
          model: MODEL,
          messages: history,
          signal,
          onDelta: (delta) => {
            setMessages((previous) =>
              previous.map((message) =>
                message.id === assistantId
                  ? { ...message, content: message.content + delta }
                  : message
              )
            );
          },
        })
      );

      if (failure) {
        setMessages((previous) =>
          previous.map((message) =>
            message.id === assistantId
              ? { ...message, error: failure.message || String(failure) }
              : message
          )
        );
      }
    },
    [isStreaming, messages, run]
  );

  const closeConfirm = useCallback(() => {
    setConfirmClear(false);
    clearButtonRef.current?.focus();
  }, []);

  const doClear = useCallback(() => {
    if (mode === "chat") {
      resetStream();
      setMessages([]);
    } else {
      completionRef.current?.reset();
    }
    setConfirmClear(false);
    clearButtonRef.current?.focus();
  }, [mode, resetStream]);

  // Dismiss the confirm popover with Escape or a click anywhere outside;
  // opening it moves focus to Cancel so the choice is reachable by keyboard.
  useEffect(() => {
    if (!confirmClear) return;
    cancelClearRef.current?.focus();
    const onKeyDown = (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeConfirm();
      }
    };
    const onMouseDown = (event) => {
      if (
        confirmRef.current?.contains(event.target) ||
        clearButtonRef.current?.contains(event.target)
      ) {
        return;
      }
      closeConfirm();
    };
    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("mousedown", onMouseDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("mousedown", onMouseDown);
    };
  }, [confirmClear, closeConfirm]);

  const onTabKeyDown = (event) => {
    const ids = TABS.map((tab) => tab.id);
    const index = ids.indexOf(mode);
    let next = -1;
    switch (event.key) {
      case "ArrowRight":
        next = (index + 1) % ids.length;
        break;
      case "ArrowLeft":
        next = (index - 1 + ids.length) % ids.length;
        break;
      case "Home":
        next = 0;
        break;
      case "End":
        next = ids.length - 1;
        break;
      default:
        return;
    }
    event.preventDefault();
    changeMode(ids[next]);
    tabRefs.current[ids[next]]?.focus();
  };

  return (
    <div
      className={`mx-auto flex h-full w-full flex-col gap-4 px-4 py-4 sm:py-5 ${
        mode === "benchmarks" ? "max-w-6xl" : "max-w-3xl"
      }`}
    >
      <header className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-2.5">
          <span
            aria-hidden="true"
            className="flex h-8 w-8 items-center justify-center rounded-xl bg-accent/15 text-accent"
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M13 2 3 14h7l-1 8 10-12h-7l1-8z" />
            </svg>
          </span>
          <h1 className="text-base font-semibold tracking-tight">ZInferLM</h1>
        </div>

        <div className="flex items-center justify-between gap-3 sm:justify-end">
          <div
            role="tablist"
            aria-label="Playground mode"
            className="flex rounded-xl border border-line bg-surface p-1"
          >
            {TABS.map((tab) => {
              const selected = mode === tab.id;
              return (
                <button
                  key={tab.id}
                  id={`tab-${tab.id}`}
                  ref={(element) => {
                    tabRefs.current[tab.id] = element;
                  }}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  aria-controls={`panel-${tab.id}`}
                  tabIndex={selected ? 0 : -1}
                  onClick={() => changeMode(tab.id)}
                  onKeyDown={onTabKeyDown}
                  className={`focus-ring rounded-lg px-3.5 py-1.5 text-sm font-medium transition-colors ${
                    selected
                      ? "bg-surface-3 text-foreground"
                      : "text-muted hover:text-foreground"
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          {mode !== "benchmarks" ? (
            <div className="relative">
              <Button
                ref={clearButtonRef}
                onClick={() => setConfirmClear(true)}
                disabled={mode === "chat" && messages.length === 0}
                aria-haspopup="dialog"
                aria-expanded={confirmClear}
              >
                {mode === "chat" ? "Clear chat" : "Clear form"}
              </Button>
              {confirmClear ? (
                <div
                  ref={confirmRef}
                  role="alertdialog"
                  aria-label={
                    mode === "chat" ? "Clear conversation" : "Clear completion"
                  }
                  className="absolute right-0 top-full z-20 mt-2 w-64 rounded-xl border border-line bg-surface-2 p-3.5 shadow-xl shadow-black/40"
                >
                  <p className="text-sm leading-5 text-foreground">
                    {mode === "chat"
                      ? "Clear the entire conversation?"
                      : "Clear the prompt and output?"}
                    <span className="mt-0.5 block text-xs text-muted">
                      This cannot be undone.
                    </span>
                  </p>
                  <div className="mt-3 flex justify-end gap-2">
                    <Button
                      ref={cancelClearRef}
                      size="sm"
                      onClick={closeConfirm}
                    >
                      Cancel
                    </Button>
                    <Button size="sm" variant="danger" onClick={doClear}>
                      Clear
                    </Button>
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}
        </div>
      </header>

      <div
        role="tabpanel"
        id="panel-chat"
        aria-labelledby="tab-chat"
        className={
          mode === "chat" ? "flex min-h-0 flex-1 flex-col gap-3" : "hidden"
        }
      >
        <MessageList messages={messages} isStreaming={isStreaming} />
        <Composer onSend={send} onStop={stop} isStreaming={isStreaming} />
      </div>

      <div
        role="tabpanel"
        id="panel-completion"
        aria-labelledby="tab-completion"
        className={
          mode === "completion" ? "flex min-h-0 flex-1 flex-col" : "hidden"
        }
      >
        <CompletionPanel ref={completionRef} model={MODEL} />
      </div>

      <div
        role="tabpanel"
        id="panel-benchmarks"
        aria-labelledby="tab-benchmarks"
        className={
          mode === "benchmarks" ? "flex min-h-0 flex-1 flex-col" : "hidden"
        }
      >
        <BenchmarksPanel />
      </div>
    </div>
  );
}
