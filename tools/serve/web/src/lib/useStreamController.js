import { useCallback, useEffect, useRef, useState } from "react";

// Shared streaming lifecycle for the chat and completion views: one
// in-flight request at a time, an abort handle for Stop, and errors
// returned to the caller instead of thrown (AbortError means "user
// stopped", which is not a failure and resolves to null).
export function useStreamController() {
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef(null);

  const stop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const run = useCallback(async (streamFn) => {
    if (abortRef.current) {
      return null; // Already streaming; callers also guard on isStreaming.
    }
    const controller = new AbortController();
    abortRef.current = controller;
    setIsStreaming(true);
    try {
      await streamFn(controller.signal);
      return null;
    } catch (error) {
      return error.name === "AbortError" ? null : error;
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setIsStreaming(false);
    }
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
  }, []);

  // Never leave a stream running when the component tree goes away.
  useEffect(() => () => abortRef.current?.abort(), []);

  return { isStreaming, run, stop, reset };
}
