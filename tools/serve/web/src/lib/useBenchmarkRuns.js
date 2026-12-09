import { useCallback, useEffect, useRef, useState } from "react";

import { loadBenchmarkRuns } from "./benchmarksApi.js";

const INITIAL_STATE = {
  status: "loading",
  runs: [],
  failures: [],
  progress: { loaded: 0, total: 0 },
  loadError: null,
  refreshError: null,
  isRefreshing: false,
};

export function useBenchmarkRuns() {
  const [state, setState] = useState(INITIAL_STATE);
  const [reloadKey, setReloadKey] = useState(0);
  const runsRef = useRef([]);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    const hasData = runsRef.current.length > 0;

    setState((previous) =>
      hasData
        ? {
            ...previous,
            isRefreshing: true,
            refreshError: null,
            progress: { loaded: 0, total: previous.progress.total },
          }
        : {
            ...INITIAL_STATE,
            progress: previous.progress,
          }
    );

    loadBenchmarkRuns({
      signal: controller.signal,
      onProgress: (progress) => {
        if (!active) return;
        setState((previous) => ({ ...previous, progress }));
      },
    })
      .then(({ runs, failures, fileCount }) => {
        if (!active) return;
        runsRef.current = runs;

        if (runs.length === 0) {
          setState({
            status: failures.length > 0 ? "error" : "empty",
            runs: [],
            failures,
            progress: { loaded: fileCount, total: fileCount },
            loadError:
              failures.length > 0
                ? "None of the benchmark files could be read."
                : null,
            refreshError: null,
            isRefreshing: false,
          });
          return;
        }

        setState({
          status: "ready",
          runs,
          failures,
          progress: { loaded: fileCount, total: fileCount },
          loadError: null,
          refreshError: null,
          isRefreshing: false,
        });
      })
      .catch((error) => {
        if (!active || error?.name === "AbortError") return;
        setState((previous) => {
          if (runsRef.current.length > 0) {
            return {
              ...previous,
              isRefreshing: false,
              refreshError: error?.message || String(error),
            };
          }
          return {
            ...INITIAL_STATE,
            status: "error",
            loadError: error?.message || String(error),
            progress: previous.progress,
          };
        });
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [reloadKey]);

  const refresh = useCallback(() => {
    setReloadKey((value) => value + 1);
  }, []);

  return { ...state, refresh };
}
