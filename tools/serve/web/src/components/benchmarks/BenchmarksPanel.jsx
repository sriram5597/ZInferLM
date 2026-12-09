import { useCallback, useMemo, useRef, useState } from "react";

import { formatInteger } from "../../lib/format.js";
import { useBenchmarkRuns } from "../../lib/useBenchmarkRuns.js";
import Button from "../ui/Button";
import ComparisonTable from "./ComparisonTable.jsx";
import { usePrefersReducedMotion } from "./charts.jsx";
import { getLatencyMetric, LATENCY_METRICS, THROUGHPUT_METRIC } from "./metrics.js";
import RunDetail from "./RunDetail.jsx";
import SummaryCards from "./SummaryCards.jsx";
import TrendChart from "./TrendChart.jsx";

function MetricToggle({ value, onChange }) {
  return (
    <div
      role="group"
      aria-label="Latency metric"
      className="inline-flex rounded-xl border border-line bg-surface-2 p-1"
    >
      {LATENCY_METRICS.map((metric) => {
        const selected = metric.id === value;
        return (
          <button
            key={metric.id}
            type="button"
            aria-pressed={selected}
            onClick={() => onChange(metric.id)}
            className={`focus-ring min-h-8 rounded-lg px-3 text-xs font-medium transition-colors ${
              selected
                ? "bg-surface-3 text-foreground"
                : "text-muted hover:text-foreground"
            }`}
          >
            {metric.label}
          </button>
        );
      })}
    </div>
  );
}

function PanelHeader({ runs, isRefreshing, progress, onRefresh }) {
  const first = runs[0];
  const summary = useMemo(() => {
    if (!first) return "Reading guidellm JSON directly from benchmarks/.";
    const bits = [first.model, first.profileKind ? `${first.profileKind} profile` : null]
      .filter(Boolean)
      .join(" · ");
    return `${bits} · ${formatInteger(
      first.totals?.successful
    )} requests/run · ${formatInteger(first.outputTokens)} output token${
      first.outputTokens === 1 ? "" : "s"
    }`;
  }, [first]);

  const loadedLabel = isRefreshing
    ? `Refreshing ${progress.loaded}/${progress.total || ""}`.trim()
    : `${formatInteger(runs.length)} run${runs.length === 1 ? "" : "s"} loaded`;

  return (
    <header className="flex flex-wrap items-start justify-between gap-3">
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-base font-semibold tracking-tight text-foreground">
            Benchmarks
          </h2>
          <span className="rounded-full border border-line bg-surface-2 px-2 py-0.5 text-[10px] font-medium text-muted">
            guidellm {first?.source?.guidellmVersion ?? "—"}
          </span>
        </div>
        <p className="mt-1 text-xs leading-5 text-muted">
          TTFT sweep · {summary}
        </p>
      </div>

      <div className="flex shrink-0 items-center gap-2.5">
        <span
          role="status"
          aria-live="polite"
          className="text-[11px] text-muted tabular-nums"
        >
          {loadedLabel}
        </span>
        <Button
          size="sm"
          onClick={onRefresh}
          disabled={isRefreshing}
          aria-label="Refresh benchmark runs"
        >
          <svg
            aria-hidden="true"
            width="13"
            height="13"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            className={isRefreshing ? "animate-spin motion-reduce:animate-none" : ""}
          >
            <path d="M21 12a9 9 0 1 1-2.64-6.36" />
            <path d="M21 3v6h-6" />
          </svg>
          {isRefreshing ? "Refreshing…" : "Refresh"}
        </Button>
      </div>
    </header>
  );
}

function SkeletonCard({ wide = false }) {
  return (
    <div
      className={`animate-pulse motion-reduce:animate-none rounded-2xl border border-line bg-surface p-4 ${
        wide ? "min-h-72" : ""
      }`}
    >
      <div className="h-2.5 w-24 rounded bg-surface-3" />
      <div className="mt-3 h-7 w-36 max-w-full rounded bg-surface-3" />
      {wide ? (
        <>
          <div className="mt-6 h-44 rounded-xl bg-surface-3/70" />
          <div className="mt-3 h-2.5 w-48 rounded bg-surface-3" />
        </>
      ) : (
        <div className="mt-2 h-2.5 w-32 rounded bg-surface-3" />
      )}
    </div>
  );
}

function BenchmarksSkeleton({ progress }) {
  return (
    <div aria-busy="true" className="space-y-4">
      <p role="status" className="text-xs text-muted">
        Loading benchmark runs
        {progress.total > 0
          ? ` · ${progress.loaded} of ${progress.total}`
          : "…"}
      </p>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <SkeletonCard />
        <SkeletonCard />
        <SkeletonCard />
        <SkeletonCard />
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <SkeletonCard wide />
        <SkeletonCard wide />
      </div>
      <div className="animate-pulse motion-reduce:animate-none rounded-2xl border border-line bg-surface p-4">
        <div className="h-3 w-32 rounded bg-surface-3" />
        <div className="mt-4 space-y-2">
          {Array.from({ length: 6 }, (_, index) => (
            <div key={index} className="h-8 rounded-lg bg-surface-3/70" />
          ))}
        </div>
      </div>
    </div>
  );
}

function BenchmarksError({ loadError, failures, onRetry }) {
  return (
    <div
      role="alert"
      className="rounded-2xl border border-danger/30 bg-danger/5 p-5"
    >
      <h3 className="text-sm font-semibold text-foreground">
        Could not load benchmark runs
      </h3>
      <p className="mt-1.5 text-sm leading-6 text-muted">
        {loadError ??
          "The benchmark JSON files could not be read. Check that the server can see the benchmarks/ directory."}
      </p>
      {failures.length > 0 ? (
        <ul className="mt-3 space-y-1 text-xs text-muted">
          {failures.map((failure) => (
            <li key={failure.file} className="break-all">
              <span className="text-foreground">{failure.file}</span> —{" "}
              {failure.message}
            </li>
          ))}
        </ul>
      ) : null}
      <div className="mt-4 flex flex-wrap items-center gap-3">
        <Button size="sm" variant="primary" onClick={onRetry}>
          Retry
        </Button>
        <p className="text-[11px] text-muted">
          Expected JSON at <code>/benchmarks/</code>, read from the repository&apos;s{" "}
          <code>benchmarks/</code> directory.
        </p>
      </div>
    </div>
  );
}

function BenchmarksEmpty({ onRetry }) {
  return (
    <div className="rounded-2xl border border-line bg-surface p-8 text-center">
      <h3 className="text-sm font-semibold text-foreground">
        No benchmark JSON files found
      </h3>
      <p className="mx-auto mt-1.5 max-w-md text-sm leading-6 text-muted">
        Add guidellm JSON outputs to the <code>benchmarks/</code> directory, then
        refresh. The UI reads the directory directly and does not require a
        rebuild.
      </p>
      <div className="mt-4">
        <Button size="sm" onClick={onRetry}>
          Refresh
        </Button>
      </div>
    </div>
  );
}

function FailureBanner({ failures }) {
  if (failures.length === 0) return null;
  return (
    <div
      role="status"
      className="rounded-xl border border-warning/30 bg-warning/10 px-4 py-3 text-xs text-warning"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p>
          Loaded the remaining runs; {failures.length} file
          {failures.length === 1 ? "" : "s"} could not be read.
        </p>
        <details className="w-full sm:w-auto">
          <summary className="focus-ring cursor-pointer rounded-md font-medium text-foreground">
            Show details
          </summary>
          <ul className="mt-2 space-y-0.5">
            {failures.map((failure) => (
              <li key={failure.file} className="break-all">
                {failure.file}: {failure.message}
              </li>
            ))}
          </ul>
        </details>
      </div>
    </div>
  );
}

function RefreshErrorBanner({ message, onRetry }) {
  if (!message) return null;
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-danger/30 bg-danger/5 px-4 py-3 text-xs text-danger"
    >
      <p>Could not refresh. Showing the last loaded data. {message}</p>
      <Button size="sm" onClick={onRetry}>
        Retry
      </Button>
    </div>
  );
}

export default function BenchmarksPanel() {
  const {
    status,
    runs,
    failures,
    progress,
    loadError,
    refreshError,
    isRefreshing,
    refresh,
  } = useBenchmarkRuns();
  const [metricId, setMetricId] = useState("ttft");
  const [selectedId, setSelectedId] = useState(null);
  const detailRef = useRef(null);
  const prefersReducedMotion = usePrefersReducedMotion();

  const selectedRun =
    runs.find((run) => run.id === selectedId) ??
    runs[Math.floor(runs.length / 2)] ??
    null;
  const metric = getLatencyMetric(metricId);

  const selectRun = useCallback(
    (id, reveal = false) => {
      setSelectedId(id);
      if (reveal) {
        requestAnimationFrame(() => {
          detailRef.current?.scrollIntoView({
            behavior: prefersReducedMotion ? "auto" : "smooth",
            block: "start",
          });
        });
      }
    },
    [prefersReducedMotion]
  );

  const container = (
    <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto scroll-thin px-1 pb-6">
      <PanelHeader
        runs={runs}
        isRefreshing={isRefreshing}
        progress={progress}
        onRefresh={refresh}
      />

      {status === "loading" ? (
        <BenchmarksSkeleton progress={progress} />
      ) : null}

      {status === "error" ? (
        <BenchmarksError
          loadError={loadError}
          failures={failures}
          onRetry={refresh}
        />
      ) : null}

      {status === "empty" ? <BenchmarksEmpty onRetry={refresh} /> : null}

      {status === "ready" && runs.length > 0 ? (
        <>
          <RefreshErrorBanner message={refreshError} onRetry={refresh} />
          <FailureBanner failures={failures} />
          <SummaryCards runs={runs} />

          <div className="grid gap-4 xl:grid-cols-2">
            <section className="min-w-0 rounded-2xl border border-line bg-surface p-4 sm:p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0">
                  <h3 className="text-sm font-semibold text-foreground">
                    {metric.title}
                  </h3>
                  <p className="mt-0.5 text-xs leading-5 text-muted">
                    {metric.description}
                  </p>
                </div>
                <MetricToggle value={metricId} onChange={setMetricId} />
              </div>
              <div className="mt-4">
                <TrendChart
                  runs={runs}
                  metric={metric}
                  selectedId={selectedRun?.id}
                  onSelect={(id) => selectRun(id)}
                  height={280}
                />
              </div>
            </section>

            <section className="min-w-0 rounded-2xl border border-line bg-surface p-4 sm:p-5">
              <div>
                <h3 className="text-sm font-semibold text-foreground">
                  {THROUGHPUT_METRIC.title}
                </h3>
                <p className="mt-0.5 text-xs leading-5 text-muted">
                  {THROUGHPUT_METRIC.description}
                </p>
              </div>
              <div className="mt-4">
                <TrendChart
                  runs={runs}
                  metric={THROUGHPUT_METRIC}
                  selectedId={selectedRun?.id}
                  onSelect={(id) => selectRun(id)}
                  height={280}
                />
              </div>
            </section>
          </div>

          <ComparisonTable
            runs={runs}
            selectedId={selectedRun?.id}
            onSelect={selectRun}
          />

          {selectedRun ? (
            <RunDetail run={selectedRun} sectionRef={detailRef} />
          ) : null}

          <p className="sr-only" role="status" aria-live="polite">
            {selectedRun
              ? `Showing run ${selectedRun.label} prompt tokens.`
              : ""}
          </p>
        </>
      ) : null}
    </div>
  );

  return container;
}
