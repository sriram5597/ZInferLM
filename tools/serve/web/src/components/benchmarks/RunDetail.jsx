import {
  formatDateTime,
  formatDecimal,
  formatDuration,
  formatInteger,
  formatMs,
  formatRate,
} from "../../lib/format.js";
import RequestTimeline from "./RequestTimeline.jsx";
import StatCard from "./StatCard.jsx";

const PERCENTILES = ["p10", "p25", "p50", "p75", "p90", "p95", "p99"];

const PERCENTILE_ROWS = [
  {
    id: "ttft",
    label: "TTFT",
    getStats: (run) => run.metrics.ttft,
    format: (value) => formatMs(value),
  },
  {
    id: "latency",
    label: "Request latency",
    getStats: (run) => run.metrics.requestLatency,
    format: (value) => formatMs(value),
  },
  {
    id: "throughput",
    label: "Prompt tok/s",
    getStats: (run) => run.metrics.promptTokensPerSecond,
    format: (value) => formatRate(value),
  },
];

function ConfigItem({ label, value, breakAll = false }) {
  return (
    <div className="min-w-0">
      <dt className="text-[11px] font-medium uppercase tracking-[0.07em] text-muted">
        {label}
      </dt>
      <dd
        className={`mt-0.5 text-xs leading-5 text-foreground ${
          breakAll ? "break-all" : "break-words"
        }`}
      >
        {value ?? "—"}
      </dd>
    </div>
  );
}

function StatusChip({ tone = "default", children }) {
  const toneClass =
    tone === "success"
      ? "border-success/30 bg-success/10 text-success"
      : tone === "warning"
        ? "border-warning/30 bg-warning/10 text-warning"
        : "border-line bg-surface-2 text-muted";
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-medium ${toneClass}`}
    >
      {children}
    </span>
  );
}

export default function RunDetail({ run, sectionRef }) {
  const { ttft, requestLatency, tpot, promptTokensPerSecond } = run.metrics;
  const failed =
    (run.totals?.errored ?? 0) + (run.totals?.incomplete ?? 0);
  const profileValue = run.profileKind
    ? run.strategy && run.strategy !== run.profileKind
      ? `${run.profileKind} · ${run.strategy}`
      : run.profileKind
    : run.strategy;

  return (
    <section
      ref={sectionRef}
      aria-labelledby={`run-detail-${run.id}`}
      className="scroll-mt-4 rounded-2xl border border-line bg-surface"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line px-4 py-4 sm:px-5">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h3
              id={`run-detail-${run.id}`}
              className="text-sm font-semibold text-foreground"
            >
              Run detail: {run.label} prompt tokens
            </h3>
            <StatusChip tone={failed > 0 ? "warning" : "success"}>
              {formatInteger(run.totals?.successful)} successful
            </StatusChip>
            {failed > 0 ? (
              <StatusChip tone="warning">
                {formatInteger(failed)} failed/incomplete
              </StatusChip>
            ) : null}
            {run.warningCount > 0 ? (
              <StatusChip tone="warning">
                {formatInteger(run.warningCount)} warnings
              </StatusChip>
            ) : null}
          </div>
          <p className="mt-1 break-all font-mono text-[10px] text-muted">
            {run.file}
          </p>
        </div>
        <a
          href={run.rawUrl}
          target="_blank"
          rel="noreferrer"
          className="focus-ring inline-flex shrink-0 items-center gap-1 rounded-md text-xs font-medium text-accent transition-colors hover:text-accent-2"
        >
          Open raw JSON
          <span aria-hidden="true">↗</span>
        </a>
      </div>

      <div className="space-y-4 p-4 sm:p-5">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-6">
          <StatCard
            label="TTFT p50"
            value={formatMs(ttft?.p50)}
            detail={ttft ? `${formatInteger(ttft.count)} requests` : null}
            tone="positive"
          />
          <StatCard label="TTFT p90" value={formatMs(ttft?.p90)} />
          <StatCard label="TTFT p99" value={formatMs(ttft?.p99)} />
          <StatCard
            label="Prompt throughput"
            value={formatRate(promptTokensPerSecond?.mean)}
            detail="mean"
            tone="accent"
          />
          <StatCard
            label="Latency p50"
            value={formatMs(requestLatency?.p50)}
          />
          <StatCard label="TPOT p50" value={formatMs(tpot?.p50)} />
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <div className="min-w-0 rounded-xl border border-line bg-surface-2/30 p-3.5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h4 className="text-xs font-semibold text-foreground">
                Percentiles
              </h4>
              <p className="text-[10px] text-muted">
                TPOT tracks TTFT with one output token
              </p>
            </div>
            <div
              className="scroll-thin mt-2.5 overflow-x-auto"
              tabIndex={0}
              role="region"
              aria-label={`Percentile table for ${run.label}`}
            >
              <table className="w-full min-w-[24rem] border-collapse text-left text-xs">
                <caption className="sr-only">
                  Selected-run metric percentiles
                </caption>
                <thead>
                  <tr className="border-b border-line text-[10px] uppercase tracking-wide text-muted">
                    <th scope="col" className="py-1.5 pr-3 font-medium">
                      Metric
                    </th>
                    {PERCENTILES.map((percentile) => (
                      <th
                        key={percentile}
                        scope="col"
                        className="py-1.5 pl-3 text-right font-medium"
                      >
                        {percentile}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {PERCENTILE_ROWS.map((row) => {
                    const stats = row.getStats(run);
                    return (
                      <tr
                        key={row.id}
                        className="border-b border-line/60 last:border-0"
                      >
                        <th
                          scope="row"
                          className="py-1.5 pr-3 font-normal text-foreground"
                        >
                          {row.label}
                        </th>
                        {PERCENTILES.map((percentile) => (
                          <td
                            key={percentile}
                            className="py-1.5 pl-3 text-right tabular-nums text-muted"
                          >
                            {stats ? row.format(stats[percentile]) : "—"}
                          </td>
                        ))}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="min-w-0 rounded-xl border border-line bg-surface-2/30 p-3.5">
            <h4 className="text-xs font-semibold text-foreground">
              Run configuration
            </h4>
            <dl className="mt-2.5 grid gap-x-4 gap-y-3 sm:grid-cols-2">
              <ConfigItem label="Model" value={run.model} breakAll />
              <ConfigItem label="Endpoint" value={run.target} breakAll />
              <ConfigItem label="Profile" value={profileValue} />
              <ConfigItem label="Constraint" value={run.constraint} />
              <ConfigItem
                label="Configured prompt tokens"
                value={formatInteger(run.promptTokens)}
              />
              <ConfigItem
                label="Measured input tokens"
                value={
                  run.measuredPromptTokens != null
                    ? formatDecimal(run.measuredPromptTokens, 1)
                    : "—"
                }
              />
              <ConfigItem
                label="Output tokens"
                value={formatInteger(run.outputTokens)}
              />
              <ConfigItem
                label="Requests"
                value={`${formatInteger(run.totals?.successful)} ok · ${formatInteger(
                  run.totals?.errored
                )} errored · ${formatInteger(run.totals?.incomplete)} incomplete`}
              />
              <ConfigItem
                label="Run started"
                value={formatDateTime(run.startedAt)}
              />
              <ConfigItem
                label="Duration"
                value={formatDuration(run.durationSec)}
              />
              <ConfigItem
                label="Guidellm"
                value={run.source?.guidellmVersion ?? "—"}
              />
              <ConfigItem
                label="Platform"
                value={run.source?.platform ?? "—"}
                breakAll
              />
            </dl>
          </div>
        </div>

        <div className="rounded-xl border border-line bg-surface-2/30 p-3.5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h4 className="text-xs font-semibold text-foreground">
                Per-request TTFT
              </h4>
              <p className="mt-0.5 text-[10px] text-muted">
                Each point is one successful request. The y-axis is zoomed to
                this run&apos;s range; the dashed line is p50.
              </p>
            </div>
            <span className="text-[10px] text-muted">
              {formatInteger(run.requests.length)} samples
            </span>
          </div>
          <div className="mt-3">
            <RequestTimeline run={run} />
          </div>
        </div>
      </div>
    </section>
  );
}
