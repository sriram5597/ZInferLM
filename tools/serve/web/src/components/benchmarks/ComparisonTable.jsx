import { useMemo, useState } from "react";

import {
  formatDuration,
  formatInteger,
  formatMs,
  formatRate,
} from "../../lib/format.js";
import Button from "../ui/Button";

const COLUMNS = [
  {
    id: "prompt",
    label: "Run",
    getValue: (run) => run.promptTokens,
    headerClassName: "",
    cellClassName: "",
  },
  {
    id: "requests",
    label: "Requests",
    getValue: (run) => run.totals?.successful,
    headerClassName: "hidden sm:table-cell",
    cellClassName: "hidden sm:table-cell",
    align: "right",
  },
  {
    id: "duration",
    label: "Duration",
    getValue: (run) => run.durationSec,
    headerClassName: "hidden md:table-cell",
    cellClassName: "hidden md:table-cell",
    align: "right",
  },
  {
    id: "ttft50",
    label: "TTFT p50",
    getValue: (run) => run.metrics.ttft?.p50,
    headerClassName: "",
    cellClassName: "",
    align: "right",
  },
  {
    id: "ttft99",
    label: "TTFT p99",
    getValue: (run) => run.metrics.ttft?.p99,
    headerClassName: "hidden lg:table-cell",
    cellClassName: "hidden lg:table-cell",
    align: "right",
  },
  {
    id: "throughput",
    label: "Prompt tok/s",
    getValue: (run) => run.metrics.promptTokensPerSecond?.mean,
    headerClassName: "",
    cellClassName: "",
    align: "right",
  },
  {
    id: "latency",
    label: "Latency p50",
    getValue: (run) => run.metrics.requestLatency?.p50,
    headerClassName: "hidden xl:table-cell",
    cellClassName: "hidden xl:table-cell",
    align: "right",
  },
];

const NUMERIC_FORMATTERS = {
  requests: (run) => formatInteger(run.totals?.successful),
  duration: (run) => formatDuration(run.durationSec),
  ttft50: (run) => formatMs(run.metrics.ttft?.p50),
  ttft99: (run) => formatMs(run.metrics.ttft?.p99),
  throughput: (run) => formatRate(run.metrics.promptTokensPerSecond?.mean),
  latency: (run) => formatMs(run.metrics.requestLatency?.p50),
};

function compareValues(a, b, direction) {
  const left = a ?? null;
  const right = b ?? null;
  if (left == null && right == null) return 0;
  if (left == null) return 1;
  if (right == null) return -1;
  const result = left - right;
  return direction === "asc" ? result : -result;
}

function SortLabel({ active, direction, children }) {
  return (
    <span className="inline-flex items-center gap-1">
      {children}
      <span
        aria-hidden="true"
        className={active ? "text-accent" : "text-muted/60"}
      >
        {active ? (direction === "asc" ? "↑" : "↓") : "↕"}
      </span>
    </span>
  );
}

export default function ComparisonTable({ runs, selectedId, onSelect }) {
  const [sort, setSort] = useState({ id: "prompt", direction: "asc" });

  const sorted = useMemo(() => {
    const column = COLUMNS.find((entry) => entry.id === sort.id) ?? COLUMNS[0];
    return [...runs].sort(
      (a, b) =>
        compareValues(
          column.getValue(a),
          column.getValue(b),
          sort.direction
        ) || a.id.localeCompare(b.id)
    );
  }, [runs, sort]);

  const toggleSort = (id) => {
    setSort((previous) =>
      previous.id === id
        ? {
            id,
            direction: previous.direction === "asc" ? "desc" : "asc",
          }
        : { id, direction: "asc" }
    );
  };

  return (
    <div className="rounded-2xl border border-line bg-surface">
      <div className="flex flex-wrap items-end justify-between gap-2 border-b border-line px-4 py-3.5 sm:px-5">
        <div>
          <h3 className="text-sm font-semibold text-foreground">
            Run comparison
          </h3>
          <p className="mt-0.5 text-xs text-muted">
            Sorted by prompt length by default. Select a column to re-sort.
          </p>
        </div>
        <p className="text-[11px] text-muted md:hidden">
          Tap Inspect for full metrics.
        </p>
      </div>

      <ul className="divide-y divide-line md:hidden">
        {sorted.map((run) => {
          const selected = run.id === selectedId;
          const badRequests =
            (run.totals?.errored ?? 0) + (run.totals?.incomplete ?? 0);
          return (
            <li
              key={run.id}
              aria-current={selected ? "true" : undefined}
              className={`px-4 py-3 ${selected ? "bg-surface-2" : ""}`}
            >
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span
                      aria-hidden="true"
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                        selected ? "bg-accent" : "bg-line"
                      }`}
                    />
                    <p className="truncate text-sm font-medium text-foreground">
                      {run.label}
                      {selected ? (
                        <span className="sr-only"> selected</span>
                      ) : null}
                    </p>
                  </div>
                  <p className="truncate text-[10px] text-muted" title={run.file}>
                    {run.file}
                  </p>
                  {badRequests > 0 ? (
                    <p className="mt-0.5 text-[10px] text-warning">
                      {formatInteger(badRequests)} failed/incomplete
                    </p>
                  ) : null}
                </div>
                <Button
                  size="sm"
                  onClick={() => onSelect(run.id, true)}
                  aria-label={`Inspect ${run.label} run`}
                >
                  Inspect
                </Button>
              </div>
              <dl className="mt-2.5 grid grid-cols-2 gap-2">
                <div className="rounded-lg border border-line/70 bg-surface-2/40 px-2.5 py-2">
                  <dt className="text-[10px] uppercase tracking-wide text-muted">
                    TTFT p50
                  </dt>
                  <dd className="mt-0.5 text-sm font-medium tabular-nums text-foreground">
                    {formatMs(run.metrics.ttft?.p50)}
                  </dd>
                </div>
                <div className="rounded-lg border border-line/70 bg-surface-2/40 px-2.5 py-2">
                  <dt className="text-[10px] uppercase tracking-wide text-muted">
                    Prompt tok/s
                  </dt>
                  <dd className="mt-0.5 text-sm font-medium tabular-nums text-foreground">
                    {formatRate(run.metrics.promptTokensPerSecond?.mean)}
                  </dd>
                </div>
              </dl>
            </li>
          );
        })}
      </ul>

      <div
        className="scroll-thin hidden overflow-x-auto md:block"
        tabIndex={0}
        role="region"
        aria-label="Benchmark run comparison table"
      >
        <table className="w-full min-w-[34rem] border-collapse text-left text-sm">
          <caption className="sr-only">
            Guidellm runs with prompt size, request count, duration, TTFT
            percentiles, throughput and request latency.
          </caption>
          <thead>
            <tr className="border-b border-line text-[11px] uppercase tracking-[0.07em] text-muted">
              {COLUMNS.map((column) => {
                const active = sort.id === column.id;
                const ariaSort = active
                  ? sort.direction === "asc"
                    ? "ascending"
                    : "descending"
                  : "none";
                return (
                  <th
                    key={column.id}
                    scope="col"
                    aria-sort={ariaSort}
                    className={`px-3 py-2.5 font-medium first:pl-4 last:pr-4 sm:px-4 ${
                      column.align === "right" ? "text-right" : "text-left"
                    } ${column.headerClassName}`}
                  >
                    <button
                      type="button"
                      onClick={() => toggleSort(column.id)}
                      className="focus-ring rounded-md text-inherit transition-colors hover:text-foreground"
                      aria-label={`Sort by ${column.label}${
                        active
                          ? sort.direction === "asc"
                            ? ", currently ascending"
                            : ", currently descending"
                          : ""
                      }`}
                    >
                      <SortLabel active={active} direction={sort.direction}>
                        {column.label}
                      </SortLabel>
                    </button>
                  </th>
                );
              })}
              <th
                scope="col"
                className="px-3 py-2.5 pr-4 text-right font-medium sm:px-4"
              >
                <span className="sr-only">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((run) => {
              const selected = run.id === selectedId;
              const badRequests =
                (run.totals?.errored ?? 0) + (run.totals?.incomplete ?? 0);
              return (
                <tr
                  key={run.id}
                  aria-current={selected ? "true" : undefined}
                  className={`border-b border-line/70 last:border-0 transition-colors ${
                    selected ? "bg-surface-2" : "hover:bg-surface-2/40"
                  }`}
                >
                  <th
                    scope="row"
                    className="px-3 py-2.5 pl-4 text-left font-normal sm:px-4"
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      <span
                        aria-hidden="true"
                        className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                          selected ? "bg-accent" : "bg-line"
                        }`}
                      />
                      <span className="min-w-0">
                        <span className="block truncate font-medium text-foreground">
                          {run.label}
                          <span className="sr-only">
                            {selected ? " selected" : ""}
                          </span>
                        </span>
                        <span
                          className="block max-w-[11rem] truncate text-[10px] text-muted"
                          title={run.file}
                        >
                          {run.file}
                        </span>
                        {badRequests > 0 ? (
                          <span className="mt-0.5 block text-[10px] text-warning">
                            {formatInteger(badRequests)} failed/incomplete
                          </span>
                        ) : null}
                      </span>
                    </span>
                  </th>
                  {COLUMNS.slice(1).map((column) => (
                    <td
                      key={column.id}
                      className={`px-3 py-2.5 tabular-nums sm:px-4 ${
                        column.align === "right" ? "text-right" : "text-left"
                      } ${column.cellClassName}`}
                    >
                      {NUMERIC_FORMATTERS[column.id](run)}
                    </td>
                  ))}
                  <td className="px-3 py-2 pr-4 text-right sm:px-4">
                    <Button
                      size="sm"
                      onClick={() => onSelect(run.id, true)}
                      aria-label={`Inspect ${run.label} run`}
                    >
                      Inspect
                    </Button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
