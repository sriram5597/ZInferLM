import { useMemo, useState } from "react";

import {
  formatDecimal,
  formatMs,
  formatRate,
  formatSeconds,
} from "../../lib/format.js";
import {
  clamp,
  ticksBetween,
  useElementWidth,
} from "./charts.jsx";

const MARGIN = { top: 16, right: 18, bottom: 28, left: 58 };

function TimelineTooltip({ request, x, y, width }) {
  const tooltipWidth = 188;
  const above = y > 96;
  const left = clamp(x, tooltipWidth / 2 + 8, width - tooltipWidth / 2 - 8);
  const top = above ? y - 12 : y + 12;

  return (
    <div
      role="presentation"
      className="pointer-events-none absolute z-10 rounded-xl border border-line bg-surface-2/95 px-3 py-2.5 text-xs shadow-xl shadow-black/40 backdrop-blur"
      style={{
        left,
        top,
        width: tooltipWidth,
        transform: `translate(-50%, ${above ? "-100%" : "0"})`,
      }}
    >
      <p className="font-medium text-foreground">Request {request.index}</p>
      <dl className="mt-1.5 grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5 tabular-nums">
        <dt className="text-muted">TTFT</dt>
        <dd className="text-right text-foreground">
          {formatMs(request.ttftMs)}
        </dd>
        <dt className="text-muted">Latency</dt>
        <dd className="text-right text-foreground">
          {formatMs(request.latencyMs)}
        </dd>
        <dt className="text-muted">Started</dt>
        <dd className="text-right text-foreground">
          {formatSeconds(request.startOffsetSec)}
        </dd>
      </dl>
    </div>
  );
}

export default function RequestTimeline({ run, height = 224 }) {
  const [containerRef, width] = useElementWidth();
  const [activeIndex, setActiveIndex] = useState(null);

  const requests = useMemo(
    () => run.requests.filter((request) => Number.isFinite(request.ttftMs)),
    [run]
  );

  const chart = useMemo(() => {
    if (width <= 0 || requests.length === 0) return null;
    const innerWidth = Math.max(width - MARGIN.left - MARGIN.right, 10);
    const innerHeight = Math.max(height - MARGIN.top - MARGIN.bottom, 10);
    const values = requests.map((request) => request.ttftMs);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const padding = Math.max((max - min) * 0.12, 1);
    const ticks = ticksBetween(min - padding, max + padding, 4);
    const domainMin = ticks[0];
    const domainMax = ticks[ticks.length - 1];
    const span = domainMax - domainMin || 1;

    const xFor = (index) =>
      requests.length === 1
        ? MARGIN.left + innerWidth / 2
        : MARGIN.left + (index / (requests.length - 1)) * innerWidth;
    const yFor = (value) =>
      MARGIN.top + innerHeight - ((value - domainMin) / span) * innerHeight;

    const stats = run.metrics.ttft;
    return {
      innerWidth,
      innerHeight,
      ticks,
      xFor,
      yFor,
      p50: Number.isFinite(stats?.p50) ? stats.p50 : null,
      p10: Number.isFinite(stats?.p10) ? stats.p10 : null,
      p90: Number.isFinite(stats?.p90) ? stats.p90 : null,
    };
  }, [width, height, requests, run]);

  const activeRequest =
    activeIndex != null ? requests[activeIndex] : null;
  const activeX = activeRequest && chart ? chart.xFor(activeIndex) : null;
  const activeY =
    activeRequest && chart ? chart.yFor(activeRequest.ttftMs) : null;

  if (requests.length === 0) {
    return (
      <p className="rounded-xl border border-dashed border-line bg-surface-2/40 px-4 py-8 text-center text-sm text-muted">
        No per-request TTFT samples for this run.
      </p>
    );
  }

  const xTickStep = Math.max(1, Math.round(requests.length / 4));

  return (
    <figure className="m-0">
      <div ref={containerRef} className="relative w-full" style={{ height }}>
        {chart ? (
          <>
            <svg
              width={width}
              height={height}
              viewBox={`0 0 ${width} ${height}`}
              role="img"
              aria-label={`Per-request time to first token for the ${run.label} run. The y-axis is zoomed to the run's range.`}
              className="block overflow-visible"
            >
              <g aria-hidden="true">
                {chart.ticks.map((tick) => {
                  const y = chart.yFor(tick);
                  return (
                    <g key={tick}>
                      <line
                        x1={MARGIN.left}
                        x2={width - MARGIN.right}
                        y1={y}
                        y2={y}
                        stroke="var(--color-line)"
                        strokeWidth={1}
                      />
                      <text
                        x={MARGIN.left - 8}
                        y={y + 3.5}
                        textAnchor="end"
                        fontSize={10.5}
                        fill="var(--color-muted)"
                      >
                        {formatDecimal(tick, tick >= 1000 ? 0 : 1)}
                      </text>
                    </g>
                  );
                })}

                {chart.p10 != null && chart.p90 != null ? (
                  <rect
                    x={MARGIN.left}
                    y={chart.yFor(chart.p90)}
                    width={chart.innerWidth}
                    height={Math.max(
                      chart.yFor(chart.p10) - chart.yFor(chart.p90),
                      1
                    )}
                    fill="var(--color-chart-ttft)"
                    opacity={0.08}
                  />
                ) : null}

                {chart.p50 != null ? (
                  <line
                    x1={MARGIN.left}
                    x2={width - MARGIN.right}
                    y1={chart.yFor(chart.p50)}
                    y2={chart.yFor(chart.p50)}
                    stroke="var(--color-chart-ttft)"
                    strokeWidth={1}
                    strokeDasharray="4 4"
                    opacity={0.55}
                  />
                ) : null}

                {requests.map((request, index) => {
                  const x = chart.xFor(index);
                  const y = chart.yFor(request.ttftMs);
                  return (
                    <circle
                      key={request.id}
                      cx={x}
                      cy={y}
                      r={2.4}
                      fill="var(--color-chart-ttft)"
                      opacity={0.72}
                    />
                  );
                })}

                {requests.map((request, index) => {
                  if (
                    index % xTickStep !== 0 &&
                    index !== requests.length - 1
                  ) {
                    return null;
                  }
                  const x = chart.xFor(index);
                  return (
                    <text
                      key={`x-${request.id}`}
                      x={x}
                      y={height - 8}
                      textAnchor="middle"
                      fontSize={10.5}
                      fill="var(--color-muted)"
                    >
                      {index + 1}
                    </text>
                  );
                })}

                <text
                  x={MARGIN.left}
                  y={12}
                  fontSize={10.5}
                  fill="var(--color-muted)"
                >
                  ms · zoomed
                </text>
              </g>

              <rect
                x={MARGIN.left}
                y={MARGIN.top}
                width={chart.innerWidth}
                height={chart.innerHeight}
                fill="transparent"
                onPointerMove={(event) => {
                  const rect = event.currentTarget.getBoundingClientRect();
                  const localX = event.clientX - rect.left;
                  const ratio = clamp(localX / chart.innerWidth, 0, 1);
                  const index = Math.round(ratio * (requests.length - 1));
                  setActiveIndex(index);
                }}
                onPointerLeave={() => setActiveIndex(null)}
              />
            </svg>

            {activeRequest ? (
              <TimelineTooltip
                request={activeRequest}
                x={activeX}
                y={activeY}
                width={width}
              />
            ) : null}
          </>
        ) : null}
      </div>

      <details className="mt-3 rounded-lg border border-line bg-surface-2/40 px-3 py-2 text-xs text-muted">
        <summary className="focus-ring cursor-pointer rounded-md py-0.5 font-medium text-foreground">
          View request data ({requests.length} rows)
        </summary>
        <div className="scroll-thin mt-2 max-h-64 overflow-auto">
          <table className="w-full border-collapse text-left">
            <caption className="sr-only">
              Per-request samples for {run.label}
            </caption>
            <thead className="sticky top-0 bg-surface-2">
              <tr className="border-b border-line text-[11px] uppercase tracking-wide">
                <th scope="col" className="py-1.5 pr-3 font-medium">
                  #
                </th>
                <th scope="col" className="py-1.5 pr-3 text-right font-medium">
                  Started
                </th>
                <th scope="col" className="py-1.5 pr-3 text-right font-medium">
                  TTFT
                </th>
                <th scope="col" className="py-1.5 pr-3 text-right font-medium">
                  Latency
                </th>
                <th scope="col" className="py-1.5 text-right font-medium">
                  tok/s
                </th>
              </tr>
            </thead>
            <tbody>
              {requests.map((request) => (
                <tr
                  key={request.id}
                  className="border-b border-line/60 last:border-0"
                >
                  <th scope="row" className="py-1.5 pr-3 font-normal text-foreground">
                    {request.index}
                  </th>
                  <td className="py-1.5 pr-3 text-right tabular-nums">
                    {formatSeconds(request.startOffsetSec)}
                  </td>
                  <td className="py-1.5 pr-3 text-right tabular-nums">
                    {formatMs(request.ttftMs)}
                  </td>
                  <td className="py-1.5 pr-3 text-right tabular-nums">
                    {formatMs(request.latencyMs)}
                  </td>
                  <td className="py-1.5 text-right tabular-nums">
                    {formatRate(request.tokensPerSecond)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
