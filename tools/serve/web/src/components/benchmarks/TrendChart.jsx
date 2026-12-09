import { useId, useMemo, useState } from "react";

import {
  formatAxisTokens,
  formatInteger,
  formatTokens,
} from "../../lib/format.js";
import {
  clamp,
  ticksFromZero,
  useElementWidth,
} from "./charts.jsx";

const MARGIN = { top: 18, right: 18, bottom: 30, left: 54 };

function markerLabel(run, metric) {
  const stats = metric.getStats(run);
  if (!stats) return `${run.label}: no data`;
  return `${run.label} prompt tokens. ${metric.title} p50 ${metric.formatValue(
    stats.p50
  )}, p10 ${metric.formatValue(stats.p10)}, p90 ${metric.formatValue(
    stats.p90
  )}, ${formatInteger(stats.count)} requests.`;
}

function ChartTooltip({ point, metric, x, y, width }) {
  const tooltipWidth = 196;
  const above = y > 108;
  const left = clamp(x, tooltipWidth / 2 + 8, width - tooltipWidth / 2 - 8);
  const top = above ? y - 14 : y + 14;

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
      <p className="font-medium text-foreground">{point.run.label}</p>
      <dl className="mt-1.5 grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5 tabular-nums">
        <dt className="text-muted">p50</dt>
        <dd className="text-right text-foreground">
          {metric.formatValue(point.stats.p50)}
        </dd>
        <dt className="text-muted">p10–p90</dt>
        <dd className="text-right text-foreground">
          {metric.formatValue(point.stats.p10)} –{" "}
          {metric.formatValue(point.stats.p90)}
        </dd>
        <dt className="text-muted">requests</dt>
        <dd className="text-right text-foreground">
          {formatInteger(point.stats.count)}
        </dd>
      </dl>
    </div>
  );
}

export default function TrendChart({
  runs,
  metric,
  selectedId,
  onSelect,
  height = 280,
  emptyMessage,
}) {
  const [containerRef, width] = useElementWidth();
  const [activeIndex, setActiveIndex] = useState(null);
  const tableId = useId();

  const points = useMemo(
    () =>
      runs
        .map((run) => ({ run, stats: metric.getStats(run) }))
        .filter((point) => point.stats && Number.isFinite(point.stats.p50)),
    [runs, metric]
  );

  const chart = useMemo(() => {
    if (width <= 0 || points.length === 0) return null;
    const innerWidth = Math.max(width - MARGIN.left - MARGIN.right, 10);
    const innerHeight = Math.max(height - MARGIN.top - MARGIN.bottom, 10);
    const maxValue = Math.max(
      ...points.map((point) =>
        Number.isFinite(point.stats.p90)
          ? point.stats.p90
          : point.stats.p50
      )
    );
    const ticks = ticksFromZero(maxValue, 5);
    const domainMax = ticks[ticks.length - 1] || 1;
    const xFor = (index) =>
      points.length === 1
        ? MARGIN.left + innerWidth / 2
        : MARGIN.left + (index / (points.length - 1)) * innerWidth;
    const yFor = (value) =>
      MARGIN.top + innerHeight - (value / domainMax) * innerHeight;

    const linePoints = points.map((point, index) => ({
      x: xFor(index),
      y: yFor(point.stats.p50),
    }));
    const linePath = linePoints
      .map((point, index) => `${index === 0 ? "M" : "L"}${point.x},${point.y}`)
      .join(" ");

    const bandPoints = points.filter(
      (point) =>
        Number.isFinite(point.stats.p10) && Number.isFinite(point.stats.p90)
    );
    let bandPath = null;
    if (bandPoints.length === points.length && points.length > 1) {
      const top = points.map((point, index) => {
        const x = xFor(index);
        return `${index === 0 ? "M" : "L"}${x},${yFor(point.stats.p90)}`;
      });
      const bottom = [...points].reverse().map((point, reverseIndex) => {
        const index = points.length - 1 - reverseIndex;
        const x = xFor(index);
        return `L${x},${yFor(point.stats.p10)}`;
      });
      bandPath = `${top.join(" ")} ${bottom.join(" ")} Z`;
    }

    return {
      innerWidth,
      innerHeight,
      ticks,
      domainMax,
      xFor,
      yFor,
      linePath,
      bandPath,
    };
  }, [width, height, points]);

  const activePoint =
    activeIndex != null && chart ? points[activeIndex] : null;
  const activeX =
    activePoint && chart ? chart.xFor(activeIndex) : null;
  const activeY =
    activePoint && chart ? chart.yFor(activePoint.stats.p50) : null;

  if (points.length === 0) {
    return (
      <p className="rounded-xl border border-dashed border-line bg-surface-2/40 px-4 py-10 text-center text-sm text-muted">
        {emptyMessage ?? `No ${metric.title.toLowerCase()} data for these runs.`}
      </p>
    );
  }

  return (
    <figure className="m-0">
      <div
        ref={containerRef}
        className="relative w-full"
        style={{ height }}
      >
        {chart ? (
          <>
            <svg
              width={width}
              height={height}
              viewBox={`0 0 ${width} ${height}`}
              role="group"
              aria-label={`${metric.title} by prompt length`}
              aria-describedby={tableId}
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
                        {metric.formatAxis(tick)}
                      </text>
                    </g>
                  );
                })}

                {points.map((point, index) => {
                  const x = chart.xFor(index);
                  const showLabel =
                    points.length <= 8 || index % 2 === 0 || index === points.length - 1;
                  return (
                    <g key={`tick-${point.run.id}`}>
                      <line
                        x1={x}
                        x2={x}
                        y1={MARGIN.top}
                        y2={height - MARGIN.bottom}
                        stroke="var(--color-line)"
                        strokeWidth={1}
                        opacity={0.45}
                      />
                      {showLabel ? (
                        <text
                          x={x}
                          y={height - 8}
                          textAnchor="middle"
                          fontSize={10.5}
                          fill="var(--color-muted)"
                        >
                          {formatAxisTokens(point.run.promptTokens)}
                        </text>
                      ) : null}
                    </g>
                  );
                })}

                {chart.bandPath ? (
                  <path
                    d={chart.bandPath}
                    fill={metric.color}
                    opacity={0.13}
                  />
                ) : null}
                <path
                  d={chart.linePath}
                  fill="none"
                  stroke={metric.color}
                  strokeWidth={2}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </g>

              {points.map((point, index) => {
                const x = chart.xFor(index);
                const y = chart.yFor(point.stats.p50);
                const selected = point.run.id === selectedId;
                const active = activeIndex === index;
                return (
                  <g
                    key={point.run.id}
                    role="button"
                    tabIndex={0}
                    focusable="true"
                    aria-label={markerLabel(point.run, metric)}
                    aria-current={selected ? "true" : undefined}
                    onClick={() => onSelect?.(point.run.id)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        onSelect?.(point.run.id);
                      }
                    }}
                    onFocus={() => setActiveIndex(index)}
                    onBlur={() => setActiveIndex(null)}
                    onPointerEnter={() => setActiveIndex(index)}
                    onPointerLeave={() =>
                      setActiveIndex((current) =>
                        current === index ? null : current
                      )
                    }
                    className="chart-point cursor-pointer"
                  >
                    {active || selected ? (
                      <circle
                        role="presentation"
                        cx={x}
                        cy={y}
                        r={active ? 9 : 6.5}
                        fill="none"
                        stroke={metric.color}
                        strokeWidth={active ? 1.5 : 1}
                        opacity={active ? 0.45 : 0.35}
                      />
                    ) : null}
                    <circle
                      role="presentation"
                      cx={x}
                      cy={y}
                      r={selected ? 5 : 3.75}
                      fill={selected ? metric.color : "var(--color-surface)"}
                      stroke={metric.color}
                      strokeWidth={selected ? 2 : 1.75}
                    />
                    <circle
                      role="presentation"
                      cx={x}
                      cy={y}
                      r={13}
                      fill="transparent"
                    />
                  </g>
                );
              })}
            </svg>

            {activePoint ? (
              <ChartTooltip
                point={activePoint}
                metric={metric}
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
          View chart data
        </summary>
        <div className="scroll-thin mt-2 overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <caption className="sr-only">
              {metric.title} by prompt length
            </caption>
            <thead>
              <tr className="border-b border-line text-[11px] uppercase tracking-wide">
                <th scope="col" className="py-1.5 pr-3 font-medium">
                  Prompt
                </th>
                <th scope="col" className="py-1.5 pr-3 text-right font-medium">
                  p50
                </th>
                <th scope="col" className="py-1.5 pr-3 text-right font-medium">
                  p10
                </th>
                <th scope="col" className="py-1.5 pr-3 text-right font-medium">
                  p90
                </th>
                <th scope="col" className="py-1.5 text-right font-medium">
                  Requests
                </th>
              </tr>
            </thead>
            <tbody>
              {points.map((point) => (
                <tr key={point.run.id} className="border-b border-line/60 last:border-0">
                  <th scope="row" className="py-1.5 pr-3 font-normal text-foreground">
                    {formatTokens(point.run.promptTokens)}
                  </th>
                  <td className="py-1.5 pr-3 text-right tabular-nums">
                    {metric.formatValue(point.stats.p50)}
                  </td>
                  <td className="py-1.5 pr-3 text-right tabular-nums">
                    {metric.formatValue(point.stats.p10)}
                  </td>
                  <td className="py-1.5 pr-3 text-right tabular-nums">
                    {metric.formatValue(point.stats.p90)}
                  </td>
                  <td className="py-1.5 text-right tabular-nums">
                    {formatInteger(point.stats.count)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <span id={tableId} className="sr-only">
        The chart is also available as a data table.
      </span>
    </figure>
  );
}
