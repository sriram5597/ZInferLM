import { formatAxisNumber, formatMs, formatRate } from "../../lib/format.js";

export const LATENCY_METRICS = [
  {
    id: "ttft",
    label: "TTFT",
    title: "Time to first token",
    description:
      "p50 across the prompt-token sweep. Hover a point for its p10–p90 range.",
    unit: "ms",
    color: "var(--color-chart-ttft)",
    getStats: (run) => run.metrics.ttft,
    formatValue: (value) => formatMs(value),
    formatAxis: (value) => formatAxisNumber(value),
  },
  {
    id: "latency",
    label: "Latency",
    title: "Request latency",
    description:
      "End-to-end request duration. With one output token this closely tracks TTFT. Hover for percentiles.",
    unit: "ms",
    color: "var(--color-chart-latency)",
    getStats: (run) => run.metrics.requestLatency,
    formatValue: (value) => formatMs(value),
    formatAxis: (value) => formatAxisNumber(value),
  },
  {
    id: "tpot",
    label: "TPOT",
    title: "Time per output token",
    description:
      "Milliseconds per generated token. With one output token this matches TTFT. Hover for percentiles.",
    unit: "ms",
    color: "var(--color-chart-tpot)",
    getStats: (run) => run.metrics.tpot,
    formatValue: (value) => formatMs(value),
    formatAxis: (value) => formatAxisNumber(value),
  },
];

export const THROUGHPUT_METRIC = {
  id: "throughput",
  label: "Prompt throughput",
  title: "Prompt processing throughput",
  description:
    "Guidellm's prompt tokens per second. Throughput rises with context until fixed overhead is amortised, then falls.",
  unit: "tok/s",
  color: "var(--color-chart-throughput)",
  getStats: (run) => run.metrics.promptTokensPerSecond,
  formatValue: (value) => formatRate(value),
  formatAxis: (value) => formatAxisNumber(value),
};

export function getLatencyMetric(id) {
  return LATENCY_METRICS.find((metric) => metric.id === id) ?? LATENCY_METRICS[0];
}
