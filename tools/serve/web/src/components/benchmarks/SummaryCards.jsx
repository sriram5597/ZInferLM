import { formatInteger, formatMs, formatRate, formatTokens } from "../../lib/format.js";
import StatCard from "./StatCard.jsx";

function minBy(runs, read) {
  return runs.reduce((best, run) => {
    const value = read(run);
    if (!Number.isFinite(value)) return best;
    if (!best || value < best.value) return { run, value };
    return best;
  }, null);
}

function maxBy(runs, read) {
  return runs.reduce((best, run) => {
    const value = read(run);
    if (!Number.isFinite(value)) return best;
    if (!best || value > best.value) return { run, value };
    return best;
  }, null);
}

export default function SummaryCards({ runs }) {
  const totalRequests = runs.reduce(
    (sum, run) => sum + (run.totals?.successful ?? run.requests.length),
    0
  );
  const promptTokens = runs
    .map((run) => run.promptTokens)
    .filter((value) => Number.isFinite(value));
  const bestTtft = minBy(runs, (run) => run.metrics.ttft?.p50);
  const peakThroughput = maxBy(
    runs,
    (run) => run.metrics.promptTokensPerSecond?.mean
  );

  const promptRange =
    promptTokens.length > 0
      ? `${formatTokens(Math.min(...promptTokens))} → ${formatTokens(
          Math.max(...promptTokens)
        )}`
      : "—";

  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      <StatCard
        label="Runs loaded"
        value={formatInteger(runs.length)}
        detail={`${formatInteger(totalRequests)} successful requests`}
      />
      <StatCard
        label="Prompt sweep"
        value={promptRange}
        detail="prompt tokens per run"
      />
      <StatCard
        label="Lowest TTFT"
        value={bestTtft ? formatMs(bestTtft.value) : "—"}
        detail={bestTtft ? `at ${bestTtft.run.label} · p50` : "no TTFT data"}
        tone="positive"
      />
      <StatCard
        label="Peak prompt throughput"
        value={peakThroughput ? formatRate(peakThroughput.value) : "—"}
        detail={
          peakThroughput
            ? `at ${peakThroughput.run.label} · mean`
            : "no throughput data"
        }
        tone="accent"
      />
    </div>
  );
}
