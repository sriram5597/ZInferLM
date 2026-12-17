import { formatTokens, isFiniteNumber } from "./format.js";

// Pure guidellm JSON normalisation. No fetch or DOM access lives here so the
// same parser can be exercised from Node against every file in benchmarks/.

function numberOrNull(value) {
  return isFiniteNumber(value) ? value : null;
}

function average(values) {
  const finite = values.filter(isFiniteNumber);
  if (finite.length === 0) return null;
  return finite.reduce((sum, value) => sum + value, 0) / finite.length;
}

function percentile(sorted, fraction) {
  if (sorted.length === 0) return null;
  if (sorted.length === 1) return sorted[0];
  const index = (sorted.length - 1) * fraction;
  const lower = Math.floor(index);
  const upper = Math.ceil(index);
  if (lower === upper) return sorted[lower];
  const weight = index - lower;
  return sorted[lower] + (sorted[upper] - sorted[lower]) * weight;
}

function statsFromValues(values) {
  const sorted = values.filter(isFiniteNumber).sort((a, b) => a - b);
  if (sorted.length === 0) return null;
  const mean = sorted.reduce((sum, value) => sum + value, 0) / sorted.length;
  const variance =
    sorted.reduce((sum, value) => sum + (value - mean) ** 2, 0) /
    sorted.length;
  return {
    mean,
    median: percentile(sorted, 0.5),
    p10: percentile(sorted, 0.1),
    p25: percentile(sorted, 0.25),
    p50: percentile(sorted, 0.5),
    p75: percentile(sorted, 0.75),
    p90: percentile(sorted, 0.9),
    p95: percentile(sorted, 0.95),
    p99: percentile(sorted, 0.99),
    min: sorted[0],
    max: sorted[sorted.length - 1],
    stdDev: Math.sqrt(variance),
    count: sorted.length,
  };
}

function statsFromMetric(metric) {
  const successful = metric?.successful;
  if (!successful) return null;
  const percentiles = successful.percentiles ?? {};
  const stats = {
    mean: numberOrNull(successful.mean),
    median:
      numberOrNull(successful.median) ?? numberOrNull(percentiles.p50),
    p10: numberOrNull(percentiles.p10),
    p25: numberOrNull(percentiles.p25),
    p50: numberOrNull(percentiles.p50),
    p75: numberOrNull(percentiles.p75),
    p90: numberOrNull(percentiles.p90),
    p95: numberOrNull(percentiles.p95),
    p99: numberOrNull(percentiles.p99),
    min: numberOrNull(successful.min),
    max: numberOrNull(successful.max),
    stdDev:
      numberOrNull(successful.std_dev) ?? numberOrNull(successful.stddev),
    count: numberOrNull(successful.count),
  };
  if (stats.p50 == null) stats.p50 = stats.median;
  if (stats.median == null) stats.median = stats.p50;
  return Object.values(stats).some(isFiniteNumber) ? stats : null;
}

function scaleStats(stats, factor) {
  if (!stats) return null;
  const scaled = { ...stats };
  for (const key of Object.keys(scaled)) {
    if (key === "count") continue;
    if (isFiniteNumber(scaled[key])) scaled[key] *= factor;
  }
  return scaled;
}

function metricStats(metrics, key, { fallbackValues, scale = 1 } = {}) {
  const fromMetric = statsFromMetric(metrics?.[key]);
  const stats =
    fromMetric ??
    (fallbackValues ? statsFromValues(fallbackValues) : null);
  return scaleStats(stats, scale);
}

function describeConstraint(spec, runConfig) {
  const fromSpec = Array.isArray(spec?.constraints) ? spec.constraints[0] : null;
  if (fromSpec) {
    if (fromSpec.kind === "max_requests" && isFiniteNumber(fromSpec.count)) {
      return `${fromSpec.count} requests`;
    }
    if (fromSpec.kind === "max_duration" && isFiniteNumber(fromSpec.seconds)) {
      return `${fromSpec.seconds}s`;
    }
    if (fromSpec.kind) return String(fromSpec.kind);
  }

  const bucket = runConfig?.constraints;
  if (bucket && typeof bucket === "object") {
    const first = Object.values(bucket)[0];
    const args = first?.args;
    if (args?.kind === "max_requests" && isFiniteNumber(args.count)) {
      return `${args.count} requests`;
    }
    if (args?.kind === "max_duration" && isFiniteNumber(args.seconds)) {
      return `${args.seconds}s`;
    }
    if (args?.kind) return String(args.kind);
  }
  return null;
}

function promptTokensFromFilename(file) {
  const match = /(?:^|[^0-9])(\d+)(?:[^0-9]*)$/.exec(file ?? "");
  return match ? Number(match[1]) : null;
}

function normaliseRequests(requests, runStart) {
  return requests.map((request, index) => {
    const start = numberOrNull(request.request_start_time);
    return {
      id: request.request_id ?? `request-${index + 1}`,
      index: index + 1,
      promptTokens: numberOrNull(request.prompt_tokens),
      outputTokens: numberOrNull(request.output_tokens),
      ttftMs: numberOrNull(request.time_to_first_token_ms),
      tpotMs: numberOrNull(request.time_per_output_token_ms),
      latencyMs:
        numberOrNull(request.request_latency) != null
          ? request.request_latency * 1000
          : null,
      tokensPerSecond: numberOrNull(request.tokens_per_second),
      outputTokensPerSecond: numberOrNull(request.output_tokens_per_second),
      avgRoundTripMs: numberOrNull(request.avg_round_trip_time_ms),
      startOffsetSec:
        start != null && runStart != null ? start - runStart : null,
    };
  });
}

function parseRun(benchmark, raw, file, benchmarkIndex) {
  const spec = raw?.config?.spec ?? {};
  const dataSpec = Array.isArray(spec.data) ? spec.data[0] : spec.data;
  const runConfig = benchmark?.config ?? {};
  const backend = runConfig.backend ?? spec.backend ?? {};
  const profile = runConfig.profile ?? spec.profile ?? {};
  const requests = Array.isArray(benchmark?.requests?.successful)
    ? benchmark.requests.successful
    : [];

  const configuredPromptTokens =
    numberOrNull(dataSpec?.prompt_tokens) ??
    numberOrNull(requests[0]?.prompt_tokens) ??
    promptTokensFromFilename(file);
  const configuredOutputTokens =
    numberOrNull(dataSpec?.output_tokens) ??
    numberOrNull(requests[0]?.output_tokens);

  const runStart =
    numberOrNull(benchmark?.start_time) ??
    numberOrNull(requests[0]?.request_start_time);
  const normalisedRequests = normaliseRequests(requests, runStart);
  const measuredPromptTokens = average(
    normalisedRequests.map((request) => request.promptTokens)
  );
  const measuredOutputTokens = average(
    normalisedRequests.map((request) => request.outputTokens)
  );

  const metrics = benchmark?.metrics ?? {};
  const ttftValues = normalisedRequests.map((request) => request.ttftMs);
  const tpotValues = normalisedRequests.map((request) => request.tpotMs);
  const latencyValues = normalisedRequests.map((request) => request.latencyMs);
  const throughputValues = normalisedRequests.map(
    (request) => request.tokensPerSecond
  );

  const totals = benchmark?.metrics?.request_totals ?? {};
  const successful =
    numberOrNull(totals.successful) ??
    normalisedRequests.length;
  const errored =
    numberOrNull(totals.errored) ?? benchmark?.requests?.errored?.length ?? 0;
  const incomplete =
    numberOrNull(totals.incomplete) ??
    benchmark?.requests?.incomplete?.length ??
    0;
  const total = numberOrNull(totals.total) ?? successful + errored + incomplete;

  const warningCount = Array.isArray(benchmark?.warnings)
    ? benchmark.warnings.length
    : 0;
  const runIndex = numberOrNull(runConfig.run_index) ?? benchmarkIndex;
  const baseLabel =
    configuredPromptTokens != null
      ? formatTokens(configuredPromptTokens)
      : (file ?? `run-${benchmarkIndex + 1}`).replace(/\.json$/i, "");

  return {
    id: `${file}#${benchmarkIndex}`,
    file,
    rawUrl: `/benchmarks/${String(file)
      .split("/")
      .map((segment) => encodeURIComponent(segment))
      .join("/")}`,
    label: baseLabel,
    baseLabel,
    runIndex,
    promptTokens: configuredPromptTokens,
    outputTokens: configuredOutputTokens,
    measuredPromptTokens,
    measuredOutputTokens,
    model: backend.model ?? null,
    target: backend.target ?? null,
    requestFormat: backend.request_format ?? null,
    profileKind: profile.kind ?? null,
    strategy: runConfig.strategy?.type_ ?? null,
    workerCount: numberOrNull(runConfig.strategy?.worker_count),
    maxConcurrency: numberOrNull(runConfig.strategy?.max_concurrency),
    constraint: describeConstraint(spec, runConfig),
    dataKind: dataSpec?.kind ?? null,
    startedAt: numberOrNull(benchmark?.start_time),
    endedAt: numberOrNull(benchmark?.end_time),
    durationSec: numberOrNull(benchmark?.duration),
    totals: { successful, errored, incomplete, total },
    warningCount,
    metrics: {
      ttft: metricStats(metrics, "time_to_first_token_ms", {
        fallbackValues: ttftValues,
      }),
      tpot: metricStats(metrics, "time_per_output_token_ms", {
        fallbackValues: tpotValues,
      }),
      requestLatency: metricStats(metrics, "request_latency", {
        fallbackValues: latencyValues,
        scale: 1000,
      }),
      promptTokensPerSecond: metricStats(metrics, "prompt_tokens_per_second"),
      outputTokensPerSecond: metricStats(metrics, "output_tokens_per_second"),
      tokensPerSecond: metricStats(metrics, "tokens_per_second", {
        fallbackValues: throughputValues,
      }),
      requestsPerSecond: metricStats(metrics, "requests_per_second"),
      concurrency: metricStats(metrics, "request_concurrency"),
      interTokenLatency: metricStats(metrics, "inter_token_latency_ms"),
      roundTripTime: metricStats(metrics, "avg_round_trip_time_ms"),
    },
    requests: normalisedRequests,
    source: {
      guidellmVersion: raw?.metadata?.guidellm_version ?? null,
      pythonVersion: raw?.metadata?.python_version ?? null,
      platform: raw?.metadata?.platform ?? null,
    },
    warnings: Array.isArray(benchmark?.warnings) ? benchmark.warnings : [],
  };
}

function addDuplicateSuffixes(runs) {
  const counts = new Map();
  for (const run of runs) {
    const key = run.baseLabel;
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  if ([...counts.values()].every((count) => count === 1)) return runs;

  const seen = new Map();
  return runs.map((run) => {
    if (counts.get(run.baseLabel) <= 1) return run;
    const next = (seen.get(run.baseLabel) ?? 0) + 1;
    seen.set(run.baseLabel, next);
    return { ...run, label: `${run.baseLabel} · run ${next}` };
  });
}

export function parseBenchmarkFile(raw, file) {
  if (!raw || typeof raw !== "object") {
    throw new Error(`${file}: expected a JSON object.`);
  }
  const benchmarks = Array.isArray(raw.benchmarks) ? raw.benchmarks : [];
  if (benchmarks.length === 0) {
    throw new Error(`${file}: no benchmarks[] entries found.`);
  }

  const runs = benchmarks.map((benchmark, index) =>
    parseRun(benchmark, raw, file, index)
  );
  return addDuplicateSuffixes(runs);
}

export function parseBenchmarkFiles(entries) {
  const runs = [];
  const failures = [];
  for (const entry of entries) {
    try {
      runs.push(...parseBenchmarkFile(entry.raw, entry.file));
    } catch (error) {
      failures.push({
        file: entry.file,
        message: error instanceof Error ? error.message : String(error),
      });
    }
  }
  runs.sort(
    (a, b) =>
      (a.promptTokens ?? Number.MAX_SAFE_INTEGER) -
        (b.promptTokens ?? Number.MAX_SAFE_INTEGER) ||
      a.file.localeCompare(b.file) ||
      a.id.localeCompare(b.id)
  );
  return { runs, failures };
}

// Exported for tests/tools that need the same statistic shape without a
// guidellm metrics object.
export { statsFromValues };
