// Shared number/time formatting for the benchmark views. Kept dependency-free
// so it can also be imported by the Node validation script.

const integerFormatter = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 0,
});

export function isFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value);
}

export function formatInteger(value) {
  return isFiniteNumber(value) ? integerFormatter.format(Math.round(value)) : "—";
}

export function formatDecimal(value, digits = 2) {
  if (!isFiniteNumber(value)) return "—";
  return value.toLocaleString("en-US", { maximumFractionDigits: digits });
}

export function formatTokens(value) {
  if (!isFiniteNumber(value)) return "—";
  if (value >= 10000) return `${formatDecimal(value / 1000, 1)}K`;
  return formatInteger(value);
}

// Compact axis labels for the prompt-token sweep: 64, 128, …, 1K, 2K, 8K.
export function formatAxisTokens(value) {
  if (!isFiniteNumber(value)) return "—";
  if (value >= 1024 && value % 1024 === 0) {
    return `${value / 1024}K`;
  }
  if (value >= 1000) {
    const thousands = value / 1000;
    return `${Number.isInteger(thousands) ? thousands : formatDecimal(thousands, 1)}K`;
  }
  return formatInteger(value);
}

export function formatAxisNumber(value) {
  if (!isFiniteNumber(value)) return "—";
  if (value === 0) return "0";
  if (Math.abs(value) >= 1000) {
    const thousands = value / 1000;
    return `${formatDecimal(thousands, Math.abs(thousands) >= 10 ? 0 : 1)}K`;
  }
  if (Math.abs(value) < 10) return formatDecimal(value, 1);
  return formatInteger(value);
}

export function formatMs(value) {
  if (!isFiniteNumber(value)) return "—";
  if (value >= 1000) {
    return `${formatDecimal(value / 1000, value >= 10000 ? 1 : 2)} s`;
  }
  return `${formatDecimal(value, value < 10 ? 1 : 0)} ms`;
}

export function formatRate(value) {
  return `${formatInteger(value)} tok/s`;
}

export function formatSeconds(value) {
  if (!isFiniteNumber(value)) return "—";
  return `${formatDecimal(value, value < 10 ? 2 : 1)} s`;
}

export function formatDuration(value) {
  if (!isFiniteNumber(value)) return "—";
  if (value < 60) return formatSeconds(value);
  const totalSeconds = Math.round(value);
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  return `${minutes}m ${seconds}s`;
}

export function formatDateTime(epochSeconds) {
  if (!isFiniteNumber(epochSeconds)) return "—";
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(epochSeconds * 1000));
}

export function formatPercent(value, digits = 1) {
  if (!isFiniteNumber(value)) return "—";
  return `${formatDecimal(value, digits)}%`;
}
