import { parseBenchmarkFile } from "./benchmarkParser.js";

const MANIFEST_URL = "/benchmarks/";

export class BenchmarkLoadError extends Error {
  constructor(message, { url, status, cause } = {}) {
    super(message, cause ? { cause } : undefined);
    this.name = "BenchmarkLoadError";
    this.url = url;
    this.status = status;
  }
}

async function fetchJson(url, signal) {
  let response;
  try {
    response = await fetch(url, {
      signal,
      cache: "no-store",
      headers: { Accept: "application/json" },
    });
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    throw new BenchmarkLoadError(`Could not reach ${url}.`, {
      url,
      cause: error,
    });
  }

  if (!response.ok) {
    throw new BenchmarkLoadError(
      `Request to ${url} failed with HTTP ${response.status}.`,
      { url, status: response.status }
    );
  }

  const contentType = response.headers.get("content-type") ?? "";
  if (!contentType.includes("application/json")) {
    throw new BenchmarkLoadError(
      `${url} did not return JSON (received ${contentType || "no content type"}).`,
      { url, status: response.status }
    );
  }

  try {
    return await response.json();
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    throw new BenchmarkLoadError(`Could not parse JSON from ${url}.`, {
      url,
      status: response.status,
      cause: error,
    });
  }
}

function normaliseManifest(payload) {
  const rawFiles = Array.isArray(payload?.files) ? payload.files : [];
  const seen = new Set();
  const files = [];
  for (const entry of rawFiles) {
    const name =
      typeof entry === "string"
        ? entry
        : typeof entry?.name === "string"
          ? entry.name
          : null;
    if (!name || seen.has(name)) continue;
    // Allow top-level JSON files and <scenario>/results.json paths.
    const valid =
      /^[A-Za-z0-9][A-Za-z0-9._-]*\.json$/i.test(name) ||
      /^[A-Za-z0-9][A-Za-z0-9._-]*\/results\.json$/i.test(name);
    if (!valid || name.includes("..")) {
      continue;
    }
    seen.add(name);
    files.push(name);
  }
  return files;
}

export async function fetchBenchmarkManifest(signal) {
  const payload = await fetchJson(MANIFEST_URL, signal);
  return normaliseManifest(payload);
}

export async function fetchBenchmarkFile(file, signal) {
  const encoded = file
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/");
  return fetchJson(`/benchmarks/${encoded}`, signal);
}

export async function loadBenchmarkRuns({ signal, onProgress } = {}) {
  const files = await fetchBenchmarkManifest(signal);
  if (files.length === 0) {
    return { runs: [], failures: [], fileCount: 0 };
  }

  let loaded = 0;
  const fail = (file, error) => ({
    file,
    message: error instanceof Error ? error.message : String(error),
  });

  const results = await Promise.allSettled(
    files.map(async (file) => {
      try {
        const raw = await fetchBenchmarkFile(file, signal);
        return parseBenchmarkFile(raw, file);
      } finally {
        loaded += 1;
        onProgress?.({ loaded, total: files.length });
      }
    })
  );

  if (signal?.aborted) {
    throw new DOMException("The benchmark load was aborted.", "AbortError");
  }

  const runs = [];
  const failures = [];
  results.forEach((result, index) => {
    if (result.status === "fulfilled") {
      runs.push(...result.value);
    } else {
      failures.push(fail(files[index], result.reason));
    }
  });

  runs.sort(
    (a, b) =>
      (a.promptTokens ?? Number.MAX_SAFE_INTEGER) -
        (b.promptTokens ?? Number.MAX_SAFE_INTEGER) ||
      a.file.localeCompare(b.file) ||
      a.id.localeCompare(b.id)
  );

  return { runs, failures, fileCount: files.length };
}
