#!/usr/bin/env node
// Validates that every guidellm JSON file in benchmarks/ is parseable by the
// same normaliser the UI uses. Run with: npm run benchmarks:check

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { parseBenchmarkFile } from "../src/lib/benchmarkParser.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const benchmarksDir = path.resolve(here, "../../../../benchmarks");

if (!fs.existsSync(benchmarksDir)) {
  console.error(`Missing benchmarks directory: ${benchmarksDir}`);
  process.exit(1);
}

const files = [];
for (const entry of fs.readdirSync(benchmarksDir, { withFileTypes: true })) {
  if (entry.isFile() && entry.name.toLowerCase().endsWith(".json")) {
    files.push(entry.name);
  } else if (entry.isDirectory() && !entry.name.startsWith("_")) {
    const nested = path.join(benchmarksDir, entry.name, "results.json");
    if (fs.existsSync(nested)) {
      files.push(`${entry.name}/results.json`);
    }
  }
}
files.sort();

if (files.length === 0) {
  console.error(`No JSON files found in ${benchmarksDir}`);
  process.exit(1);
}

let failed = false;
let runCount = 0;
let requestCount = 0;
const summaries = [];

for (const file of files) {
  try {
    const raw = JSON.parse(
      fs.readFileSync(path.join(benchmarksDir, ...file.split("/")), "utf8")
    );
    const runs = parseBenchmarkFile(raw, file);
    runCount += runs.length;
    for (const run of runs) {
      requestCount += run.requests.length;
      const ttft = run.metrics.ttft;
      const throughput = run.metrics.promptTokensPerSecond;
      if (!ttft || !throughput) {
        throw new Error(`${file}: missing TTFT or prompt-throughput stats.`);
      }
      if (run.requests.length === 0) {
        throw new Error(`${file}: no successful requests.`);
      }
      summaries.push(
        [
          run.label.padEnd(10),
          `${String(run.requests.length).padStart(3)} req`,
          `TTFT p50 ${ttft.p50?.toFixed(1) ?? "—"} ms`,
          `prompt ${throughput.mean?.toFixed(0) ?? "—"} tok/s`,
        ].join("  ")
      );
    }
  } catch (error) {
    failed = true;
    console.error(`✗ ${file}: ${error.message}`);
  }
}

for (const summary of summaries) console.log(`✓ ${summary}`);

console.log(
  `\n${files.length} files, ${runCount} runs, ${requestCount} successful requests.`
);

if (failed) process.exit(1);
