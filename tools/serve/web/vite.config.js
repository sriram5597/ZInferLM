import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// During development the UI runs on the Vite dev server while the C++ server
// keeps owning /v1, /health and /metrics. Requests are proxied so the browser
// sees a single origin and no CORS configuration is needed.
const backend = process.env.ZINFERLM_BACKEND || "http://127.0.0.1:8080";

// Serve guidellm outputs directly from the repository's benchmarks/ directory
// in dev and preview, mirroring the C++ server's /benchmarks routes.
const benchmarksDir = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../benchmarks"
);

function sendJson(res, status, payload) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  res.end(JSON.stringify(payload));
}

function benchmarksFsMiddleware(req, res, next) {
  if (!req.url || !req.url.startsWith("/benchmarks")) {
    next();
    return;
  }

  let pathname;
  try {
    pathname = new URL(req.url, "http://localhost").pathname;
  } catch {
    sendJson(res, 400, { error: "Invalid URL." });
    return;
  }

  const isManifest =
    pathname === "/benchmarks" || pathname === "/benchmarks/";
  const isFile = pathname.startsWith("/benchmarks/");
  if (!isManifest && !isFile) {
    next();
    return;
  }

  if (req.method !== "GET") {
    sendJson(res, 405, { error: "Method not allowed." });
    return;
  }

  try {
    if (isManifest) {
      const files = fs
        .readdirSync(benchmarksDir, { withFileTypes: true })
        .filter((entry) => entry.isFile() && entry.name.endsWith(".json"))
        .map((entry) => entry.name)
        .sort();
      sendJson(res, 200, { files });
      return;
    }

    const name = decodeURIComponent(
      pathname.slice("/benchmarks/".length)
    );
    if (
      !name ||
      !/^[A-Za-z0-9._-]+\.json$/i.test(name) ||
      name.includes("..")
    ) {
      sendJson(res, 404, {
        error: `Benchmark file not found: ${pathname}`,
      });
      return;
    }

    const body = fs.readFileSync(path.join(benchmarksDir, name));
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Cache-Control", "no-store");
    res.end(body);
  } catch (error) {
    if (error?.code === "ENOENT" || error?.code === "ENOTDIR") {
      sendJson(res, 404, {
        error: error?.code === "ENOTDIR"
          ? "benchmarks is not a directory."
          : "Benchmark file not found.",
      });
      return;
    }
    sendJson(res, 500, {
      error: error instanceof Error ? error.message : String(error),
    });
  }
}

const benchmarksFsPlugin = {
  name: "zinferlm-benchmarks-fs",
  configureServer(server) {
    server.middlewares.use(benchmarksFsMiddleware);
  },
  configurePreviewServer(server) {
    server.middlewares.use(benchmarksFsMiddleware);
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss(), benchmarksFsPlugin],
  server: {
    port: 5173,
    proxy: {
      "/v1": backend,
      "/health": backend,
      "/metrics": backend,
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
