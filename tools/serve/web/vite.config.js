import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// During development the UI runs on the Vite dev server while the C++ server
// keeps owning /v1, /health and /metrics. Requests are proxied so the browser
// sees a single origin and no CORS configuration is needed.
const backend = process.env.ZINFERLM_BACKEND || "http://127.0.0.1:8080";

export default defineConfig({
  plugins: [react(), tailwindcss()],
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
