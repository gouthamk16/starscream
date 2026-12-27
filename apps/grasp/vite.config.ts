import preact from "@preact/preset-vite";
import { defineConfig } from "vitest/config";

export default defineConfig({
  base: "./",
  plugins: [preact()],
  build: { target: "es2023", chunkSizeWarningLimit: 900 },
  worker: { format: "es" },
  optimizeDeps: { exclude: ["@mediapipe/tasks-vision"] },
  test: { environment: "jsdom", include: ["test/**/*.test.ts"] },
});
