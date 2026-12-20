import { defineConfig } from "vitest/config";

export default defineConfig({
  // Relative paths, so the site works from any folder or preview host, not only from the domain root.
  base: "./",
  build: {
    target: "es2022",
    assetsInlineLimit: 0,
  },
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  test: {
    environment: "node",
    include: ["test/**/*.test.ts"],
  },
});
