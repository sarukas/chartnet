import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { fs: { allow: [".."] } }, // the samples are the visual test cases
  test: { include: ["test/**/*.test.ts"] },
});
