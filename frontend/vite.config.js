import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  // Relative asset paths so the build works under any path or host.
  base: "./",
  server: {
    port: 5173,
    // Dev mirrors production: the UI calls /api/*, forwarded to uvicorn
    // with the /api prefix stripped (same as deploy/nginx.conf).
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ""),
      },
    },
  },
});
