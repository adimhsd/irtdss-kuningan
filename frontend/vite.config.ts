import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  define: {
    __PUBLIC_DEMO_MODE__: JSON.stringify(
      process.env.PUBLIC_DEMO_MODE ?? process.env.VITE_PUBLIC_DEMO_MODE ?? ""
    ),
  },
  server: {
    host: "127.0.0.1",
    port: 5175,
    strictPort: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8020",
        changeOrigin: true,
      },
    },
  },
});
