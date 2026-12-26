import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the page is served by Vite on :5173 and API calls are forwarded to FastAPI,
// so the browser sees one origin and no CORS setup is needed. In production nginx does this.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/search": "http://127.0.0.1:8000" } },
});
