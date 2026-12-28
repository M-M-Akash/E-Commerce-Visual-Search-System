import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const api = "http://127.0.0.1:8000";

// Two pages: index.html (public search) and products.html (for vendors, behind a login).
// In development Vite serves both on :5173 and forwards API calls to FastAPI, so the browser
// sees one origin and no CORS setup is needed. In production nginx does this.
export default defineConfig({
  plugins: [react()],
  build: { rollupOptions: { input: ["index.html", "products.html"] } },
  server: {
    // Matches /products and /products/..., but not the /products.html page.
    proxy: { "/search": api, "/vendors": api, "^/products([/?]|$)": api },
  },
});
