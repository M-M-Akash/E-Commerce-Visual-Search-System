import "@fontsource-variable/archivo/wdth.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "../styles.css";
import "./products.css";
import { ProductsPage } from "./ProductsPage";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ProductsPage />
  </StrictMode>,
);
