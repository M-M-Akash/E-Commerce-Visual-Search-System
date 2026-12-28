import "@fontsource-variable/archivo/wdth.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "../styles.css";
import "./products.css";
import { Account } from "./Account";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Account />
  </StrictMode>,
);
