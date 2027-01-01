import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { migrateLegacyStorageKeys } from "./utils/storageMigration";
import "./styles.css";
import "./mobile.css";
import "./styles/focus-accessibility.css";

migrateLegacyStorageKeys();

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
