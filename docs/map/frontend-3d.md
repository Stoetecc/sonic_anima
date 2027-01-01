---
status: verified
verified_at: 2026-12-06
commit: 9922e00
---
# Frontend, Contratos API y Visualizador 3D

Mapa de pestañas React, contratos compartidos con FastAPI, renderizado WebGL y build de producción.

---

## 1. Pestañas y Puentes entre Vistas (`frontend/src/App.tsx`)

| Pestaña (`activeTab`) | Componente | Puentes transversales en `App.tsx` |
| :--- | :--- | :--- |
| `lyrics` *(por defecto)* | `LyricsTab` (`frontend/src/App.tsx:344`) | Recibe `externalChatPrompt` desde Constelaciones / inspector. |
| `discover` | `DiscoverTab` (`frontend/src/App.tsx:346`) | Navega a Procesamiento vía `onNavigateToProcessing`. Incluye `NewReleasesSection.tsx`, `DiscoverEntityDrawer.tsx`, `DiscoverAdvisorPanel.tsx`. |
| `visualizer` | `VisualizerTab` (`frontend/src/App.tsx:349`) | Orquesta `PointCloudCanvas.tsx`, `ConstellationControlPanel.tsx` y `TrackInspectorPanel.tsx` (`VisualizerTab.tsx:35-36`). Envía pistas al Chatbot. |
| `experiments` | `ExperimentsTab` (`frontend/src/App.tsx:357`) | Selector modular por pills: `Puente Sonoro (A → B)` (`TrackTransitionModule`) e `Instrumentación & Mezcla` (`AudioLabTab` simplificado con gestión de VRAM). |
| `analysis` *(sistema)* | `AnalysisTab` (`frontend/src/App.tsx:359`) | Controla Pipeline Maestro, `GenreTaxonomySection.tsx` y `ArtworkPrecacheSection.tsx`. |

---

## 2. Contratos Compartidos y Renderizado 3D

- **Contratos HTTP/SSE**: todas las llamadas viven en `frontend/src/api/client.ts` y los tipos compartidos en `frontend/src/types/index.ts`, reflejando `backend/models.py`.
- **Visualizador 3D (`VisualizerTab.tsx:44` + `PointCloudCanvas.tsx`)**:
  - Dos modos espaciales (`SpatialMode = "umap" | "manual"`): UMAP sobre `ultra_hybrid` (`robust` + `hdbscan`) o ejes acústicos manuales.
  - 5 lentes de color: `constellations`, `fourth_dimension`, `macro_genre`, `lyric_theme`, `listening_heatmap`.
  - Mantener shaders/geometrías fluidos en WebGL sin bloquear el hilo principal ni disparar re-renders innecesarios.
- **Estilos**: `frontend/src/styles.css` (~12.1k líneas) + hojas temáticas por pestaña (`LyricsTabSoulTheme.css`, `MacroThemesShowcase.css`, `DiscoverTab.css`, `VisualizerSoulTheme.css`, `AnalysisTabSoulTheme.css`). Evitar seguir engordando `styles.css` con estilos específicos de una sola pestaña.

---

## 3. Regla de Compilación y Despliegue

- **Afecta a**: si el usuario prueba en `:8000` o `SonicAnima.exe`, **todo cambio en `frontend/` requiere**:
  ```powershell
  cd frontend; npm run build
  ```
  para regenerar `frontend/dist` (que FastAPI sirve directamente).
- **NO afecta a**: el build de frontend no toca `backend/music_library.db` ni reinicia el worker IPC.
