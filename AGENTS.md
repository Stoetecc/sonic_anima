# Guía de Arquitectura y Desarrollo — Sonic Anima

Este documento sirve como mapa técnico, referencia de invariantes y guía de buenas prácticas para desarrolladores y agentes que trabajen en **Sonic Anima**.

> [!NOTE]
> **Configuración local opcional (`AGENTS.local.md`)**: si existe un fichero `AGENTS.local.md` en la raíz del checkout principal (ignorado por Git), es obligatorio leerlo antes de ejecutar operaciones remotas de Git o despliegues, ya que sus reglas locales prevalecen sobre la sección de flujo Git de este documento. En clones o *forks* estándar donde `AGENTS.local.md` no existe, aplica directamente las reglas generales de este fichero.

### Mapa Rápido de Subsistemas (`docs/map/`)
Antes de modificar áreas con acoplamiento transversal, abre solo la ficha correspondiente:
- **Impacto de cambios y consumidores externos (*Hits / Does not hit*)**: [docs/map/effects.md](docs/map/effects.md)
- **IPC, Worker de cómputo y Pipeline Maestro**: [docs/map/ipc-pipeline.md](docs/map/ipc-pipeline.md)
- **Letras, RAG Tri-Modal, Chatbot SSE y LLM local**: [docs/map/rag-lyrics.md](docs/map/rag-lyrics.md)
- **Descubrimiento, Last.fm, Plex y carátulas (local vs externo)**: [docs/map/discover-media.md](docs/map/discover-media.md)
- **Frontend, contratos API/TS, WebGL 3D y build `:8000`**: [docs/map/frontend-3d.md](docs/map/frontend-3d.md)
- **Verificación de enlaces y citas `archivo:línea`**: `backend\.venv\Scripts\python.exe docs\map\check_links.py`

---

## 1. Visión General y Stack Real

**Sonic Anima** *(Curaduría Musical IA · RAG Lírico & Acústico · Descubrimiento & Constelaciones)* es una plataforma local de alto rendimiento en Windows para curaduría musical con IA, análisis lírico/acústico profundo, descubrimiento híbrido (local + externo) y exploración espacial 3D de bibliotecas musicales de gran escala (~26.000–30.000 pistas `FLAC`/`WAV`/`MP3`, en disco local o NAS SMB).

### Stack Tecnológico
- **Frontend**: React 18, TypeScript, Three.js / WebGL (shaders GLSL personalizados), Lucide React, Vite (`frontend/`).
- **Backend Web & Cómputo**: FastAPI, Uvicorn, Python 3.10+ (`backend/.venv`), SQLite en modo WAL (`music_library.db` + `ipc_bus.db`), Pydantic v2, `httpx`, `mutagen`, `pystray`, Pillow.
- **DSP y Modelos Neuronales de Audio**: Librosa, SoundFile, SoXR, PyTorch CUDA (FP16), Scikit-learn, UMAP-learn, HDBSCAN:
  - **MERT-v1-330M (1024D)** y **LAION-CLAP Music (512D)** (embeddings guardados como `BLOB` en SQLite; vectores de gusto acústico L2-normalizados cacheados en `backend/.projection_cache/acoustic_taste_vectors_v2.npz`).
  - **Beat This!** (beat/downbeat tracking).
  - **Audio-LLM** bajo demanda en GPU: `Qwen2-Audio-7B-Instruct`, `MOSS-Music-8B` (Instruct/Thinking) y modo Híbrido DSP.
- **Letras, NLP, Taxonomía y RAG Tri-Modal**: `intfloat/multilingual-e5-base` (768D), `BAAI/bge-reranker-v2-m3`, SQLite **FTS5 BM25** (`track_lyrics_fts`), y LLM OpenAI-compatible vía `backend/services/lmstudio_client.py` (**LM Studio** local o en red local / **Ollama**, con limpieza de bloques `<think>`, JSON Schema estructurado y fallback automático XML `<tool_call>` para modelos sin `tool_use` nativo, sin fallback heurístico).
- **Integraciones Externas Opcionales**:
  - **MusicBrainz** (1 req/s estricto) y **LRCLIB** (letras sincronizadas/planas).
  - **Last.fm API v2** (tags, historial de scrobbles + grafo colaborativo `artist.getSimilar`, `track.getSimilar`, `artist.getTopAlbums`, `artist.getTopTracks` y estación `recommended`).
  - **Plex Media Server** (valoraciones `0–5★` y `plex_view_count` vía API HTTP o SQLite read-only).
  - **Traza** (fuente canónica opcional de scrobbles y almacén compartido de features acústicas/líricas vía `/api/v1/music/*`).
  - **Catálogos públicos de Deezer e iTunes/Apple Music** (previews oficiales de 30s sin evasión de DRM, portadas externas, tracklists y radar de lanzamientos *Out Now* / *Coming Soon*, más enlaces directos a tiendas lossless: Bandcamp, Qobuz, 7digital, HDtracks).

---

## 2. Arquitectura de Procesos, IPC y Ejecución

### Aislamiento en 2 procesos + IPC SQLite
- **Proceso Web (`backend/main.py`)**: sirve la API REST/SSE y los archivos estáticos en `:8000`. Arranca y supervisa al worker mediante `backend/services/worker_supervisor.py` y precalienta modelos RAG (`schedule_neural_rag_prewarm`).
- **Proceso Worker (`backend/compute_worker.py`)**: ejecuta en proceso independiente (prioridad `BELOW_NORMAL`, afinidad a P-Cores y watchdog del padre) el cómputo pesado de CPU/GPU gestionado por IPC: Pipeline Maestro (`pipeline.*`), análisis DSP/GPU (`analysis.*`), enriquecimiento (`enrichment.*`), pre-cálculo de proyecciones (`precompute.*`) y barridos de constelaciones (`constellations.*`).
- **Orquestadores ligeros / I/O en el Proceso Web**: tareas asíncronas o de red/LLM lanzadas desde endpoints REST corren como hilos gestionados en el proceso web (`artwork_precache_orchestrator`, `lastfm_graph_sync_orchestrator`, `new_releases_sync_orchestrator`, `genre_taxonomy_orchestrator`, y ejecuciones directas fuera del pipeline).
- **Bus IPC (`backend/ipc_bus.db` vía `backend/services/ipc_manager.py`)**: tablas `ipc_commands` y `ipc_telemetry` en una BD SQLite independiente de `music_library.db` para evitar contención WAL.
- **Regla de sincronización IPC**: si añades o cambias comandos, parámetros o telemetría del worker, mantén alineados `backend/main.py` ↔ `backend/services/worker_supervisor.py` ↔ `backend/compute_worker.py`.

### Modos de ejecución
1. **Desarrollo (`start_app.bat`)**: levanta FastAPI en `:8000` y Vite HMR en `:5173`.
2. **Producción / Bandeja del sistema (`SonicAnima.exe` compilado con `build_launcher.bat` desde `Launcher.cs` → `backend/tray_service.py`)**: ejecuta FastAPI en segundo plano sin consola sirviendo `frontend/dist` directamente en `:8000` (loopback y LAN), con soporte de inicio automático en Windows (`SonicAnima.lnk`) y regla de firewall (`permitir_acceso_red_local.bat`).
   - **Acceso HTTPS opcional**: publicable detrás de Tailscale Serve o un reverse proxy como Caddy (`flush_interval -1` para SSE).
   - **Importante**: cualquier cambio en `frontend/` requiere compilar `frontend/dist` con `npm run build` (`build_frontend.bat`) para que `:8000` y `SonicAnima.exe` sirvan la versión nueva.

---

## 3. Organización Funcional

1. **Lírica, Temas & Chatbot IA (`LyricsTab`)**: captura de letras, análisis semántico LLM por pista y álbum conceptual, 16 macro-temas canónicos, clustering de sub-temas y **Chatbot Agente RAG Tri-Modal** (E5 + CLAP centrado + Reranker + FTS5 + Tool-Calling + SSE).
2. **Descubrimiento & Last.fm (`DiscoverTab`)**: *En tu librería*, *Joyas Olvidadas*, *Fuera de tu librería* (previews 30s Deezer/iTunes y enlaces lossless), *Novedades (`NewReleasesSection.tsx`)*, *Wishlist* y **Asesor IA bajo demanda (`DiscoverAdvisorPanel.tsx`)**.
3. **Constelaciones (`VisualizerTab`)**: explorador espacial 3D en perspectiva (`PointCloudCanvas.tsx`, `ConstellationControlPanel.tsx`) con modos `umap` / `manual`, **5 lentes de color**, inspector lateral (`TrackInspectorPanel.tsx`) y reproductor con forma de onda (`TrackAudioPlayer.tsx`).
4. **Experimentos (`ExperimentsTab`)**: *Puente Sonoro (A → B)*, *Instrumentación & Mezcla (`AudioLabTab`)* y *Auditor de Duplicados Acústicos* (100% read-only).
5. **Procesamiento (`AnalysisTab`)**: Pipeline Maestro, Taxonomía Jerárquica de Géneros con IA, pre-caché de carátulas, KPIs de salud, calculadora predictiva de tiempos y mantenimiento de BD.

---

## 4. Invariantes Técnicos y Reglas Críticas

1. **Carátulas locales (`artwork_service.py`) vs. Portadas externas (`preview_resolver_service.py`)**:
   - Para pistas locales (`tracks`), extraer **estrictamente** arte incrustado en cada archivo de audio (nunca `folder.jpg` ni descargas externas), almacenando previews WebP compactas deduplicadas por SHA-1 en `backend/.artwork_cache/blobs/`.
   - En cache hit local, nunca hacer `os.stat` ni lecturas sobre SMB/NAS; respetar el semáforo de concurrencia SMB y nunca envenenar la caché negativa si el NAS no está disponible temporalmente.
   - Las portadas y previews de 30s de candidatos externos se gestionan por separado en `external_preview_cache` mediante APIs públicas oficiales (Deezer / iTunes, sin evasión de DRM).
2. **Compresión HTTP (`main.py`)**: `_SelectiveGZipMiddleware` debe excluir siempre rutas `/stream` (SSE) y `/artwork` (WebP ya comprimido).
3. **Identidad de archivos (`database.py`)**: mantener `partial_hash` (BLAKE2b 128-bit de primeros/últimos 64 KB + tamaño) para preservar metadatos, ratings, scrobbles y embeddings ante renombrados o movimientos de carpetas.
4. **Separación Plex vs Last.fm**: las valoraciones por estrellas (`user_rating` en escala `0.0..5.0★`) y `plex_view_count` son independientes de los scrobbles de Last.fm (`user_play_count`).
5. **Rate limits, LLM sin fallback heurístico y VRAM**: respetar 1 req/s en MusicBrainz, 0.25 s en Last.fm y rate limiters en Deezer/iTunes; exigir modelo real activo en LM Studio/Ollama limpiando `<think>` con `lmstudio_client.py` sin inventar heurísticas silenciosas; respetar los perfiles automáticos de VRAM (`SONIC_ANIMA_RAG_DEVICE=auto|cpu|cuda` en `< 16 GB` y `SONIC_ANIMA_AUDIO_LAB_QUANT=auto|4bit|fp16` en `< 18 GB`) descargando explícitamente AudioLab (`unload_model`).
6. **Cachés y entorno en disco**: nunca borrar `backend/music_library.db` ni las cachés (`backend/.artwork_cache`, `.projection_cache`, `.model_cache`, `.waveform_cache`, `.enrichment_cache`) salvo petición explícita, y excluirlas siempre junto a `.venv` y `node_modules` al buscar.
7. **Compatibilidad con consumidores externos Read-Only**: `backend/music_library.db` (`?mode=ro`), `backend/.artwork_cache/blobs/`, `backend/.waveform_cache/` y `/api/export/v1/*` pueden ser consumidos por servicios externos de solo lectura. Preserva compatibilidad hacia atrás en tablas/columnas clave (`tracks`, `track_lyrics`, `lyric_macro_themes`, `album_genre_taxonomy`, `user_scrobbles`, `user_plex_ratings`, `track_artwork_cache`) y en los DTOs de `backend/routers/export_models.py`.

---

## 5. Comandos de Entorno, Compilación y Verificación

- **Intérprete Python del proyecto**: usar siempre `backend\.venv\Scripts\python.exe`.
- **Tests de Backend** (`pytest` no es requerido; son scripts ejecutables):
  ```powershell
  backend\.venv\Scripts\python.exe docs\map\check_links.py
  backend\.venv\Scripts\python.exe backend\tests\test_core_infra.py
  backend\.venv\Scripts\python.exe backend\tests\test_lyrics_system.py
  backend\.venv\Scripts\python.exe backend\tests\test_plex_integration.py
  backend\.venv\Scripts\python.exe backend\tests\test_traza_integration.py
  backend\.venv\Scripts\python.exe backend\tests\test_export_api.py
  backend\.venv\Scripts\python.exe backend\tests\test_audio_lab.py
  backend\.venv\Scripts\python.exe backend\tests\test_retag_lyrics.py
  backend\.venv\Scripts\python.exe backend\tests\test_recommendations.py
  backend\.venv\Scripts\python.exe backend\tests\test_lastfm_window_sync.py
  backend\.venv\Scripts\python.exe backend\tests\test_lmstudio_features.py
  ```
- **Typecheck y build de Frontend**: `cd frontend; npm run build`
- **Compilación de lanzador Windows**: `build_launcher.bat`

---

## 6. Flujo Git e Higiene del Repositorio

- **Ramas por tarea**: trabajar en ramas descriptivas (`feat/<slug>`, `fix/<slug>`, `refactor/<slug>`, `chore/<slug>`, `docs/<slug>`) o *worktrees* aislados.
- **Commits claros**: usar *Conventional Commits*.
- **Higiene Git**: nunca incluir `AGENTS.local.md`, `.env`, `.env.*` (salvo `.env.example`), `SonicAnima.exe`, `SonicAnima.pdb`, `backend/*.db*`, `backend/.*_cache/`, `backend/.venv/`, `frontend/node_modules/`, `frontend/dist/` ni `*.log*` en commits.

---

## 7. Principios de Diseño

1. **Fluidez de la UI y Renderizado**: priorizar altos FPS e interactividad en WebGL; nunca bloquear el hilo principal ni el loop de FastAPI con cálculo síncrono pesado (delegar en `compute_worker.py` o `asyncio.to_thread`).
2. **Separación Limpia**: HTTP/SSE en `frontend/src/api/client.ts`, contratos en `frontend/src/types/index.ts` ↔ `backend/models.py`, lógica pesada modularizada en `backend/services/` y `backend/db/`.
3. **Prioridad a la petición del usuario**: mantener claridad y estabilidad sin convertir las guías en restricciones dogmáticas.
