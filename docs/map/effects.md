---
status: verified
verified_at: 2026-12-06
commit: 9922e00
---
# Mapa de Impacto de Cambios (Effects)

Consulta esta tabla **antes** de tocar áreas con acoplamiento transversal. Resume efectos de primer orden (**Afecta a**) y trampas frecuentes (**NO afecta a**), más los consumidores externos que no aparecen en el código.

---

## 1. Matriz de Impacto Interno

| Si cambias… | Revisa / actualiza también (**Afecta a**) | **NO** afecta a (evita mezclar) | Ficha de detalle |
| :--- | :--- | :--- | :--- |
| Comandos, parámetros o telemetría del worker IPC | `backend/main.py`, `backend/services/worker_supervisor.py`, `backend/compute_worker.py`, `backend/services/ipc_manager.py` | Orquestadores que corren en hilos del proceso Web (`artwork_precache`, `lastfm_graph_sync`, `new_releases_sync`, `genre_taxonomy`) | [ipc-pipeline.md](ipc-pipeline.md) |
| Endpoints FastAPI o esquemas Pydantic (`backend/models.py`) | `frontend/src/types/index.ts`, `frontend/src/api/client.ts` y build `frontend/dist` (`cd frontend; npm run build`) | `backend/ipc_bus.db` (salvo que cambie el contrato de telemetría del worker) | [frontend-3d.md](frontend-3d.md) |
| Middleware HTTP o rutas `/stream` / `/artwork` en `backend/main.py` | `_SelectiveGZipMiddleware` (`backend/main.py:248`) debe seguir excluyendo `/stream` (SSE) y `/artwork` (WebP) | Respuestas JSON normales | [frontend-3d.md](frontend-3d.md) |
| Esquema SQLite en `backend/database.py` | `init_db` (`backend/database.py:119`), `compute_partial_hash` (`backend/database.py:28`), tests en `backend/tests/` | `backend/ipc_bus.db` (BD separada en `ipc_manager.py`) | [ipc-pipeline.md](ipc-pipeline.md) |
| Carátulas locales (`backend/services/artwork_service.py`) | Solo arte embebido en el archivo de audio; deduplicación SHA-1 en `backend/.artwork_cache/blobs/`; nunca `os.stat` sobre SMB en cache hit | `external_preview_cache` ni `preview_resolver_service.py` (portadas externas de Discover) | [discover-media.md](discover-media.md) |
| Portadas o previews de 30s externos (`preview_resolver_service.py`) | Refresco de URLs firmadas expiradas (`_is_preview_url_expired`, `backend/services/preview_resolver_service.py:74`), `recommendation_service.py` y `new_releases_service.py` | `track_artwork_cache` ni `artwork_service.py` (arte local embebido) | [discover-media.md](discover-media.md) |
| Ratings Plex vs Scrobbles Last.fm | `plex_rating_service.py` (`user_rating` 0..5★ y `plex_view_count`) vs `lastfm_scrobble_service.py` (`user_play_count`) | Nunca mezclar ambos contadores ni asumir que Plex sustituye a Last.fm | [discover-media.md](discover-media.md) |
| Chatbot RAG, tools LLM o modelos E5/CLAP/Reranker | `chatbot_agent.py`, `neural_rag_engine.py`, `lmstudio_client.py` (limpieza `<think>`, sin fallback heurístico), `LyricsTab.tsx` | Embeddings DSP/MERT de `projection_engine.py` (salvo si se regenera la matriz CLAP) | [rag-lyrics.md](rag-lyrics.md) |
| Cualquier archivo bajo `frontend/src/` | Compilar `frontend/dist` (`cd frontend; npm run build`) para que `:8000` y `SonicAnima.exe` sirvan el cambio | `start_app.bat` con Vite HMR (`:5173`) no refleja errores de build de producción | [frontend-3d.md](frontend-3d.md) |

---

## 2. Consumidores Externos (*Reverse Walk*)

Sistemas fuera del árbol Git que apuntan a Sonic Anima y pueden romperse silenciosamente si cambias puertos, rutas o contratos:

| Consumidor externo | Qué consume / dónde vive | Qué rompe si cambia |
| :--- | :--- | :--- |
| **Reverse Proxy HTTPS (opcional)** | Proxy inverso hacia `http://127.0.0.1:8000` con `flush_interval -1` (Caddy) o sin buffering para SSE | Cambiar puerto `:8000`, comprimir rutas `/stream` con GZip o romper cabeceras SSE |
| **Monitorización HTTP (opcional)** | Healthcheck sobre `GET http://<host>:8000/api/health` | Cambiar puerto `:8000` o alterar la estructura `{ status: "ok" }` |
| **Lanzador Windows (`SonicAnima.exe` / `Launcher.cs`)** | Compilado con `build_launcher.bat`; ejecuta `backend/tray_service.py` sirviendo `frontend/dist` en `:8000` y LAN | Olvidar `npm run build`, cambiar la ruta de `frontend/dist` o exigir consola interactiva |
| **Biblioteca local / NAS** | Archivos `FLAC`/`WAV`/`MP3` en disco local o recurso compartido SMB | Hacer `os.stat` en cache hits de carátulas, abrir demasiadas conexiones sin semáforo o envenenar caché negativa |
| **LM Studio (`127.0.0.1:1234/v1` o LAN) / Ollama** | API OpenAI-compatible vía `backend/services/lmstudio_client.py` | Cambiar formato JSON Schema o omitir `strip_thinking_tags` (`lmstudio_client.py:130`) |
| **Plex Media Server** | API HTTP o copia SQLite read-only (`plex_rating_service.py:133`) | Cambiar escala `0..10` ↔ `0.0..5.0★` (`plex_rating_service.py:48`) |
| **Traza (opcional)** | API externa `/api/v1/music/*` configurada vía `TRAZA_API_URL` / UI (`traza_sync_service.py:27`, `lastfm_scrobble_service.py:643`) | Cambiar contratos `/api/v1/music/scrobbles`, `/tracks`, `/features/batch` o `/ratings` |
| **Consumidores externos RO (`/api/export/v1/*`)** | API REST RO protegida por Bearer `SONIC_ANIMA_EXPORT_TOKEN` (`backend/routers/export_router.py:1`) | Renombrar/eliminar campos v1, desactivar Bearer auth o cambiar `partial_hash` / `tracks_signature` / `llm_analyzed_at` |
