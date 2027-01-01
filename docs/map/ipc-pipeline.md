---
status: verified
verified_at: 2026-12-06
commit: 9922e00
---
# IPC, Worker de Cómputo y Pipeline Maestro

Mapa del aislamiento en 2 procesos (Web + Worker), el bus SQLite `ipc_bus.db` y dónde vive realmente el estado de cada orquestador.

---

## 1. Flujo Principal (Web ↔ IPC ↔ Worker)

1. **Arranque y supervisión**: `backend/main.py:264` (`on_startup`) inicializa la BD, arranca `WorkerProcessSupervisor.start_worker` (`backend/services/worker_supervisor.py:43`) y lanza el precalentamiento RAG en segundo plano.
2. **Despacho de comandos**: los endpoints REST envían comandos vía `dispatch_command_and_wait` (`backend/services/worker_supervisor.py:142`), que inserta en `ipc_commands` mediante `enqueue_command` (`backend/services/ipc_manager.py:199`).
3. **Ejecución en el worker**: `ComputeWorkerDaemon` (`backend/compute_worker.py:78`, prioridad `BELOW_NORMAL` + afinidad a P-Cores en `apply_process_optimizations`, `backend/compute_worker.py:52`) recoge comandos con `fetch_pending_commands` (`backend/services/ipc_manager.py:215`), despacha por nombre (`backend/compute_worker.py:280-391`) y publica estado periódico con `publish_telemetry_batch` (`backend/services/ipc_manager.py:93`).
4. **Lectura de estado**: el proceso Web lee canales de telemetría con `read_telemetry` (`backend/services/ipc_manager.py:136`) sin bloquear `music_library.db`.

---

## 2. Dónde Vive Cada Orquestador (Crítico al Consultar Estado)

| Dominio | Proceso dueño | Módulos principales | Comandos IPC (`compute_worker.py`) |
| :--- | :--- | :--- | :--- |
| **Pipeline Maestro** | **Worker** | `backend/services/pipeline_orchestrator.py:67` | `pipeline.start`, `pipeline.start_projections_only`, `pipeline.start_constellations_sweep_only`, `pipeline.pause/resume/stop` (`compute_worker.py:280-307`) |
| **Análisis DSP/GPU** | **Worker** | `backend/services/analysis_manager.py`, `backend/services/dsp_extractor.py` | `analysis.start`, `analysis.set_auto_precompute`, `analysis.pause/resume/stop/reset` (`compute_worker.py:313-331`) |
| **Proyecciones y Constelaciones** | **Worker** | `backend/services/precompute_engine.py`, `backend/services/projection_engine.py`, `backend/services/constellation_engine.py` | `precompute.start/cancel`, `constellations.sweep_start/sweep_cancel` (`compute_worker.py:338-366`) |
| **Enriquecimiento MB/Last.fm** | **Worker** | `backend/services/external_enrichment.py` | `enrichment.start/pause/resume/stop` (`compute_worker.py:372-383`) |
| **Pre-caché de carátulas** | **Web (hilo)** | `backend/services/artwork_service.py:554` (`artwork_precache_orchestrator`) | N/A — endpoints en `backend/main.py:523-560` |
| **Grafo Last.fm / Novedades / Taxonomía IA** | **Web (hilo)** | `recommendation_service.py:794`, `new_releases_service.py:517`, `genre_taxonomy_service.py` | N/A — endpoints en `backend/main.py:1718-1953` |
| **Sync Last.fm, Plex, Letras y Letras LLM** | **Ambos** (Web si se lanzan solos; Worker si corren dentro del Pipeline) | `lastfm_scrobble_service.py:225`, `plex_rating_service.py:841`, `lyrics_service.py`, `lyrics_llm_service.py` | El worker publica su telemetría al correr dentro de `PipelineMasterOrchestrator._run_pipeline_master_thread` (`pipeline_orchestrator.py:931`) |

---

## 3. Impacto al Modificar

- **Afecta a**: cualquier comando nuevo en `compute_worker.py` exige actualizar el invocador en `backend/main.py` y comprobar tiempos de espera en `worker_supervisor.py:142`. Si añades una tabla o columna usada por el worker, actualízala en `init_db` (`backend/database.py:119`).
- **NO afecta a**: `ipc_bus.db` es completamente independiente de `music_library.db` para evitar contención WAL; un cambio de esquema en `database.py` no requiere migrar `ipc_manager.py`.
