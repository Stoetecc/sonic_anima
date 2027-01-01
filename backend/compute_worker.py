"""Proceso Worker Independiente para Cómputo Pesado (Sonic Anima).

Aisla el cálculo intensivo de la API web:
- Extracción acústica DSP (CPU multiproceso en 8 P-Cores).
- Inferencia Deep Learning GPU (CUDA: HPSS exacta, LAION-CLAP 512D, MERT 1024D).
- Reducciones de dimensionalidad (PCA, UMAP, t-SNE) y persistencia en disco.
- Barrido exhaustivo de constelaciones (HDBSCAN 10..120 + K-Means + Cascos 3D P85 + MST).
- Publicación periódica de telemetría a través de SQLite WAL (ipc_telemetry).
"""

import argparse
import gc
import logging
import os
import signal
import sys
import threading
import time
from typing import Any, Dict, Optional

# Evitar crash AVX-512 (0xC0000005) en Numba/llvmlite sobre CPUs AMD Zen 4 en Windows
os.environ.setdefault("NUMBA_CPU_NAME", "skylake")

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format="[ComputeWorker %(process)d] %(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sonic_anima.worker")

from config import DB_PATH
from database import get_db_file_stamp, init_db
from services.ipc_manager import (
    enqueue_command,
    fail_stale_processing_commands,
    fetch_pending_commands,
    init_ipc_db,
    mark_command_done,
    prune_old_ipc_records,
    publish_telemetry,
    publish_telemetry_batch,
)
from services.analysis_manager import analysis_orchestrator
from services.constellation_engine import constellation_sweep_manager
from services.external_enrichment import enrichment_orchestrator
from services.lastfm_scrobble_service import lastfm_sync_orchestrator
from services.lyrics_llm_service import album_lyrics_llm_orchestrator, lyrics_llm_orchestrator
from services.lyrics_service import lyrics_orchestrator
from services.plex_rating_service import plex_sync_orchestrator
from services.pipeline_orchestrator import pipeline_orchestrator
from services.precompute_engine import precompute_manager
from services.projection_engine import warmup_projection_engines


def apply_process_optimizations() -> None:
    """Configura prioridad de proceso y afinidad de núcleos en Windows."""
    # Afinidad y prioridad en Windows
    try:
        import psutil
        p = psutil.Process()
        # Prioridad por debajo de lo normal para que nunca freezee el navegador ni Uvicorn
        if sys.platform == "win32":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            p.nice(5)

        # En CPUs híbridas con >= 16 hilos lógicos (p. ej. 8 P-Cores = hilos 0..15),
        # asignar afinidad preferente a los P-Cores para máximo rendimiento de reloj (~4.9 GHz)
        cpu_count = os.cpu_count() or 8
        if cpu_count >= 16:
            p_core_threads = list(range(16))
            try:
                p.cpu_affinity(p_core_threads)
                logger.info(f"Afinidad de CPU asignada a P-Cores (hilos 0..15) de {cpu_count} hilos lógicos.")
            except Exception as aff_err:
                logger.warning(f"No se pudo asignar afinidad de núcleos: {aff_err}")
    except Exception as exc:
        logger.warning(f"No se pudieron aplicar optimizaciones de proceso (psutil): {exc}")


class ComputeWorkerDaemon:
    def __init__(self, parent_pid: Optional[int] = None) -> None:
        self.parent_pid = parent_pid
        self.my_pid = os.getpid()
        self.running = True
        self._watchdog_thread: Optional[threading.Thread] = None
        self._telemetry_thread: Optional[threading.Thread] = None
        self._was_busy: bool = False
        self._last_full_telemetry_db_stamp: Optional[tuple] = None
        self._last_full_telemetry_time: float = 0.0

    def start(self) -> None:
        logger.info(f"Iniciando ComputeWorkerDaemon (PID={self.my_pid}, ParentPID={self.parent_pid})...")
        apply_process_optimizations()
        init_db()
        init_ipc_db()
        fail_stale_processing_commands()
        prune_old_ipc_records(keep_hours=6.0)
        try:
            from services.constellation_engine import prune_obsolete_projection_cache
            prune_obsolete_projection_cache()
        except Exception:
            pass

        # Iniciar watchdog de proceso padre si se especificó
        if self.parent_pid and self.parent_pid > 0:
            self._watchdog_thread = threading.Thread(target=self._parent_watchdog_loop, daemon=True, name="ParentWatchdog")
            self._watchdog_thread.start()

        # Publicar snapshot inicial de inmediato para confirmar arranque al Supervisor
        self.publish_all_telemetry()

        # Iniciar publicador continuo de telemetría (cada 250ms)
        self._telemetry_thread = threading.Thread(target=self._telemetry_loop, daemon=True, name="TelemetryLoop")
        self._telemetry_thread.start()

        # Calentar JIT de Numba/UMAP en segundo plano sin retrasar el primer heartbeat
        threading.Thread(target=warmup_projection_engines, daemon=True, name="WorkerNumbaWarmup").start()

        # Bucle principal de consumo de comandos IPC
        logger.info("Worker listo y escuchando cola de comandos IPC.")
        self._command_consumer_loop()

    def _parent_watchdog_loop(self) -> None:
        """Verifica periódicamente que el proceso padre (FastAPI) siga vivo; de lo contrario, se auto-termina."""
        while self.running:
            time.sleep(1.8)
            if self.parent_pid:
                parent_alive = True
                try:
                    import psutil
                    if not psutil.pid_exists(self.parent_pid):
                        parent_alive = False
                    else:
                        proc = psutil.Process(self.parent_pid)
                        if proc.status() in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
                            parent_alive = False
                except Exception:
                    parent_alive = False

                if not parent_alive:
                    logger.warning(f"Proceso padre (PID={self.parent_pid}) ya no existe. Auto-terminando Worker cleanly...")
                    self.stop()
                    sys.exit(0)

    def _telemetry_loop(self) -> None:
        """Publica periódicamente el estado de todos los orquestadores en SQLite WAL."""
        while self.running:
            sleep_time = 2.0
            try:
                is_busy = (
                    pipeline_orchestrator.state in ("RUNNING", "PAUSED", "STOPPING")
                    or getattr(analysis_orchestrator, "is_active", False)
                    or getattr(enrichment_orchestrator, "is_active", False)
                    or getattr(lastfm_sync_orchestrator, "is_active", False)
                    or getattr(plex_sync_orchestrator, "is_active", False)
                    or getattr(precompute_manager, "is_active", False)
                    or getattr(constellation_sweep_manager, "is_active", False)
                    or bool(lyrics_orchestrator.get_status().get("is_running"))
                    or bool(lyrics_llm_orchestrator.get_status().get("is_running"))
                    or bool(album_lyrics_llm_orchestrator.get_status().get("is_running"))
                )
                if is_busy:
                    self.publish_all_telemetry(force_full=True)
                    self._was_busy = True
                    sleep_time = 0.5
                else:
                    cur_stamp = get_db_file_stamp(DB_PATH)
                    now = time.time()
                    should_refresh_full = (
                        self._was_busy
                        or self._last_full_telemetry_db_stamp is None
                        or (
                            cur_stamp != self._last_full_telemetry_db_stamp
                            and (now - self._last_full_telemetry_time) >= 5.0
                        )
                    )
                    if should_refresh_full:
                        self.publish_all_telemetry(force_full=False)
                    else:
                        self.publish_heartbeat_only()
                    self._was_busy = False
                    sleep_time = 2.0
            except Exception as exc:
                logger.debug(f"Error publicando telemetría: {exc}")
                sleep_time = 1.0
            time.sleep(sleep_time)

    def publish_heartbeat_only(self) -> None:
        """Publica únicamente el latido del worker en ipc_bus.db sin consultar music_library.db."""
        pid = self.my_pid
        publish_telemetry_batch(
            {
                "worker_heartbeat": {
                    "status": "healthy",
                    "pid": pid,
                    "parent_pid": self.parent_pid,
                    "timestamp": time.time(),
                }
            },
            worker_pid=pid,
            force=False,
        )

    def publish_all_telemetry(self, force_full: bool = False) -> None:
        """Toma snapshots de los subsistemas y los guarda atómicamente en un solo commit WAL."""
        pid = self.my_pid
        pipe_st = pipeline_orchestrator.get_status()
        anal_st = analysis_orchestrator.get_status()
        enrich_st = enrichment_orchestrator.get_status()
        precomp_st = precompute_manager.get_status()
        sweep_st = constellation_sweep_manager.get_status()

        channels: Dict[str, Dict[str, Any]] = {
            "pipeline": pipe_st,
            "analysis": anal_st,
            "enrichment": enrich_st,
            "precompute": precomp_st,
            "constellations_sweep": sweep_st,
            "worker_heartbeat": {
                "status": "healthy",
                "pid": pid,
                "parent_pid": self.parent_pid,
                "timestamp": time.time(),
            },
        }
        if lastfm_sync_orchestrator.is_active:
            channels["lastfm_sync"] = lastfm_sync_orchestrator.get_status()
        if plex_sync_orchestrator.is_active:
            channels["plex_sync"] = plex_sync_orchestrator.get_status()

        lyr_cap_st = lyrics_orchestrator.get_status()
        if lyr_cap_st.get("is_running"):
            channels["lyrics_capture"] = lyr_cap_st
        lyr_llm_st = lyrics_llm_orchestrator.get_status()
        if lyr_llm_st.get("is_running"):
            channels["lyrics_llm"] = lyr_llm_st
        alb_llm_st = album_lyrics_llm_orchestrator.get_status()
        if alb_llm_st.get("is_running"):
            channels["album_lyrics_llm"] = alb_llm_st

        publish_telemetry_batch(
            channels,
            worker_pid=pid,
            force=force_full,
        )
        self._last_full_telemetry_db_stamp = get_db_file_stamp(DB_PATH)
        self._last_full_telemetry_time = time.time()

    def _command_consumer_loop(self) -> None:
        """Escucha y ejecuta comandos encolados desde FastAPI."""
        while self.running:
            try:
                cmds = fetch_pending_commands(worker_pid=self.my_pid, limit=1)
                if not cmds:
                    time.sleep(0.5)
                    continue

                for cmd_item in cmds:
                    cmd_id = cmd_item["id"]
                    cmd_name = cmd_item["command"]
                    params = cmd_item["params"]
                    logger.info(f"Ejecutando comando IPC #{cmd_id}: {cmd_name} con params={params}")

                    try:
                        res = self._dispatch_command(cmd_name, params)
                        mark_command_done(cmd_id, status="COMPLETED", result=res)
                    except ValueError as exc:
                        logger.warning(f"Error de validación en comando #{cmd_id} ({cmd_name}): {exc}")
                        mark_command_done(cmd_id, status="FAILED", result={"_error_type": "ValueError"}, error=f"ValueError: {exc}")
                    except Exception as exc:
                        logger.exception(f"Error al ejecutar comando #{cmd_id} ({cmd_name}): {exc}")
                        mark_command_done(cmd_id, status="FAILED", error=str(exc))

                    # Publicar inmediatamente telemetría actualizada tras el comando
                    self.publish_all_telemetry()

            except Exception as loop_err:
                logger.error(f"Error en bucle de comandos IPC: {loop_err}", exc_info=True)
                time.sleep(0.5)

    def _dispatch_command(self, command: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Enruta los comandos a los orquestadores correspondientes."""
        # ---------------------------------------------------------------------
        # PIPELINE MAESTRO
        # ---------------------------------------------------------------------
        if command == "pipeline.start":
            return pipeline_orchestrator.start_pipeline(
                folder_path=params["folder_path"],
                preset=params.get("preset", "DEEP"),
                include_enrichment=params.get("include_enrichment", True),
                include_lastfm_sync=params.get("include_lastfm_sync", True),
                include_plex_sync=params.get("include_plex_sync", True),
                include_projections_and_constellations=params.get("include_projections_and_constellations", True),
                full_constellation_sweep=params.get("full_constellation_sweep", False),
                include_lyrics_rag=params.get("include_lyrics_rag", False),
                include_lyrics_llm=params.get("include_lyrics_llm", True),
                policy=params.get("policy", "UPGRADE_QUALITY"),
                max_tracks=params.get("max_tracks"),
            )
        elif command == "pipeline.start_projections_only":
            return pipeline_orchestrator.start_projections_only(
                force_refresh=params.get("force_refresh", False),
                full_constellation_sweep=params.get("full_constellation_sweep", False),
            )
        elif command == "pipeline.start_constellations_sweep_only":
            return pipeline_orchestrator.start_constellations_sweep_only(
                force_refresh=params.get("force_refresh", False),
            )
        elif command == "pipeline.pause":
            return pipeline_orchestrator.pause_pipeline()
        elif command == "pipeline.resume":
            return pipeline_orchestrator.resume_pipeline()
        elif command == "pipeline.stop":
            return pipeline_orchestrator.stop_pipeline()

        # ---------------------------------------------------------------------
        # ANÁLISIS ACÚSTICO INDEPENDIENTE
        # ---------------------------------------------------------------------
        elif command == "analysis.start":
            return analysis_orchestrator.start_or_resume_job(
                folder_path=params["folder_path"],
                preset=params.get("preset", "DEEP"),
                policy=params.get("policy", "UPGRADE_QUALITY"),
                max_workers=params.get("max_workers"),
                max_tracks=params.get("max_tracks"),
                auto_precompute=params.get("auto_precompute", True),
            )
        elif command == "analysis.set_auto_precompute":
            analysis_orchestrator.set_auto_precompute(params.get("auto_precompute", True))
            return {"status": "ok", "auto_precompute": analysis_orchestrator.auto_precompute}
        elif command == "analysis.pause":
            return analysis_orchestrator.pause_job()
        elif command == "analysis.resume":
            return analysis_orchestrator.resume_job()
        elif command == "analysis.stop":
            return analysis_orchestrator.stop_job()
        elif command == "analysis.reset":
            analysis_orchestrator.reset()
            return {"status": "ok"}

        # ---------------------------------------------------------------------
        # PRE-CÁLCULO DE PROYECCIONES
        # ---------------------------------------------------------------------
        elif command == "precompute.start":
            return precompute_manager.start_precompute(
                algorithms=params.get("algorithms"),
                scalings=params.get("scalings"),
                feature_spaces=params.get("feature_spaces"),
                force_refresh=params.get("force_refresh", False),
                include_constellations=params.get("include_constellations", True),
                full_constellation_sweep=params.get("full_constellation_sweep", False),
            )
        elif command == "precompute.cancel":
            return precompute_manager.cancel_precompute()

        # ---------------------------------------------------------------------
        # BARRIDO DE CONSTELACIONES
        # ---------------------------------------------------------------------
        elif command == "constellations.sweep_start":
            return constellation_sweep_manager.start_sweep(
                algorithm=params.get("algorithm", "umap"),
                dimensions=params.get("dimensions", 3),
                scaling=params.get("scaling", "robust"),
                feature_space=params.get("feature_space", "ultra_hybrid"),
                axis_x=params.get("axis_x", "bpm"),
                axis_y=params.get("axis_y", "spectral_centroid_mean"),
                axis_z=params.get("axis_z", "lufs_integrated_approx"),
                spaces=params.get("spaces"),
                methods=params.get("methods"),
                force_refresh=params.get("force_refresh", False),
            )
        elif command == "constellations.sweep_cancel":
            return constellation_sweep_manager.cancel_sweep()

        # ---------------------------------------------------------------------
        # ENRIQUECIMIENTO ONLINE
        # ---------------------------------------------------------------------
        elif command == "enrichment.start":
            return enrichment_orchestrator.start_enrichment(
                mode=params.get("mode", "UNENRICHED_ONLY"),
                max_tracks=params.get("max_tracks"),
                override_genre=params.get("override_genre", False),
                override_year=params.get("override_year", False),
            )
        elif command == "enrichment.pause":
            return enrichment_orchestrator.pause_enrichment()
        elif command == "enrichment.resume":
            return enrichment_orchestrator.resume_enrichment()
        elif command == "enrichment.stop":
            return enrichment_orchestrator.stop_enrichment()

        # ---------------------------------------------------------------------
        # MANTENIMIENTO Y CONTROL
        # ---------------------------------------------------------------------
        elif command == "worker.ping":
            return {"status": "pong", "worker_pid": self.my_pid, "timestamp": time.time()}
        elif command == "worker.stop":
            logger.info("Comando worker.stop recibido. Cerrando worker...")
            self.stop()
            return {"status": "stopping"}

        else:
            raise ValueError(f"Comando desconocido: {command}")

    def stop(self) -> None:
        self.running = False
        try:
            pipeline_orchestrator.stop_pipeline()
            analysis_orchestrator.stop_job()
            enrichment_orchestrator.stop_enrichment()
            lastfm_sync_orchestrator.stop_sync()
            plex_sync_orchestrator.stop_sync()
            precompute_manager.cancel_precompute()
            constellation_sweep_manager.cancel_sweep()
            lyrics_orchestrator.stop()
            lyrics_llm_orchestrator.stop()
            album_lyrics_llm_orchestrator.stop()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Sonic Anima Compute Worker")
    parser.add_argument("--parent-pid", type=int, default=None, help="PID del proceso padre (FastAPI/main.py)")
    args = parser.parse_args()

    daemon = ComputeWorkerDaemon(parent_pid=args.parent_pid)

    def sig_handler(sig, frame):
        logger.info(f"Señal {sig} recibida. Deteniendo daemon...")
        daemon.stop()
        sys.exit(0)

    try:
        signal.signal(signal.SIGINT, sig_handler)
        signal.signal(signal.SIGTERM, sig_handler)
    except Exception:
        pass

    daemon.start()


if __name__ == "__main__":
    main()
