"""Orquestador de Análisis Acústico con soporte de Pausa, Reanudación y Checkpointing en SQLite WAL."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
import gc
import os
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

from config import CLAP_MODEL_ID, PRESET_QUALITY_RANK, SUPPORTED_EXTENSIONS
from database import (
    delete_track_by_path,
    format_file_mtime_iso,
    get_canonical_folder_root,
    get_db_connection,
    get_last_analyzed_folder,
    get_library_summary_counts,
    get_pending_tracks_for_job,
    get_recent_folders,
    invalidate_library_signature_cache,
    mark_track_error,
    prune_missing_tracks_for_folder,
    register_scanned_files,
    save_track_analysis_atomic,
    set_app_setting,
)
from services.dsp_extractor import (
    CudaFatalHardwareError,
    check_cuda_hardware_health,
    compute_beat_this_metrics_batched,
    compute_clap_embedding_from_chunks,
    compute_clap_embeddings_batched,
    compute_hpss_energies_exact,
    compute_mert_embeddings_batched,
    ensure_beat_this_model_loaded,
    ensure_clap_model_loaded,
    ensure_mert_model_loaded,
    get_beat_this_model_status,
    get_mert_model_status,
    get_neural_model_status,
    init_dsp_worker_process,
    unload_dsp_neural_models,
    worker_analyze_single_cpu,
)
from services.notification_service import send_windows_notification


class AnalysisOrchestrator:
    """Gestiona el ciclo de vida del análisis por lotes con soporte de Pausa/Reanudación."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state: str = "IDLE"
        self.folder_path: Optional[str] = None
        self.active_preset: Optional[str] = None
        self.policy: Optional[str] = None
        self.max_tracks: Optional[int] = None
        self.total_discovered: int = 0
        self.queued_for_job: int = 0
        self.processed_in_job: int = 0
        self.skipped_in_job: int = 0
        self.failed_in_job: int = 0
        self.current_file: Optional[str] = None
        self.tracks_per_sec: float = 0.0
        self.steady_tracks_per_sec: float = 0.0
        self.last_startup_seconds: float = 0.0
        self.last_steady_seconds: float = 0.0
        self.last_steady_items: int = 0
        self.last_error: Optional[str] = None
        self.recent_tracks: Deque[Dict[str, Any]] = deque(maxlen=25)

        self._pause_event = threading.Event()
        self._pause_event.set()  # Desbloqueado por defecto
        self._stop_requested = False
        self._worker_thread: Optional[threading.Thread] = None
        self.auto_precompute: bool = True

        self.gpu_available, self.gpu_device_name = self._detect_gpu()

    @staticmethod
    def _detect_gpu() -> tuple[bool, Optional[str]]:
        try:
            import torch

            if torch.cuda.is_available():
                return True, torch.cuda.get_device_name(0)
        except Exception:
            pass
        return False, None

    def set_auto_precompute(self, enabled: bool) -> None:
        """Activa o desactiva la ejecución automática de todas las proyecciones al finalizar."""
        with self._lock:
            self.auto_precompute = bool(enabled)

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self.state in ("SCANNING", "RUNNING", "PAUSED", "STOPPING")

    def start_or_resume_job(
        self,
        folder_path: str,
        preset: str = "DEEP",
        policy: str = "UPGRADE_QUALITY",
        max_workers: Optional[int] = None,
        max_tracks: Optional[int] = None,
        auto_precompute: bool = True,
    ) -> Dict[str, Any]:
        """Inicia un nuevo trabajo de análisis sobre una carpeta o reanuda si estaba en pausa."""
        with self._lock:
            self.auto_precompute = bool(auto_precompute)
            if self.state == "PAUSED" and self.folder_path == folder_path and self.active_preset == preset:
                self.state = "RUNNING"
                self._pause_event.set()
                return self.get_status()

            if self.state in ("RUNNING", "SCANNING", "STOPPING"):
                raise RuntimeError("Ya hay un análisis en curso. Pausa o detén el actual antes de iniciar otro.")

            target_dir = Path(folder_path).expanduser().resolve()
            if not target_dir.exists() or not target_dir.is_dir():
                raise ValueError(f"La carpeta especificada no existe o no es válida: {folder_path}")

            if preset.upper() == "DEEP":
                is_healthy, gpu_err = check_cuda_hardware_health()
                if not is_healthy:
                    raise RuntimeError(
                        f"CRITICAL_GPU_ERROR: No es posible iniciar el Preset DEEP ({gpu_err}). "
                        "Por favor, reinicia el equipo para recuperar la GPU."
                    )

            limit_val = int(max_tracks) if (max_tracks is not None and max_tracks > 0) else None

            target_str = get_canonical_folder_root(str(target_dir))
            set_app_setting("last_folder_path", target_str)

            self.state = "SCANNING"
            self.folder_path = target_str
            self.active_preset = preset.upper()
            self.policy = policy
            self.max_tracks = limit_val
            self.total_discovered = 0
            self.queued_for_job = 0
            self.processed_in_job = 0
            self.skipped_in_job = 0
            self.failed_in_job = 0
            self.current_file = None
            self.tracks_per_sec = 0.0
            self.steady_tracks_per_sec = 0.0
            self.last_startup_seconds = 0.0
            self.last_steady_seconds = 0.0
            self.last_steady_items = 0
            self.last_error = None
            self._stop_requested = False
            self._pause_event.set()

        self._worker_thread = threading.Thread(
            target=self._run_pipeline,
            args=(str(target_dir), preset.upper(), policy, max_workers, limit_val),
            daemon=True,
        )
        self._worker_thread.start()
        return self.get_status()

    def pause_job(self) -> Dict[str, Any]:
        """Pausa el despacho de nuevas canciones manteniendo intacto el progreso ya comiteado."""
        with self._lock:
            if self.state == "RUNNING":
                self.state = "PAUSED"
                self._pause_event.clear()
        return self.get_status()

    def resume_job(self) -> Dict[str, Any]:
        """Reanuda el análisis pausado exactamente desde la última pista pendiente."""
        with self._lock:
            if self.state == "PAUSED":
                self.state = "RUNNING"
                self._pause_event.set()
        return self.get_status()

    def stop_job(self) -> Dict[str, Any]:
        """Detiene limpiamente la cola de trabajo. Todo lo analizado queda guardado en SQLite."""
        with self._lock:
            if self.state in ("RUNNING", "PAUSED", "SCANNING"):
                self.state = "STOPPING"
                self._stop_requested = True
                self._pause_event.set()
        return self.get_status()

    def _scan_directory_fast(self, root_path: Path, folder_root: str) -> List[Tuple[str, str, str, str, int, Optional[str]]]:
        """
        Escanea recursivamente con os.scandir obteniendo tamaño y fecha st_mtime del archivo
        directamente de la caché MFT/SMB de Windows sin hacer stat() ni resolve() adicionales.
        """
        prebuilt_rows: List[Tuple[str, str, str, str, int, Optional[str]]] = []
        dirs_stack: List[str] = [str(root_path)]
        while dirs_stack and not self._stop_requested:
            current_dir = dirs_stack.pop()
            try:
                with os.scandir(current_dir) as it:
                    for entry in it:
                        if self._stop_requested:
                            break
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                dirs_stack.append(entry.path)
                            elif entry.is_file(follow_symlinks=False):
                                ext = os.path.splitext(entry.name)[1].lower()
                                if ext in SUPPORTED_EXTENSIONS:
                                    try:
                                        st = entry.stat(follow_symlinks=False)
                                        sz = int(st.st_size)
                                        added_iso = format_file_mtime_iso(st.st_mtime)
                                    except OSError:
                                        sz = 0
                                        added_iso = None
                                    prebuilt_rows.append(
                                        (
                                            entry.path,
                                            entry.name,
                                            folder_root,
                                            ext.lstrip(".").upper(),
                                            sz,
                                            added_iso,
                                        )
                                    )
                        except OSError:
                            continue
            except OSError:
                continue
        return prebuilt_rows

    def _run_pipeline(
        self,
        folder_root: str,
        preset: str,
        policy: str,
        max_workers: Optional[int],
        max_tracks: Optional[int] = None,
    ) -> None:
        try:
            folder_root = get_canonical_folder_root(folder_root)
            root_path = Path(folder_root)
            prebuilt_rows = self._scan_directory_fast(root_path, folder_root)
            register_scanned_files([], folder_root, prebuilt_rows=prebuilt_rows)
            if not self._stop_requested and root_path.exists() and root_path.is_dir():
                try:
                    with os.scandir(root_path):
                        pass
                    prune_missing_tracks_for_folder(folder_root, [r[0] for r in prebuilt_rows])
                except OSError:
                    pass

            target_level = PRESET_QUALITY_RANK[preset]
            all_pending = get_pending_tracks_for_job(folder_root, target_level, policy)

            total_eligible = len(all_pending)
            if max_tracks is not None and max_tracks > 0:
                pending_rows = all_pending[:max_tracks]
            else:
                pending_rows = all_pending

            with self._lock:
                self.total_discovered = len(prebuilt_rows)
                self.queued_for_job = len(pending_rows)
                self.skipped_in_job = max(0, self.total_discovered - total_eligible)
                if self._stop_requested:
                    self.state = "IDLE"
                    return
                if self.queued_for_job == 0:
                    self.state = "COMPLETED"
                    if self.auto_precompute:
                        try:
                            from database import get_completed_library_signature
                            from services.precompute_engine import precompute_manager
                            sig = get_completed_library_signature()
                            if sig[0] > 0:
                                precompute_manager.start_precompute(force_refresh=False)
                        except Exception:
                            pass
                    return
                self.state = "RUNNING"

            job_active_t0 = time.perf_counter()

            # Si el trabajo es DEEP (Nivel 3), pre-cargamos LAION-CLAP, MERT y Beat This! en GPU antes de lanzar los hilos
            if target_level >= 3 and not self._stop_requested:
                with self._lock:
                    self.current_file = f"Inicializando modelos neuronales (MERT 1024D + CLAP 512D + Beat This! GPU)..."
                ensure_clap_model_loaded()
                ensure_mert_model_loaded()
                ensure_beat_this_model_loaded()

            cpu_count = os.cpu_count() or 8
            if target_level >= 3:
                # En CPUs híbridas o con >= 16 hilos lógicos, 8 workers saturan
                # los P-Cores de forma óptima sin contención ni paginación en RAM.
                if cpu_count >= 16:
                    default_workers = max_workers or 8
                else:
                    default_workers = max_workers or max(2, min(cpu_count - 2, 8))
                workers = min(default_workers, max(1, len(pending_rows))) if pending_rows else default_workers
                max_in_flight = workers + 4  # Mantener cola nutrida para alimentar la GPU por lotes
            else:
                # Aprovechar hasta 16 procesos en FAST/NORMAL donde el payload por pista es de pocos KB
                default_workers = max_workers or max(2, min(cpu_count - 4, 16))
                workers = min(default_workers, max(1, len(pending_rows))) if pending_rows else default_workers
                max_in_flight = workers + 4

            start_time = time.perf_counter()
            paused_accum_sec = 0.0
            first_batch_completed_at: Optional[float] = None
            first_batch_count: int = 0
            paused_at_first_batch_sec: float = 0.0

            pending_queue: Deque[Dict[str, Any]] = deque(pending_rows)
            active_futures: Dict[Future, Dict[str, Any]] = {}
            uncommitted_count = 0
            last_commit_time = time.perf_counter()

            with get_db_connection() as db_conn, ProcessPoolExecutor(
                max_workers=workers,
                initializer=init_dsp_worker_process,
            ) as executor:
                while (pending_queue or active_futures) and not self._stop_requested:
                    # Si el usuario ha pulsado Pausar, congelamos de inmediato el consumo en GPU y
                    # el avance de la barra de progreso, cancelando tareas en cola aún no iniciadas.
                    if not self._pause_event.is_set():
                        for fut in list(active_futures.keys()):
                            if fut.cancel():
                                cancelled_row = active_futures.pop(fut)
                                pending_queue.appendleft(cancelled_row)
                        if uncommitted_count > 0:
                            db_conn.commit()
                            uncommitted_count = 0
                            invalidate_library_signature_cache()
                        with self._lock:
                            self.current_file = "En pausa (progreso guardado en SQLite)"
                        gc.collect()
                        pause_t0 = time.perf_counter()
                        self._pause_event.wait()
                        paused_accum_sec += max(0.0, time.perf_counter() - pause_t0)
                        if self._stop_requested:
                            break
                        continue

                    # Rellenar la ventana deslizante mientras no esté en pausa
                    while (
                        self._pause_event.is_set()
                        and not self._stop_requested
                        and pending_queue
                        and len(active_futures) < max_in_flight
                    ):
                        row = pending_queue.popleft()
                        fut = executor.submit(
                            worker_analyze_single_cpu,
                            row["file_path"],
                            preset,
                            self.gpu_available,
                        )
                        active_futures[fut] = row

                    if not active_futures:
                        continue

                    done, _ = wait(
                        list(active_futures.keys()),
                        timeout=0.3,
                        return_when=FIRST_COMPLETED,
                    )

                    # Si hay más tareas ya terminadas o a punto de terminar, recolectarlas en el mismo lote
                    # para aprovechar al máximo la inferencia por lotes en la GPU CUDA
                    all_done = set(done)
                    for f in list(active_futures.keys()):
                        if f.done():
                            all_done.add(f)

                    if len(all_done) < 4 and len(active_futures) > len(all_done) and target_level >= 3:
                        extra_done, _ = wait(
                            [f for f in active_futures if f not in all_done],
                            timeout=0.04,
                            return_when=FIRST_COMPLETED,
                        )
                        all_done.update(extra_done)

                    completed_batch = []
                    clap_batch_requests = []
                    clap_batch_indices = []
                    mert_batch_requests = []
                    mert_batch_indices = []
                    beat_this_batch_requests = []
                    beat_this_batch_indices = []

                    for future in all_done:
                        if not self._pause_event.is_set() or self._stop_requested:
                            break
                        row = active_futures.pop(future)

                        # Reabastecer inmediatamente la cola CPU para que los workers sigan ocupados
                        if self._pause_event.is_set() and not self._stop_requested and pending_queue:
                            nxt_row = pending_queue.popleft()
                            nxt_fut = executor.submit(
                                worker_analyze_single_cpu,
                                nxt_row["file_path"],
                                preset,
                                self.gpu_available,
                            )
                            active_futures[nxt_fut] = nxt_row
                        f_path = row["file_path"]
                        try:
                            res = future.result()
                            clap_payload = res.pop("clap_payload", None)
                            if clap_payload is not None:
                                if len(clap_payload) == 6:
                                    chunks_48k, chunks_24k, weights_np, fallback_emb, S_fair_deferred, y_beat_this_22k = clap_payload
                                elif len(clap_payload) == 5:
                                    chunks_48k, chunks_24k, weights_np, fallback_emb, S_fair_deferred = clap_payload
                                    y_beat_this_22k = None
                                elif len(clap_payload) == 4:
                                    chunks_48k, weights_np, fallback_emb, S_fair_deferred = clap_payload
                                    chunks_24k = None
                                    y_beat_this_22k = None
                                else:
                                    chunks_48k, weights_np, fallback_emb = clap_payload
                                    chunks_24k = None
                                    S_fair_deferred = None
                                    y_beat_this_22k = None
                                del clap_payload

                                if S_fair_deferred is not None:
                                    try:
                                        harm_e, perc_e = compute_hpss_energies_exact(S_fair_deferred)
                                    except CudaFatalHardwareError as cuda_err:
                                        if uncommitted_count > 0:
                                            db_conn.commit()
                                            uncommitted_count = 0
                                        err_desc = (
                                            f"CRITICAL_GPU_ERROR: {cuda_err}. "
                                            "El análisis se ha DETENIDO automáticamente para evitar continuar en CPU lenta "
                                            "y proteger la integridad de los embeddings. Es necesario reiniciar el PC para recuperar la GPU."
                                        )
                                        with self._lock:
                                            self.state = "ERROR"
                                            self.last_error = err_desc
                                        try:
                                            send_windows_notification("Sonic Anima - Error de GPU", err_desc)
                                        except Exception:
                                            pass
                                        for fut in list(active_futures.keys()):
                                            fut.cancel()
                                        for p in getattr(executor, "_processes", {}).values():
                                            try:
                                                p.terminate()
                                            except Exception:
                                                pass
                                        return

                                    del S_fair_deferred
                                    tot_e = harm_e + perc_e + 1e-9
                                    res["scalar_metrics"]["harmonic_ratio"] = round(harm_e / tot_e, 5)
                                    res["scalar_metrics"]["percussive_ratio"] = round(perc_e / tot_e, 5)

                                batch_idx = len(completed_batch)
                                clap_batch_requests.append((chunks_48k, weights_np, fallback_emb))
                                clap_batch_indices.append(batch_idx)
                                if chunks_24k is not None:
                                    mert_batch_requests.append((chunks_24k, fallback_emb))
                                    mert_batch_indices.append(batch_idx)
                                if y_beat_this_22k is not None:
                                    beat_this_batch_requests.append((y_beat_this_22k, res["scalar_metrics"].get("bpm", 120.0)))
                                    beat_this_batch_indices.append(batch_idx)

                            completed_batch.append((row, res))
                        except Exception as exc:
                            if uncommitted_count > 0:
                                db_conn.commit()
                                uncommitted_count = 0
                            if isinstance(exc, FileNotFoundError) or not os.path.exists(f_path):
                                delete_track_by_path(f_path, conn=db_conn, auto_commit=True)
                                last_commit_time = time.perf_counter()
                            else:
                                mark_track_error(f_path, str(exc), conn=db_conn, auto_commit=True)
                                last_commit_time = time.perf_counter()
                                with self._lock:
                                    self.failed_in_job += 1
                                    self.last_error = f"{row.get('file_name', f_path)}: {exc}"

                    # Inferencia agrupada en GPU CUDA en un único pase para exprimir los núcleos CUDA
                    if clap_batch_requests:
                        try:
                            clap_results = compute_clap_embeddings_batched(clap_batch_requests)
                            mert_results = compute_mert_embeddings_batched(mert_batch_requests) if mert_batch_requests else []
                            beat_this_results = compute_beat_this_metrics_batched(beat_this_batch_requests) if beat_this_batch_requests else []
                        except CudaFatalHardwareError as cuda_err:
                            if uncommitted_count > 0:
                                db_conn.commit()
                                uncommitted_count = 0
                            err_desc = (
                                f"CRITICAL_GPU_ERROR: {cuda_err}. "
                                "El análisis se ha DETENIDO automáticamente para evitar continuar en CPU lenta "
                                "y proteger la integridad de los embeddings. Es necesario reiniciar el PC para recuperar la GPU."
                            )
                            with self._lock:
                                self.state = "ERROR"
                                self.last_error = err_desc
                            try:
                                send_windows_notification("Sonic Anima - Error de GPU", err_desc)
                            except Exception:
                                pass
                            for fut in list(active_futures.keys()):
                                fut.cancel()
                            for p in getattr(executor, "_processes", {}).values():
                                try:
                                    p.terminate()
                                except Exception:
                                    pass
                            return

                        for _, res_init in completed_batch:
                            res_init.setdefault("mert_embedding", [])

                        for batch_idx, clap_item in zip(clap_batch_indices, clap_results):
                            res = completed_batch[batch_idx][1]
                            if len(clap_item) == 3:
                                deep_emb, clap_var, clap_vocal = clap_item
                            else:
                                deep_emb, clap_var = clap_item
                                clap_vocal = 0.5
                            res["deep_embedding"] = deep_emb
                            res["scalar_metrics"]["clap_temporal_variation"] = round(clap_var, 5)
                            res["scalar_metrics"]["clap_vocal_score"] = round(clap_vocal, 4)

                            # Ensamble híbrido Zero-Shot CLAP + acústico espectral (TASK-009)
                            if not res["metadata"].get("is_instrumental"):
                                acoustic_voc = res["scalar_metrics"].get("vocal_presence_ratio", 0.5)
                                hybrid_score = round(0.65 * clap_vocal + 0.35 * acoustic_voc, 4)
                                res["scalar_metrics"]["vocal_score"] = hybrid_score
                                res["scalar_metrics"]["is_instrumental"] = 1.0 if hybrid_score < 0.28 else 0.0
                                res["metadata"]["is_instrumental"] = (res["scalar_metrics"]["is_instrumental"] == 1.0)

                        for batch_idx, mert_emb in zip(mert_batch_indices, mert_results):
                            completed_batch[batch_idx][1]["mert_embedding"] = mert_emb

                        for batch_idx, beat_metrics in zip(beat_this_batch_indices, beat_this_results):
                            completed_batch[batch_idx][1]["scalar_metrics"].update(beat_metrics)

                    for row, res in completed_batch:
                        if self._stop_requested:
                            break
                        f_path = row["file_path"]
                        f_name = row["file_name"]
                        save_track_analysis_atomic(
                            file_path=f_path,
                            metadata=res["metadata"],
                            preset_analyzed=preset,
                            preset_level=target_level,
                            scalar_metrics=res["scalar_metrics"],
                            stats_metrics=res["stats_metrics"],
                            deep_embedding=res.get("deep_embedding", []),
                            mert_embedding=res.get("mert_embedding", []),
                            conn=db_conn,
                            auto_commit=False,
                            track_id=row.get("id"),
                        )
                        uncommitted_count += 1
                        now_t = time.perf_counter()
                        if uncommitted_count >= 8 or (now_t - last_commit_time) >= 0.6:
                            db_conn.commit()
                            uncommitted_count = 0
                            last_commit_time = now_t
                            invalidate_library_signature_cache()

                        elapsed = max(0.001, (now_t - start_time) - paused_accum_sec)
                        with self._lock:
                            self.processed_in_job += 1
                            self.current_file = f_name
                            self.tracks_per_sec = round(self.processed_in_job / elapsed, 2)
                            self.recent_tracks.appendleft(
                                {
                                    "file_name": f_name,
                                    "title": res["metadata"].get("title", f_name),
                                    "artist": res["metadata"].get("artist", "Unknown"),
                                    "format": res["metadata"].get("format", ""),
                                    "preset": preset,
                                    "duration_sec": res["scalar_metrics"].get("duration_sec", 0.0),
                                    "bpm": res["scalar_metrics"].get("bpm"),
                                    "beat_stability": res["scalar_metrics"].get("beat_stability"),
                                    "beats_per_bar": res["scalar_metrics"].get("beats_per_bar"),
                                    "meter_complexity": res["scalar_metrics"].get("meter_complexity"),
                                    "camelot_code": res["metadata"].get("camelot_code", ""),
                                    "musical_key": res["metadata"].get("musical_key", ""),
                                    "is_live": bool(res["metadata"].get("is_live", False)),
                                    "is_instrumental": bool(res["metadata"].get("is_instrumental", False)),
                                    "spectral_centroid_mean": res["scalar_metrics"].get(
                                        "spectral_centroid_mean"
                                    ),
                                    "rms_energy_mean": res["scalar_metrics"].get("rms_energy_mean"),
                                    "clap_temporal_variation": res["scalar_metrics"].get(
                                        "clap_temporal_variation"
                                    ),
                                }
                            )

                        # TASK-013: Telemetría en tiempo real por la terminal
                        try:
                            dur_sec = res["scalar_metrics"].get("duration_sec", 0.0)
                            dur_str = f"{int(dur_sec // 60)}:{int(dur_sec % 60):02d}"
                            bpm_val = res["scalar_metrics"].get("bpm", 0.0) or 0.0
                            key_val = res["metadata"].get("musical_key", "")
                            camelot_val = res["metadata"].get("camelot_code", "")
                            key_str = f" | {camelot_val} ({key_val})" if camelot_val else ""
                            inst_tag = " [INST]" if res["scalar_metrics"].get("is_instrumental") == 1.0 else ""
                            live_tag = " [LIVE]" if res["scalar_metrics"].get("is_live") == 1.0 else ""
                            art = res["metadata"].get("artist", "Unknown")
                            tit = res["metadata"].get("title", f_name)
                            print(
                                f"[{self.processed_in_job}/{self.queued_for_job}] [{self.tracks_per_sec:.1f} trk/s] "
                                f"{art} - {tit}{inst_tag}{live_tag} "
                                f"(BPM: {bpm_val:.1f}{key_str} | {dur_str})",
                                flush=True,
                            )
                        except Exception:
                            pass

                        del res

                    if completed_batch and first_batch_completed_at is None:
                        first_batch_completed_at = time.perf_counter()
                        first_batch_count = self.processed_in_job
                        paused_at_first_batch_sec = paused_accum_sec
                    elif completed_batch and first_batch_completed_at is not None and self.processed_in_job > first_batch_count:
                        steady_dt_live = max(
                            0.001,
                            (time.perf_counter() - first_batch_completed_at) - (paused_accum_sec - paused_at_first_batch_sec),
                        )
                        steady_cnt_live = self.processed_in_job - first_batch_count
                        if steady_dt_live >= 1.5 and steady_cnt_live >= 2:
                            with self._lock:
                                self.steady_tracks_per_sec = round(steady_cnt_live / steady_dt_live, 3)

                    if target_level >= 3 and self.processed_in_job % 16 == 0:
                        gc.collect()

                if self._stop_requested:
                    for fut in list(active_futures.keys()):
                        fut.cancel()
                    for p in getattr(executor, "_processes", {}).values():
                        try:
                            p.terminate()
                        except Exception:
                            pass

                if uncommitted_count > 0:
                    db_conn.commit()
                invalidate_library_signature_cache()
                try:
                    db_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except Exception:
                    pass

            gc.collect()

            end_active_t = time.perf_counter()
            total_job_dt = max(0.001, (end_active_t - job_active_t0) - paused_accum_sec)
            with self._lock:
                if not self._stop_requested and self.processed_in_job > 0:
                    if (
                        first_batch_completed_at is not None
                        and self.processed_in_job > first_batch_count
                        and (self.processed_in_job - first_batch_count) >= 3
                    ):
                        steady_cnt = self.processed_in_job - first_batch_count
                        steady_dt = max(
                            0.001,
                            (end_active_t - first_batch_completed_at) - (paused_accum_sec - paused_at_first_batch_sec),
                        )
                        steady_rate = steady_cnt / steady_dt
                        first_batch_work = first_batch_count / max(0.05, steady_rate)
                        first_batch_elapsed = max(
                            0.0,
                            (first_batch_completed_at - job_active_t0) - paused_at_first_batch_sec,
                        )
                        startup_dt = max(0.0, min(total_job_dt * 0.85, first_batch_elapsed - first_batch_work))
                        self.last_startup_seconds = round(startup_dt, 2)
                        self.last_steady_seconds = round(max(0.001, total_job_dt - startup_dt), 2)
                        self.last_steady_items = self.processed_in_job
                        self.steady_tracks_per_sec = round(self.processed_in_job / self.last_steady_seconds, 3)
                    else:
                        model_load_dt = max(0.0, start_time - job_active_t0)
                        self.last_startup_seconds = round(model_load_dt, 2)
                        self.last_steady_seconds = round(max(0.001, total_job_dt - model_load_dt), 2)
                        self.last_steady_items = self.processed_in_job
                        self.steady_tracks_per_sec = round(self.processed_in_job / self.last_steady_seconds, 3)
                self.state = "IDLE" if self._stop_requested else "COMPLETED"
                self.current_file = None
                should_auto_precompute = (not self._stop_requested) and self.auto_precompute

            if should_auto_precompute:
                try:
                    from database import get_completed_library_signature
                    from services.precompute_engine import precompute_manager
                    sig = get_completed_library_signature()
                    if sig[0] > 0:
                        precompute_manager.start_precompute(force_refresh=False)
                except Exception:
                    pass

        except Exception as exc:
            with self._lock:
                self.state = "ERROR"
                self.last_error = str(exc)
        finally:
            try:
                unload_dsp_neural_models()
            except Exception:
                pass

    def get_status(self) -> Dict[str, Any]:
        """Devuelve una instantánea thread-safe del progreso actual y conteos en base de datos."""
        counts = get_library_summary_counts()
        neural_st = get_neural_model_status()
        last_folder = self.folder_path or get_last_analyzed_folder()
        recent_folders = get_recent_folders()
        with self._lock:
            return {
                "state": self.state,
                "auto_precompute": self.auto_precompute,
                "folder_path": self.folder_path,
                "last_folder_path": last_folder,
                "recent_folders": recent_folders,
                "active_preset": self.active_preset,
                "policy": self.policy,
                "max_tracks": self.max_tracks,
                "total_discovered": self.total_discovered,
                "queued_for_job": self.queued_for_job,
                "processed_in_job": self.processed_in_job,
                "skipped_in_job": self.skipped_in_job,
                "failed_in_job": self.failed_in_job,
                "current_file": self.current_file,
                "tracks_per_sec": self.tracks_per_sec,
                "steady_tracks_per_sec": self.steady_tracks_per_sec,
                "last_startup_seconds": self.last_startup_seconds,
                "last_steady_seconds": self.last_steady_seconds,
                "last_steady_items": self.last_steady_items,
                "gpu_available": self.gpu_available,
                "gpu_device_name": self.gpu_device_name,
                "neural_model_name": neural_st.get("model_id", CLAP_MODEL_ID),
                "neural_model_ready": bool(neural_st.get("loaded", False)),
                "library_counts": counts,
                "recent_tracks": list(self.recent_tracks),
                "last_error": self.last_error,
            }

    def reset(self) -> None:
        """Reinicia thread-safe el estado del orquestador y limpia contadores y listas en memoria."""
        with self._lock:
            self.state = "IDLE"
            self.folder_path = None
            self.active_preset = None
            self.policy = None
            self.max_tracks = None
            self.total_discovered = 0
            self.queued_for_job = 0
            self.processed_in_job = 0
            self.skipped_in_job = 0
            self.failed_in_job = 0
            self.current_file = None
            self.tracks_per_sec = 0.0
            self.steady_tracks_per_sec = 0.0
            self.last_startup_seconds = 0.0
            self.last_steady_seconds = 0.0
            self.last_steady_items = 0
            self.last_error = None
            self.recent_tracks.clear()
            self._stop_requested = False
            self._pause_event.set()


analysis_orchestrator = AnalysisOrchestrator()
