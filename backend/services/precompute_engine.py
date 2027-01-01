"""Motor de Preprocesamiento y Gestión de Caché para el Mapa 3D y Constelaciones.

Orquesta el pre-cálculo de la proyección canónica utilizada por la aplicación:
  - 1 Algoritmo: UMAP 3D (k-NN GPU)
  - 1 Escalado: Robusto (IQR percentiles 5%-95%)
  - 1 Espacio de Características: Ultra-Híbrido (DSP + MERT 1024D + CLAP 512D)
  - Constelaciones HDBSCAN en 3D Visual (base P85 o barrido 10..120 + absorción de polvo)
"""

from datetime import datetime, timezone
import gc
import logging
import threading
import time
from typing import Any, Dict, List, Literal, Optional, Tuple

logger = logging.getLogger("sonic_anima.precompute")

from services.constellation_engine import (
    compute_constellations,
    get_constellation_sweep_stats,
    get_projection_cache_filenames,
    is_standard_constellation_cached,
    run_constellation_sweep_for_projection,
)
from services.projection_engine import (
    compute_library_projection,
    get_completed_library_signature,
    _get_disk_cache_path,
)

ALL_ALGORITHMS: List[Literal["umap"]] = ["umap"]
ALL_SCALINGS: List[Literal["robust"]] = ["robust"]
ALL_FEATURE_SPACES: List[str] = ["ultra_hybrid"]

# Estimaciones empíricas promedio por pista para cálculo inicial de ETA
ALGO_TIME_WEIGHTS = {
    "pca": 0.5,
    "umap": 18.0,
    "tsne": 34.0,
}


_CACHE_MATRIX_CACHED_RES: Optional[Tuple[Dict[str, Dict[str, Dict[str, bool]]], Dict[str, Dict[str, Dict[str, bool]]], int, int, int]] = None
_CACHE_MATRIX_CACHED_TIME: float = 0.0
_CACHE_MATRIX_CACHED_SIG: Optional[Tuple[int, str, int]] = None


def get_cache_matrix(
    sig: Optional[Tuple[int, str, int]] = None,
) -> Tuple[
    Dict[str, Dict[str, Dict[str, bool]]],
    Dict[str, Dict[str, Dict[str, bool]]],
    int,
    int,
    int,
]:
    """
    Inspecciona los archivos .npy y constelaciones en disco y devuelve:
    (matrix, constel_matrix, cached_count, constel_cached_count, total_count)
    Usa una caché corta en memoria de 2.0s para no saturar con 90 llamadas I/O por segundo.
    """
    global _CACHE_MATRIX_CACHED_RES, _CACHE_MATRIX_CACHED_TIME, _CACHE_MATRIX_CACHED_SIG
    if sig is None:
        sig = get_completed_library_signature()

    now = time.time()
    if (
        _CACHE_MATRIX_CACHED_RES is not None
        and _CACHE_MATRIX_CACHED_SIG == sig
        and (now - _CACHE_MATRIX_CACHED_TIME) < 15.0
    ):
        return _CACHE_MATRIX_CACHED_RES

    matrix: Dict[str, Dict[str, Dict[str, bool]]] = {}
    constel_matrix: Dict[str, Dict[str, Dict[str, bool]]] = {}
    cached_count = 0
    constel_cached_count = 0
    total_count = len(ALL_ALGORITHMS) * len(ALL_SCALINGS) * len(ALL_FEATURE_SPACES)

    has_tracks = sig[0] > 0
    cache_files = get_projection_cache_filenames() if has_tracks else set()

    for algo in ALL_ALGORITHMS:
        matrix[algo] = {}
        constel_matrix[algo] = {}
        for sc in ALL_SCALINGS:
            matrix[algo][sc] = {}
            constel_matrix[algo][sc] = {}
            for sp in ALL_FEATURE_SPACES:
                if not has_tracks:
                    matrix[algo][sc][sp] = False
                    constel_matrix[algo][sc][sp] = False
                    continue

                hyp = (
                    30.0 if algo == "tsne" else 0.0,
                    25 if algo == "umap" else 0,
                    0.1 if algo == "umap" else 0.0,
                )
                k_3d = (sig, algo, 3, sc, sp, (0, 0, 0), hyp)
                path = _get_disk_cache_path(k_3d)
                is_present = path.name in cache_files
                matrix[algo][sc][sp] = is_present
                if is_present:
                    cached_count += 1

                is_constel_present = is_standard_constellation_cached(sig, algo, sc, sp, dimensions=3)
                constel_matrix[algo][sc][sp] = is_constel_present
                if is_constel_present:
                    constel_cached_count += 1

    res = (matrix, constel_matrix, cached_count, constel_cached_count, total_count)
    _CACHE_MATRIX_CACHED_RES = res
    _CACHE_MATRIX_CACHED_TIME = now
    _CACHE_MATRIX_CACHED_SIG = sig
    return res


def inspect_projection_cache_state(full_constellation_sweep: bool = False) -> Dict[str, Any]:
    """Comprueba si la proyección UMAP 3D y las constelaciones (base o barrido completo) están al día en disco."""
    sig = get_completed_library_signature()
    if sig[0] <= 0:
        return {
            "has_tracks": False,
            "proj_ready": True,
            "constel_ready": True,
            "sweep_pct": 100.0,
        }
    _, _, cached_count, constel_cached_count, total_count = get_cache_matrix(sig)
    proj_ready = total_count > 0 and cached_count >= total_count
    if full_constellation_sweep:
        try:
            sweep_st = get_constellation_sweep_stats(
                algorithm="umap",
                dimensions=3,
                scaling="robust",
                feature_space="ultra_hybrid",
            )
            sweep_pct = float(sweep_st.get("overall_pct", 0.0) or 0.0)
        except Exception:
            sweep_pct = 0.0
        constel_ready = proj_ready and sweep_pct >= 99.9
    else:
        sweep_pct = 100.0 if (total_count > 0 and constel_cached_count >= total_count) else 0.0
        constel_ready = proj_ready and sweep_pct >= 99.9
    return {
        "has_tracks": True,
        "proj_ready": proj_ready,
        "constel_ready": constel_ready,
        "sweep_pct": sweep_pct,
    }


class ProjectionPrecomputeManager:
    """Gestiona el proceso en segundo plano de preprocesamiento de proyecciones."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.is_active: bool = False
        self.status: Literal["IDLE", "RUNNING", "COMPLETED", "CANCELLED", "ERROR"] = "IDLE"
        self.total_combinations: int = len(ALL_ALGORITHMS) * len(ALL_SCALINGS) * len(ALL_FEATURE_SPACES)
        self.completed_combinations: int = 0
        self.current_index: int = 0
        self.current_combination: Optional[Dict[str, str]] = None
        self.start_time: Optional[float] = None
        self.elapsed_seconds: float = 0.0
        self.eta_seconds: Optional[float] = None
        self.error_message: Optional[str] = None
        self.last_finished_at: Optional[str] = None
        self.last_computed_projections: int = 0
        self.last_computed_constellations: int = 0
        self._cancel_requested: bool = False
        self._worker_thread: Optional[threading.Thread] = None
        self._cached_idle_status: Optional[Dict[str, Any]] = None
        self._cached_idle_time: float = 0.0

    def _get_status_unlocked(self) -> Dict[str, Any]:
        """Construye el diccionario de estado asumiendo que self._lock ya está adquirido."""
        now = time.time()
        if not self.is_active and self._cached_idle_status is not None and (now - self._cached_idle_time) < 3.0:
            return self._cached_idle_status

        sig = get_completed_library_signature()
        matrix, constel_matrix, cached_count, constel_cached_count, total_count = get_cache_matrix(sig)

        elapsed = 0.0
        if self.is_active and self.start_time:
            elapsed = round(time.time() - self.start_time, 1)
        elif not self.is_active:
            elapsed = self.elapsed_seconds

        res = {
            "is_active": self.is_active,
            "status": self.status,
            "total_combinations": self.total_combinations,
            "completed_combinations": self.completed_combinations,
            "current_index": self.current_index,
            "current_combination": self.current_combination,
            "elapsed_seconds": elapsed,
            "eta_seconds": self.eta_seconds if self.is_active else None,
            "cached_count": cached_count,
            "total_count": total_count,
            "matrix": matrix,
            "constellation_matrix": constel_matrix,
            "constellations_cached_count": constel_cached_count,
            "error_message": self.error_message,
            "last_finished_at": self.last_finished_at,
            "last_computed_projections": self.last_computed_projections,
            "last_computed_constellations": self.last_computed_constellations,
        }
        if not self.is_active:
            self._cached_idle_status = res
            self._cached_idle_time = now
        return res

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return self._get_status_unlocked()

    def start_precompute(
        self,
        algorithms: Optional[List[str]] = None,
        scalings: Optional[List[str]] = None,
        feature_spaces: Optional[List[str]] = None,
        force_refresh: bool = False,
        include_constellations: bool = True,
        full_constellation_sweep: bool = False,
    ) -> Dict[str, Any]:
        """Inicia el trabajo en segundo plano para preprocesar las combinaciones seleccionadas."""
        with self._lock:
            if self.is_active:
                return self._get_status_unlocked()

            sig = get_completed_library_signature()
            if sig[0] == 0:
                raise ValueError("No hay pistas analizadas en la base de datos para preprocesar.")

            target_algos = [a for a in ALL_ALGORITHMS if algorithms is None or a in algorithms] or list(ALL_ALGORITHMS)
            target_scalings = [s for s in ALL_SCALINGS if scalings is None or s in scalings] or list(ALL_SCALINGS)
            target_spaces = [sp for sp in ALL_FEATURE_SPACES if feature_spaces is None or sp in feature_spaces] or list(ALL_FEATURE_SPACES)

            planned_combos: List[Tuple[str, str, str, bool, bool]] = []
            fully_ready_count = 0
            cache_files = get_projection_cache_filenames()
            for algo in target_algos:
                for sc in target_scalings:
                    for sp in target_spaces:
                        hyp = (
                            30.0 if algo == "tsne" else 0.0,
                            25 if algo == "umap" else 0,
                            0.1 if algo == "umap" else 0.0,
                        )
                        k_3d = (sig, algo, 3, sc, sp, (0, 0, 0), hyp)
                        path = _get_disk_cache_path(k_3d)
                        proj_exists = path.name in cache_files
                        if full_constellation_sweep:
                            sweep_st = get_constellation_sweep_stats(
                                algorithm=algo,
                                dimensions=3,
                                scaling=sc,
                                feature_space=sp,
                            )
                            constel_exists = sweep_st.get("overall_pct", 0.0) >= 99.9
                        else:
                            constel_exists = is_standard_constellation_cached(sig, algo, sc, sp, dimensions=3)

                        need_proj = force_refresh or not proj_exists
                        need_constel = include_constellations and (force_refresh or not constel_exists)

                        if not need_proj and (not include_constellations or not need_constel):
                            fully_ready_count += 1
                        else:
                            planned_combos.append((algo, sc, sp, need_proj, need_constel))

            matrix, constel_matrix, cached_count, constel_cached_count, total_count = get_cache_matrix(sig)

            if not planned_combos:
                self.is_active = False
                self.status = "COMPLETED"
                self.completed_combinations = total_count
                self.total_combinations = total_count
                self.current_index = total_count
                self.current_combination = None
                self.eta_seconds = 0.0
                self.last_computed_projections = 0
                self.last_computed_constellations = 0
                self.last_finished_at = datetime.now(timezone.utc).isoformat()
                return self._get_status_unlocked()

            self.is_active = True
            self.status = "RUNNING"
            self.total_combinations = total_count
            self.completed_combinations = fully_ready_count if not force_refresh else 0
            self.current_index = 0
            self.current_combination = None
            self.start_time = time.time()
            self.elapsed_seconds = 0.0
            self.error_message = None
            self.last_computed_projections = sum(1 for item in planned_combos if item[3])
            self.last_computed_constellations = sum(1 for item in planned_combos if item[4])
            self._cancel_requested = False

            # Calcular ETA inicial ponderado teniendo en cuenta el coste empírico real (UMAP 3D + HDBSCAN 3D)
            tracks_factor = max(0.2, sig[0] / 25000.0)
            constel_cost = (42.0 * tracks_factor) if full_constellation_sweep else (3.5 * tracks_factor)
            raw_proj_cost = sum(
                (ALGO_TIME_WEIGHTS.get(item[0], 18.0) * tracks_factor if item[3] else 0.0)
                for item in planned_combos
            )
            raw_constel_cost = sum(
                (constel_cost if item[4] else 0.0)
                for item in planned_combos
            )
            initial_eta = raw_proj_cost + raw_constel_cost
            self.eta_seconds = max(1.0, round(initial_eta, 1))

            worker = threading.Thread(
                target=self._worker_loop,
                args=(planned_combos, sig, force_refresh, include_constellations, full_constellation_sweep),
                daemon=True,
                name="ProjectionBatchPrecomputer",
            )
            self._worker_thread = worker
            worker.start()

            return self._get_status_unlocked()

    def is_cancel_requested(self) -> bool:
        """Comprueba de forma thread-safe si se ha solicitado cancelar el pre-cálculo."""
        with self._lock:
            return self._cancel_requested

    def cancel_precompute(self) -> Dict[str, Any]:
        """Solicita la cancelación limpia e inmediata del trabajo de preprocesamiento."""
        with self._lock:
            self._cancel_requested = True
            self.status = "CANCELLED"
            self.is_active = False
            self.eta_seconds = None
            self.current_combination = None
            try:
                from services.projection_engine import cancel_background_prewarm

                cancel_background_prewarm()
            except Exception:
                pass
            return self._get_status_unlocked()

    def _worker_loop(
        self,
        planned_combos: List[Tuple[str, str, str, bool, bool]],
        sig: Tuple[int, str, int],
        force_refresh: bool,
        include_constellations: bool,
        full_constellation_sweep: bool = False,
    ) -> None:
        import concurrent.futures

        total_to_do = len(planned_combos)
        completed_count = 0
        durations: List[float] = []
        failed_errors: List[str] = []

        def _execute_single(item_idx: int, item: Tuple[str, str, str, bool, bool]) -> None:
            nonlocal completed_count
            algo, sc, sp, need_proj, need_constel = item

            if self.is_cancel_requested():
                return

            with self._lock:
                self.current_index = min(self.total_combinations, self.completed_combinations + 1)
                self.current_combination = {
                    "algorithm": algo,
                    "scaling": sc,
                    "feature_space": sp,
                    "step": "projection" if need_proj else "constellations",
                }

            t0 = time.time()
            try:
                # 1. Proyección
                if need_proj:
                    compute_library_projection(
                        algorithm=algo,
                        dimensions=3,
                        scaling=sc,
                        feature_space=sp,
                        perplexity=30.0,
                        n_neighbors=25,
                        min_dist=0.1,
                        coords_only=True,
                        cached_count=sig[0],
                        cached_is_demo=False,
                        force_refresh=force_refresh and need_proj,
                        _from_prewarm=True,
                        cancel_check=self.is_cancel_requested,
                    )

                if self.is_cancel_requested():
                    return

                # 2. Constelaciones
                if need_constel:
                    with self._lock:
                        self.current_combination = {
                            "algorithm": algo,
                            "scaling": sc,
                            "feature_space": sp,
                            "step": "constellations",
                        }
                    if full_constellation_sweep:
                        # Barrido de escala HDBSCAN en 3D Visual (10..120 pistas + absorción de polvo)
                        run_constellation_sweep_for_projection(
                            algorithm=algo,
                            dimensions=3,
                            scaling=sc,
                            feature_space=sp,
                            axis_x="bpm",
                            axis_y="spectral_centroid_mean",
                            axis_z="lufs_integrated_approx",
                            spaces=["spatial_3d"],
                            methods=["hdbscan"],
                            force_refresh=force_refresh,
                            cancel_check=self.is_cancel_requested,
                        )
                    else:
                        compute_constellations(
                            algorithm=algo,
                            dimensions=3,
                            scaling=sc,
                            feature_space=sp,
                            axis_x="bpm",
                            axis_y="spectral_centroid_mean",
                            axis_z="lufs_integrated_approx",
                            perplexity=30.0,
                            n_neighbors=25,
                            min_dist=0.1,
                            use_demo_if_empty=False,
                            clustering_space="spatial_3d",
                            clustering_method="hdbscan",
                            min_cluster_size=35,
                            assign_noise=False,
                            core_percentile=85.0,
                            force_refresh=force_refresh,
                            allow_compute=True,
                            _from_prewarm=True,
                            cancel_check=self.is_cancel_requested,
                        )
            except Exception as single_err:
                logger.error(f"Error procesando combinación {algo}/{sc}/{sp}: {single_err}", exc_info=True)
                failed_errors.append(f"{algo}/{sc}/{sp}: {single_err}")
            finally:
                gc.collect()

            dur = time.time() - t0
            with self._lock:
                completed_count += 1
                self.completed_combinations += 1
                durations.append(dur)
                rem = total_to_do - completed_count
                if rem > 0:
                    avg_dur = sum(durations) / max(1, len(durations))
                    self.eta_seconds = max(1.0, round(rem * avg_dur, 1))
                else:
                    self.eta_seconds = 0.0

        try:
            for item_idx, combo in enumerate(planned_combos):
                if self.is_cancel_requested():
                    break
                _execute_single(item_idx, combo)

            with self._lock:
                if not self._cancel_requested:
                    if failed_errors:
                        self.status = "ERROR"
                        self.error_message = "; ".join(failed_errors[:3])
                    else:
                        self.status = "COMPLETED"
                        self.error_message = None
                    self.eta_seconds = 0.0
                    self.last_finished_at = datetime.now(timezone.utc).isoformat()
                if self.start_time:
                    self.elapsed_seconds = round(time.time() - self.start_time, 1)

        except Exception as exc:
            with self._lock:
                if self._cancel_requested or isinstance(exc, InterruptedError):
                    self.status = "CANCELLED"
                    self.error_message = None
                else:
                    self.status = "ERROR"
                    self.error_message = str(exc)
                if self.start_time:
                    self.elapsed_seconds = round(time.time() - self.start_time, 1)
        finally:
            with self._lock:
                self.is_active = False
                self.current_combination = None
                self._worker_thread = None


precompute_manager = ProjectionPrecomputeManager()
