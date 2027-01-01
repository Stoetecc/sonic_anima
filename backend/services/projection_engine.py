"""Suite de Reducción de Dimensionalidad (t-SNE, UMAP, PCA, Ejes Manuales) y Escalado Matemático.

Incluye:
1. Escaladores matemáticos contra outliers:
   - Lineal (Min-Max)
   - Robusto (Rango Intercuartílico / Percentiles 5%-95% con clipping suave)
   - Logarítmico (log1p + Min-Max)
2. Proyecciones 2D y 3D con t-SNE, UMAP, PCA y selección de ejes explícitos.
3. Generador determinista de Galaxia Demo de 30.000 pistas para pruebas de estrés de
   120 FPS en GPU antes o durante el análisis de la librería real.
"""

from typing import Any, Callable, Dict, List, Literal, Optional, Tuple
import hashlib
import os
from pathlib import Path
import threading
import time
import numpy as np

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 8))

from config import PROJECTION_CACHE_DIR
from database import (
    fetch_all_completed_tracks,
    fetch_genre_taxonomy_overlay_map,
    fetch_lastfm_overlay_map,
    fetch_lyrics_overlay_map,
    get_completed_library_signature,
    get_genre_taxonomy_overlay_signature,
    get_lastfm_overlay_signature,
    get_lyrics_overlay_signature,
)
from models import FeatureSpaceType

CORE_VISUAL_METRICS = [
    "bpm",
    "beat_stability",
    "beats_per_bar",
    "meter_complexity",
    "duration_sec",
    "year",
    "lufs_integrated_approx",
    "dynamic_range_db",
    "spectral_centroid_mean",
    "spectral_centroid_std",
    "spectral_flatness_mean",
    "onset_strength_mean",
    "tonal_strength",
    "harmonic_ratio",
    "onset_density_per_sec",
    "clap_temporal_variation",
    "vocal_score",
    "camelot_number",
    "tonal_mode",
    "key_correlation",
    "lyric_valence",
    "poetic_density",
    "user_play_count",
    "user_rating",
]

# Variables discretas, booleanas o metadatos categóricos que no deben incluirse
# en la reducción dimensional espacial (PCA, UMAP, t-SNE) para evitar particiones
# y abismos artificiales (como la división en 2 discos por tonal_mode o 4 cuadrantes por year=0).
DISCRETE_NON_SPATIAL_METRICS = {
    "year",
    "tonal_mode",
    "camelot_number",
    "camelot_letter",
    "key_pitch_class",
    "is_live",
    "is_instrumental",
    "bpm_neural",
    "beats_per_bar",
    "lyric_valence",
    "poetic_density",
    "user_play_count",
    "user_rating",
}

# Cachés en memoria de alto rendimiento para cambio instantáneo de proyecciones
_DEMO_BASE_CACHE: Dict[int, Dict[str, Any]] = {}
_DEMO_COORD_CACHE: Dict[Tuple[Any, ...], np.ndarray] = {}
_DEMO_DETAIL_CACHE: Dict[int, Dict[str, Any]] = {}

_LIBRARY_DATA_CACHE: Dict[str, Any] = {
    "signature": None,
    "data": None,
}
_SCALED_INPUT_CACHE: Dict[Tuple[Any, ...], Tuple[np.ndarray, bool]] = {}
_PCA_REDUCTION_CACHE: Dict[Tuple[Any, ...], np.ndarray] = {}
_REAL_COORD_CACHE: Dict[Tuple[Any, ...], np.ndarray] = {}
_KNN_GRAPH_CACHE: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}
_CACHE_LOCK = threading.Lock()
_COMPUTE_LOCK = threading.Lock()
_KEY_LOCKS: Dict[Any, threading.Lock] = {}
_PREWARM_ACTIVE = False
_PREWARM_CANCELLED = False
_NUMBA_WARMED = False


def cancel_background_prewarm() -> None:
    """Cancela inmediatamente cualquier cálculo en segundo plano de pre-calentamiento."""
    global _PREWARM_CANCELLED
    with _CACHE_LOCK:
        _PREWARM_CANCELLED = True


def _get_disk_cache_path(coord_cache_key: Tuple[Any, ...]) -> Path:
    PROJECTION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw_key = ("v4_clean_acoustics", repr(coord_cache_key))
    key_hash = hashlib.sha256(repr(raw_key).encode("utf-8")).hexdigest()[:16]
    try:
        sig_cnt = coord_cache_key[0][0]
        algo = coord_cache_key[1]
        dims = coord_cache_key[2]
        prefix = f"{algo}_{dims}d_{sig_cnt}tracks_"
    except Exception:
        prefix = "proj_"
    return PROJECTION_CACHE_DIR / f"{prefix}{key_hash}.npy"


def _load_from_disk_cache(coord_cache_key: Tuple[Any, ...]) -> Optional[np.ndarray]:
    try:
        path = _get_disk_cache_path(coord_cache_key)
        if path.exists():
            coords = np.load(path)
            if isinstance(coords, np.ndarray) and coords.ndim == 2:
                return coords.astype(np.float32)
    except Exception:
        pass
    return None


def _save_to_disk_cache(coord_cache_key: Tuple[Any, ...], coords: np.ndarray) -> None:
    try:
        path = _get_disk_cache_path(coord_cache_key)
        tmp_path = path.with_suffix(".tmp.npy")
        np.save(tmp_path, coords.astype(np.float32))
        tmp_path.replace(path)
    except Exception:
        pass


def warmup_projection_engines() -> None:
    """Pre-compila en segundo plano el JIT de Numba/UMAP al arrancar y pre-calienta la librería existente."""
    global _NUMBA_WARMED
    if _NUMBA_WARMED:
        return

    def _jit_worker() -> None:
        global _NUMBA_WARMED
        try:
            import umap

            dummy = np.random.default_rng(42).normal(0, 1, size=(24, 8)).astype(np.float32)
            umap.UMAP(n_components=3, n_neighbors=5, n_epochs=10, n_jobs=-1).fit_transform(dummy)
            _NUMBA_WARMED = True
        except Exception:
            pass

        # Si ya hay canciones completadas en la base de datos, disparar pre-calentamiento en segundo plano
        try:
            sig = get_completed_library_signature()
            if sig[0] > 0:
                _schedule_background_prewarm(
                    sig=sig,
                    n_tracks=sig[0],
                    scaling="robust",
                    feature_space="hybrid",
                )
        except Exception:
            pass

    threading.Thread(target=_jit_worker, daemon=True).start()


def _svd_flip_deterministic(proj: np.ndarray) -> np.ndarray:
    """Garantiza orientación determinista de los ejes PCA (evita inversión aleatoria de signos)."""
    if proj.size == 0:
        return proj
    max_abs_rows = np.argmax(np.abs(proj), axis=0)
    signs = np.sign(proj[max_abs_rows, range(proj.shape[1])])
    signs[signs == 0] = 1.0
    return proj * signs


def _fast_pca(matrix: np.ndarray, n_components: int, cache_key: Optional[Tuple[Any, ...]] = None) -> np.ndarray:
    """
    Ejecuta PCA ultra-rápido aprovechando PyTorch CUDA (si hay GPU dedicada y matriz grande)
    o SVD aleatorizado en CPU, con caché en memoria reutilizable entre PCA, UMAP y t-SNE.
    """
    n_samples, n_features = matrix.shape
    n_comp = max(1, min(int(n_components), n_samples, n_features))

    if cache_key is not None:
        with _CACHE_LOCK:
            cached = _PCA_REDUCTION_CACHE.get(cache_key)
            if cached is not None and cached.shape[0] == n_samples and cached.shape[1] >= n_comp:
                return cached[:, :n_comp]

    compute_comp = max(n_comp, min(50, n_samples - 1, n_features)) if cache_key is not None else n_comp
    compute_comp = max(1, min(compute_comp, n_samples, n_features))

    proj: Optional[np.ndarray] = None
    if n_samples * n_features >= 15000:
        try:
            import torch

            if torch.cuda.is_available():
                torch.manual_seed(42)
                x_tensor = torch.from_numpy(np.ascontiguousarray(matrix, dtype=np.float32)).cuda()
                _, _, v_mat = torch.pca_lowrank(x_tensor, q=compute_comp, center=True, niter=3)
                centered = x_tensor - x_tensor.mean(dim=0, keepdim=True)
                proj_gpu = torch.matmul(centered, v_mat[:, :compute_comp])
                proj = _svd_flip_deterministic(proj_gpu.cpu().numpy().astype(np.float32))
        except Exception:
            proj = None

    if proj is None:
        from sklearn.decomposition import PCA

        solver = "randomized" if min(n_samples, n_features) > 60 and compute_comp < min(n_samples, n_features) * 0.8 else "full"
        proj = PCA(n_components=compute_comp, svd_solver=solver, random_state=42).fit_transform(matrix).astype(np.float32)

    if cache_key is not None:
        with _CACHE_LOCK:
            if len(_PCA_REDUCTION_CACHE) > 24:
                _PCA_REDUCTION_CACHE.clear()
            _PCA_REDUCTION_CACHE[cache_key] = proj

    return proj[:, :n_comp]


def _compute_gpu_knn_graph(
    X: np.ndarray,
    k: int = 35,
    cache_key: Optional[Tuple[Any, ...]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Calcula el grafo k-NN exacto utilizando PyTorch CUDA por bloques en la GPU.
    Devuelve (knn_indices, knn_dists) donde cada fila contiene los k vecinos más cercanos.
    Permite a UMAP saltar al 100% la construcción y búsqueda de árboles en CPU con identidad exacta.
    """
    n_samples, n_dim = X.shape
    if n_samples < 50:
        return None

    if cache_key is not None:
        with _CACHE_LOCK:
            cached = _KNN_GRAPH_CACHE.get(cache_key)
            if cached is not None and cached[0].shape[0] == n_samples and cached[0].shape[1] >= k:
                return cached[0][:, :k], cached[1][:, :k]

    try:
        import torch

        if not torch.cuda.is_available():
            return None

        device = torch.device("cuda")
        t_X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device)

        # Procesar en bloques de 4096 filas para mantener VRAM < 300 MB en 30.000 puntos
        block_size = 4096
        all_indices = []
        all_dists = []

        with torch.inference_mode():
            for i in range(0, n_samples, block_size):
                end_i = min(n_samples, i + block_size)
                chunk = t_X[i:end_i]
                dist_mat = torch.cdist(chunk, t_X, p=2.0)
                vals, inds = torch.topk(dist_mat, k=k, largest=False, sorted=True)
                all_indices.append(inds.cpu().numpy().astype(np.int32))
                all_dists.append(vals.cpu().numpy().astype(np.float32))

        del t_X

        knn_indices = np.vstack(all_indices)
        knn_dists = np.vstack(all_dists)

        if cache_key is not None:
            with _CACHE_LOCK:
                if len(_KNN_GRAPH_CACHE) > 16:
                    _KNN_GRAPH_CACHE.clear()
                _KNN_GRAPH_CACHE[cache_key] = (knn_indices, knn_dists)

        return knn_indices, knn_dists
    except Exception:
        return None


def scale_neural_embedding(
    matrix: np.ndarray,
    mode: Literal["linear", "robust", "logarithmic"] = "robust",
) -> np.ndarray:
    """
    Escala un bloque de embeddings neuronales (CLAP o MERT) preservando la geometría
    esférica y las distancias angulares relativas sin distorsionar dimensiones individuales.
    """
    X = np.nan_to_num(np.asarray(matrix, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if X.size == 0:
        return X

    # Centrado global del espacio latente
    centered = X - np.mean(X, axis=0, keepdims=True)

    # Dispersión global para equilibrar la magnitud con el bloque DSP sin amplificar ruido
    if mode == "robust":
        norms = np.linalg.norm(centered, axis=1)
        p95_norm = float(np.percentile(norms, 95.0))
        scale = np.sqrt(X.shape[1]) * (p95_norm if p95_norm > 1e-6 else 1.0)
    else:
        scale = float(np.std(centered) * np.sqrt(X.shape[1]))

    if scale < 1e-6:
        scale = 1.0

    return (centered / scale).astype(np.float32)


def apply_mathematical_scaling(
    matrix: np.ndarray,
    mode: Literal["linear", "robust", "logarithmic"] = "robust",
) -> np.ndarray:
    """
    Aplica el escalado matemático seleccionado a cada columna de la matriz (N x D)
    devolviendo valores acotados en [-1.0, 1.0] libres de distorsión por outliers.
    """
    X = np.nan_to_num(np.asarray(matrix, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if X.size == 0:
        return X

    if mode == "logarithmic":
        # Desplazar al dominio no negativo y aplicar log1p
        col_mins = np.min(X, axis=0, keepdims=True)
        shifted = X - col_mins
        X = np.log1p(np.maximum(0.0, shifted))

    if mode == "robust":
        # Escalado robusto usando percentiles amplios (0.5% y 99.5%) para neutralizar errores aberrantes
        # sin aplanar canciones reales
        p005 = np.percentile(X, 0.5, axis=0, keepdims=True)
        p995 = np.percentile(X, 99.5, axis=0, keepdims=True)
        span = np.where((p995 - p005) < 1e-8, 1.0, (p995 - p005))
        clipped = np.clip(X, p005, p995)
        norm_01 = (clipped - p005) / span
    else:
        # Escalado lineal Min-Max
        c_min = np.min(X, axis=0, keepdims=True)
        c_max = np.max(X, axis=0, keepdims=True)
        span = np.where((c_max - c_min) < 1e-8, 1.0, (c_max - c_min))
        norm_01 = (X - c_min) / span

    # Mapear de [0, 1] a [-1, 1] para centrar la galaxia en el origen (0, 0, 0)
    return (norm_01 * 2.0 - 1.0).astype(np.float32)


def smooth_spatial_scale(
    coords: np.ndarray,
    scaling_mode: Literal["linear", "robust", "logarithmic"] = "robust",
    target_linear_bound: float = 38.0,
    max_bound: float = 43.5,
) -> np.ndarray:
    """
    Normaliza y escala las coordenadas espaciales 2D o 3D garantizando:
    1. Cero efecto pared: Sin cúmulos artificiales ni aplanamiento contra las caras exteriores.
    2. Rango acotado dentro de [-max_bound, max_bound] para encajar perfectamente en la caja Three.js [-45, 45].
    3. Para el 99% de las pistas normales (|coord| <= target_linear_bound), la proyección es 100% fiel y lineal.
    4. Para outliers atípicos exteriores, se aplica una compresión suave (tanh) estrictamente monótona,
       asegurando que cada canción mantenga su posición relativa única sin colapsar contra el muro.
    """
    X = np.nan_to_num(np.asarray(coords, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if X.size == 0 or X.shape[0] <= 1:
        return np.zeros_like(X, dtype=np.float32)

    if scaling_mode == "logarithmic":
        col_mins = np.min(X, axis=0, keepdims=True)
        shifted = X - col_mins
        X = np.log1p(np.maximum(0.0, shifted))

    if scaling_mode == "linear":
        c_min = np.min(X, axis=0, keepdims=True)
        c_max = np.max(X, axis=0, keepdims=True)
        span = np.where((c_max - c_min) < 1e-8, 1.0, (c_max - c_min))
        norm_01 = (X - c_min) / span
        return ((norm_01 * 2.0 - 1.0) * max_bound).astype(np.float32)

    # Modo "robust" (estándar para espacios latentes 2D/3D)
    # Centrado balanceado robusto: punto medio del rango interdecil P01-P99 combinado con la media global
    # para evitar que clusters densos asimétricos empujen a otros grupos contra el muro
    p01 = np.percentile(X, 1.0, axis=0, keepdims=True)
    p99_val = np.percentile(X, 99.0, axis=0, keepdims=True)
    mid_range = 0.5 * (p01 + p99_val)
    mean_val = np.mean(X, axis=0, keepdims=True)
    center = 0.5 * mid_range + 0.5 * mean_val
    centered = X - center

    # Percentil 99 de dispersión absoluta con respecto al centro de la galaxia
    p99 = np.percentile(np.abs(centered), 99.0, axis=0, keepdims=True)
    p99 = np.where(p99 < 1e-6, np.max(np.abs(centered), axis=0, keepdims=True), p99)
    scale = target_linear_bound / np.where(p99 < 1e-6, 1.0, p99)
    scaled = centered * scale

    buffer = max_bound - target_linear_bound
    out = np.zeros_like(scaled, dtype=np.float32)

    pos_mask = scaled > target_linear_bound
    neg_mask = scaled < -target_linear_bound
    linear_mask = (~pos_mask) & (~neg_mask)

    out[linear_mask] = scaled[linear_mask]

    # Compresión suave monótona (tanh) en la banda perimetral [38, 43.5]
    pos_excess = scaled[pos_mask] - target_linear_bound
    out[pos_mask] = target_linear_bound + buffer * np.tanh(pos_excess / buffer)

    neg_excess = -scaled[neg_mask] - target_linear_bound
    out[neg_mask] = -(target_linear_bound + buffer * np.tanh(neg_excess / buffer))

    return out.astype(np.float32)


def _compute_coordinates(
    feature_matrix: np.ndarray,
    algorithm: str,
    dimensions: int,
    scaling: Literal["linear", "robust", "logarithmic"],
    perplexity: float,
    n_neighbors: int,
    min_dist: float,
    manual_indices: Tuple[int, int, int],
    already_scaled: bool = False,
    pca_cache_key: Optional[Tuple[Any, ...]] = None,
) -> np.ndarray:
    """Proyecta la matriz de características escalada a coordenadas 2D o 3D en [-50, 50]."""
    n_samples, n_features = feature_matrix.shape
    scaled = feature_matrix if already_scaled else apply_mathematical_scaling(feature_matrix, mode=scaling)

    if n_samples == 1:
        return np.zeros((1, 3), dtype=np.float32)

    if algorithm == "manual":
        ix, iy, iz = manual_indices
        raw_x = feature_matrix[:, min(ix, n_features - 1)]
        raw_y = feature_matrix[:, min(iy, n_features - 1)]
        raw_z = (
            feature_matrix[:, min(iz, n_features - 1)]
            if dimensions == 3
            else np.zeros(n_samples, dtype=np.float32)
        )
        raw_coords = np.stack([raw_x, raw_y, raw_z], axis=1)
        coords = smooth_spatial_scale(raw_coords, scaling_mode=scaling)
        if dimensions == 2:
            coords[:, 2] = 0.0
        return coords

    if algorithm == "pca":
        n_comp = min(dimensions, n_samples, n_features)
        proj = _fast_pca(scaled, n_components=n_comp, cache_key=pca_cache_key)
    elif algorithm == "umap":
        # Pre-reducción adaptativa con PCA: 20D si n_samples > 10.000 para aceleración cuadrática
        pca_target = 20 if n_samples > 10000 else 40
        umap_input = (
            _fast_pca(scaled, n_components=min(pca_target, n_samples - 1, n_features), cache_key=pca_cache_key)
            if n_features > pca_target and n_samples > pca_target
            else scaled
        )
        try:
            import umap

            eff_neighbors = max(2, min(int(n_neighbors), n_samples - 1))
            # Inicialización determinista desde las primeras componentes PCA:
            # permite usar n_jobs=-1 (multihilo real en Numba) sin perder reproducibilidad visual
            pca_init_raw = umap_input[:, : min(dimensions, umap_input.shape[1])]
            if pca_init_raw.shape[1] < dimensions:
                pad = np.zeros((n_samples, dimensions - pca_init_raw.shape[1]), dtype=np.float32)
                pca_init_raw = np.hstack([pca_init_raw, pad])
            pca_init = apply_mathematical_scaling(pca_init_raw, mode="robust") * 10.0

            # Optimización GPU: calcular grafo k-NN exacto en CUDA para omitir la búsqueda en CPU
            knn_tuple = None
            if pca_cache_key is not None and n_samples >= 100:
                knn_key = ("umap_knn_gpu", pca_cache_key)
                gpu_knn = _compute_gpu_knn_graph(umap_input, k=eff_neighbors, cache_key=knn_key)
                if gpu_knn is not None:
                    knn_tuple = (gpu_knn[0][:, :eff_neighbors], gpu_knn[1][:, :eff_neighbors])

            epochs = 60 if n_samples > 10000 else (150 if n_samples > 500 else None)
            umap_kwargs: Dict[str, Any] = {
                "n_components": dimensions,
                "n_neighbors": eff_neighbors,
                "min_dist": float(min_dist),
                "init": pca_init if n_samples > dimensions + 2 else "spectral",
                "n_epochs": epochs,
                "n_jobs": -1,
            }
            if knn_tuple is not None:
                umap_kwargs["precomputed_knn"] = knn_tuple

            reducer = umap.UMAP(**umap_kwargs)
            proj = reducer.fit_transform(umap_input)
        except Exception:
            from sklearn.manifold import TSNE

            eff_perp = max(1.0, min(float(perplexity), (n_samples - 1) / 3.0))
            max_iter = 250
            angle = 0.85 if n_samples > 10000 else (0.75 if dimensions == 3 else 0.65)
            proj = TSNE(
                n_components=dimensions,
                perplexity=eff_perp,
                init="pca",
                learning_rate="auto",
                max_iter=max_iter,
                angle=angle,
                random_state=42,
                n_jobs=-1,
            ).fit_transform(umap_input)
    else:  # t-SNE por defecto
        from sklearn.manifold import TSNE

        # Pre-reducción a 18D si la librería supera 10.000 pistas para optimizar el árbol Barnes-Hut
        pca_target = 18 if n_samples > 10000 else 40
        tsne_input = (
            _fast_pca(scaled, n_components=min(pca_target, n_samples - 1, n_features), cache_key=pca_cache_key)
            if n_features > pca_target and n_samples > pca_target
            else scaled
        )
        eff_perp = max(1.0, min(float(perplexity), max(1.0, (n_samples - 1) / 3.0)))
        # 500 iteraciones permite completar early exaggeration (0-250) y optimización orgánica real (251-500)
        max_iter = 500
        angle = 0.85 if n_samples > 10000 else (0.75 if dimensions == 3 else 0.65)
        proj = TSNE(
            n_components=dimensions,
            perplexity=eff_perp,
            init="pca",
            learning_rate="auto",
            max_iter=max_iter,
            angle=angle,
            random_state=42,
            n_jobs=-1,
        ).fit_transform(tsne_input)

    # Normalizar las coordenadas resultantes al cubo [-45, 45] para la cámara 3D sin efecto pared
    coords_3d = np.zeros((n_samples, 3), dtype=np.float32)
    proj_scaled = smooth_spatial_scale(proj, scaling_mode="robust")
    coords_3d[:, : proj_scaled.shape[1]] = proj_scaled
    if dimensions == 2:
        coords_3d[:, 2] = 0.0
    return coords_3d


def _get_or_create_demo_base(count: int) -> Dict[str, Any]:
    """Genera y cachea en memoria los vectores base y metadatos de la Galaxia Demo."""
    with _CACHE_LOCK:
        cached = _DEMO_BASE_CACHE.get(count)
        if cached is not None:
            return cached

    rng = np.random.default_rng(42)
    archetypes = [
        # (genre, bpm_mu, centroid_mu, rms_mu, dyn_range_mu, harm_ratio, cluster_center_3d)
        ("Ambient / Drone", 72.0, 950.0, 0.06, 18.5, 0.88, (-32.0, -24.0, 18.0)),
        ("Classical Orchestra", 88.0, 1450.0, 0.09, 24.0, 0.84, (-25.0, -10.0, 28.0)),
        ("Contemporary Jazz", 112.0, 1950.0, 0.13, 16.5, 0.72, (-12.0, 8.0, 14.0)),
        ("Acoustic / Folk", 104.0, 1750.0, 0.12, 15.0, 0.78, (-18.0, 4.0, -8.0)),
        ("Post-Rock / Shoegaze", 118.0, 2400.0, 0.19, 19.5, 0.65, (-4.0, -6.0, -22.0)),
        ("Synthwave / Retrowave", 122.0, 2750.0, 0.24, 9.5, 0.60, (10.0, 12.0, -14.0)),
        ("Deep House / Melodic", 124.0, 2550.0, 0.26, 8.2, 0.54, (18.0, 18.0, 6.0)),
        ("Peak-Time Techno", 136.0, 3200.0, 0.31, 6.8, 0.35, (28.0, 22.0, 20.0)),
        ("Progressive Metal", 148.0, 3650.0, 0.29, 11.4, 0.46, (22.0, -22.0, -18.0)),
        ("Drum & Bass / Neurofunk", 174.0, 4100.0, 0.34, 7.1, 0.31, (36.0, -8.0, 26.0)),
    ]

    n_clusters = len(archetypes)
    cluster_ids = rng.integers(0, n_clusters, size=count)
    formats = rng.choice(["FLAC", "FLAC", "FLAC", "FLAC", "WAV", "MP3"], size=count)

    bpm_arr = np.zeros(count, dtype=np.float32)
    dur_arr = np.zeros(count, dtype=np.float32)
    centroid_arr = np.zeros(count, dtype=np.float32)
    rms_arr = np.zeros(count, dtype=np.float32)
    rms_std_arr = np.zeros(count, dtype=np.float32)
    dyn_arr = np.zeros(count, dtype=np.float32)
    rolloff_arr = np.zeros(count, dtype=np.float32)
    zcr_arr = np.zeros(count, dtype=np.float32)
    harm_arr = np.zeros(count, dtype=np.float32)
    perc_arr = np.zeros(count, dtype=np.float32)
    centers_xyz = np.zeros((count, 3), dtype=np.float32)
    unit_offsets_xyz = np.zeros((count, 3), dtype=np.float32)

    for c_idx, (genre, b_mu, c_mu, r_mu, d_mu, h_mu, center) in enumerate(archetypes):
        mask = cluster_ids == c_idx
        m_cnt = int(np.sum(mask))
        if m_cnt == 0:
            continue
        bpm_arr[mask] = np.clip(rng.normal(b_mu, 7.5, m_cnt), 50.0, 210.0)
        dur_arr[mask] = np.clip(rng.lognormal(mean=np.log(235.0), sigma=0.35, size=m_cnt), 18.0, 1320.0)
        centroid_arr[mask] = np.clip(rng.normal(c_mu, 380.0, m_cnt), 300.0, 7500.0)
        rms_arr[mask] = np.clip(rng.normal(r_mu, 0.035, m_cnt), 0.01, 0.55)
        rms_std_arr[mask] = np.clip(rms_arr[mask] * rng.uniform(0.18, 0.65, m_cnt), 0.005, 0.30)
        dyn_arr[mask] = np.clip(rng.normal(d_mu, 2.8, m_cnt), 3.0, 32.0)
        rolloff_arr[mask] = np.clip(centroid_arr[mask] * rng.uniform(1.85, 2.45, m_cnt), 800.0, 15800.0)
        zcr_arr[mask] = np.clip(centroid_arr[mask] / 28000.0 + rng.normal(0, 0.015, m_cnt), 0.01, 0.35)
        harm_arr[mask] = np.clip(rng.normal(h_mu, 0.08, m_cnt), 0.1, 0.95)
        perc_arr[mask] = np.clip(1.0 - harm_arr[mask] + rng.normal(0, 0.03, m_cnt), 0.05, 0.90)

        centers_xyz[mask] = np.array(center, dtype=np.float32)
        unit_offsets_xyz[mask] = rng.normal(0.0, 1.0, size=(m_cnt, 3)).astype(np.float32)

    # Inyectar un 0.5% de outliers de duración (intros de 15s y suites progresivas de 22 min)
    outlier_idx = rng.choice(count, size=max(10, count // 200), replace=False)
    dur_arr[outlier_idx[: len(outlier_idx) // 2]] = rng.uniform(12.0, 20.0, size=len(outlier_idx) // 2)
    dur_arr[outlier_idx[len(outlier_idx) // 2 :]] = rng.uniform(
        950.0, 1380.0, size=len(outlier_idx) - len(outlier_idx) // 2
    )

    centroid_std = np.clip(centroid_arr * 0.22, 10.0, 1500.0)
    rolloff_std = np.clip(rolloff_arr * 0.18, 20.0, 2500.0)
    bandwidth_arr = np.clip(centroid_arr * 0.65, 100.0, 4500.0)
    flatness_arr = np.clip(zcr_arr * 0.45, 0.001, 0.95)
    onset_arr = np.clip(perc_arr * 1.3, 0.05, 3.5)

    metric_arrays: Dict[str, np.ndarray] = {
        "bpm": bpm_arr,
        "duration_sec": dur_arr,
        "rms_energy_mean": rms_arr,
        "rms_energy_std": rms_std_arr,
        "rms_energy_median": np.clip(rms_arr * 0.96, 0.005, 0.6),
        "rms_energy_p10": np.maximum(0.005, rms_arr * 0.6),
        "rms_energy_p90": rms_arr * 1.4,
        "rms_energy_p90_p10_spread": rms_arr * 0.8,
        "dynamic_range_db": dyn_arr,
        "crest_factor_db": np.clip(20.0 - dyn_arr * 0.4, 4.0, 22.0),
        "lufs_integrated_approx": np.clip(-28.0 + rms_arr * 45.0, -35.0, -5.0),
        "spectral_centroid_mean": centroid_arr,
        "spectral_centroid_std": centroid_std,
        "spectral_centroid_median": centroid_arr * 0.98,
        "spectral_centroid_p10": np.maximum(200.0, centroid_arr * 0.72),
        "spectral_centroid_p90": centroid_arr * 1.32,
        "spectral_rolloff_mean": rolloff_arr,
        "spectral_rolloff_std": rolloff_std,
        "spectral_rolloff_median": rolloff_arr * 0.97,
        "spectral_rolloff_p10": rolloff_arr * 0.70,
        "spectral_rolloff_p90": rolloff_arr * 1.28,
        "spectral_bandwidth_mean": bandwidth_arr,
        "spectral_bandwidth_std": bandwidth_arr * 0.2,
        "spectral_bandwidth_median": bandwidth_arr * 0.98,
        "spectral_bandwidth_p10": bandwidth_arr * 0.75,
        "spectral_bandwidth_p90": bandwidth_arr * 1.25,
        "spectral_flatness_mean": flatness_arr,
        "spectral_flatness_std": flatness_arr * 0.22,
        "spectral_flatness_median": flatness_arr * 0.97,
        "spectral_flatness_p10": flatness_arr * 0.65,
        "spectral_flatness_p90": flatness_arr * 1.35,
        "onset_strength_mean": onset_arr,
        "onset_strength_std": onset_arr * 0.25,
        "onset_strength_median": onset_arr * 0.96,
        "onset_strength_p10": onset_arr * 0.68,
        "onset_strength_p90": onset_arr * 1.38,
        "zero_crossing_rate_mean": zcr_arr,
        "zero_crossing_rate_std": np.clip(zcr_arr * 0.22, 0.002, 0.1),
        "zero_crossing_rate_median": zcr_arr * 0.97,
        "zero_crossing_rate_p10": zcr_arr * 0.65,
        "zero_crossing_rate_p90": zcr_arr * 1.35,
        "tonal_strength": harm_arr * 0.9,
        "harmonic_ratio": harm_arr,
        "percussive_ratio": perc_arr,
        "beat_stability": np.clip(1.0 - (rms_std_arr * 1.5), 0.5, 0.98),
        "beats_per_bar": np.where(cluster_ids == 5, 7.0, 4.0),
        "meter_complexity": np.where(cluster_ids == 5, 0.72, 0.05),
        "onset_density_per_sec": np.clip(bpm_arr / 30.0, 1.5, 9.0),
        "ultrasonic_energy_ratio": np.where(formats == "FLAC", 0.035, 0.001).astype(np.float32),
        "clap_temporal_variation": np.clip(rms_std_arr * 2.5, 0.05, 0.85),
        "vocal_score": np.clip(np.where(np.isin(cluster_ids, [0, 1]), 0.08, 0.78) + rng.normal(0, 0.12, count), 0.0, 1.0).astype(np.float32),
        "camelot_number": np.clip(np.round(rng.uniform(1.0, 12.0, count)), 1.0, 12.0).astype(np.float32),
        "tonal_mode": rng.choice([0.0, 1.0], size=count, p=[0.45, 0.55]).astype(np.float32),
        "key_correlation": np.clip(harm_arr * 0.85 + rng.normal(0, 0.06, count), 0.15, 0.98).astype(np.float32),
        "lyric_valence": np.clip(np.where(np.isin(cluster_ids, [0, 1]), 0.0, rng.normal(0.05, 0.45, count)), -1.0, 1.0).astype(np.float32),
        "poetic_density": np.clip(np.where(np.isin(cluster_ids, [0, 1]), 0.0, rng.uniform(0.25, 0.88, count)), 0.0, 1.0).astype(np.float32),
        "user_play_count": np.where(rng.random(count) < 0.35, 0.0, np.round(rng.pareto(1.8, count) * 4.0)).astype(np.float32),
        "user_rating": rng.choice([0.0, 3.0, 3.5, 4.0, 4.5, 5.0], size=count, p=[0.68, 0.06, 0.06, 0.08, 0.04, 0.08]).astype(np.float32),
        "year": np.array([1975 + (i % 51) for i in range(count)], dtype=np.float32),
    }

    rounded_metric_arrays = {k: np.round(arr.astype(np.float64), 4) for k, arr in metric_arrays.items()}
    base_nodes: List[Dict[str, Any]] = []
    presets_cycle = ["DEEP", "DEEP", "DEEP", "FAST"]

    demo_theme_map = {2: 5, 3: 4, 4: 12, 5: 9, 6: 11, 7: 7, 8: 4, 9: 7}
    demo_macro_genre_map = {
        0: (12, "Ambient & Experimental", ["Drone", "Dark Ambient"]),
        1: (10, "Clásica & Orquestal", ["Orchestral", "Modern Classical"]),
        2: (7, "Jazz", ["Contemporary Jazz", "Modal Jazz"]),
        3: (9, "Folk & Acústico", ["Acoustic Folk", "Indie Folk"]),
        4: (14, "Indie & Alternativo", ["Post-Rock", "Shoegaze"]),
        5: (4, "Electrónica", ["Synthwave", "Retrowave"]),
        6: (4, "Electrónica", ["Deep House", "Melodic House"]),
        7: (4, "Electrónica", ["Peak-Time Techno", "Industrial Techno"]),
        8: (1, "Metal", ["Progressive Metal", "Technical Metal"]),
        9: (4, "Electrónica", ["Drum & Bass", "Neurofunk"]),
    }

    for i in range(count):
        c_id = int(cluster_ids[i])
        genre_name = archetypes[c_id][0]
        fmt = str(formats[i])
        preset_name = presets_cycle[i % 4]
        preset_lvl = 3 if preset_name == "DEEP" else 1
        node_metrics = {k: float(arr[i]) for k, arr in rounded_metric_arrays.items()}
        track_id = i + 1
        is_demo_inst = c_id in (0, 1)
        demo_macro = 0 if is_demo_inst else ((demo_theme_map.get(c_id, 1) + (i % 3)) % 12) + 1
        d_mg_id, d_mg_name, d_subs = demo_macro_genre_map.get(c_id, (2, "Rock", ["Alternative Rock"]))
        base_nodes.append(
            {
                "id": track_id,
                "file_path": f"E:/MusicLibrary/{genre_name.split('/')[0].strip()}/Track_{track_id:05d}.{fmt.lower()}",
                "title": f"Sonic Horizon #{track_id:05d}",
                "artist": f"Ensemble {genre_name.split('/')[0].strip()} {(i % 85) + 1}",
                "album": f"Session Vol. {(i % 40) + 1}",
                "genre": genre_name,
                "macro_genre_id": d_mg_id,
                "macro_genre": d_mg_name,
                "clean_subgenres": list(d_subs),
                "year": 1975 + (i % 51),
                "format": fmt,
                "bitrate_kbps": 320 if fmt == "MP3" else (1411 if fmt == "WAV" else 980),
                "sample_rate": 44100 if fmt == "MP3" else (96000 if i % 5 == 0 else 44100),
                "preset_analyzed": preset_name,
                "preset_level": preset_lvl,
                "is_instrumental": 1 if is_demo_inst else 0,
                "user_play_count": int(rounded_metric_arrays["user_play_count"][i]),
                "user_rating": round(float(rounded_metric_arrays["user_rating"][i]), 2),
                "lyrics_status": "instrumental" if is_demo_inst else "analyzed",
                "lyric_macro_theme_id": demo_macro,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "metrics": node_metrics,
            }
        )

    feat_stack = np.column_stack(list(metric_arrays.values()))
    base_bundle = {
        "metric_arrays": metric_arrays,
        "feat_stack": feat_stack,
        "centers_xyz": centers_xyz,
        "unit_offsets_xyz": unit_offsets_xyz,
        "available_metrics": list(metric_arrays.keys()),
        "base_nodes": base_nodes,
    }
    with _CACHE_LOCK:
        _DEMO_BASE_CACHE[count] = base_bundle
    return base_bundle


def _generate_synthetic_30k_galaxy(
    count: int = 30000,
    algorithm: str = "tsne",
    dimensions: int = 3,
    scaling: Literal["linear", "robust", "logarithmic"] = "robust",
    feature_space: FeatureSpaceType = "ultra_hybrid",
    axis_x: str = "bpm",
    axis_y: str = "spectral_centroid_mean",
    axis_z: str = "lufs_integrated_approx",
    coords_only: bool = False,
) -> Dict[str, Any]:
    """
    Genera de forma determinista una Galaxia Musical sintética de 30.000 pistas agrupadas en
    clústeres acústicos realistas (Ambient, Classical, Jazz, Deep House, Drum & Bass,
    Progressive Metal, Post-Rock, Synthwave, Techno, Acoustic Folk) para validar a 120 FPS
    el renderizador GPU y los escaladores matemáticos.
    """
    base = _get_or_create_demo_base(count)
    metric_arrays = base["metric_arrays"]
    axis_key = (axis_x, axis_y, axis_z) if algorithm == "manual" else ("", "", "")
    coord_key = (count, algorithm, dimensions, scaling, feature_space, axis_key)

    with _CACHE_LOCK:
        coords_rounded = _DEMO_COORD_CACHE.get(coord_key)

    if coords_rounded is None:
        spread = 4.6 if feature_space == "deep_only" else (6.2 if feature_space == "hybrid" else 8.4)
        base_xyz = base["centers_xyz"] + base["unit_offsets_xyz"] * spread
        bpm_arr = metric_arrays["bpm"]
        centroid_arr = metric_arrays["spectral_centroid_mean"]
        lufs_arr = metric_arrays.get("lufs_integrated_approx", metric_arrays["rms_energy_mean"])

        if algorithm == "manual":
            def _get_demo_metric_arr(key: str, fallback: np.ndarray) -> np.ndarray:
                if key in metric_arrays:
                    return metric_arrays[key]
                if f"{key}_mean" in metric_arrays:
                    return metric_arrays[f"{key}_mean"]
                for mk, arr in metric_arrays.items():
                    if mk.startswith(f"{key}_"):
                        return arr
                return fallback

            arr_x = _get_demo_metric_arr(axis_x, bpm_arr)
            arr_y = _get_demo_metric_arr(axis_y, centroid_arr)
            arr_z = _get_demo_metric_arr(axis_z, lufs_arr)

            mx = smooth_spatial_scale(arr_x[:, None], scaling_mode=scaling)[:, 0]
            my = smooth_spatial_scale(arr_y[:, None], scaling_mode=scaling)[:, 0]
            mz = (
                smooth_spatial_scale(arr_z[:, None], scaling_mode=scaling)[:, 0]
                if dimensions == 3
                else np.zeros(count, dtype=np.float32)
            )
            coords = np.stack([mx, my, mz], axis=1)
        elif algorithm == "umap":
            coords = smooth_spatial_scale(base_xyz * 1.15, scaling_mode=scaling)
            if dimensions == 2:
                coords[:, 2] = 0.0
        elif algorithm == "pca":
            scaled_f = apply_mathematical_scaling(base["feat_stack"], mode=scaling)
            pca_proj = _fast_pca(scaled_f, n_components=3, cache_key=("demo_pca", count, scaling))
            coords = smooth_spatial_scale(pca_proj, scaling_mode="robust")
            if dimensions == 2:
                coords[:, 2] = 0.0
        else:  # t-SNE
            coords = smooth_spatial_scale(base_xyz, scaling_mode=scaling)
            if dimensions == 2:
                coords[:, 2] = 0.0

        coords_rounded = np.round(coords.astype(np.float64), 4)
        with _CACHE_LOCK:
            if len(_DEMO_COORD_CACHE) > 64:
                _DEMO_COORD_CACHE.clear()
            _DEMO_COORD_CACHE[coord_key] = coords_rounded

    if coords_only:
        return {
            "is_demo_data": True,
            "total_points": count,
            "algorithm": algorithm,
            "dimensions": dimensions,
            "scaling": scaling,
            "feature_space": feature_space,
            "deep_tracks_count": count // 2,
            "embedding_dim": 512,
            "available_metrics": base["available_metrics"],
            "nodes": [],
            "coords": coords_rounded.tolist(),
        }

    base_nodes = base["base_nodes"]
    nodes = [
        {
            **node,
            "x": float(coords_rounded[i, 0]),
            "y": float(coords_rounded[i, 1]),
            "z": float(coords_rounded[i, 2]),
        }
        for i, node in enumerate(base_nodes)
    ]

    return {
        "is_demo_data": True,
        "total_points": count,
        "algorithm": algorithm,
        "dimensions": dimensions,
        "scaling": scaling,
        "feature_space": feature_space,
        "deep_tracks_count": count // 2,
        "embedding_dim": 512,
        "available_metrics": base["available_metrics"],
        "nodes": nodes,
        "coords": None,
    }


def get_demo_track_detail(track_id: int) -> Dict[str, Any]:
    """Construye bajo demanda el desglose estadístico completo (Media, Std, Mediana, P10, P90) de un nodo demo."""
    rng = np.random.default_rng(track_id + 1000)
    bpm = round(float(rng.uniform(72.0, 172.0)), 2)
    centroid_mean = round(float(rng.uniform(900.0, 4200.0)), 2)
    centroid_std = round(centroid_mean * 0.22, 2)
    rms_mean = round(float(rng.uniform(0.06, 0.34)), 4)
    rms_std = round(rms_mean * 0.35, 4)

    stats = {
        "rms_energy": {
            "mean": rms_mean,
            "std": rms_std,
            "median": round(rms_mean * 0.96, 4),
            "p10": round(max(0.005, rms_mean - 1.3 * rms_std), 4),
            "p90": round(rms_mean + 1.4 * rms_std, 4),
        },
        "spectral_centroid": {
            "mean": centroid_mean,
            "std": centroid_std,
            "median": round(centroid_mean * 0.98, 2),
            "p10": round(max(200.0, centroid_mean - 1.25 * centroid_std), 2),
            "p90": round(centroid_mean + 1.35 * centroid_std, 2),
        },
        "spectral_rolloff": {
            "mean": round(centroid_mean * 2.1, 2),
            "std": round(centroid_std * 1.9, 2),
            "median": round(centroid_mean * 2.05, 2),
            "p10": round(centroid_mean * 1.4, 2),
            "p90": round(min(16000.0, centroid_mean * 2.8), 2),
        },
        "zero_crossing_rate": {
            "mean": round(centroid_mean / 29000.0, 4),
            "std": 0.018,
            "median": round(centroid_mean / 30000.0, 4),
            "p10": 0.021,
            "p90": 0.145,
        },
    }

    return {
        "id": track_id,
        "file_path": f"E:/MusicLibrary/Demo/Track_{track_id:05d}.flac",
        "title": f"Sonic Horizon #{track_id:05d}",
        "artist": f"Demo Artist #{(track_id % 85) + 1}",
        "album": f"Acoustic Anthology Vol. {(track_id % 40) + 1}",
        "genre": "Synthetic Galaxy Preview",
        "year": 1975 + (track_id % 51),
        "format": "FLAC",
        "bitrate_kbps": 980,
        "sample_rate": 44100,
        "bit_depth": 24,
        "channels": 2,
        "status": "COMPLETED",
        "preset_analyzed": "DEEP",
        "preset_level": 3,
        "analyzed_at": "2026-10-29T17:25:00Z",
        "scalar_metrics": {
            "bpm": bpm,
            "beat_stability": 0.88,
            "beats_per_bar": 4.0,
            "meter_complexity": 0.08,
            "duration_sec": 242.5,
            "rms_energy_mean": rms_mean,
            "rms_energy_std": rms_std,
            "dynamic_range_db": 14.2,
            "crest_factor_db": 11.8,
            "lufs_integrated_approx": -13.4,
            "spectral_centroid_mean": centroid_mean,
            "spectral_rolloff_mean": round(centroid_mean * 2.1, 2),
            "harmonic_ratio": 0.68,
            "percussive_ratio": 0.32,
        },
        "statistical_metrics": stats,
        "external_metadata": {
            "provider_status": "Pendiente de conexión (MusicBrainz / Last.fm / Discogs)",
            "fair_band_compensation_hz": "20 Hz - 16,000 Hz",
        },
    }


def _get_or_load_library_data(
    force_refresh: bool = False,
    cached_count: Optional[int] = None,
) -> Tuple[Tuple[int, str, int], Optional[Dict[str, Any]]]:
    """Obtiene o reutiliza desde caché las matrices de características y nodos base de SQLite."""
    if not force_refresh:
        with _CACHE_LOCK:
            cached_data = _LIBRARY_DATA_CACHE["data"]
            cached_sig = _LIBRARY_DATA_CACHE["signature"]
            # Si el visualizador ya tiene cargada una instantánea (cached_count), mantenerla estable
            # al cambiar entre proyecciones aunque haya un análisis corriendo en segundo plano en la Pestaña 2
            if cached_data is not None and cached_sig is not None and cached_count == cached_data["n_tracks"]:
                return cached_sig, cached_data

    sig = get_completed_library_signature()
    if sig[0] == 0:
        return sig, None

    if not force_refresh:
        with _CACHE_LOCK:
            if _LIBRARY_DATA_CACHE["signature"] == sig and _LIBRARY_DATA_CACHE["data"] is not None:
                return sig, _LIBRARY_DATA_CACHE["data"]

        # Intentar cargar bundle compilado desde disco (ultra-rápido en <40ms sin SQLite ni JSON parsing)
        raw_sig = repr(("v5_clean_acoustics_strict_dim", sig)).encode("utf-8")
        sig_hash = hashlib.sha256(raw_sig).hexdigest()[:16]
        bundle_disk_path = PROJECTION_CACHE_DIR / f"lib_bundle_{sig[0]}tr_{sig_hash}.pkl.gz"
        if bundle_disk_path.exists():
            try:
                import gzip, pickle
                with gzip.open(bundle_disk_path, "rb") as f:
                    disk_bundle = pickle.load(f)
                if isinstance(disk_bundle, dict) and disk_bundle.get("n_tracks") == sig[0]:
                    with _CACHE_LOCK:
                        _LIBRARY_DATA_CACHE["signature"] = sig
                        _LIBRARY_DATA_CACHE["data"] = disk_bundle
                        _SCALED_INPUT_CACHE.clear()
                        _PCA_REDUCTION_CACHE.clear()
                        _REAL_COORD_CACHE.clear()
                    return sig, disk_bundle
            except Exception:
                pass

    tracks = fetch_all_completed_tracks()
    if not tracks:
        return (0, "", 0), None

    metric_keys_set = set()
    for t in tracks:
        yr = t.get("year")
        if yr is not None and yr > 0:
            t["scalar_metrics"]["year"] = float(yr)
        metric_keys_set.update(t["scalar_metrics"].keys())
    ordered_metrics = [m for m in CORE_VISUAL_METRICS if m in metric_keys_set]
    for m in sorted(metric_keys_set):
        if m not in ordered_metrics:
            ordered_metrics.append(m)

    if not ordered_metrics:
        ordered_metrics = ["duration_sec"]

    visual_metrics = [m for m in ordered_metrics if not m.startswith("mfcc_")]
    spatial_metrics = [m for m in ordered_metrics if m not in DISCRETE_NON_SPATIAL_METRICS]
    if not spatial_metrics:
        spatial_metrics = visual_metrics or ordered_metrics

    n_tracks = len(tracks)
    n_feats = len(ordered_metrics)
    n_spatial_feats = len(spatial_metrics)
    feature_matrix = np.zeros((n_tracks, n_feats), dtype=np.float64)
    spatial_feature_matrix = np.zeros((n_tracks, n_spatial_feats), dtype=np.float64)

    max_emb_dim = 0
    max_mert_dim = 0
    for t in tracks:
        emb = t.get("deep_embedding")
        if emb is not None and len(emb) > max_emb_dim:
            max_emb_dim = len(emb)
        m_emb = t.get("mert_embedding")
        if m_emb is not None and len(m_emb) > max_mert_dim:
            max_mert_dim = len(m_emb)

    deep_tracks_count = 0
    mert_tracks_count = 0
    missing_deep_indices: List[int] = []
    missing_mert_indices: List[int] = []

    for row_idx, t in enumerate(tracks):
        sm = t["scalar_metrics"]
        for col_idx, k in enumerate(ordered_metrics):
            feature_matrix[row_idx, col_idx] = float(sm.get(k, 0.0) or 0.0)
        for col_idx, k in enumerate(spatial_metrics):
            spatial_feature_matrix[row_idx, col_idx] = float(sm.get(k, 0.0) or 0.0)

        emb = t.get("deep_embedding")
        if emb is not None and max_emb_dim > 0 and len(emb) == max_emb_dim:
            deep_tracks_count += 1
        else:
            missing_deep_indices.append(row_idx)

        m_emb = t.get("mert_embedding")
        if m_emb is not None and max_mert_dim > 0 and len(m_emb) == max_mert_dim:
            mert_tracks_count += 1
        else:
            missing_mert_indices.append(row_idx)

    has_deep = deep_tracks_count > 0 and max_emb_dim > 0
    has_mert = mert_tracks_count > 0 and max_mert_dim > 0

    emb_matrix = np.zeros((n_tracks, max_emb_dim), dtype=np.float32) if has_deep else np.empty((n_tracks, 0), dtype=np.float32)
    if has_deep:
        for row_idx, t in enumerate(tracks):
            emb = t.get("deep_embedding")
            if emb is not None and len(emb) == max_emb_dim:
                emb_matrix[row_idx, :] = emb

    mert_matrix = np.zeros((n_tracks, max_mert_dim), dtype=np.float32) if has_mert else np.empty((n_tracks, 0), dtype=np.float32)
    if has_mert:
        for row_idx, t in enumerate(tracks):
            m_emb = t.get("mert_embedding")
            if m_emb is not None and len(m_emb) == max_mert_dim:
                mert_matrix[row_idx, :] = m_emb

    base_nodes: List[Dict[str, Any]] = []
    for t in tracks:
        sm = t["scalar_metrics"]
        base_nodes.append(
            {
                "id": t["id"],
                "file_path": t["file_path"],
                "title": t["title"] or t["file_name"],
                "artist": t["artist"] or "Unknown Artist",
                "album": t["album"] or "Unknown Album",
                "genre": t["genre"] or "Unknown",
                "year": t["year"],
                "format": t["format"] or "FLAC",
                "bitrate_kbps": t["bitrate_kbps"],
                "sample_rate": t["sample_rate"],
                "preset_analyzed": t["preset_analyzed"],
                "preset_level": t["preset_level"],
                "partial_hash": t.get("partial_hash", ""),
                "camelot_code": t.get("camelot_code", ""),
                "musical_key": t.get("musical_key", ""),
                "is_live": t.get("is_live", 0),
                "is_instrumental": t.get("is_instrumental", 0),
                "user_play_count": t.get("user_play_count", 0),
                "last_played_at": t.get("last_played_at"),
                "file_added_at": t.get("file_added_at"),
                "user_rating": round(float(t.get("user_rating") or 0.0), 2),
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "metrics": {
                    k: round(float(sm.get(k, 0.0) or 0.0), 4)
                    for k in visual_metrics
                },
            }
        )

    bundle = {
        "n_tracks": n_tracks,
        "n_feats": n_feats,
        "n_spatial_feats": n_spatial_feats,
        "ordered_metrics": ordered_metrics,
        "spatial_metrics": spatial_metrics,
        "visual_metrics": visual_metrics,
        "feature_matrix": feature_matrix,
        "spatial_feature_matrix": spatial_feature_matrix,
        "emb_matrix": emb_matrix,
        "mert_matrix": mert_matrix,
        "deep_tracks_count": deep_tracks_count,
        "mert_tracks_count": mert_tracks_count,
        "max_emb_dim": max_emb_dim,
        "max_mert_dim": max_mert_dim,
        "has_deep": has_deep,
        "has_mert": has_mert,
        "missing_deep_indices": missing_deep_indices,
        "missing_mert_indices": missing_mert_indices,
        "base_nodes": base_nodes,
    }

    # Persistir en disco para arranques instantáneos (Worker y Web API)
    try:
        import gzip, pickle
        raw_sig = repr(("v5_clean_acoustics_strict_dim", sig)).encode("utf-8")
        sig_hash = hashlib.sha256(raw_sig).hexdigest()[:16]
        bundle_disk_path = PROJECTION_CACHE_DIR / f"lib_bundle_{sig[0]}tr_{sig_hash}.pkl.gz"
        tmp_bundle_path = bundle_disk_path.with_suffix(".tmp.pkl.gz")
        with gzip.open(tmp_bundle_path, "wb", compresslevel=1) as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_bundle_path.replace(bundle_disk_path)
    except Exception:
        pass

    with _CACHE_LOCK:
        _LIBRARY_DATA_CACHE["signature"] = sig
        _LIBRARY_DATA_CACHE["data"] = bundle
        _SCALED_INPUT_CACHE.clear()
        _PCA_REDUCTION_CACHE.clear()
        _REAL_COORD_CACHE.clear()

    return sig, bundle


def _get_proj_input(
    sig: Tuple[int, str, int],
    lib: Dict[str, Any],
    algorithm: str,
    scaling: Literal["linear", "robust", "logarithmic"],
    feature_space: FeatureSpaceType = "ultra_hybrid",
) -> Tuple[np.ndarray, bool]:
    """Obtiene o calcula la matriz combinada y escalada (DSP / IA CLAP / MERT / Híbrido) con caché en memoria."""
    has_deep = lib.get("has_deep", False)
    has_mert = lib.get("has_mert", False)

    if algorithm == "manual":
        eff_space: str = "dsp_only"
    elif not has_mert and not has_deep:
        eff_space = "dsp_only"
    elif feature_space in ("ultra_hybrid", "hybrid"):
        eff_space = "ultra_hybrid"
    elif feature_space == "mert_only" and not has_mert:
        eff_space = "deep_only" if has_deep else "dsp_only"
    elif feature_space in ("clap_only", "deep_only") and not has_deep:
        eff_space = "mert_only" if has_mert else "dsp_only"
    else:
        eff_space = feature_space

    cache_key = (sig, scaling, eff_space)

    with _CACHE_LOCK:
        cached = _SCALED_INPUT_CACHE.get(cache_key)
        if cached is not None:
            return cached

    if algorithm == "manual":
        feature_matrix = lib["feature_matrix"]
        dsp_scaled = apply_mathematical_scaling(feature_matrix, mode=scaling)
        return (dsp_scaled, True)

    feature_matrix = lib.get("spatial_feature_matrix", lib["feature_matrix"])
    dsp_scaled = apply_mathematical_scaling(feature_matrix, mode=scaling)
    n_feats = lib.get("n_spatial_feats", lib["n_feats"])

    if eff_space == "dsp_only":
        result = (dsp_scaled, True)
    elif eff_space == "mert_only":
        max_mert_dim = lib["max_mert_dim"]
        mert_scaled = scale_neural_embedding(lib["mert_matrix"], mode=scaling)
        reps = int(np.ceil(max_mert_dim / max(1, n_feats)))
        for row_idx in lib["missing_mert_indices"]:
            mert_scaled[row_idx, :] = np.tile(dsp_scaled[row_idx, :], reps)[:max_mert_dim] * 0.25
        result = (mert_scaled, True)
    elif eff_space in ("deep_only", "clap_only"):
        max_emb_dim = lib["max_emb_dim"]
        emb_scaled = scale_neural_embedding(lib["emb_matrix"], mode=scaling)
        reps = int(np.ceil(max_emb_dim / max(1, n_feats)))
        for row_idx in lib["missing_deep_indices"]:
            emb_scaled[row_idx, :] = np.tile(dsp_scaled[row_idx, :], reps)[:max_emb_dim] * 0.25
        result = (emb_scaled, True)
    elif eff_space == "ultra_hybrid":
        dsp_block = dsp_scaled / np.sqrt(max(1.0, float(n_feats)))
        blocks = [dsp_block]
        if has_mert:
            max_mert_dim = lib["max_mert_dim"]
            mert_scaled = scale_neural_embedding(lib["mert_matrix"], mode=scaling)
            reps = int(np.ceil(max_mert_dim / max(1, n_feats)))
            for row_idx in lib["missing_mert_indices"]:
                mert_scaled[row_idx, :] = np.tile(dsp_scaled[row_idx, :], reps)[:max_mert_dim] * 0.25
            blocks.append(mert_scaled / np.sqrt(max(1.0, float(max_mert_dim))))
        if has_deep:
            max_emb_dim = lib["max_emb_dim"]
            emb_scaled = scale_neural_embedding(lib["emb_matrix"], mode=scaling)
            reps = int(np.ceil(max_emb_dim / max(1, n_feats)))
            for row_idx in lib["missing_deep_indices"]:
                emb_scaled[row_idx, :] = np.tile(dsp_scaled[row_idx, :], reps)[:max_emb_dim] * 0.25
            blocks.append(emb_scaled / np.sqrt(max(1.0, float(max_emb_dim))))
        proj_input = np.hstack(blocks).astype(np.float32)
        result = (proj_input, True)
    else:
        # Modo 'hybrid' por defecto: combina 50% DSP físico con 50% Embedding IA (CLAP 512D para vibe/géneros o MERT 1024D)
        dsp_block = dsp_scaled / np.sqrt(max(1.0, float(n_feats)))
        if has_deep:
            max_dim = lib["max_emb_dim"]
            ai_scaled = scale_neural_embedding(lib["emb_matrix"], mode=scaling)
            reps = int(np.ceil(max_dim / max(1, n_feats)))
            for row_idx in lib["missing_deep_indices"]:
                ai_scaled[row_idx, :] = np.tile(dsp_scaled[row_idx, :], reps)[:max_dim] * 0.25
        elif has_mert:
            max_dim = lib["max_mert_dim"]
            ai_scaled = scale_neural_embedding(lib["mert_matrix"], mode=scaling)
            reps = int(np.ceil(max_dim / max(1, n_feats)))
            for row_idx in lib["missing_mert_indices"]:
                ai_scaled[row_idx, :] = np.tile(dsp_scaled[row_idx, :], reps)[:max_dim] * 0.25
        else:
            max_dim = 1
            ai_scaled = np.zeros((lib["n_tracks"], 1), dtype=np.float32)

        ai_block = ai_scaled / np.sqrt(max(1.0, float(max_dim)))
        proj_input = np.hstack([dsp_block, ai_block]).astype(np.float32)
        result = (proj_input, True)

    with _CACHE_LOCK:
        if len(_SCALED_INPUT_CACHE) > 8:
            _SCALED_INPUT_CACHE.clear()
        _SCALED_INPUT_CACHE[cache_key] = result
    return result


def _schedule_background_prewarm(
    sig: Tuple[int, str, int],
    n_tracks: int,
    scaling: Literal["linear", "robust", "logarithmic"] = "robust",
    feature_space: FeatureSpaceType = "ultra_hybrid",
    perplexity: float = 30.0,
    n_neighbors: int = 25,
    min_dist: float = 0.1,
) -> None:
    """Pre-calcula en segundo plano y persiste en disco PCA, UMAP y t-SNE para que el cambio entre pestañas sea 0 ms."""
    global _PREWARM_ACTIVE, _PREWARM_CANCELLED
    with _CACHE_LOCK:
        if _PREWARM_ACTIVE or _PREWARM_CANCELLED:
            return
        _PREWARM_ACTIVE = True
        _PREWARM_CANCELLED = False

    def _worker() -> None:
        global _PREWARM_ACTIVE
        try:
            # Breve pausa para permitir que la interfaz web complete su carga inicial sin contención de CPU
            time.sleep(3.5)
            try:
                from services.analysis_manager import analysis_orchestrator

                if analysis_orchestrator.get_status().get("state") in ("SCANNING", "RUNNING"):
                    return
            except Exception:
                pass

            # Precalcular en orden de rapidez: PCA primero (~1s), luego UMAP (~30s), luego t-SNE
            for target_algo in ("pca", "umap", "tsne"):
                with _CACHE_LOCK:
                    if _PREWARM_CANCELLED or _LIBRARY_DATA_CACHE["signature"] != sig:
                        return

                eff_space = "dsp_only" if target_algo == "manual" else feature_space
                hyp_k = (
                    round(float(perplexity), 2) if target_algo == "tsne" else 0.0,
                    int(n_neighbors) if target_algo == "umap" else 0,
                    round(float(min_dist), 3) if target_algo == "umap" else 0.0,
                )
                k_3d = (sig, target_algo, 3, scaling, eff_space, (0, 0, 0), hyp_k)

                # Si ya está guardado en disco, no desperdiciar CPU
                if _load_from_disk_cache(k_3d) is not None:
                    continue

                compute_library_projection(
                    algorithm=target_algo,
                    dimensions=3,
                    scaling=scaling,
                    feature_space=feature_space,
                    perplexity=perplexity,
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    coords_only=True,
                    cached_count=n_tracks,
                    cached_is_demo=False,
                    _from_prewarm=True,
                )
        except Exception:
            pass
        finally:
            with _CACHE_LOCK:
                _PREWARM_ACTIVE = False

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


def _apply_lyrics_overlay_to_bundle(lib: Dict[str, Any]) -> None:
    """Superpone métricas y temas líricos sobre un bundle sin invalidar cachés acústicas."""
    overlay_sig = get_lyrics_overlay_signature()
    with _CACHE_LOCK:
        if lib.get("_lyrics_overlay_sig") == overlay_sig:
            return

    overlay_map = fetch_lyrics_overlay_map()
    with _CACHE_LOCK:
        if lib.get("_lyrics_overlay_sig") == overlay_sig:
            return
        base_nodes = lib["base_nodes"]
        n_tracks = len(base_nodes)
        ordered_metrics: List[str] = list(lib["ordered_metrics"])
        visual_metrics: List[str] = list(lib["visual_metrics"])
        feat_matrix: np.ndarray = lib["feature_matrix"]

        for lk in ("lyric_valence", "poetic_density"):
            if lk not in ordered_metrics:
                ordered_metrics.append(lk)
                feat_matrix = np.column_stack([feat_matrix, np.zeros(n_tracks, dtype=np.float64)])
            if lk not in visual_metrics:
                visual_metrics.append(lk)

        idx_val = ordered_metrics.index("lyric_valence")
        idx_poe = ordered_metrics.index("poetic_density")

        for row_i, node in enumerate(base_nodes):
            tid = int(node["id"])
            ov = overlay_map.get(tid)
            if ov:
                st = ov["lyrics_status"]
                mid = ov["lyric_macro_theme_id"]
                val = round(float(ov["lyric_valence"]), 4)
                poe = round(float(ov["poetic_density"]), 4)
            else:
                st = "instrumental" if int(node.get("is_instrumental") or 0) == 1 else "pending"
                mid = 0
                val = 0.0
                poe = 0.0
            node["lyrics_status"] = st
            node["lyric_macro_theme_id"] = mid
            node["metrics"]["lyric_valence"] = val
            node["metrics"]["poetic_density"] = poe
            feat_matrix[row_i, idx_val] = val
            feat_matrix[row_i, idx_poe] = poe

        lib["ordered_metrics"] = ordered_metrics
        lib["visual_metrics"] = visual_metrics
        lib["feature_matrix"] = feat_matrix
        lib["n_feats"] = len(ordered_metrics)
        lib["_lyrics_overlay_sig"] = overlay_sig


def _apply_lastfm_overlay_to_bundle(lib: Dict[str, Any]) -> None:
    """Superpone métricas de escucha Last.fm y estrellas Plex sobre un bundle sin invalidar cachés acústicas."""
    overlay_sig = get_lastfm_overlay_signature()
    with _CACHE_LOCK:
        if lib.get("_lastfm_overlay_sig") == overlay_sig:
            return

    overlay_map = fetch_lastfm_overlay_map()
    with _CACHE_LOCK:
        if lib.get("_lastfm_overlay_sig") == overlay_sig:
            return
        base_nodes = lib["base_nodes"]
        n_tracks = len(base_nodes)
        ordered_metrics: List[str] = list(lib["ordered_metrics"])
        visual_metrics: List[str] = list(lib["visual_metrics"])
        feat_matrix: np.ndarray = lib["feature_matrix"]

        if "user_play_count" not in ordered_metrics:
            ordered_metrics.append("user_play_count")
            feat_matrix = np.column_stack([feat_matrix, np.zeros(n_tracks, dtype=np.float64)])
        if "user_play_count" not in visual_metrics:
            visual_metrics.append("user_play_count")

        if "user_rating" not in ordered_metrics:
            ordered_metrics.append("user_rating")
            feat_matrix = np.column_stack([feat_matrix, np.zeros(n_tracks, dtype=np.float64)])
        if "user_rating" not in visual_metrics:
            visual_metrics.append("user_rating")

        idx_play = ordered_metrics.index("user_play_count")
        idx_rating = ordered_metrics.index("user_rating")

        for row_i, node in enumerate(base_nodes):
            tid = int(node["id"])
            ov = overlay_map.get(tid)
            if ov:
                play_cnt = int(ov["user_play_count"])
                rating_val = round(float(ov.get("user_rating") or 0.0), 2)
                last_at = ov["last_played_at"]
                added_at = ov.get("file_added_at")
            else:
                play_cnt = 0
                rating_val = 0.0
                last_at = None
                added_at = node.get("file_added_at")
            node.pop("is_loved", None)
            node["user_play_count"] = play_cnt
            node["user_rating"] = rating_val
            node["last_played_at"] = last_at
            node["file_added_at"] = added_at
            node["metrics"]["user_play_count"] = float(play_cnt)
            node["metrics"]["user_rating"] = float(rating_val)
            feat_matrix[row_i, idx_play] = float(play_cnt)
            feat_matrix[row_i, idx_rating] = float(rating_val)

        lib["ordered_metrics"] = ordered_metrics
        lib["visual_metrics"] = visual_metrics
        lib["feature_matrix"] = feat_matrix
        lib["n_feats"] = len(ordered_metrics)
        lib["_lastfm_overlay_sig"] = overlay_sig


def _apply_genre_taxonomy_overlay_to_bundle(lib: Dict[str, Any]) -> None:
    """Superpone la taxonomía jerárquica de géneros (macro_genre + subgéneros limpios) sin invalidar cachés acústicas."""
    overlay_sig = get_genre_taxonomy_overlay_signature()
    with _CACHE_LOCK:
        if lib.get("_genre_taxonomy_overlay_sig") == overlay_sig:
            return

    overlay_map = fetch_genre_taxonomy_overlay_map()
    with _CACHE_LOCK:
        if lib.get("_genre_taxonomy_overlay_sig") == overlay_sig:
            return
        base_nodes = lib["base_nodes"]
        for node in base_nodes:
            tid = int(node["id"])
            ov = overlay_map.get(tid)
            if ov:
                node["macro_genre_id"] = int(ov["macro_genre_id"])
                node["macro_genre"] = str(ov["macro_genre"])
                node["clean_subgenres"] = list(ov["clean_subgenres"])
            else:
                node["macro_genre_id"] = 0
                node["macro_genre"] = ""
                node["clean_subgenres"] = []
        lib["_genre_taxonomy_overlay_sig"] = overlay_sig


def compute_library_projection(
    algorithm: str = "tsne",
    dimensions: int = 3,
    scaling: Literal["linear", "robust", "logarithmic"] = "robust",
    feature_space: FeatureSpaceType = "ultra_hybrid",
    axis_x: str = "bpm",
    axis_y: str = "spectral_centroid_mean",
    axis_z: str = "lufs_integrated_approx",
    perplexity: float = 30.0,
    n_neighbors: int = 25,
    min_dist: float = 0.1,
    use_demo_if_empty: bool = True,
    demo_count: int = 30000,
    coords_only: bool = False,
    cached_count: Optional[int] = None,
    cached_is_demo: Optional[bool] = None,
    force_refresh: bool = False,
    allow_compute: bool = False,
    _from_prewarm: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Calcula la proyección 2D o 3D sobre las pistas reales analizadas en SQLite.
    Soporta 3 modos de espacio de características:
    - 'hybrid': Balanceo matemático 50% Métricas Físicas DSP + 50% Embedding Neuronal LAION-CLAP (512D).
    - 'deep_only': 100% Espacio Latente Semántico-Musical IA (LAION-CLAP 512D).
    - 'dsp_only': 100% Descriptores Acústicos / Espectrales clásicos.
    """
    if cancel_check and cancel_check():
        raise InterruptedError("Procesamiento cancelado por el usuario.")
    sig, lib = _get_or_load_library_data(
        force_refresh=force_refresh,
        cached_count=cached_count if cached_is_demo is False else None,
    )
    if lib is not None:
        _apply_lyrics_overlay_to_bundle(lib)
        _apply_lastfm_overlay_to_bundle(lib)
        _apply_genre_taxonomy_overlay_to_bundle(lib)
    if lib is None:
        if use_demo_if_empty:
            can_demo_coords_only = bool(
                coords_only and not force_refresh and cached_is_demo is True and cached_count == demo_count
            )
            return _generate_synthetic_30k_galaxy(
                count=demo_count,
                algorithm=algorithm,
                dimensions=dimensions,
                scaling=scaling,
                feature_space=feature_space,
                axis_x=axis_x,
                axis_y=axis_y,
                axis_z=axis_z,
                coords_only=can_demo_coords_only,
            )
        return {
            "is_demo_data": False,
            "total_points": 0,
            "algorithm": algorithm,
            "dimensions": dimensions,
            "scaling": scaling,
            "feature_space": feature_space,
            "deep_tracks_count": 0,
            "embedding_dim": 0,
            "available_metrics": CORE_VISUAL_METRICS,
            "nodes": [],
            "coords": None,
        }

    ordered_metrics = lib["ordered_metrics"]
    visual_metrics = lib["visual_metrics"]
    n_tracks = lib["n_tracks"]
    n_feats = lib["n_feats"]

    def _find_metric_index(metric_key: str, fallback_idx: int) -> int:
        if metric_key in ordered_metrics:
            return ordered_metrics.index(metric_key)
        if f"{metric_key}_mean" in ordered_metrics:
            return ordered_metrics.index(f"{metric_key}_mean")
        for idx, k in enumerate(ordered_metrics):
            if k.startswith(f"{metric_key}_"):
                return idx
        return min(fallback_idx, n_feats - 1)

    ix = _find_metric_index(axis_x, 0)
    iy = _find_metric_index(axis_y, 1)
    iz = _find_metric_index(axis_z, 2)

    eff_space = "dsp_only" if (algorithm == "manual" or (not lib.get("has_deep") and not lib.get("has_mert"))) else feature_space
    axis_key = (ix, iy, iz) if algorithm == "manual" else (0, 0, 0)
    uses_lyric_axis = algorithm == "manual" and any(
        ax in ("lyric_valence", "poetic_density") for ax in (axis_x, axis_y, axis_z)
    )
    uses_lastfm_axis = algorithm == "manual" and any(
        ax in ("user_play_count", "user_rating") for ax in (axis_x, axis_y, axis_z)
    )
    hyper_key: Tuple[Any, ...] = (
        round(float(perplexity), 2) if algorithm == "tsne" else 0.0,
        int(n_neighbors) if algorithm == "umap" else 0,
        round(float(min_dist), 3) if algorithm == "umap" else 0.0,
    )
    if uses_lyric_axis:
        hyper_key = hyper_key + (lib.get("_lyrics_overlay_sig"),)
    if uses_lastfm_axis:
        hyper_key = hyper_key + (lib.get("_lastfm_overlay_sig"),)
    key_3d = (sig, algorithm, 3, scaling, eff_space, axis_key, hyper_key)
    key_2d = (sig, algorithm, 2, scaling, eff_space, axis_key, hyper_key)
    coord_cache_key = key_2d if dimensions == 2 else key_3d

    coords_rounded: Optional[np.ndarray] = None
    if not force_refresh:
        with _CACHE_LOCK:
            coords_rounded = _REAL_COORD_CACHE.get(coord_cache_key)
            if coords_rounded is None and dimensions == 2:
                cached_3d = _REAL_COORD_CACHE.get(key_3d)
                if cached_3d is not None:
                    coords_rounded = cached_3d.copy()
                    coords_rounded[:, 2] = 0.0
                    _REAL_COORD_CACHE[key_2d] = coords_rounded

        # Si no está en RAM, consultar la caché persistente en disco
        if coords_rounded is None:
            disk_coords = _load_from_disk_cache(coord_cache_key)
            if disk_coords is None and dimensions == 2:
                disk_3d = _load_from_disk_cache(key_3d)
                if disk_3d is not None:
                    disk_coords = disk_3d.copy()
                    disk_coords[:, 2] = 0.0
                    _save_to_disk_cache(key_2d, disk_coords)
            if disk_coords is not None:
                with _CACHE_LOCK:
                    _REAL_COORD_CACHE[coord_cache_key] = disk_coords
                coords_rounded = disk_coords

    if coords_rounded is None:
        # Si no está precalculado y no se autoriza cómputo al vuelo (modo visualizador puro sin esperas)
        if not allow_compute and not _from_prewarm and algorithm != "manual":
            return {
                "is_demo_data": False,
                "not_precomputed": True,
                "total_points": n_tracks,
                "algorithm": algorithm,
                "dimensions": dimensions,
                "scaling": scaling,
                "feature_space": eff_space,
                "deep_tracks_count": lib.get("deep_tracks_count", 0),
                "embedding_dim": lib.get("deep_dim", 0),
                "available_metrics": visual_metrics,
                "nodes": [],
                "coords": None,
            }

        with _COMPUTE_LOCK:
            key_lock = _KEY_LOCKS.setdefault(coord_cache_key, threading.Lock())
            if len(_KEY_LOCKS) > 128:
                _KEY_LOCKS.clear()
                key_lock = _KEY_LOCKS.setdefault(coord_cache_key, threading.Lock())

        with key_lock:
            if not force_refresh:
                with _CACHE_LOCK:
                    coords_rounded = _REAL_COORD_CACHE.get(coord_cache_key)
                if coords_rounded is None:
                    coords_rounded = _load_from_disk_cache(coord_cache_key)
                    if coords_rounded is not None:
                        with _CACHE_LOCK:
                            _REAL_COORD_CACHE[coord_cache_key] = coords_rounded

            if coords_rounded is None:
                if cancel_check and cancel_check():
                    raise InterruptedError("Procesamiento cancelado por el usuario.")
                proj_input, already_scaled = _get_proj_input(sig, lib, algorithm, scaling, feature_space)
                pca_cache_key = ("real_pca", sig, scaling, eff_space)
                # Calculamos siempre el espacio 3D base y derivamos el plano 2D (Z=0) al instante
                coords_raw = _compute_coordinates(
                    feature_matrix=proj_input,
                    algorithm=algorithm,
                    dimensions=3,
                    scaling=scaling,
                    perplexity=perplexity,
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    manual_indices=(ix, iy, iz),
                    already_scaled=already_scaled,
                    pca_cache_key=pca_cache_key,
                )
                if cancel_check and cancel_check():
                    raise InterruptedError("Procesamiento cancelado por el usuario.")
                coords_3d_rounded = np.round(coords_raw.astype(np.float64), 4)
                coords_2d_rounded = coords_3d_rounded.copy()
                coords_2d_rounded[:, 2] = 0.0
                with _CACHE_LOCK:
                    if len(_REAL_COORD_CACHE) > 64:
                        _REAL_COORD_CACHE.clear()
                    _REAL_COORD_CACHE[key_3d] = coords_3d_rounded
                    _REAL_COORD_CACHE[key_2d] = coords_2d_rounded
                    coords_rounded = coords_2d_rounded if dimensions == 2 else coords_3d_rounded

                # Guardar de forma persistente en disco para arranques y cambios instantáneos (0 ms)
                _save_to_disk_cache(key_3d, coords_3d_rounded)
                _save_to_disk_cache(key_2d, coords_2d_rounded)

    if not _from_prewarm:
        _schedule_background_prewarm(
            sig=sig,
            n_tracks=n_tracks,
            scaling=scaling,
            feature_space=feature_space,
            perplexity=perplexity,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
        )

    reported_deep_count = lib["mert_tracks_count"] if eff_space == "mert_only" else lib["deep_tracks_count"]
    reported_emb_dim = lib["max_mert_dim"] if eff_space == "mert_only" else lib["max_emb_dim"]

    if coords_only:
        return {
            "is_demo_data": False,
            "total_points": n_tracks,
            "algorithm": algorithm,
            "dimensions": dimensions,
            "scaling": scaling,
            "feature_space": feature_space,
            "deep_tracks_count": reported_deep_count,
            "embedding_dim": reported_emb_dim,
            "available_metrics": visual_metrics,
            "nodes": [],
            "coords": coords_rounded,
        }

    base_nodes = lib["base_nodes"]
    nodes = [
        {
            **node,
            "x": float(coords_rounded[idx, 0]),
            "y": float(coords_rounded[idx, 1]),
            "z": float(coords_rounded[idx, 2]),
        }
        for idx, node in enumerate(base_nodes)
    ]

    return {
        "is_demo_data": False,
        "total_points": n_tracks,
        "algorithm": algorithm,
        "dimensions": dimensions,
        "scaling": scaling,
        "feature_space": feature_space,
        "deep_tracks_count": reported_deep_count,
        "embedding_dim": reported_emb_dim,
        "available_metrics": visual_metrics,
        "nodes": nodes,
        "coords": None,
    }


def compute_acoustic_similarity(
    track_id: int,
    feature_space: FeatureSpaceType = "ultra_hybrid",
    scaling: Literal["linear", "robust", "logarithmic"] = "robust",
    is_demo: bool = False,
    demo_count: int = 30000,
) -> Dict[str, Any]:
    """
    Calcula la Similitud Acústica Absoluta (SAA) multidimensional completa (DSP y/o CLAP 512D)
    entre una pista seleccionada y todas las pistas de la biblioteca.
    Devuelve:
    - Las 5 pistas acústicamente más cercanas (gemelos sónicos)
    - Las 5 pistas acústicamente más lejanas (antónimos sónicos)
    - Vector normalizado [0.0, 1.0] de distancias para todas las pistas en orden de nodos.
    """
    sig, lib = _get_or_load_library_data()
    use_demo = is_demo or lib is None

    if use_demo:
        base = _get_or_create_demo_base(demo_count)
        base_nodes = base["base_nodes"]
        feat_matrix = base["feat_stack"]
        scaled_matrix = apply_mathematical_scaling(feat_matrix, mode=scaling)
        n_tracks = len(base_nodes)
    else:
        proj_input, _ = _get_proj_input(sig, lib, algorithm="pca", scaling=scaling, feature_space=feature_space)
        scaled_matrix = proj_input
        base_nodes = lib["base_nodes"]
        n_tracks = lib["n_tracks"]

    if n_tracks == 0:
        return {
            "track_id": track_id,
            "total_tracks": 0,
            "feature_space": feature_space,
            "scaling": scaling,
            "closest": [],
            "furthest": [],
            "distances": [],
        }

    # Buscar el índice del nodo objetivo
    target_idx = -1
    for i, node in enumerate(base_nodes):
        if node["id"] == track_id:
            target_idx = i
            break
    if target_idx == -1:
        target_idx = 0

    target_vec = scaled_matrix[target_idx]
    diff = scaled_matrix - target_vec
    raw_dists = np.linalg.norm(diff, axis=1)

    min_d = float(np.min(raw_dists))
    max_d = float(np.max(raw_dists))
    span = max_d - min_d if (max_d - min_d) > 1e-8 else 1.0
    norm_dists = (raw_dists - min_d) / span

    # Top 5 más cercanas (excluyendo el nodo objetivo)
    dists_for_closest = raw_dists.copy()
    dists_for_closest[target_idx] = np.inf
    closest_k = min(5, n_tracks - 1 if n_tracks > 1 else 1)
    if closest_k > 0:
        closest_indices = np.argsort(dists_for_closest)[:closest_k]
    else:
        closest_indices = np.array([], dtype=int)

    # Top 5 más lejanas (excluyendo el nodo objetivo)
    dists_for_furthest = raw_dists.copy()
    dists_for_furthest[target_idx] = -np.inf
    furthest_k = min(5, n_tracks - 1 if n_tracks > 1 else 1)
    if furthest_k > 0:
        furthest_indices = np.argsort(dists_for_furthest)[-furthest_k:][::-1]
    else:
        furthest_indices = np.array([], dtype=int)

    def _build_neighbor_dict(idx: int) -> Dict[str, Any]:
        node = base_nodes[idx]
        sim_pct = float(np.clip((1.0 - norm_dists[idx]) * 100.0, 0.0, 100.0))
        return {
            "id": node["id"],
            "title": node["title"],
            "artist": node["artist"],
            "album": node["album"],
            "genre": node["genre"],
            "format": node["format"],
            "distance": round(float(raw_dists[idx]), 4),
            "similarity_pct": round(sim_pct, 1),
            "x": float(node.get("x", 0.0)),
            "y": float(node.get("y", 0.0)),
            "z": float(node.get("z", 0.0)),
        }

    closest = [_build_neighbor_dict(int(i)) for i in closest_indices]
    furthest = [_build_neighbor_dict(int(i)) for i in furthest_indices]
    distances = np.round(norm_dists.astype(np.float64), 3).tolist()

    return {
        "track_id": track_id,
        "total_tracks": n_tracks,
        "feature_space": feature_space,
        "scaling": scaling,
        "closest": closest,
        "furthest": furthest,
        "distances": distances,
    }
