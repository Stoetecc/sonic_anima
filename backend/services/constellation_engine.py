"""Motor de Detección No Supervisada de Constelaciones Sonoras (ROADMAP-002).

Incluye:
1. Agrupamiento dual seleccionable:
   - HDBSCAN (cúmulos de densidad natural + detección de polvo estelar)
   - MiniBatchKMeans (partición completa en K constelaciones)
2. Espacio matemático seleccionable:
   - 'spatial_3d': sobre las coordenadas 3D/2D de la proyección activa (envolventes limpias sin solapamiento visual)
   - 'latent_nd': sobre reducción intermedia 16D del espacio latente (constelaciones invariantes entre PCA/UMAP/t-SNE)
3. Geometría astronómica 3D/2D por constelación:
   - Casco convexo (ConvexHull) podado al núcleo denso (percentil 85 por defecto) para evitar deformación por outliers
   - Esqueleto estelar interno (Árbol Generador Mínimo / MST sobre medoides representativos)
   - Centroide 3D robusto y radio de encuadre para vuelo de cámara
4. Bautizado automático híbrido:
   - Zero-Shot LAION-CLAP en texto + Centroides Prototipo 512D centrados
   - Moda de género ID3/Vorbis y artistas principales del cúmulo
   - Perfil acústico DSP (BPM mediano, centroide espectral, sonoridad LUFS y ratio armónico)
"""

from collections import Counter, OrderedDict
import concurrent.futures
import gzip
import hashlib
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

logger = logging.getLogger("sonic_anima.constellations")

from models import FeatureSpaceType

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import HDBSCAN, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors

from config import PROJECTION_CACHE_DIR
from services.dsp_extractor import _CLAP_LOCK, _CLAP_STATE, ensure_clap_model_loaded
from services.projection_engine import (
    _fast_pca,
    _get_or_create_demo_base,
    _get_or_load_library_data,
    _get_proj_input,
    compute_library_projection,
)

# Paleta astronómica de 24 colores de alto contraste para fondo oscuro (#070a12)
CONSTELLATION_PALETTE: List[str] = [
    "#38bdf8",  # Cyan neón
    "#f43f5e",  # Rosa/Rojo estelar
    "#10b981",  # Esmeralda brillante
    "#f59e0b",  # Ámbar solar
    "#a855f7",  # Violeta pulsar
    "#ec4899",  # Magenta cósmico
    "#06b6d4",  # Turquesa profundo
    "#84cc16",  # Lima ácido
    "#f97316",  # Naranja supernova
    "#6366f1",  # Índigo eléctrico
    "#14b8a6",  # Verde azulado
    "#eab308",  # Dorado estelar
    "#d946ef",  # Fucsia neón
    "#3b82f6",  # Azul real
    "#22c55e",  # Verde neón
    "#ef4444",  # Rojo carmesí
    "#8b5cf6",  # Púrpura brillante
    "#0ea5e9",  # Azul celeste
    "#f472b6",  # Rosa coral
    "#4ade80",  # Menta luminoso
    "#fb923c",  # Mandarina
    "#c084fc",  # Lavanda brillante
    "#2dd4bf",  # Aguamarina
    "#facc15",  # Amarillo eléctrico
]

# Vocabulario curado para Zero-Shot LAION-CLAP Text-to-Audio (Prompt en inglés -> Etiqueta corta)
CLAP_CONSTELLATION_VOCAB: List[Tuple[str, str]] = [
    ("aggressive thrash metal and heavy metal song with fast distorted guitar riffs", "Thrash / Heavy Metal"),
    ("melodic power metal and symphonic metal with epic orchestral arrangement", "Symphonic / Power Metal"),
    ("extreme death metal and black metal with harsh growls and fast blast beats", "Extreme / Death Metal"),
    ("progressive metal and complex technical rock with odd time signatures", "Progressive Metal"),
    ("alternative metal, nu metal and modern heavy groove rock", "Alternative / Nu Metal"),
    ("doom metal, sludge and slow heavy distorted guitars", "Doom / Sludge Metal"),
    ("metalcore and post-hardcore with breakdowns and melodic choruses", "Modern Metalcore / Djent"),
    ("classic hard rock and arena rock with electric guitar solos", "Classic / Hard Rock"),
    ("indie rock, alternative rock and post-punk band with guitars", "Indie / Alternative Rock"),
    ("energetic punk rock, pop punk and garage rock song", "Punk / Garage Rock"),
    ("grunge rock and 90s alternative distorted guitar song", "Grunge / Alt-Rock"),
    ("post-rock, shoegaze and atmospheric instrumental guitar music", "Post-Rock / Shoegaze"),
    ("psychedelic rock and progressive classic rock", "Psychedelic / Chill Rock"),
    ("90s boom bap underground hip hop with classic drum breaks and rap vocals", "Boom Bap Hip-Hop"),
    ("modern trap hip hop beat with heavy 808 sub bass and hi-hat rolls", "Trap / Urban Hip-Hop"),
    ("melodic rap, conscious hip hop and urban rhythm with vocals", "Melodic Rap / Hip-Hop"),
    ("hardcore hip hop and aggressive rap beat", "Hardcore Rap / Hip-Hop"),
    ("lo-fi hip hop chill beat with dusty vinyl Rhodes piano", "Lo-Fi / Chill Hop"),
    ("dark synthwave, retrowave and 80s analog synthesizer electronic music", "Dark Synthwave / Retro"),
    ("driving peak-time techno, industrial rave and acid electronic music", "Peak-Time Techno"),
    ("deep house, melodic house and groovy club electronic music", "Deep / Melodic House"),
    ("high energy drum and bass, neurofunk and fast breakbeat electronic", "Drum & Bass / Breakbeat"),
    ("electro, big beat, dubstep and heavy bass synthesizer music", "Electro / Heavy Bass"),
    ("trance and progressive electronic dance music with euphoric synths", "Trance / Progressive EDM"),
    ("idm, glitch and experimental electronica with complex beats", "Ambient / IDM & Downtempo"),
    ("upbeat dance pop, synth-pop and catchy commercial pop song", "Dance / Synth-Pop"),
    ("modern pop ballad and mainstream vocal pop music", "Vocal / Modern Pop"),
    ("epic cinematic orchestral soundtrack and dramatic film score", "Cinematic / Orchestral OST"),
    ("video game soundtrack, action adventure score and retro synth music", "Video Game Soundtrack"),
    ("dark ambient, drone and atmospheric electronic soundscape without drums", "Ambient / Atmospheric"),
    ("acoustic folk song with fingerstyle guitar and warm intimate vocals", "Acoustic / Indie Folk"),
    ("country, americana and acoustic roots music", "Americana / Country Folk"),
    ("smooth contemporary R&B, neo-soul and sensual vocal groove", "R&B / Neo-Soul"),
    ("funk, disco and groovy bassline dance music", "Funk / Disco Groove"),
    ("jazz instrumental with saxophone, trumpet, upright bass and piano", "Contemporary Jazz"),
    ("blues guitar and soulful rhythm and blues song", "Blues / Soul Rock"),
    ("latin urban music, reggaeton, salsa and tropical percussion rhythm", "Latin / Urban Groove"),
    ("flamenco, spanish guitar and mediterranean acoustic music", "Spanish / Acoustic Guitar"),
    ("japanese rock, anime opening soundtrack, j-pop and asian pop music", "Anime / J-Rock & J-Pop"),
    ("classical music, string orchestra and solo piano composition", "Classical / Chamber"),
]

_CONSTELLATION_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_CONSTELLATION_LOCK = threading.Lock()
_CLAP_TEXT_MEM_CACHE: Optional[Tuple[np.ndarray, List[str]]] = None
_NORMALIZED_EMB_CACHE: Dict[Any, np.ndarray] = {}
_LATENT_LABELS_CACHE_MAX = 64
_LATENT_LABELS_CACHE: "OrderedDict[Tuple[Any, ...], np.ndarray]" = OrderedDict()


class _PreindexedLibraryMetadata:
    """Estructuras contiguas en NumPy para eliminar millones de lookups en dicts de Python por segundo."""
    def __init__(self, base_nodes: List[Dict[str, Any]]) -> None:
        n = len(base_nodes)
        self.bpm_arr = np.empty(n, dtype=np.float32)
        self.centroid_arr = np.empty(n, dtype=np.float32)
        self.lufs_arr = np.empty(n, dtype=np.float32)
        self.harm_arr = np.empty(n, dtype=np.float32)
        self.perc_arr = np.empty(n, dtype=np.float32)
        self.tonal_arr = np.empty(n, dtype=np.float32)
        self.dyn_arr = np.empty(n, dtype=np.float32)
        self.onset_dens_arr = np.empty(n, dtype=np.float32)
        self.genres_list: List[str] = []
        self.artists_list: List[str] = []
        for i, node in enumerate(base_nodes):
            m = node.get("metrics") or {}
            self.bpm_arr[i] = float(m.get("bpm") or 0.0)
            self.centroid_arr[i] = float(m.get("spectral_centroid_mean") or 0.0)
            self.lufs_arr[i] = float(m.get("lufs_integrated_approx") if "lufs_integrated_approx" in m else -14.0)
            self.harm_arr[i] = float(m.get("harmonic_ratio") if "harmonic_ratio" in m else 0.5)
            self.perc_arr[i] = float(m.get("percussive_ratio") if "percussive_ratio" in m else 0.5)
            self.tonal_arr[i] = float(m.get("tonal_strength") if "tonal_strength" in m else 1.0)
            self.dyn_arr[i] = float(m.get("dynamic_range_db") if "dynamic_range_db" in m else 10.0)
            self.onset_dens_arr[i] = float(m.get("onset_density_per_sec") if "onset_density_per_sec" in m else 2.0)
            clean_subs = node.get("clean_subgenres") or []
            clean_sub_label = str(clean_subs[0]).strip() if isinstance(clean_subs, list) and clean_subs else ""
            raw_g = str(node.get("genre") or "").strip()
            macro_g = str(node.get("macro_genre") or "").strip()
            eff_g = clean_sub_label or (raw_g if raw_g.lower() not in ("", "unknown", "other", "none", "general", "music", "varios", "various") else macro_g) or raw_g
            self.genres_list.append(eff_g)
            self.artists_list.append(str(node.get("artist") or "").strip())


_PREINDEXED_METADATA_CACHE: Dict[Any, _PreindexedLibraryMetadata] = {}


def _get_or_create_preindexed_meta(lib_sig_key: Any, base_nodes: List[Dict[str, Any]]) -> _PreindexedLibraryMetadata:
    with _CONSTELLATION_LOCK:
        cached = _PREINDEXED_METADATA_CACHE.get(lib_sig_key)
        if cached is not None and len(cached.genres_list) == len(base_nodes):
            return cached
    meta = _PreindexedLibraryMetadata(base_nodes)
    with _CONSTELLATION_LOCK:
        if len(_PREINDEXED_METADATA_CACHE) > 16:
            _PREINDEXED_METADATA_CACHE.clear()
        _PREINDEXED_METADATA_CACHE[lib_sig_key] = meta
    return meta


def _get_constellation_disk_cache_path(cache_key: Tuple[Any, ...]) -> Path:
    PROJECTION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw_key = repr(cache_key).encode("utf-8")
    key_hash = hashlib.sha256(raw_key).hexdigest()[:16]
    try:
        sig_cnt = cache_key[0][0]
        space = cache_key[1]
        method = cache_key[2]
        prefix = f"constel_v2_{space}_{method}_{sig_cnt}tr_"
    except Exception:
        prefix = "constel_v2_"
    return PROJECTION_CACHE_DIR / f"{prefix}{key_hash}.json.gz"


def _load_constellation_from_disk(cache_key: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
    try:
        path = _get_constellation_disk_cache_path(cache_key)
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "clusters" in data:
                return data
    except Exception:
        pass
    return None


def _save_constellation_to_disk(cache_key: Tuple[Any, ...], data: Dict[str, Any]) -> None:
    try:
        path = _get_constellation_disk_cache_path(cache_key)
        tmp_path = path.with_suffix(".tmp.json.gz")
        raw_bytes = json.dumps(data, separators=(",", ":")).encode("utf-8")
        compressed = gzip.compress(raw_bytes, compresslevel=1)
        tmp_path.write_bytes(compressed)
        tmp_path.replace(path)
    except Exception:
        pass


def get_standard_constellation_cache_key(
    sig: Any,
    algorithm: str,
    scaling: str,
    feature_space: str,
    dimensions: int = 3,
) -> Tuple[Any, ...]:
    spatial_key = (
        algorithm,
        dimensions,
        scaling,
        feature_space,
        "bpm",
        "spectral_centroid_mean",
        "lufs_integrated_approx",
    )
    return (
        sig,
        "spatial_3d",
        "hdbscan",
        35,
        False,
        85.0,
        spatial_key,
    )


_DIR_FILENAMES_CACHE: Tuple[float, set] = (0.0, set())


def get_projection_cache_filenames(max_age_sec: float = 20.0) -> set:
    """Devuelve el conjunto de nombres de archivo en PROJECTION_CACHE_DIR usando un único os.scandir (<2ms)."""
    global _DIR_FILENAMES_CACHE
    import os

    now = time.time()
    if (now - _DIR_FILENAMES_CACHE[0]) < max_age_sec and _DIR_FILENAMES_CACHE[1]:
        return _DIR_FILENAMES_CACHE[1]
    try:
        PROJECTION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with os.scandir(PROJECTION_CACHE_DIR) as it:
            names = {entry.name for entry in it}
        _DIR_FILENAMES_CACHE = (now, names)
        return names
    except Exception:
        return _DIR_FILENAMES_CACHE[1]


def prune_obsolete_projection_cache(current_track_count: Optional[int] = None) -> int:
    """
    Elimina archivos de caché obsoletos de barridos y constelaciones de firmas anteriores.
    Evita la degradación del sistema de archivos NTFS provocada por acumulación de decenas de miles de archivos.
    """
    global _DIR_FILENAMES_CACHE
    import os
    import re
    if current_track_count is None:
        try:
            from database import get_completed_library_signature
            sig = get_completed_library_signature()
            current_track_count = sig[0]
        except Exception:
            return 0

    if not current_track_count or current_track_count <= 0:
        return 0

    if not PROJECTION_CACHE_DIR.exists():
        return 0

    removed = 0
    pattern = re.compile(r"_(\d+)tr_")

    try:
        with os.scandir(PROJECTION_CACHE_DIR) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                m = pattern.search(entry.name)
                if m:
                    file_cnt = int(m.group(1))
                    if file_cnt != current_track_count:
                        try:
                            os.unlink(entry.path)
                            removed += 1
                        except Exception:
                            pass
        if removed > 0:
            _DIR_FILENAMES_CACHE = (0.0, set())
            logger.info("Limpieza de caché: eliminados %d archivos obsoletos en .projection_cache", removed)
    except Exception as exc:
        logger.warning("Error durante la limpieza de .projection_cache: %s", exc)

    return removed


def is_standard_constellation_cached(
    sig: Any,
    algorithm: str,
    scaling: str,
    feature_space: str,
    dimensions: int = 3,
) -> bool:
    key = get_standard_constellation_cache_key(sig, algorithm, scaling, feature_space, dimensions)
    with _CONSTELLATION_LOCK:
        if key in _CONSTELLATION_CACHE:
            return True
    path = _get_constellation_disk_cache_path(key)
    return path.name in get_projection_cache_filenames()


def _get_clap_text_vocab_embeddings() -> Optional[Tuple[np.ndarray, List[str]]]:
    """
    Obtiene o calcula (una sola vez, persistiendo en disco) la matriz (N_prompts, 512)
    de embeddings de texto centrados y L2-normalizados con LAION-CLAP.
    """
    global _CLAP_TEXT_MEM_CACHE
    if _CLAP_TEXT_MEM_CACHE is not None:
        return _CLAP_TEXT_MEM_CACHE

    PROJECTION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vocab_cache_path = PROJECTION_CACHE_DIR / "clap_text_vocab_v2.npz"
    prompts = [item[0] for item in CLAP_CONSTELLATION_VOCAB]
    labels = [item[1] for item in CLAP_CONSTELLATION_VOCAB]

    if vocab_cache_path.exists():
        try:
            data = np.load(vocab_cache_path, allow_pickle=False)
            emb_mat = data["embeddings"].astype(np.float32)
            if emb_mat.shape[0] == len(labels) and emb_mat.shape[1] > 0:
                _CLAP_TEXT_MEM_CACHE = (emb_mat, labels)
                return _CLAP_TEXT_MEM_CACHE
        except Exception:
            pass

    status = ensure_clap_model_loaded()
    if not status["loaded"] or _CLAP_STATE["model"] is None or _CLAP_STATE["processor"] is None:
        return None

    try:
        import torch

        processor = _CLAP_STATE["processor"]
        model = _CLAP_STATE["model"]

        with _CLAP_LOCK, torch.inference_mode():
            device = next(model.parameters()).device
            inputs = processor(text=prompts, return_tensors="pt", padding=True)
            inputs_dev = {k: v.to(device) for k, v in inputs.items()}
            raw_text_out = model.get_text_features(**inputs_dev)
            if hasattr(raw_text_out, "pooler_output") and raw_text_out.pooler_output is not None:
                raw_text_out = raw_text_out.pooler_output
            elif isinstance(raw_text_out, (tuple, list)) and len(raw_text_out) > 0:
                raw_text_out = raw_text_out[0]
            text_features = raw_text_out.float().cpu().numpy()

        # Eliminar el sesgo anisotrópico común del codificador RoBERTa/CLAP centrando y estandarizando
        tf_centered = (text_features - np.mean(text_features, axis=0, keepdims=True)) / (
            np.std(text_features, axis=0, keepdims=True) + 1e-6
        )
        norms = np.linalg.norm(tf_centered, axis=1, keepdims=True) + 1e-8
        norm_feats = (tf_centered / norms).astype(np.float32)

        try:
            np.savez_compressed(vocab_cache_path, embeddings=norm_feats)
        except Exception:
            pass

        _CLAP_TEXT_MEM_CACHE = (norm_feats, labels)
        return _CLAP_TEXT_MEM_CACHE
    except Exception:
        return None


def _compute_cluster_hull_and_mst(
    cluster_coords_3d: np.ndarray,
    dimensions: int,
    core_percentile: float = 85.0,
) -> Tuple[List[float], float, List[float], List[float], List[float]]:
    """
    Calcula para un cúmulo de puntos:
    - centroid: [x, y, z] robusto
    - bounding_radius: radio al percentil 90 para encuadre de cámara
    - hull_positions: triángulos orientados hacia afuera (x1,y1,z1, x2,y2,z2, x3,y3,z3, ...)
    - hull_edges: segmentos únicos de las aristas del casco convexo (x1,y1,z1, x2,y2,z2, ...)
    - mst_segments: esqueleto estelar interno (Minimum Spanning Tree entre estrellas medoides)
    """
    n_pts = cluster_coords_3d.shape[0]
    if n_pts == 0:
        return [0.0, 0.0, 0.0], 10.0, [], [], []

    pts = cluster_coords_3d.copy().astype(np.float64)
    if dimensions == 2:
        pts[:, 2] = 0.0

    centroid = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - centroid, axis=1)
    bounding_radius = float(max(4.5, np.percentile(dists, 90.0) if n_pts >= 5 else np.max(dists) + 3.0))

    # Poda al núcleo denso (ej. P85) para evitar que outliers deformen el casco convexo
    if n_pts >= 10 and core_percentile < 99.9:
        cutoff = np.percentile(dists, core_percentile)
        core_mask = dists <= max(cutoff, 1e-4)
        core_pts = pts[core_mask]
        if core_pts.shape[0] < 4:
            core_pts = pts
    else:
        core_pts = pts

    hull_positions: List[float] = []
    hull_edges: List[float] = []

    # 1. Cálculo del Casco Convexo (3D o 2D)
    try:
        if dimensions == 3 and core_pts.shape[0] >= 4:
            if core_pts.shape[0] > 450:
                rng = np.random.default_rng(42)
                extremal_idx = np.unique(
                    np.concatenate([np.argmin(core_pts, axis=0), np.argmax(core_pts, axis=0)])
                )
                sample_idx = rng.choice(core_pts.shape[0], size=400, replace=False)
                sel_idx = np.unique(np.concatenate([extremal_idx, sample_idx]))
                hull_input = core_pts[sel_idx]
            else:
                hull_input = core_pts

            rng_j = np.random.default_rng(101)
            hull_input_j = hull_input + rng_j.normal(0, 1e-4, size=hull_input.shape)
            hull = ConvexHull(hull_input_j)
            hull_verts = hull_input

            # Vectorización matemática exacta del casco convexo 3D (orientación hacia afuera y aristas)
            simplices = hull.simplices
            tris = hull_verts[simplices].copy()  # (n_simplices, 3, 3)
            v0 = tris[:, 0, :]
            v1 = tris[:, 1, :]
            v2 = tris[:, 2, :]
            normals = np.cross(v1 - v0, v2 - v0)
            dot_prods = np.einsum("ij,ij->i", normals, v0 - centroid)
            flip_mask = dot_prods < 0
            if np.any(flip_mask):
                tris[flip_mask, 1, :], tris[flip_mask, 2, :] = tris[flip_mask, 2, :].copy(), tris[flip_mask, 1, :].copy()
            hull_positions = np.round(tris.reshape(-1), 3).tolist()

            edges = np.vstack([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [2, 0]]])
            edges.sort(axis=1)
            unique_edges = np.unique(edges, axis=0)
            edge_verts = hull_verts[unique_edges]  # (n_edges, 2, 3)
            hull_edges = np.round(edge_verts.reshape(-1), 3).tolist()

        elif core_pts.shape[0] >= 3:
            pts_2d = core_pts[:, :2]
            rng_j = np.random.default_rng(101)
            hull_2d = ConvexHull(pts_2d + rng_j.normal(0, 1e-4, size=pts_2d.shape))
            ordered_idx = hull_2d.vertices
            perim = core_pts[ordered_idx]
            n_perim = len(perim)
            cx, cy = float(centroid[0]), float(centroid[1])

            for k in range(n_perim):
                p_cur = perim[k]
                p_nxt = perim[(k + 1) % n_perim]
                hull_positions.extend(
                    [
                        round(cx, 3),
                        round(cy, 3),
                        0.0,
                        round(float(p_cur[0]), 3),
                        round(float(p_cur[1]), 3),
                        0.0,
                        round(float(p_nxt[0]), 3),
                        round(float(p_nxt[1]), 3),
                        0.0,
                    ]
                )
                hull_edges.extend(
                    [
                        round(float(p_cur[0]), 3),
                        round(float(p_cur[1]), 3),
                        0.0,
                        round(float(p_nxt[0]), 3),
                        round(float(p_nxt[1]), 3),
                        0.0,
                    ]
                )
    except Exception:
        pass

    # 2. Esqueleto Estelar Interno (Minimum Spanning Tree entre medoides del núcleo)
    mst_segments: List[float] = []
    try:
        if core_pts.shape[0] >= 3:
            n_stars = min(18, max(5, int(np.sqrt(core_pts.shape[0]) * 0.42)))
            n_stars = min(n_stars, core_pts.shape[0])
            if core_pts.shape[0] <= n_stars:
                star_pts = core_pts
            else:
                # Selección determinista Farthest-Point + Medoid en <0.5ms (sin sobrecarga de KMeans por cluster)
                sub_pts = core_pts[:: max(1, core_pts.shape[0] // 240)]
                chosen_idx = [int(np.argmin(np.linalg.norm(sub_pts - centroid, axis=1)))]
                min_sq_dists = np.sum(np.square(sub_pts - sub_pts[chosen_idx[0]]), axis=1)
                for _ in range(1, min(n_stars, len(sub_pts))):
                    nxt = int(np.argmax(min_sq_dists))
                    chosen_idx.append(nxt)
                    new_sq = np.sum(np.square(sub_pts - sub_pts[nxt]), axis=1)
                    min_sq_dists = np.minimum(min_sq_dists, new_sq)
                star_pts = sub_pts[np.unique(chosen_idx)]

            if star_pts.shape[0] >= 2:
                dist_matrix = cdist(star_pts, star_pts)
                mst_csr = minimum_spanning_tree(dist_matrix).tocoo()
                for r_idx, c_idx in zip(mst_csr.row, mst_csr.col):
                    p1 = star_pts[int(r_idx)]
                    p2 = star_pts[int(c_idx)]
                    mst_segments.extend(
                        [
                            round(float(p1[0]), 3),
                            round(float(p1[1]), 3),
                            round(float(p1[2]), 3),
                            round(float(p2[0]), 3),
                            round(float(p2[1]), 3),
                            round(float(p2[2]), 3),
                        ]
                    )
    except Exception:
        pass

    centroid_list = [
        round(float(centroid[0]), 3),
        round(float(centroid[1]), 3),
        0.0 if dimensions == 2 else round(float(centroid[2]), 3),
    ]
    return centroid_list, round(bounding_radius, 2), hull_positions, hull_edges, mst_segments


def _synthesize_subgenre_archetype(
    top_genres: List[Dict[str, Any]],
    centroid_mean: float,
    lufs_mean: float,
    harm_mean: float,
    bpm_median: float,
    clap_raw_label: str,
    perc_mean: float = 0.5,
    tonal_mean: float = 1.0,
    dyn_mean: float = 10.0,
    onset_dens_mean: float = 2.0,
) -> str:
    """
    Combina el perfil espectral/dinámico DSP, la distribución de etiquetas de género y
    la señal de LAION-CLAP para inferir el arquetipo musical exacto de la constelación.
    """
    g_map: Dict[str, float] = {item["genre"].lower(): float(item["pct"]) for item in top_genres}
    dom_g = top_genres[0]["genre"] if top_genres else "Eclectic"
    dom_low = dom_g.lower()

    metal_pct = sum(v for k, v in g_map.items() if "metal" in k)
    rock_pct = sum(v for k, v in g_map.items() if "rock" in k)
    alt_pct = sum(v for k, v in g_map.items() if "alternative" in k or "indie" in k)
    rap_pct = sum(v for k, v in g_map.items() if "rap" in k or "hip hop" in k or "hip-hop" in k)
    electro_pct = sum(v for k, v in g_map.items() if "electro" in k or "dance" in k or "techno" in k or "house" in k)
    ost_pct = sum(v for k, v in g_map.items() if "game" in k or "soundtrack" in k or "films" in k)
    pop_pct = sum(v for k, v in g_map.items() if "pop" in k)
    latin_pct = sum(v for k, v in g_map.items() if "latin" in k or "reggaeton" in k)
    rnb_pct = sum(v for k, v in g_map.items() if "r&b" in k or "soul" in k)

    # 1. Cúmulos con fuerte presencia de Videojuegos / Bandas Sonoras
    if ost_pct >= 14.0 or "game" in dom_low or "soundtrack" in dom_low:
        if electro_pct >= 12.0 or centroid_mean > 2700:
            return "Video Game / Synth OST"
        return "Cinematic / Game Soundtrack"

    # 2. Cúmulos de Metal y subgéneros pesados
    if "metal" in dom_low or metal_pct >= 34.0:
        if perc_mean >= 0.52 or onset_dens_mean >= 3.8:
            if lufs_mean >= -10.6 and centroid_mean >= 3050:
                return "Modern Metalcore / Djent"
            if centroid_mean >= 3150:
                return "Extreme / Thrash & Blastbeats"
        if tonal_mean >= 1.35 or harm_mean >= 0.72:
            return "Symphonic / Power Metal"
        if centroid_mean >= 2750 and lufs_mean >= -11.8:
            return "Heavy / Groove & Prog Metal"
        if centroid_mean < 2550 or harm_mean >= 0.82:
            return "Atmospheric / Sludge Metal"
        return "Heavy / Riff Metal"

    # 3. Cúmulos de Rap / Hip-Hop / Urbano
    if "rap" in dom_low or "hip hop" in dom_low or rap_pct >= 30.0:
        if electro_pct >= 11.5 or centroid_mean >= 3150:
            return "Electro-Rap / Bass & Club"
        if perc_mean >= 0.54 or (lufs_mean >= -11.8 and centroid_mean >= 2450):
            return "Trap / Heavy 808 Urban"
        if tonal_mean >= 1.25 or harm_mean >= 0.75:
            return "Melodic Rap / R&B Hip-Hop"
        if lufs_mean <= -13.5 or harm_mean >= 0.805:
            return "Boom Bap / Chill Hop"
        return "Underground / Melodic Rap"

    # 4. Cúmulos Electrónicos / Dance / Club
    if electro_pct >= 26.0 or "electro" in dom_low or "dance" in dom_low:
        if perc_mean >= 0.52 and (bpm_median >= 128 or centroid_mean >= 2900):
            return "Peak-Time Techno / Breakbeat"
        if tonal_mean >= 1.30 or harm_mean >= 0.78:
            return "Dark Synthwave / Melodic EDM"
        if bpm_median < 112 and onset_dens_mean <= 1.8:
            return "Downtempo / Ambient Chill"
        return "Electronic / Bass Groove"

    # 5. Cúmulos de Rock / Alternative / Ambient
    if "rock" in dom_low or "alternative" in dom_low or (rock_pct + alt_pct) >= 32.0:
        if centroid_mean <= 1650 and lufs_mean <= -14.8:
            return "Ambient / Downtempo & IDM"
        if centroid_mean <= 2050 and (harm_mean >= 0.84 or tonal_mean >= 1.35):
            return "Psychedelic / Chill Alternative"
        if metal_pct >= 25.0:
            if centroid_mean >= 2600:
                return "Heavy Rock / Alt-Metal"
            return "Stoner / Post-Metal & Rock"
        if alt_pct >= 18.0:
            if centroid_mean >= 2750:
                return "Indie / Britpop & Alt-Rock"
            return "Alternative / Post-Rock"
        if perc_mean >= 0.51 and (centroid_mean >= 2850 or bpm_median >= 135):
            return "Energetic Hard / Garage Rock"
        return "Classic / Melodic Rock"

    # 6. Pop / Latin / R&B
    if latin_pct >= 18.0 or "latin" in dom_low:
        return "Latin / Urban Groove"
    if rnb_pct >= 18.0 or "r&b" in dom_low:
        return "Contemporary R&B / Neo-Soul"
    if pop_pct >= 20.0 or "pop" in dom_low:
        return "Synth-Pop / Modern Pop"

    if clap_raw_label:
        return clap_raw_label
    return f"Dynamic {dom_g}"


def _infer_constellation_identity(
    cluster_indices: np.ndarray,
    base_nodes: List[Dict[str, Any]],
    emb_matrix_norm_centered: Optional[np.ndarray],
    clap_vocab: Optional[Tuple[np.ndarray, List[str]]],
    used_names: set,
    preindexed_meta: Optional[_PreindexedLibraryMetadata] = None,
) -> Dict[str, Any]:
    """
    Infiere el nombre y metadatos de una constelación combinando:
    1) Similitud coseno Zero-Shot con vocabulario de texto LAION-CLAP (512D centrado)
    2) Moda de géneros ID3/Vorbis (excluyendo Unknown) y Top 4 artistas
    3) Perfil acústico DSP (mediana BPM, centroide espectral, sonoridad LUFS, ratio armónico,
       ratio percusivo GPU exacto, fuerza tonal y rango dinámico)
    """
    ignored_genres = {"", "unknown", "other", "none", "general", "music", "varios", "various"}
    ignored_artists = {"", "unknown artist", "unknown", "various artists", "va"}

    if preindexed_meta is not None:
        sub_bpms = preindexed_meta.bpm_arr[cluster_indices]
        valid_bpms = sub_bpms[sub_bpms > 0]
        bpm_median = float(np.median(valid_bpms)) if valid_bpms.size > 0 else 120.0

        sub_cent = preindexed_meta.centroid_arr[cluster_indices]
        valid_cent = sub_cent[sub_cent > 0]
        centroid_mean = float(np.mean(valid_cent)) if valid_cent.size > 0 else 2000.0

        sub_lufs = preindexed_meta.lufs_arr[cluster_indices]
        lufs_mean = float(np.mean(sub_lufs)) if sub_lufs.size > 0 else -14.0

        sub_harm = preindexed_meta.harm_arr[cluster_indices]
        harm_mean = float(np.mean(sub_harm)) if sub_harm.size > 0 else 0.5

        sub_perc = preindexed_meta.perc_arr[cluster_indices]
        perc_mean = float(np.mean(sub_perc)) if sub_perc.size > 0 else 0.5

        sub_tonal = preindexed_meta.tonal_arr[cluster_indices]
        tonal_mean = float(np.mean(sub_tonal)) if sub_tonal.size > 0 else 1.0

        sub_dyn = preindexed_meta.dyn_arr[cluster_indices]
        dyn_mean = float(np.mean(sub_dyn)) if sub_dyn.size > 0 else 10.0

        sub_onset_dens = preindexed_meta.onset_dens_arr[cluster_indices]
        onset_dens_mean = float(np.mean(sub_onset_dens)) if sub_onset_dens.size > 0 else 2.0

        genre_counter = Counter(
            preindexed_meta.genres_list[idx]
            for idx in cluster_indices
            if preindexed_meta.genres_list[idx] and preindexed_meta.genres_list[idx].lower() not in ignored_genres
        )
        artist_counter = Counter(
            preindexed_meta.artists_list[idx]
            for idx in cluster_indices
            if preindexed_meta.artists_list[idx] and preindexed_meta.artists_list[idx].lower() not in ignored_artists
        )
    else:
        genre_counter = Counter()
        artist_counter = Counter()
        bpms: List[float] = []
        centroids_hz: List[float] = []
        lufs_vals: List[float] = []
        harm_vals: List[float] = []
        perc_vals: List[float] = []
        tonal_vals: List[float] = []
        dyn_vals: List[float] = []
        onset_dens_vals: List[float] = []

        for idx in cluster_indices:
            node = base_nodes[int(idx)]
            g = str(node.get("genre") or "").strip()
            if g and g.lower() not in ignored_genres:
                genre_counter[g] += 1

            a = str(node.get("artist") or "").strip()
            if a and a.lower() not in ignored_artists:
                artist_counter[a] += 1

            m = node.get("metrics") or {}
            if "bpm" in m and m["bpm"] > 0:
                bpms.append(float(m["bpm"]))
            if "spectral_centroid_mean" in m and m["spectral_centroid_mean"] > 0:
                centroids_hz.append(float(m["spectral_centroid_mean"]))
            if "lufs_integrated_approx" in m:
                lufs_vals.append(float(m["lufs_integrated_approx"]))
            if "harmonic_ratio" in m:
                harm_vals.append(float(m["harmonic_ratio"]))
            if "percussive_ratio" in m:
                perc_vals.append(float(m["percussive_ratio"]))
            if "tonal_strength" in m:
                tonal_vals.append(float(m["tonal_strength"]))
            if "dynamic_range_db" in m:
                dyn_vals.append(float(m["dynamic_range_db"]))
            if "onset_density_per_sec" in m:
                onset_dens_vals.append(float(m["onset_density_per_sec"]))

        bpm_median = float(np.median(bpms)) if bpms else 120.0
        centroid_mean = float(np.mean(centroids_hz)) if centroids_hz else 2000.0
        lufs_mean = float(np.mean(lufs_vals)) if lufs_vals else -14.0
        harm_mean = float(np.mean(harm_vals)) if harm_vals else 0.5
        perc_mean = float(np.mean(perc_vals)) if perc_vals else 0.5
        tonal_mean = float(np.mean(tonal_vals)) if tonal_vals else 1.0
        dyn_mean = float(np.mean(dyn_vals)) if dyn_vals else 10.0
        onset_dens_mean = float(np.mean(onset_dens_vals)) if onset_dens_vals else 2.0

    n_in_cluster = max(1, len(cluster_indices))
    top_genres = [
        {"genre": g, "count": cnt, "pct": round((cnt / n_in_cluster) * 100.0, 1)}
        for g, cnt in genre_counter.most_common(4)
    ]
    top_artists = [
        {"artist": a, "count": cnt}
        for a, cnt in artist_counter.most_common(4)
    ]
    dominant_genre = top_genres[0]["genre"] if top_genres else "Eclectic"

    # Inferencia Zero-Shot LAION-CLAP sobre el centroide 512D centrado del cluster
    clap_descriptor = ""
    clap_score = 0.0

    if (
        emb_matrix_norm_centered is not None
        and emb_matrix_norm_centered.shape[1] == 512
        and clap_vocab is not None
    ):
        vocab_embs, vocab_labels = clap_vocab
        sub_embs = emb_matrix_norm_centered[cluster_indices]
        mean_vec = np.mean(sub_embs, axis=0).astype(np.float32)
        mean_norm = float(np.linalg.norm(mean_vec))
        if mean_norm > 1e-6:
            mean_vec /= mean_norm
            sims = vocab_embs @ mean_vec
            best_idx = int(np.argmax(sims))
            clap_descriptor = vocab_labels[best_idx]
            clap_score = round(float(sims[best_idx]), 3)

    # Síntesis híbrida de subgénero y carácter acústico
    base_label = _synthesize_subgenre_archetype(
        top_genres=top_genres,
        centroid_mean=centroid_mean,
        lufs_mean=lufs_mean,
        harm_mean=harm_mean,
        bpm_median=bpm_median,
        clap_raw_label=clap_descriptor,
        perc_mean=perc_mean,
        tonal_mean=tonal_mean,
        dyn_mean=dyn_mean,
        onset_dens_mean=onset_dens_mean,
    )

    bpm_tag = f"{int(round(bpm_median))} BPM"
    candidate_name = f"{base_label} · {bpm_tag}"

    # Si otra constelación ya tiene ese nombre exacto, enriquecer con el artista insignia del cúmulo
    if candidate_name in used_names and top_artists:
        lead_artist = top_artists[0]["artist"].split(",")[0].strip()
        candidate_name = f"{base_label} ({lead_artist}) · {bpm_tag}"

    suffix = 2
    orig_cand = candidate_name
    while candidate_name in used_names:
        candidate_name = f"{orig_cand} #{suffix}"
        suffix += 1

    used_names.add(candidate_name)

    return {
        "name": candidate_name,
        "short_label": base_label,
        "clap_descriptor": clap_descriptor or base_label,
        "clap_score": clap_score,
        "dominant_genre": dominant_genre,
        "top_genres": top_genres,
        "top_artists": top_artists,
        "metrics_summary": {
            "bpm_median": round(bpm_median, 1),
            "centroid_mean": round(centroid_mean, 1),
            "lufs_mean": round(lufs_mean, 2),
            "harmonic_ratio_mean": round(harm_mean, 3),
            "percussive_ratio_mean": round(perc_mean, 3),
            "tonal_strength_mean": round(tonal_mean, 3),
            "dynamic_range_db_mean": round(dyn_mean, 2),
            "onset_density_per_sec_mean": round(onset_dens_mean, 2),
        },
    }


def _package_and_cache_constellation_result(
    raw_labels: np.ndarray,
    coords_3d: np.ndarray,
    dimensions: int,
    core_percentile: float,
    base_nodes: List[Dict[str, Any]],
    emb_matrix_norm_centered: Optional[np.ndarray],
    clap_vocab: Optional[Tuple[np.ndarray, List[str]]],
    is_demo: bool,
    total_tracks: int,
    clustering_space: str,
    clustering_method: str,
    cache_key: Tuple[Any, ...],
) -> Dict[str, Any]:
    """Empaqueta, bautiza semánticamente (CLAP + ID3 + DSP) y persiste en disco/memoria el resultado."""
    raw_counts = Counter(int(lbl) for lbl in raw_labels if lbl >= 0)
    sorted_raw_ids = [cid for cid, _ in raw_counts.most_common()]

    final_labels = np.full(total_tracks, -1, dtype=np.int32)
    for new_id, old_id in enumerate(sorted_raw_ids):
        final_labels[raw_labels == old_id] = new_id

    clap_active = clap_vocab is not None
    used_names: set = set()
    clusters_summary: List[Dict[str, Any]] = []

    # Extraer arrays vectorizados de metadatos (evita millones de lecturas a diccionarios)
    lib_sig_key = cache_key[0]
    preindexed_meta = _get_or_create_preindexed_meta(lib_sig_key, base_nodes)

    # Particionado de índices en O(N) sin escanear repetidamente final_labels
    cluster_indices_map: Dict[int, np.ndarray] = {}
    valid_mask = np.where(final_labels >= 0)[0]
    if valid_mask.size > 0:
        order = np.argsort(final_labels[valid_mask])
        sorted_valid = valid_mask[order]
        lbls = final_labels[sorted_valid]
        split_idx = np.searchsorted(lbls, np.arange(1, len(sorted_raw_ids)))
        groups = np.split(sorted_valid, split_idx)
        for c_id, grp in enumerate(groups):
            if grp.size > 0:
                cluster_indices_map[c_id] = grp

    for c_id in range(len(sorted_raw_ids)):
        c_indices = cluster_indices_map.get(c_id)
        if c_indices is None or len(c_indices) == 0:
            continue
        c_count = int(len(c_indices))

        color_hex = CONSTELLATION_PALETTE[c_id % len(CONSTELLATION_PALETTE)]
        c_coords = coords_3d[c_indices]

        centroid, bounding_radius, hull_positions, hull_edges, mst_segments = _compute_cluster_hull_and_mst(
            cluster_coords_3d=c_coords,
            dimensions=dimensions,
            core_percentile=core_percentile,
        )

        identity = _infer_constellation_identity(
            cluster_indices=c_indices,
            base_nodes=base_nodes,
            emb_matrix_norm_centered=emb_matrix_norm_centered,
            clap_vocab=clap_vocab,
            used_names=used_names,
            preindexed_meta=preindexed_meta,
        )

        clusters_summary.append(
            {
                "cluster_id": c_id,
                "name": identity["name"],
                "short_label": identity["short_label"],
                "color": color_hex,
                "track_count": c_count,
                "pct_of_library": round((c_count / total_tracks) * 100.0, 2),
                "centroid": centroid,
                "bounding_radius": bounding_radius,
                "clap_descriptor": identity["clap_descriptor"],
                "clap_score": identity["clap_score"],
                "dominant_genre": identity["dominant_genre"],
                "top_genres": identity["top_genres"],
                "top_artists": identity["top_artists"],
                "metrics_summary": identity["metrics_summary"],
                "hull_positions": hull_positions,
                "hull_edges": hull_edges,
                "mst_segments": mst_segments,
            }
        )

    clustered_tracks = int(np.sum(final_labels >= 0))
    noise_tracks = int(total_tracks - clustered_tracks)

    response = {
        "is_demo_data": is_demo,
        "total_tracks": total_tracks,
        "clustered_tracks": clustered_tracks,
        "noise_tracks": noise_tracks,
        "clustering_space": clustering_space,
        "clustering_method": clustering_method,
        "clap_zero_shot_active": clap_active,
        "clusters": clusters_summary,
        "node_cluster_ids": final_labels.tolist(),
    }

    with _CONSTELLATION_LOCK:
        if len(_CONSTELLATION_CACHE) > 128:
            _CONSTELLATION_CACHE.clear()
        _CONSTELLATION_CACHE[cache_key] = response

    _save_constellation_to_disk(cache_key, response)
    return response


def compute_constellations(
    algorithm: str = "pca",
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
    clustering_space: Literal["spatial_3d", "latent_nd"] = "spatial_3d",
    clustering_method: Literal["hdbscan", "kmeans"] = "hdbscan",
    min_cluster_size: int = 35,
    n_clusters: int = 24,
    assign_noise: bool = False,
    core_percentile: float = 85.0,
    force_refresh: bool = False,
    allow_compute: bool = True,
    _from_prewarm: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Calcula las constelaciones sonoras sobre la biblioteca activa (o Galaxia Demo),
    generando etiquetas híbridas (Zero-Shot CLAP + ID3 + DSP), cascos convexos P85 y redes MST.
    """
    if cancel_check and cancel_check():
        raise InterruptedError("Procesamiento de constelaciones cancelado.")

    # 1. Obtener la proyección activa desde memoria/disco en 0ms (sin invalidar la caché de coordenadas)
    proj_res = compute_library_projection(
        algorithm=algorithm,
        dimensions=dimensions,
        scaling=scaling,
        feature_space=feature_space,
        axis_x=axis_x,
        axis_y=axis_y,
        axis_z=axis_z,
        perplexity=perplexity,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        use_demo_if_empty=use_demo_if_empty,
        demo_count=demo_count,
        coords_only=True,
        force_refresh=False,
        _from_prewarm=True,
        cancel_check=cancel_check,
    )

    is_demo = bool(proj_res.get("is_demo_data", False))
    total_tracks = int(proj_res.get("total_points", 0))
    if total_tracks == 0:
        return {
            "is_demo_data": is_demo,
            "total_tracks": 0,
            "clustered_tracks": 0,
            "noise_tracks": 0,
            "clustering_space": clustering_space,
            "clustering_method": clustering_method,
            "clap_zero_shot_active": False,
            "clusters": [],
            "node_cluster_ids": [],
        }

    sig, lib = _get_or_load_library_data()
    if is_demo or lib is None:
        demo_base = _get_or_create_demo_base(total_tracks)
        base_nodes = demo_base["base_nodes"]
        emb_matrix = None
        lib_sig_key: Any = ("demo", total_tracks)
    else:
        base_nodes = lib["base_nodes"]
        emb_matrix = lib["emb_matrix"] if lib["has_deep"] else None
        lib_sig_key = sig

    # Clave de caché en memoria para respuesta en 0 ms al alternar capas
    spatial_key = (
        (algorithm, dimensions, scaling, feature_space, axis_x, axis_y, axis_z)
        if clustering_space == "spatial_3d"
        else (dimensions, scaling, feature_space, algorithm)
    )
    method_param = int(min_cluster_size) if clustering_method == "hdbscan" else int(n_clusters)
    cache_key = (
        lib_sig_key,
        clustering_space,
        clustering_method,
        method_param,
        bool(assign_noise),
        round(float(core_percentile), 1),
        spatial_key,
    )

    if not force_refresh:
        with _CONSTELLATION_LOCK:
            cached = _CONSTELLATION_CACHE.get(cache_key)
            if cached is not None:
                return cached
        disk_cached = _load_constellation_from_disk(cache_key)
        if disk_cached is not None:
            with _CONSTELLATION_LOCK:
                _CONSTELLATION_CACHE[cache_key] = disk_cached
            return disk_cached

    # Si no está en caché y no se permite cálculo al vuelo en visualizador
    if not allow_compute and not _from_prewarm and not is_demo:
        return {
            "is_demo_data": False,
            "not_precomputed": True,
            "total_tracks": total_tracks,
            "clustered_tracks": 0,
            "noise_tracks": 0,
            "clustering_space": clustering_space,
            "clustering_method": clustering_method,
            "clap_zero_shot_active": False,
            "clusters": [],
            "node_cluster_ids": [],
        }

    if cancel_check and cancel_check():
        raise InterruptedError("Procesamiento de constelaciones cancelado.")

    # Extraer coordenadas 3D/2D actuales de la proyección
    coords_raw = proj_res.get("coords")
    if coords_raw is not None and isinstance(coords_raw, np.ndarray):
        coords_3d = coords_raw.astype(np.float32)
    elif coords_raw is not None and isinstance(coords_raw, list):
        coords_3d = np.array(coords_raw, dtype=np.float32)
    else:
        nodes_proj = proj_res.get("nodes", [])
        coords_3d = np.zeros((total_tracks, 3), dtype=np.float32)
        for i, n in enumerate(nodes_proj):
            coords_3d[i, 0] = float(n.get("x", 0.0))
            coords_3d[i, 1] = float(n.get("y", 0.0))
            coords_3d[i, 2] = 0.0 if dimensions == 2 else float(n.get("z", 0.0))

    # 2. Construir la matriz de entrada para el algoritmo de clustering
    if clustering_space == "latent_nd" and not is_demo and lib is not None:
        proj_input, _ = _get_proj_input(sig, lib, algorithm="pca", scaling=scaling, feature_space=feature_space)
        target_dim = min(16, total_tracks - 1, proj_input.shape[1])
        latent_pca = _fast_pca(
            proj_input,
            n_components=max(2, target_dim),
            cache_key=("constellation_latent16", sig, scaling, feature_space),
        )
        # Normalizar L2 para evitar distorsión de distancias en 16D
        norms = np.linalg.norm(latent_pca, axis=1, keepdims=True) + 1e-8
        cluster_matrix = (latent_pca / norms * 10.0).astype(np.float32)
    elif clustering_space == "latent_nd" and is_demo:
        demo_base = _get_or_create_demo_base(total_tracks)
        latent_pca = _fast_pca(
            demo_base["feat_stack"].astype(np.float32),
            n_components=min(16, demo_base["feat_stack"].shape[1]),
            cache_key=("demo_constellation_latent16", total_tracks),
        )
        norms = np.linalg.norm(latent_pca, axis=1, keepdims=True) + 1e-8
        cluster_matrix = (latent_pca / norms * 10.0).astype(np.float32)
    else:
        cluster_matrix = coords_3d[:, :2] if dimensions == 2 else coords_3d

    # 3. Ejecutar HDBSCAN o MiniBatchKMeans
    if clustering_method == "hdbscan":
        eff_min_cluster_size = max(10, min(int(min_cluster_size), max(15, total_tracks // 3)))
        eff_min_samples = max(2, min(10, max(2, eff_min_cluster_size // 5)))

        # En HDBSCAN usamos 'leaf' para extraer subcúmulos astronómicos reales sin colapsar todo en 1-2 blobs
        primary_method = "leaf"

        clusterer = HDBSCAN(
            min_cluster_size=eff_min_cluster_size,
            min_samples=eff_min_samples,
            cluster_selection_method=primary_method,
            copy=False,
            n_jobs=-1,
        )
        raw_labels = clusterer.fit_predict(cluster_matrix)

        unique_valid = [c for c in np.unique(raw_labels) if c >= 0]

        # Comprobación de degeneración de clustering (menos de 2 cúmulos):
        if len(unique_valid) < 2 and total_tracks >= 40:
            fallback_size = max(10, eff_min_cluster_size // 2)
            clusterer_leaf = HDBSCAN(
                min_cluster_size=fallback_size,
                min_samples=max(2, fallback_size // 5),
                cluster_selection_method="leaf",
                copy=False,
                n_jobs=-1,
            )
            raw_labels = clusterer_leaf.fit_predict(cluster_matrix)
            unique_valid = [c for c in np.unique(raw_labels) if c >= 0]

        # Si aún no hay suficientes cúmulos, fallback robusto a K-Means particional
        if len(unique_valid) < 2 and total_tracks >= 40:
            km = MiniBatchKMeans(
                n_clusters=max(6, min(24, total_tracks // 20)),
                random_state=42,
                batch_size=min(2048, total_tracks),
                n_init=3,
            )
            raw_labels = km.fit_predict(cluster_matrix)
            unique_valid = [c for c in np.unique(raw_labels) if c >= 0]

        if assign_noise and len(unique_valid) > 0 and np.any(raw_labels == -1):
            valid_mask = raw_labels >= 0
            noise_mask = raw_labels == -1
            from scipy.spatial import cKDTree
            tree = cKDTree(cluster_matrix[valid_mask])
            _, nearest_idx = tree.query(cluster_matrix[noise_mask], k=1)
            raw_labels = raw_labels.copy()
            raw_labels[noise_mask] = raw_labels[valid_mask][nearest_idx]
    else:
        eff_k = max(2, min(int(n_clusters), total_tracks))
        km = MiniBatchKMeans(
            n_clusters=eff_k,
            random_state=42,
            batch_size=min(2048, total_tracks),
            n_init=5,
        )
        raw_labels = km.fit_predict(cluster_matrix)

    # 4. Empaquetar y persistir resultado
    clap_vocab = _get_clap_text_vocab_embeddings() if (emb_matrix is not None and not is_demo) else None
    emb_matrix_norm_centered: Optional[np.ndarray] = None
    if emb_matrix is not None and emb_matrix.ndim == 2 and emb_matrix.shape[1] == 512:
        with _CONSTELLATION_LOCK:
            emb_matrix_norm_centered = _NORMALIZED_EMB_CACHE.get(lib_sig_key)
        if emb_matrix_norm_centered is None:
            emb_f32 = emb_matrix.astype(np.float32)
            emb_c = (emb_f32 - np.mean(emb_f32, axis=0, keepdims=True)) / (
                np.std(emb_f32, axis=0, keepdims=True) + 1e-6
            )
            emb_norms = np.linalg.norm(emb_c, axis=1, keepdims=True) + 1e-8
            emb_matrix_norm_centered = emb_c / emb_norms
            with _CONSTELLATION_LOCK:
                _NORMALIZED_EMB_CACHE.clear()
                _NORMALIZED_EMB_CACHE[lib_sig_key] = emb_matrix_norm_centered

    return _package_and_cache_constellation_result(
        raw_labels=raw_labels,
        coords_3d=coords_3d,
        dimensions=dimensions,
        core_percentile=core_percentile,
        base_nodes=base_nodes,
        emb_matrix_norm_centered=emb_matrix_norm_centered,
        clap_vocab=clap_vocab,
        is_demo=is_demo,
        total_tracks=total_tracks,
        clustering_space=clustering_space,
        clustering_method=clustering_method,
        cache_key=cache_key,
    )


# Granularidades astronómicas pre-calculables para respuesta instantánea (0 ms) en slider
HDBSCAN_SWEEP_SIZES: List[int] = list(range(10, 125, 5))  # 23 pasos: 10, 15, ..., 120
KMEANS_SWEEP_K: List[int] = list(range(4, 102, 2))        # 49 pasos: 4, 6, ..., 100


_SWEEP_STATS_CACHE_MAX = 64
_SWEEP_STATS_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]]" = OrderedDict()


def clear_constellation_caches() -> None:
    """Limpia las cachés en memoria de constelaciones (tras borrar o reiniciar la BD)."""
    with _CONSTELLATION_LOCK:
        _CONSTELLATION_CACHE.clear()
        _NORMALIZED_EMB_CACHE.clear()
        _LATENT_LABELS_CACHE.clear()
        _SWEEP_STATS_CACHE.clear()


def get_constellation_sweep_stats(
    algorithm: str = "umap",
    dimensions: int = 3,
    scaling: str = "robust",
    feature_space: str = "ultra_hybrid",
    axis_x: str = "bpm",
    axis_y: str = "spectral_centroid_mean",
    axis_z: str = "lufs_integrated_approx",
    demo_count: int = 30000,
    use_demo_if_empty: bool = True,
) -> Dict[str, Any]:
    """Inspecciona en <0.5ms qué pasos del barrido HDBSCAN 3D están cacheados en disco (con caché de 15.0s)."""
    from database import get_completed_library_signature

    sig = get_completed_library_signature()
    is_demo = (sig[0] == 0) and use_demo_if_empty
    total_tracks = demo_count if is_demo else sig[0]
    lib_sig_key: Any = ("demo", total_tracks) if is_demo else sig

    cache_lookup_key = (lib_sig_key, algorithm, dimensions, scaling, feature_space, axis_x, axis_y, axis_z)
    now = time.time()
    cached_entry = _SWEEP_STATS_CACHE.get(cache_lookup_key)
    if cached_entry is not None and (now - cached_entry[0]) < 15.0:
        return cached_entry[1]

    stats: Dict[str, Any] = {}
    existing_files = get_projection_cache_filenames()

    spatial_key = (algorithm, dimensions, scaling, feature_space, axis_x, axis_y, axis_z)

    # HDBSCAN en 3D Visual (cada tamaño tiene 2 variantes: assign_noise=False y True = 46 variantes)
    hdb_cached = 0
    hdb_total = len(HDBSCAN_SWEEP_SIZES) * 2
    for sz in HDBSCAN_SWEEP_SIZES:
        for noise_bool in (False, True):
            k = (lib_sig_key, "spatial_3d", "hdbscan", sz, noise_bool, 85.0, spatial_key)
            if _get_constellation_disk_cache_path(k).name in existing_files:
                hdb_cached += 1

    stats["spatial_3d"] = {
        "hdbscan_cached": hdb_cached,
        "hdbscan_total": hdb_total,
        "kmeans_cached": 0,
        "kmeans_total": 0,
        "total_cached": hdb_cached,
        "total": hdb_total,
        "pct": round((hdb_cached / max(1, hdb_total)) * 100, 1),
    }

    overall_cached = hdb_cached
    overall_total = hdb_total
    stats["overall_cached"] = overall_cached
    stats["overall_total"] = overall_total
    stats["overall_pct"] = round((overall_cached / max(1, overall_total)) * 100, 1)
    _SWEEP_STATS_CACHE[cache_lookup_key] = (now, stats)
    _SWEEP_STATS_CACHE.move_to_end(cache_lookup_key)
    while len(_SWEEP_STATS_CACHE) > _SWEEP_STATS_CACHE_MAX:
        _SWEEP_STATS_CACHE.popitem(last=False)
    return stats


def run_constellation_sweep_for_projection(
    algorithm: str = "umap",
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
    spaces: Optional[List[str]] = None,
    methods: Optional[List[str]] = None,
    force_refresh: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Ejecuta el barrido masivo ultra-optimizado de granularidad de constelaciones:
    - HDBSCAN: toda la escala (10..120) + Absorción de polvo instantánea con 1-NN en el mismo pase.
    - K-Means: partición completa K (4..100).
    - Para ambos espacios: 'spatial_3d' y 'latent_nd'.
    Guarda todos los resultados comprimidos en disco (.json.gz) para respuesta en 0 ms.
    """
    if cancel_check and cancel_check():
        raise InterruptedError("Barrido de constelaciones cancelado.")

    # 1. Obtener la proyección activa (coords_3d)
    proj_res = compute_library_projection(
        algorithm=algorithm,
        dimensions=dimensions,
        scaling=scaling,
        feature_space=feature_space,
        axis_x=axis_x,
        axis_y=axis_y,
        axis_z=axis_z,
        perplexity=perplexity,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        use_demo_if_empty=use_demo_if_empty,
        demo_count=demo_count,
        coords_only=True,
        force_refresh=False,
        _from_prewarm=True,
        cancel_check=cancel_check,
    )

    is_demo = bool(proj_res.get("is_demo_data", False))
    total_tracks = int(proj_res.get("total_points", 0))
    if total_tracks == 0:
        return {"total_tracks": 0, "completed": 0}

    sig, lib = _get_or_load_library_data()
    if is_demo or lib is None:
        demo_base = _get_or_create_demo_base(total_tracks)
        base_nodes = demo_base["base_nodes"]
        emb_matrix = None
        lib_sig_key: Any = ("demo", total_tracks)
    else:
        base_nodes = lib["base_nodes"]
        emb_matrix = lib["emb_matrix"] if lib["has_deep"] else None
        lib_sig_key = sig

    # Coordenadas 3D/2D
    coords_raw = proj_res.get("coords")
    if coords_raw is not None and isinstance(coords_raw, np.ndarray):
        coords_3d = coords_raw.astype(np.float32)
    elif coords_raw is not None and isinstance(coords_raw, list):
        coords_3d = np.array(coords_raw, dtype=np.float32)
    else:
        nodes_proj = proj_res.get("nodes", [])
        coords_3d = np.zeros((total_tracks, 3), dtype=np.float32)
        for i, n in enumerate(nodes_proj):
            coords_3d[i, 0] = float(n.get("x", 0.0))
            coords_3d[i, 1] = float(n.get("y", 0.0))
            coords_3d[i, 2] = 0.0 if dimensions == 2 else float(n.get("z", 0.0))

    # Cargar vocabulario CLAP una sola vez para todo el barrido
    clap_vocab = _get_clap_text_vocab_embeddings() if (emb_matrix is not None and not is_demo) else None
    emb_matrix_norm_centered: Optional[np.ndarray] = None
    if emb_matrix is not None and emb_matrix.ndim == 2 and emb_matrix.shape[1] == 512:
        with _CONSTELLATION_LOCK:
            emb_matrix_norm_centered = _NORMALIZED_EMB_CACHE.get(lib_sig_key)
        if emb_matrix_norm_centered is None:
            emb_f32 = emb_matrix.astype(np.float32)
            emb_c = (emb_f32 - np.mean(emb_f32, axis=0, keepdims=True)) / (
                np.std(emb_f32, axis=0, keepdims=True) + 1e-6
            )
            emb_norms = np.linalg.norm(emb_c, axis=1, keepdims=True) + 1e-8
            emb_matrix_norm_centered = emb_c / emb_norms
            with _CONSTELLATION_LOCK:
                _NORMALIZED_EMB_CACHE.clear()
                _NORMALIZED_EMB_CACHE[lib_sig_key] = emb_matrix_norm_centered

    target_spaces = spaces or ["spatial_3d"]
    target_methods = methods or ["hdbscan"]

    # Pre-calcular matriz latente 16D si es requerida
    latent_matrix: Optional[np.ndarray] = None
    if "latent_nd" in target_spaces:
        if not is_demo and lib is not None:
            proj_input, _ = _get_proj_input(sig, lib, algorithm="pca", scaling=scaling, feature_space=feature_space)
            target_dim = min(16, total_tracks - 1, proj_input.shape[1])
            latent_pca = _fast_pca(
                proj_input,
                n_components=max(2, target_dim),
                cache_key=("constellation_latent16", sig, scaling, feature_space),
            )
            norms = np.linalg.norm(latent_pca, axis=1, keepdims=True) + 1e-8
            latent_matrix = (latent_pca / norms * 10.0).astype(np.float32)
        else:
            demo_base = _get_or_create_demo_base(total_tracks)
            latent_pca = _fast_pca(
                demo_base["feat_stack"].astype(np.float32),
                n_components=min(16, demo_base["feat_stack"].shape[1]),
                cache_key=("demo_constellation_latent16", total_tracks),
            )
            norms = np.linalg.norm(latent_pca, axis=1, keepdims=True) + 1e-8
            latent_matrix = (latent_pca / norms * 10.0).astype(np.float32)

    # Construir lista de tareas atómicas para ambos espacios y métodos
    tasks: List[Tuple[str, str, str, np.ndarray, Any, Any]] = []
    for space in target_spaces:
        cluster_matrix = (
            latent_matrix
            if space == "latent_nd"
            else (coords_3d[:, :2] if dimensions == 2 else coords_3d)
        )
        if cluster_matrix is None:
            continue

        spatial_key = (
            (algorithm, dimensions, scaling, feature_space, axis_x, axis_y, axis_z)
            if space == "spatial_3d"
            else (dimensions, scaling, feature_space, algorithm)
        )
        space_label = "3D Visual" if space == "spatial_3d" else "Latente 12D"

        if "hdbscan" in target_methods:
            for size in HDBSCAN_SWEEP_SIZES:
                tasks.append(("hdbscan", space, space_label, cluster_matrix, size, spatial_key))
        if "kmeans" in target_methods:
            for k_val in KMEANS_SWEEP_K:
                tasks.append(("kmeans", space, space_label, cluster_matrix, k_val, spatial_key))

    total_tasks = len(tasks)
    step_counter = 0
    progress_lock = threading.Lock()

    def _execute_sweep_task(task_item: Tuple[str, str, str, np.ndarray, Any, Any]) -> None:
        nonlocal step_counter
        method, space, space_label, c_mat, param, sp_key = task_item
        if cancel_check and cancel_check():
            return
        # Ceder brevemente el GIL al hilo de telemetría para actualizaciones continuas sin lag
        time.sleep(0.004)

        with progress_lock:
            step_counter += 1
            cur_step = step_counter
            if progress_callback:
                lbl = (
                    f"HDBSCAN {space_label}: mín. {param} pistas (+ Absorber polvo)"
                    if method == "hdbscan"
                    else f"K-Means {space_label}: K = {param} cúmulos"
                )
                progress_callback(
                    {
                        "current": cur_step,
                        "total": total_tasks,
                        "label": lbl,
                        "space": space,
                        "method": method,
                        "param": param,
                    }
                )

        if method == "hdbscan":
            size = param
            cache_key_false = (lib_sig_key, space, "hdbscan", size, False, 85.0, sp_key)
            cache_key_true = (lib_sig_key, space, "hdbscan", size, True, 85.0, sp_key)

            need_false = force_refresh or not _get_constellation_disk_cache_path(cache_key_false).exists()
            need_true = force_refresh or not _get_constellation_disk_cache_path(cache_key_true).exists()

            if not need_false and not need_true:
                return

            latent_cache_k = (lib_sig_key, scaling, feature_space, "hdbscan", size) if space == "latent_nd" else None
            raw_labels = _LATENT_LABELS_CACHE.get(latent_cache_k) if latent_cache_k else None

            if raw_labels is None:
                eff_min_cluster_size = max(10, min(int(size), max(15, total_tracks // 3)))
                eff_min_samples = max(2, min(10, max(2, eff_min_cluster_size // 5)))

                clusterer = HDBSCAN(
                    min_cluster_size=eff_min_cluster_size,
                    min_samples=eff_min_samples,
                    cluster_selection_method="leaf",
                    copy=False,
                    n_jobs=2,
                )
                raw_labels = clusterer.fit_predict(c_mat)
                unique_valid = [c for c in np.unique(raw_labels) if c >= 0]

                if len(unique_valid) < 2 and total_tracks >= 40:
                    fallback_size = max(10, eff_min_cluster_size // 2)
                    clusterer_leaf = HDBSCAN(
                        min_cluster_size=fallback_size,
                        min_samples=max(2, fallback_size // 5),
                        cluster_selection_method="leaf",
                        copy=False,
                        n_jobs=2,
                    )
                    raw_labels = clusterer_leaf.fit_predict(c_mat)
                    unique_valid = [c for c in np.unique(raw_labels) if c >= 0]

                if len(unique_valid) < 2 and total_tracks >= 40:
                    km = MiniBatchKMeans(
                        n_clusters=max(6, min(24, total_tracks // 20)),
                        random_state=42,
                        batch_size=min(2048, total_tracks),
                        n_init=3,
                    )
                    raw_labels = km.fit_predict(c_mat)
                    unique_valid = [c for c in np.unique(raw_labels) if c >= 0]

                if latent_cache_k:
                    with _CONSTELLATION_LOCK:
                        _LATENT_LABELS_CACHE[latent_cache_k] = raw_labels
                        _LATENT_LABELS_CACHE.move_to_end(latent_cache_k)
                        while len(_LATENT_LABELS_CACHE) > _LATENT_LABELS_CACHE_MAX:
                            _LATENT_LABELS_CACHE.popitem(last=False)
            else:
                unique_valid = [c for c in np.unique(raw_labels) if c >= 0]

            res_unabsorbed = None
            if need_false or need_true:
                res_unabsorbed = _package_and_cache_constellation_result(
                    raw_labels=raw_labels,
                    coords_3d=coords_3d,
                    dimensions=dimensions,
                    core_percentile=85.0,
                    base_nodes=base_nodes,
                    emb_matrix_norm_centered=emb_matrix_norm_centered,
                    clap_vocab=clap_vocab,
                    is_demo=is_demo,
                    total_tracks=total_tracks,
                    clustering_space=space,
                    clustering_method="hdbscan",
                    cache_key=cache_key_false,
                )

            if need_true:
                has_noise = len(unique_valid) > 0 and np.any(raw_labels == -1)
                if has_noise:
                    valid_mask = raw_labels >= 0
                    noise_mask = raw_labels == -1
                    from scipy.spatial import cKDTree
                    tree = cKDTree(c_mat[valid_mask])
                    _, nearest_idx = tree.query(c_mat[noise_mask], k=1)
                    raw_labels_absorbed = raw_labels.copy()
                    raw_labels_absorbed[noise_mask] = raw_labels[valid_mask][nearest_idx]

                    _package_and_cache_constellation_result(
                        raw_labels=raw_labels_absorbed,
                        coords_3d=coords_3d,
                        dimensions=dimensions,
                        core_percentile=85.0,
                        base_nodes=base_nodes,
                        emb_matrix_norm_centered=emb_matrix_norm_centered,
                        clap_vocab=clap_vocab,
                        is_demo=is_demo,
                        total_tracks=total_tracks,
                        clustering_space=space,
                        clustering_method="hdbscan",
                        cache_key=cache_key_true,
                    )
                elif res_unabsorbed is not None:
                    _save_constellation_to_disk(cache_key_true, res_unabsorbed)
                    with _CONSTELLATION_LOCK:
                        _CONSTELLATION_CACHE[cache_key_true] = res_unabsorbed

        elif method == "kmeans":
            k_val = param
            cache_key_km = (lib_sig_key, space, "kmeans", k_val, False, 85.0, sp_key)
            need_km = force_refresh or not _get_constellation_disk_cache_path(cache_key_km).exists()
            if not need_km:
                return

            latent_cache_k = (lib_sig_key, scaling, feature_space, "kmeans", k_val) if space == "latent_nd" else None
            raw_labels_km = _LATENT_LABELS_CACHE.get(latent_cache_k) if latent_cache_k else None

            if raw_labels_km is None:
                eff_k = max(2, min(int(k_val), total_tracks))
                km = MiniBatchKMeans(
                    n_clusters=eff_k,
                    random_state=42,
                    batch_size=min(2048, total_tracks),
                    n_init=3,
                )
                raw_labels_km = km.fit_predict(c_mat)
                if latent_cache_k:
                    with _CONSTELLATION_LOCK:
                        _LATENT_LABELS_CACHE[latent_cache_k] = raw_labels_km
                        _LATENT_LABELS_CACHE.move_to_end(latent_cache_k)
                        while len(_LATENT_LABELS_CACHE) > _LATENT_LABELS_CACHE_MAX:
                            _LATENT_LABELS_CACHE.popitem(last=False)
            _package_and_cache_constellation_result(
                raw_labels=raw_labels_km,
                coords_3d=coords_3d,
                dimensions=dimensions,
                core_percentile=85.0,
                base_nodes=base_nodes,
                emb_matrix_norm_centered=emb_matrix_norm_centered,
                clap_vocab=clap_vocab,
                is_demo=is_demo,
                total_tracks=total_tracks,
                clustering_space=space,
                clustering_method="kmeans",
                cache_key=cache_key_km,
            )

    # Ejecución paralela multihilo del barrido (3 workers concurrentes)
    # Procesa múltiples granularidades y espacios simultáneamente en CPU
    with concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="ConstelSweepWorker") as executor:
        futures = [executor.submit(_execute_sweep_task, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futures):
            if cancel_check and cancel_check():
                executor.shutdown(wait=False, cancel_futures=True)
                raise InterruptedError("Barrido cancelado.")
            fut.result()

    return get_constellation_sweep_stats(
        algorithm=algorithm,
        dimensions=dimensions,
        scaling=scaling,
        feature_space=feature_space,
        axis_x=axis_x,
        axis_y=axis_y,
        axis_z=axis_z,
        demo_count=demo_count,
        use_demo_if_empty=use_demo_if_empty,
    )


class ConstellationSweepManager:
    """Gestiona el barrido masivo en segundo plano para precomputar toda la escala de constelaciones."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.is_active: bool = False
        self.status: Literal["IDLE", "RUNNING", "COMPLETED", "CANCELLED", "ERROR"] = "IDLE"
        self.total_steps: int = 0
        self.completed_steps: int = 0
        self.current_step_label: Optional[str] = None
        self.start_time: Optional[float] = None
        self.elapsed_seconds: float = 0.0
        self.eta_seconds: Optional[float] = None
        self.error_message: Optional[str] = None
        self._cancel_requested: bool = False
        self._worker_thread: Optional[threading.Thread] = None
        self.current_params: Optional[Dict[str, Any]] = None

    def is_cancel_requested(self) -> bool:
        with self._lock:
            return self._cancel_requested

    def get_status(
        self,
        algorithm: str = "umap",
        dimensions: int = 3,
        scaling: str = "robust",
        feature_space: str = "ultra_hybrid",
    ) -> Dict[str, Any]:
        with self._lock:
            elapsed = 0.0
            if self.is_active and self.start_time:
                elapsed = round(time.time() - self.start_time, 1)
            elif not self.is_active:
                elapsed = self.elapsed_seconds

            stats = get_constellation_sweep_stats(
                algorithm=algorithm,
                dimensions=dimensions,
                scaling=scaling,
                feature_space=feature_space,
            )

            return {
                "is_active": self.is_active,
                "status": self.status,
                "total_steps": self.total_steps,
                "completed_steps": self.completed_steps,
                "current_step_label": self.current_step_label,
                "elapsed_seconds": elapsed,
                "eta_seconds": self.eta_seconds if self.is_active else None,
                "error_message": self.error_message,
                "stats": stats,
            }

    def cancel_sweep(self) -> Dict[str, Any]:
        with self._lock:
            self._cancel_requested = True
            self.status = "CANCELLED"
            self.is_active = False
            self.eta_seconds = None
            self.current_step_label = "Cancelado por el usuario"
            params = self.current_params or {}
            return self.get_status(
                algorithm=params.get("algorithm", "umap"),
                dimensions=params.get("dimensions", 3),
                scaling=params.get("scaling", "robust"),
                feature_space=params.get("feature_space", "ultra_hybrid"),
            )

    def start_sweep(
        self,
        algorithm: str = "umap",
        dimensions: int = 3,
        scaling: Literal["linear", "robust", "logarithmic"] = "robust",
        feature_space: FeatureSpaceType = "ultra_hybrid",
        axis_x: str = "bpm",
        axis_y: str = "spectral_centroid_mean",
        axis_z: str = "lufs_integrated_approx",
        spaces: Optional[List[str]] = None,
        methods: Optional[List[str]] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            if self.is_active:
                return self.get_status(algorithm, dimensions, scaling, feature_space)

            self.is_active = True
            self.status = "RUNNING"
            self.start_time = time.time()
            self.elapsed_seconds = 0.0
            self.error_message = None
            self._cancel_requested = False
            self.current_params = {
                "algorithm": algorithm,
                "dimensions": dimensions,
                "scaling": scaling,
                "feature_space": feature_space,
            }

            target_spaces = spaces or ["spatial_3d"]
            target_methods = methods or ["hdbscan"]
            total_calc = 0
            if "hdbscan" in target_methods:
                total_calc += len(target_spaces) * len(HDBSCAN_SWEEP_SIZES)
            if "kmeans" in target_methods:
                total_calc += len(target_spaces) * len(KMEANS_SWEEP_K)

            self.total_steps = total_calc
            self.completed_steps = 0
            self.current_step_label = "Iniciando barrido de constelaciones..."
            self.eta_seconds = round(total_calc * 1.5, 1)

            def _worker():
                t0 = time.time()
                try:
                    def _on_prog(p: Dict[str, Any]):
                        with self._lock:
                            self.completed_steps = p.get("current", 0)
                            self.total_steps = p.get("total", self.total_steps)
                            self.current_step_label = p.get("label")
                            done = self.completed_steps
                            total = self.total_steps
                            if done > 0 and total > done:
                                cur_dur = time.time() - t0
                                per_step = cur_dur / done
                                self.eta_seconds = max(1.0, round((total - done) * per_step, 1))
                            elif done >= total:
                                self.eta_seconds = 0.0

                    run_constellation_sweep_for_projection(
                        algorithm=algorithm,
                        dimensions=dimensions,
                        scaling=scaling,
                        feature_space=feature_space,
                        axis_x=axis_x,
                        axis_y=axis_y,
                        axis_z=axis_z,
                        spaces=target_spaces,
                        methods=target_methods,
                        force_refresh=force_refresh,
                        cancel_check=self.is_cancel_requested,
                        progress_callback=_on_prog,
                    )
                    with self._lock:
                        self.is_active = False
                        self.status = "COMPLETED"
                        self.eta_seconds = 0.0
                        self.current_step_label = "Barrido completado. ¡100% en caché!"
                        self.elapsed_seconds = round(time.time() - t0, 1)
                except InterruptedError:
                    with self._lock:
                        self.is_active = False
                        self.status = "CANCELLED"
                        self.current_step_label = "Barrido cancelado."
                        self.elapsed_seconds = round(time.time() - t0, 1)
                except Exception as exc:
                    with self._lock:
                        self.is_active = False
                        self.status = "ERROR"
                        self.error_message = str(exc)
                        self.current_step_label = f"Error: {exc}"
                        self.elapsed_seconds = round(time.time() - t0, 1)

            worker = threading.Thread(
                target=_worker,
                daemon=True,
                name="ConstellationSweepWorker",
            )
            self._worker_thread = worker
            worker.start()

            return self.get_status(algorithm, dimensions, scaling, feature_space)


constellation_sweep_manager = ConstellationSweepManager()
