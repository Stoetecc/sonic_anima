"""Motor de Experimentos Musicales: Puente Sonoro (Transición A -> B).

Calcula trayectorias suaves de X canciones puente entre una pista Origen (A) y una pista
Destino (B) combinando todas las señales disponibles en Sonic Anima sin cargar modelos GPU:
- Embeddings acústicos neuronales MERT-v1-330M (1024D) y LAION-CLAP Music (512D)
  reutilizando `_acoustic_store` en memoria cuando se opera sobre la biblioteca principal.
- Métricas continuas DSP (LUFS, rango dinámico, centroide espectral, flatnes, densidad
  de onsets, armónicos, vocalidad), BPM consciente de octavas (half/double time) y rueda
  armónica Camelot.
- Embeddings semánticos de letras `intfloat/multilingual-e5-base` (768D), valencia lírica
  y macro-tema cuando existen.
"""

from __future__ import annotations

import json
import logging
import math
import random
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from config import CLAP_EMBEDDING_DIM, DB_PATH, MERT_EMBEDDING_DIM
from database import get_db_connection, get_db_file_stamp, normalize_lastfm_text
from services.neural_rag_engine import E5_EMBEDDING_DIM
from services.recommendation_service import _acoustic_store

logger = logging.getLogger("sonic_anima.experiments")

DSP_FEATURE_KEYS: Tuple[str, ...] = (
    "bpm",
    "lufs_integrated_approx",
    "dynamic_range_db",
    "spectral_centroid_mean",
    "spectral_flatness_mean",
    "onset_strength_mean",
    "onset_density_per_sec",
    "harmonic_ratio",
    "tonal_strength",
    "vocal_score",
)

MODE_BASE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "hybrid": {
        "mert": 0.30,
        "clap": 0.24,
        "dsp": 0.14,
        "e5": 0.14,
        "bpm": 0.10,
        "camelot": 0.05,
        "valence": 0.03,
    },
    "neural": {
        "mert": 0.44,
        "clap": 0.36,
        "dsp": 0.16,
        "e5": 0.04,
        "bpm": 0.00,
        "camelot": 0.00,
        "valence": 0.00,
    },
    "dj_flow": {
        "mert": 0.16,
        "clap": 0.12,
        "dsp": 0.22,
        "e5": 0.00,
        "bpm": 0.28,
        "camelot": 0.22,
        "valence": 0.00,
    },
    "lyrical_mood": {
        "mert": 0.10,
        "clap": 0.22,
        "dsp": 0.08,
        "e5": 0.42,
        "bpm": 0.04,
        "camelot": 0.02,
        "valence": 0.12,
    },
}


def _strip_accents_lower(text: str) -> str:
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower().strip()


def _parse_camelot(code: str) -> Optional[Tuple[int, str]]:
    clean = str(code or "").strip().upper()
    if len(clean) < 2:
        return None
    letter = clean[-1]
    if letter not in ("A", "B"):
        return None
    try:
        num = int(clean[:-1])
    except ValueError:
        return None
    if not (1 <= num <= 12):
        return None
    return (num, letter)


def _camelot_compatibility(code_a: str, code_b: str) -> Tuple[float, str]:
    pa = _parse_camelot(code_a)
    pb = _parse_camelot(code_b)
    if pa is None or pb is None:
        return 0.50, "Sin clave"
    na, la = pa
    nb, lb = pb
    if na == nb and la == lb:
        return 1.00, f"Misma clave ({na}{la})"
    if na == nb and la != lb:
        return 0.84, f"Relativa ({na}{la}↔{nb}{lb})"
    diff = (nb - na) % 12
    wheel_dist = min(diff, 12 - diff)
    if la == lb and wheel_dist == 1:
        sign = "+1" if diff == 1 else "-1"
        return 0.88, f"Armónica ({sign})"
    if la == lb and wheel_dist == 2:
        return 0.64, "Salto energético (±2)"
    if la != lb and wheel_dist == 1:
        return 0.54, "Modulación diagonal"
    score = max(0.10, 0.52 - 0.08 * wheel_dist)
    return score, "Cambio armónico"


def _octave_aligned_bpm_score(bpm_a: float, bpm_b: float) -> Tuple[float, float]:
    """Devuelve (score_0_1, bpm_b - bpm_a) considerando equivalencias half/double time."""
    if bpm_a <= 0.0 or bpm_b <= 0.0:
        return 0.50, 0.0
    raw_delta = round(bpm_b - bpm_a, 1)
    best_rel = min(
        abs(bpm_a - bpm_b * factor) / max(bpm_a, bpm_b * factor, 1.0)
        for factor in (1.0, 2.0, 0.5)
    )
    score = math.exp(-((best_rel / 0.14) ** 2))
    return float(max(0.0, min(1.0, score))), raw_delta


def _align_target_bpm(bpm_a: float, bpm_b: float, t: float) -> float:
    if bpm_a <= 0.0 or bpm_b <= 0.0:
        return bpm_a if bpm_a > 0.0 else bpm_b
    best_b = min((bpm_b, bpm_b * 2.0, bpm_b * 0.5), key=lambda cand: abs(cand - bpm_a))
    return float(bpm_a * (1.0 - t) + best_b * t)


def _slerp_unit(vec_a: np.ndarray, vec_b: np.ndarray, t: float) -> np.ndarray:
    """Interpolación esférica (SLERP) entre dos vectores unitarios float32."""
    u = vec_a.astype(np.float32, copy=False)
    v = vec_b.astype(np.float32, copy=False)
    dot = float(np.clip(np.dot(u, v), -0.9999, 0.9999))
    if dot > 0.9995 or dot < -0.9995:
        out = (1.0 - t) * u + t * v
    else:
        omega = math.acos(dot)
        sin_omega = math.sin(omega)
        if abs(sin_omega) < 1e-6:
            out = (1.0 - t) * u + t * v
        else:
            w_a = math.sin((1.0 - t) * omega) / sin_omega
            w_b = math.sin(t * omega) / sin_omega
            out = w_a * u + w_b * v
    norm = float(np.linalg.norm(out))
    if norm <= 1e-8 or not np.isfinite(norm):
        return u.copy()
    return (out / norm).astype(np.float32, copy=False)


def _center_and_normalize_matrix(mat: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Centra la media global (elimina anisotropía) y normaliza filas válidas a norma L2=1."""
    out = mat.astype(np.float32, copy=True)
    valid_count = int(np.sum(valid_mask))
    if valid_count >= 4:
        mean_vec = np.mean(out[valid_mask], axis=0, dtype=np.float32)
        out[valid_mask] = out[valid_mask] - mean_vec
    if valid_count > 0:
        norms = np.linalg.norm(out[valid_mask], axis=1, keepdims=True)
        out[valid_mask] = out[valid_mask] / np.maximum(norms, 1e-6)
    return out


class _ExperimentsSnapshotStore:
    """Caché en memoria con metadatos, métricas DSP, E5 lírico y referencias MERT/CLAP."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._caches: Dict[str, Tuple[Tuple[int, int, tuple], Dict[str, Any]]] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._caches.clear()

    def get_snapshot(self, db_path: Optional[Path] = None) -> Dict[str, Any]:
        target_db = Path(db_path).resolve() if db_path is not None else DB_PATH.resolve()
        is_default_db = target_db == DB_PATH.resolve()
        db_key = str(target_db)

        stamp = get_db_file_stamp(target_db)
        with get_db_connection(target_db) as conn:
            row = conn.execute(
                "SELECT COUNT(id), COALESCE(MAX(id), 0) FROM tracks WHERE status = 'COMPLETED';"
            ).fetchone()
            sig = (int(row[0] or 0), int(row[1] or 0), stamp) if row else (0, 0, stamp)

        with self._lock:
            cached = self._caches.get(db_key)
            if cached is not None and cached[0] == sig:
                return cached[1]

        snap = self._build_snapshot(target_db, is_default_db)
        with self._lock:
            if len(self._caches) > 4:
                self._caches.clear()
            self._caches[db_key] = (sig, snap)
        return snap

    def _build_snapshot(self, target_db: Path, is_default_db: bool) -> Dict[str, Any]:
        t0 = time.perf_counter()

        if is_default_db:
            _acoustic_store.ensure_loaded()
            select_acoustic_cols = ""
        else:
            select_acoustic_cols = ", t.mert_embedding_blob, t.deep_embedding_blob"

        with get_db_connection(target_db) as conn:
            rows = conn.execute(
                f"""
                SELECT
                    t.id,
                    t.title,
                    t.artist,
                    t.album,
                    t.genre,
                    COALESCE(t.macro_genre, '') AS macro_genre,
                    COALESCE(t.clean_subgenres_json, '[]') AS clean_subgenres_json,
                    t.year,
                    t.file_name,
                    t.camelot_code,
                    t.musical_key,
                    COALESCE(t.user_play_count, 0) AS user_play_count,
                    COALESCE(t.user_rating, 0.0) AS user_rating,
                    t.scalar_metrics_json,
                    tl.lyric_valence,
                    COALESCE(lmt.name, '') AS macro_theme,
                    tl.lyric_embedding_blob
                    {select_acoustic_cols}
                FROM tracks t
                LEFT JOIN track_lyrics tl ON tl.track_id = t.id
                LEFT JOIN lyric_macro_themes lmt ON lmt.id = tl.macro_theme_id
                WHERE t.status = 'COMPLETED'
                ORDER BY t.id ASC;
                """
            ).fetchall()

        n = len(rows)
        if n == 0:
            return {
                "n": 0,
                "track_ids": np.empty(0, dtype=np.int32),
                "id_to_idx": {},
                "tracks": [],
                "search_blobs": [],
                "mert_norm": np.empty((0, MERT_EMBEDDING_DIM), dtype=np.float16),
                "clap_norm": np.empty((0, CLAP_EMBEDDING_DIM), dtype=np.float16),
                "dsp_norm": np.empty((0, len(DSP_FEATURE_KEYS)), dtype=np.float32),
                "e5_norm": np.empty((0, E5_EMBEDDING_DIM), dtype=np.float16),
                "has_mert": np.empty(0, dtype=np.bool_),
                "has_clap": np.empty(0, dtype=np.bool_),
                "has_e5": np.empty(0, dtype=np.bool_),
                "bpm": np.empty(0, dtype=np.float32),
                "energy": np.empty(0, dtype=np.float32),
                "brightness": np.empty(0, dtype=np.float32),
                "valence": np.empty(0, dtype=np.float32),
                "has_valence": np.empty(0, dtype=np.bool_),
                "camelot_codes": [],
                "artist_norms": [],
                "album_norms": [],
            }

        track_ids = np.zeros(n, dtype=np.int32)
        id_to_idx: Dict[int, int] = {}
        tracks: List[Dict[str, Any]] = []
        search_blobs: List[str] = []
        artist_norms: List[str] = []
        album_norms: List[str] = []
        camelot_codes: List[str] = []

        dsp_raw = np.full((n, len(DSP_FEATURE_KEYS)), np.nan, dtype=np.float64)
        e5_mat = np.zeros((n, E5_EMBEDDING_DIM), dtype=np.float32)
        has_e5 = np.zeros(n, dtype=np.bool_)

        mert_mat = np.zeros((n, MERT_EMBEDDING_DIM), dtype=np.float16)
        clap_mat = np.zeros((n, CLAP_EMBEDDING_DIM), dtype=np.float16)
        has_mert = np.zeros(n, dtype=np.bool_)
        has_clap = np.zeros(n, dtype=np.bool_)

        local_mert_tmp: Optional[np.ndarray] = None
        local_clap_tmp: Optional[np.ndarray] = None
        if not is_default_db:
            local_mert_tmp = np.zeros((n, MERT_EMBEDDING_DIM), dtype=np.float32)
            local_clap_tmp = np.zeros((n, CLAP_EMBEDDING_DIM), dtype=np.float32)

        bpm_arr = np.zeros(n, dtype=np.float32)
        lufs_arr = np.full(n, np.nan, dtype=np.float32)
        centroid_arr = np.full(n, np.nan, dtype=np.float32)
        onset_arr = np.full(n, np.nan, dtype=np.float32)
        valence_arr = np.zeros(n, dtype=np.float32)
        has_valence = np.zeros(n, dtype=np.bool_)

        for i, r in enumerate(rows):
            tid = int(r["id"])
            track_ids[i] = tid
            id_to_idx[tid] = i

            title = str(r["title"] or "").strip() or Path(str(r["file_name"] or "")).stem
            artist = str(r["artist"] or "").strip() or "Unknown Artist"
            album = str(r["album"] or "").strip() or "Unknown Album"
            genre = str(r["genre"] or "").strip()
            macro_genre = str(r["macro_genre"] or "").strip()
            if not genre:
                try:
                    subg = json.loads(str(r["clean_subgenres_json"] or "[]"))
                    if isinstance(subg, list) and subg:
                        genre = str(subg[0]).strip()
                except Exception:
                    pass
                if not genre:
                    genre = macro_genre
            year = int(r["year"]) if r["year"] else None
            camelot = str(r["camelot_code"] or "").strip().upper()
            musical_key = str(r["musical_key"] or "").strip()
            macro_theme = str(r["macro_theme"] or "").strip()
            plays = int(r["user_play_count"] or 0)
            rating = round(float(r["user_rating"] or 0.0), 2)

            duration_sec = 0.0
            bpm = 0.0
            lufs_val: Optional[float] = None
            sm: Dict[str, Any] = {}
            sm_raw = r["scalar_metrics_json"]
            if sm_raw and sm_raw != "{}":
                try:
                    parsed = json.loads(sm_raw)
                    if isinstance(parsed, dict):
                        sm = parsed
                except Exception:
                    sm = {}

            duration_sec = float(sm.get("duration_sec") or 0.0)
            bpm = float(sm.get("bpm") or 0.0)
            if sm.get("lufs_integrated_approx") is not None:
                try:
                    lufs_val = float(sm.get("lufs_integrated_approx"))
                except Exception:
                    lufs_val = None

            bpm_arr[i] = bpm if bpm > 0 else 0.0
            if lufs_val is not None and math.isfinite(lufs_val):
                lufs_arr[i] = lufs_val
            if sm.get("spectral_centroid_mean") is not None:
                try:
                    sc = float(sm.get("spectral_centroid_mean"))
                    if math.isfinite(sc):
                        centroid_arr[i] = sc
                except Exception:
                    pass
            if sm.get("onset_strength_mean") is not None:
                try:
                    os_val = float(sm.get("onset_strength_mean"))
                    if math.isfinite(os_val):
                        onset_arr[i] = os_val
                except Exception:
                    pass

            for col_j, key_name in enumerate(DSP_FEATURE_KEYS):
                val = sm.get(key_name)
                if val is not None:
                    try:
                        fval = float(val)
                        if math.isfinite(fval):
                            dsp_raw[i, col_j] = fval
                    except Exception:
                        pass

            lv = r["lyric_valence"]
            if lv is not None:
                try:
                    lv_f = float(lv)
                    if math.isfinite(lv_f):
                        valence_arr[i] = float(np.clip(lv_f, -1.0, 1.0))
                        has_valence[i] = True
                except Exception:
                    pass

            e5_blob = r["lyric_embedding_blob"]
            if e5_blob and len(e5_blob) == E5_EMBEDDING_DIM * 4:
                vec_e = np.frombuffer(e5_blob, dtype=np.float32)
                norm_e = float(np.linalg.norm(vec_e))
                if norm_e > 1e-6 and np.isfinite(norm_e):
                    e5_mat[i] = vec_e
                    has_e5[i] = True

            if is_default_db:
                a_idx = _acoustic_store.id_to_idx.get(tid)
                if a_idx is not None:
                    if _acoustic_store.has_mert[a_idx]:
                        mert_mat[i] = _acoustic_store.mert_norm[a_idx]
                        has_mert[i] = True
                    if _acoustic_store.has_clap[a_idx]:
                        clap_mat[i] = _acoustic_store.clap_norm[a_idx]
                        has_clap[i] = True
            else:
                mb = r["mert_embedding_blob"]
                if mb and len(mb) == MERT_EMBEDDING_DIM * 4 and local_mert_tmp is not None:
                    vec_m = np.frombuffer(mb, dtype=np.float32)
                    norm_m = float(np.linalg.norm(vec_m))
                    if norm_m > 1e-6 and np.isfinite(norm_m):
                        local_mert_tmp[i] = vec_m
                        has_mert[i] = True
                cb = r["deep_embedding_blob"]
                if cb and len(cb) == CLAP_EMBEDDING_DIM * 4 and local_clap_tmp is not None:
                    vec_c = np.frombuffer(cb, dtype=np.float32)
                    norm_c = float(np.linalg.norm(vec_c))
                    if norm_c > 1e-6 and np.isfinite(norm_c):
                        local_clap_tmp[i] = vec_c
                        has_clap[i] = True

            art_norm = normalize_lastfm_text(artist, strip_editions=True) or _strip_accents_lower(artist)
            alb_norm = normalize_lastfm_text(album, strip_editions=True) or _strip_accents_lower(album)
            artist_norms.append(art_norm)
            album_norms.append(alb_norm)
            camelot_codes.append(camelot)
            search_blobs.append(
                _strip_accents_lower(
                    f"{title} {artist} {album} {genre} {macro_genre} {camelot} {year or ''}"
                )
            )

            tracks.append(
                {
                    "id": tid,
                    "title": title,
                    "artist": artist,
                    "album": album,
                    "genre": genre,
                    "macro_genre": macro_genre,
                    "year": year,
                    "duration_sec": round(duration_sec, 1),
                    "bpm": round(bpm, 1),
                    "camelot_code": camelot,
                    "musical_key": musical_key,
                    "lufs": round(lufs_val, 1) if lufs_val is not None and math.isfinite(lufs_val) else None,
                    "lyric_valence": round(float(valence_arr[i]), 3) if has_valence[i] else None,
                    "macro_theme": macro_theme,
                    "user_play_count": plays,
                    "user_rating": rating,
                }
            )

        if not is_default_db and local_mert_tmp is not None and local_clap_tmp is not None:
            mert_mat = _center_and_normalize_matrix(local_mert_tmp, has_mert).astype(np.float16)
            clap_mat = _center_and_normalize_matrix(local_clap_tmp, has_clap).astype(np.float16)

        e5_norm = _center_and_normalize_matrix(e5_mat, has_e5).astype(np.float16)

        # Escalado robusto (mediana + rango P5..P95) para DSP continuo -> vector unitario
        dsp_scaled = np.zeros((n, len(DSP_FEATURE_KEYS)), dtype=np.float32)
        for col_j in range(len(DSP_FEATURE_KEYS)):
            col = dsp_raw[:, col_j]
            valid = np.isfinite(col)
            if not np.any(valid):
                continue
            vals = col[valid]
            med = float(np.median(vals))
            p5, p95 = np.percentile(vals, [5.0, 95.0])
            span = float(p95 - p5)
            filled = np.where(valid, col, med)
            if span > 1e-6:
                scaled_col = np.clip((filled - med) / span, -3.0, 3.0)
            else:
                scaled_col = np.zeros(n, dtype=np.float64)
            dsp_scaled[:, col_j] = scaled_col.astype(np.float32)

        dsp_norms_row = np.linalg.norm(dsp_scaled, axis=1, keepdims=True)
        has_dsp = (dsp_norms_row[:, 0] > 1e-6)
        if np.any(has_dsp):
            dsp_scaled[has_dsp] = dsp_scaled[has_dsp] / np.maximum(dsp_norms_row[has_dsp], 1e-6)

        # Métricas visuales normalizadas [0..1] para gráfica de energía y brillo
        energy_arr = _percentile_unit_scale(lufs_arr, onset_arr)
        brightness_arr = _percentile_unit_scale(centroid_arr, None)

        logger.debug("Snapshot de Experimentos construido (%d pistas en %.2fs)", n, time.perf_counter() - t0)

        return {
            "n": n,
            "track_ids": track_ids,
            "id_to_idx": id_to_idx,
            "tracks": tracks,
            "search_blobs": search_blobs,
            "mert_norm": mert_mat,
            "clap_norm": clap_mat,
            "dsp_norm": dsp_scaled.astype(np.float32, copy=False),
            "e5_norm": e5_norm,
            "has_mert": has_mert,
            "has_clap": has_clap,
            "has_e5": has_e5,
            "bpm": bpm_arr,
            "energy": energy_arr,
            "brightness": brightness_arr,
            "valence": valence_arr,
            "has_valence": has_valence,
            "camelot_codes": camelot_codes,
            "artist_norms": artist_norms,
            "album_norms": album_norms,
        }


def _percentile_unit_scale(primary: np.ndarray, secondary: Optional[np.ndarray]) -> np.ndarray:
    n = len(primary)
    out = np.full(n, 0.5, dtype=np.float32)
    valid = np.isfinite(primary)
    if np.sum(valid) >= 2:
        p5, p95 = np.percentile(primary[valid], [5.0, 95.0])
        span = float(p95 - p5)
        if span > 1e-6:
            out[valid] = np.clip((primary[valid] - p5) / span, 0.0, 1.0)
    if secondary is not None:
        valid2 = np.isfinite(secondary)
        if np.sum(valid2) >= 2:
            p5_2, p95_2 = np.percentile(secondary[valid2], [5.0, 95.0])
            span2 = float(p95_2 - p5_2)
            if span2 > 1e-6:
                sec_norm = np.clip((secondary[valid2] - p5_2) / span2, 0.0, 1.0)
                both = valid & valid2
                only2 = (~valid) & valid2
                out[both] = 0.65 * out[both] + 0.35 * sec_norm[valid[valid2]]
                out[only2] = sec_norm[~valid[valid2]]
    return np.round(out, 3)


_snapshot_store = _ExperimentsSnapshotStore()


def invalidate_experiments_cache() -> None:
    """Invalida la caché en memoria de Experimentos."""
    _snapshot_store.invalidate()


def _to_picker_item(snap: Dict[str, Any], idx: int) -> Dict[str, Any]:
    tr = snap["tracks"][idx]
    return {
        "id": tr["id"],
        "title": tr["title"],
        "artist": tr["artist"],
        "album": tr["album"],
        "genre": tr["genre"],
        "macro_genre": tr["macro_genre"],
        "year": tr["year"],
        "duration_sec": tr["duration_sec"],
        "bpm": tr["bpm"],
        "camelot_code": tr["camelot_code"],
        "has_mert": bool(snap["has_mert"][idx]),
        "has_clap": bool(snap["has_clap"][idx]),
        "has_lyrics": bool(snap["has_e5"][idx]),
    }


def search_experiment_tracks(
    query: str = "",
    limit: int = 25,
    random_pair: bool = False,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Búsqueda multi-token instantánea o selección de un par contrastado aleatorio."""
    snap = _snapshot_store.get_snapshot(db_path=db_path)
    n = int(snap["n"])
    if n == 0:
        return []

    if random_pair:
        if n == 1:
            return [_to_picker_item(snap, 0)]
        rng = random.Random()
        rich_pool = [
            i
            for i in range(n)
            if bool(snap["has_mert"][i]) or bool(snap["has_clap"][i])
        ]
        pool = rich_pool if len(rich_pool) >= 2 else list(range(n))
        idx_a = rng.choice(pool)
        art_a = snap["artist_norms"][idx_a]

        candidates = rng.sample(pool, k=min(len(pool), 40))
        candidates = [c for c in candidates if c != idx_a]
        if not candidates:
            candidates = [i for i in range(n) if i != idx_a]

        # Elegir un destino B de otro artista con contraste interesante (similitud moderada/baja)
        best_b = candidates[0]
        best_score = -1.0
        for c in candidates:
            diff_art = 1.0 if snap["artist_norms"][c] != art_a else 0.0
            sim = _quick_acoustic_sim(snap, idx_a, c)
            # Premia contraste real (similitud entre 0.15 y 0.65) y distinto artista
            contrast_score = diff_art * 0.5 + (1.0 - abs(sim - 0.38))
            if contrast_score > best_score:
                best_score = contrast_score
                best_b = c
        return [_to_picker_item(snap, idx_a), _to_picker_item(snap, best_b)]

    tokens = [t for t in _strip_accents_lower(query).split() if t]
    blobs = snap["search_blobs"]
    matched_indices: List[int] = []
    if not tokens:
        # Priorizar pistas con más señales (MERT/CLAP/letras) al mostrar sugerencias iniciales
        scored = []
        for i in range(n):
            richness = (
                (2 if snap["has_mert"][i] else 0)
                + (2 if snap["has_clap"][i] else 0)
                + (1 if snap["has_e5"][i] else 0)
            )
            scored.append((richness, -snap["tracks"][i]["user_play_count"], i))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        matched_indices = [x[2] for x in scored[:limit]]
    else:
        for i, blob in enumerate(blobs):
            if all(tok in blob for tok in tokens):
                matched_indices.append(i)
                if len(matched_indices) >= limit:
                    break

    return [_to_picker_item(snap, i) for i in matched_indices]


def _quick_acoustic_sim(snap: Dict[str, Any], idx_a: int, idx_b: int) -> float:
    sims: List[float] = []
    if snap["has_mert"][idx_a] and snap["has_mert"][idx_b]:
        c = float(
            np.dot(
                snap["mert_norm"][idx_a].astype(np.float32),
                snap["mert_norm"][idx_b].astype(np.float32),
            )
        )
        sims.append(float(np.clip((c + 1.0) * 0.5, 0.0, 1.0)))
    if snap["has_clap"][idx_a] and snap["has_clap"][idx_b]:
        c = float(
            np.dot(
                snap["clap_norm"][idx_a].astype(np.float32),
                snap["clap_norm"][idx_b].astype(np.float32),
            )
        )
        sims.append(float(np.clip((c + 1.0) * 0.5, 0.0, 1.0)))
    if not sims:
        c = float(np.dot(snap["dsp_norm"][idx_a], snap["dsp_norm"][idx_b]))
        sims.append(float(np.clip((c + 1.0) * 0.5, 0.0, 1.0)))
    return float(sum(sims) / len(sims))


def _resolve_active_weights(
    snap: Dict[str, Any],
    idx_a: int,
    idx_b: int,
    mode: str,
) -> Tuple[Dict[str, float], List[str]]:
    base = dict(MODE_BASE_WEIGHTS.get(mode, MODE_BASE_WEIGHTS["hybrid"]))
    active: Dict[str, float] = {}
    modalities_used: List[str] = ["DSP Acústico"]

    if snap["has_mert"][idx_a] and snap["has_mert"][idx_b] and base["mert"] > 0:
        active["mert"] = base["mert"]
        modalities_used.insert(0, "MERT 1024D")
    if snap["has_clap"][idx_a] and snap["has_clap"][idx_b] and base["clap"] > 0:
        active["clap"] = base["clap"]
        modalities_used.insert(1 if "MERT 1024D" in modalities_used else 0, "CLAP 512D")

    active["dsp"] = max(base["dsp"], 0.12)

    if snap["has_e5"][idx_a] and snap["has_e5"][idx_b] and base["e5"] > 0:
        active["e5"] = base["e5"]
        modalities_used.append("Letras E5")
    if snap["bpm"][idx_a] > 0 and snap["bpm"][idx_b] > 0 and base["bpm"] > 0:
        active["bpm"] = base["bpm"]
        modalities_used.append("BPM")
    if (
        _parse_camelot(snap["camelot_codes"][idx_a]) is not None
        and _parse_camelot(snap["camelot_codes"][idx_b]) is not None
        and base["camelot"] > 0
    ):
        active["camelot"] = base["camelot"]
        modalities_used.append("Rueda Camelot")
    if snap["has_valence"][idx_a] and snap["has_valence"][idx_b] and base["valence"] > 0:
        active["valence"] = base["valence"]
        modalities_used.append("Valencia Lírica")

    total = sum(active.values())
    if total <= 1e-8:
        active = {"dsp": 1.0}
    else:
        active = {k: v / total for k, v in active.items()}
    return active, modalities_used


def _pairwise_coherence(
    snap: Dict[str, Any],
    idx_u: int,
    idx_v: int,
    weights: Dict[str, float],
) -> Dict[str, Any]:
    weighted_sum = 0.0
    weight_used = 0.0

    acoustic_parts: List[Tuple[float, float]] = []

    if weights.get("mert", 0.0) > 0 and snap["has_mert"][idx_u] and snap["has_mert"][idx_v]:
        cos_m = float(
            np.dot(
                snap["mert_norm"][idx_u].astype(np.float32),
                snap["mert_norm"][idx_v].astype(np.float32),
            )
        )
        s_m = float(np.clip((cos_m + 1.0) * 0.5, 0.0, 1.0))
        w = weights["mert"]
        weighted_sum += w * s_m
        weight_used += w
        acoustic_parts.append((w, s_m))

    if weights.get("clap", 0.0) > 0 and snap["has_clap"][idx_u] and snap["has_clap"][idx_v]:
        cos_c = float(
            np.dot(
                snap["clap_norm"][idx_u].astype(np.float32),
                snap["clap_norm"][idx_v].astype(np.float32),
            )
        )
        s_c = float(np.clip((cos_c + 1.0) * 0.5, 0.0, 1.0))
        w = weights["clap"]
        weighted_sum += w * s_c
        weight_used += w
        acoustic_parts.append((w, s_c))

    cos_d = float(np.dot(snap["dsp_norm"][idx_u], snap["dsp_norm"][idx_v]))
    s_d = float(np.clip((cos_d + 1.0) * 0.5, 0.0, 1.0))
    w_dsp = weights.get("dsp", 0.14)
    weighted_sum += w_dsp * s_d
    weight_used += w_dsp
    acoustic_parts.append((w_dsp, s_d))

    lyric_sim: Optional[float] = None
    if snap["has_e5"][idx_u] and snap["has_e5"][idx_v]:
        cos_e = float(
            np.dot(
                snap["e5_norm"][idx_u].astype(np.float32),
                snap["e5_norm"][idx_v].astype(np.float32),
            )
        )
        lyric_sim = float(np.clip((cos_e + 1.0) * 0.5, 0.0, 1.0))
        w_e5 = weights.get("e5", 0.0)
        if w_e5 > 0:
            weighted_sum += w_e5 * lyric_sim
            weight_used += w_e5

    bpm_score, bpm_delta = _octave_aligned_bpm_score(
        float(snap["bpm"][idx_u]),
        float(snap["bpm"][idx_v]),
    )
    if weights.get("bpm", 0.0) > 0 and snap["bpm"][idx_u] > 0 and snap["bpm"][idx_v] > 0:
        w_b = weights["bpm"]
        weighted_sum += w_b * bpm_score
        weight_used += w_b

    cam_score, cam_rel = _camelot_compatibility(
        snap["camelot_codes"][idx_u],
        snap["camelot_codes"][idx_v],
    )
    if (
        weights.get("camelot", 0.0) > 0
        and _parse_camelot(snap["camelot_codes"][idx_u]) is not None
        and _parse_camelot(snap["camelot_codes"][idx_v]) is not None
    ):
        w_cam = weights["camelot"]
        weighted_sum += w_cam * cam_score
        weight_used += w_cam

    if weights.get("valence", 0.0) > 0 and snap["has_valence"][idx_u] and snap["has_valence"][idx_v]:
        val_diff = abs(float(snap["valence"][idx_u]) - float(snap["valence"][idx_v]))
        val_score = float(np.clip(1.0 - val_diff * 0.5, 0.0, 1.0))
        w_val = weights["valence"]
        weighted_sum += w_val * val_score
        weight_used += w_val

    overall = float(weighted_sum / max(weight_used, 1e-6))
    ac_denom = sum(p[0] for p in acoustic_parts)
    acoustic_sim = float(sum(p[0] * p[1] for p in acoustic_parts) / max(ac_denom, 1e-6))

    notes: List[str] = []
    if acoustic_sim >= 0.78:
        notes.append("Timbre muy afín")
    elif acoustic_sim >= 0.62:
        notes.append("Textura compatible")
    if snap["bpm"][idx_u] > 0 and snap["bpm"][idx_v] > 0:
        if abs(bpm_delta) <= 4.0:
            notes.append("Pulso continuo")
        elif bpm_score >= 0.85:
            notes.append("Pulso en octava (½×/2×)")
        else:
            sign = "+" if bpm_delta > 0 else ""
            notes.append(f"{sign}{bpm_delta:.0f} BPM")
    if cam_score >= 0.80 and cam_rel != "Sin clave":
        notes.append(cam_rel)
    if lyric_sim is not None and lyric_sim >= 0.75:
        notes.append("Afinidad lírica")
    if not notes:
        notes.append("Puente progresivo")

    return {
        "overall_coherence": round(overall, 4),
        "acoustic_sim": round(acoustic_sim, 4),
        "bpm_delta": round(bpm_delta, 1) if (snap["bpm"][idx_u] > 0 and snap["bpm"][idx_v] > 0) else None,
        "camelot_relation": cam_rel,
        "lyric_sim": round(lyric_sim, 4) if lyric_sim is not None else None,
        "bridge_note": " · ".join(notes[:3]),
    }


def _compute_waypoint_scores(
    snap: Dict[str, Any],
    idx_a: int,
    idx_b: int,
    t: float,
    weights: Dict[str, float],
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Calcula el vector [0..1] de afinidad de todas las pistas al waypoint interpolado t."""
    n = int(snap["n"])
    scores = np.zeros(n, dtype=np.float32)
    denom = np.zeros(n, dtype=np.float32)

    # Dirección DSP siempre disponible para medir progresión monótona A -> B
    dsp_a = snap["dsp_norm"][idx_a]
    dsp_b = snap["dsp_norm"][idx_b]
    wp_dsp = _slerp_unit(dsp_a, dsp_b, t)
    sim_dsp = np.clip((snap["dsp_norm"] @ wp_dsp + 1.0) * 0.5, 0.0, 1.0)
    w_dsp = float(weights.get("dsp", 0.14))
    scores += w_dsp * sim_dsp
    denom += w_dsp

    # Progreso direccional combinado en las modalidades neuronales activas
    progress_acc = np.zeros(n, dtype=np.float32)
    progress_w = 0.0

    def _add_vec_modality(key: str, mat_key: str, has_key: str) -> None:
        nonlocal progress_acc, progress_w
        w = float(weights.get(key, 0.0))
        if w <= 0.0:
            return
        has_arr = snap[has_key]
        if not (has_arr[idx_a] and has_arr[idx_b]):
            return
        mat = snap[mat_key]
        ua = mat[idx_a].astype(np.float32)
        ub = mat[idx_b].astype(np.float32)
        wp = _slerp_unit(ua, ub, t)
        sim_wp = np.clip((mat.astype(np.float32) @ wp + 1.0) * 0.5, 0.0, 1.0)
        scores[has_arr] += w * sim_wp[has_arr]
        denom[has_arr] += w

        # Penalización suave si la pista está más cerca de B cuando t<0.35 o más cerca de A cuando t>0.65
        sim_a = np.clip((mat.astype(np.float32) @ ua + 1.0) * 0.5, 0.0, 1.0)
        sim_b = np.clip((mat.astype(np.float32) @ ub + 1.0) * 0.5, 0.0, 1.0)
        rel_pos = (sim_b - sim_a + 1.0) * 0.5  # ~0 cerca de A, ~1 cerca de B
        pos_fit = 1.0 - np.abs(rel_pos - t)
        progress_acc[has_arr] += w * pos_fit[has_arr]
        progress_w += w

    _add_vec_modality("mert", "mert_norm", "has_mert")
    _add_vec_modality("clap", "clap_norm", "has_clap")
    _add_vec_modality("e5", "e5_norm", "has_e5")

    w_bpm = float(weights.get("bpm", 0.0))
    if w_bpm > 0.0 and snap["bpm"][idx_a] > 0.0 and snap["bpm"][idx_b] > 0.0:
        target_bpm = _align_target_bpm(float(snap["bpm"][idx_a]), float(snap["bpm"][idx_b]), t)
        bpm_arr = snap["bpm"]
        valid_bpm = bpm_arr > 0.0
        rel_1 = np.abs(bpm_arr - target_bpm) / np.maximum(bpm_arr, target_bpm, dtype=np.float32)
        rel_2 = np.abs(bpm_arr * 2.0 - target_bpm) / np.maximum(bpm_arr * 2.0, target_bpm, dtype=np.float32)
        rel_h = np.abs(bpm_arr * 0.5 - target_bpm) / np.maximum(bpm_arr * 0.5, target_bpm, dtype=np.float32)
        best_rel = np.minimum(rel_1, np.minimum(rel_2, rel_h))
        bpm_scores = np.exp(-((best_rel / 0.14) ** 2)).astype(np.float32)
        scores[valid_bpm] += w_bpm * bpm_scores[valid_bpm]
        denom[valid_bpm] += w_bpm

    w_cam = float(weights.get("camelot", 0.0))
    if w_cam > 0.0:
        cam_a = snap["camelot_codes"][idx_a]
        cam_b = snap["camelot_codes"][idx_b]
        if _parse_camelot(cam_a) is not None and _parse_camelot(cam_b) is not None:
            cam_scores = np.zeros(n, dtype=np.float32)
            has_cam = np.zeros(n, dtype=np.bool_)
            for i, code in enumerate(snap["camelot_codes"]):
                if _parse_camelot(code) is not None:
                    sa, _ = _camelot_compatibility(cam_a, code)
                    sb, _ = _camelot_compatibility(cam_b, code)
                    cam_scores[i] = (1.0 - t) * sa + t * sb
                    has_cam[i] = True
            scores[has_cam] += w_cam * cam_scores[has_cam]
            denom[has_cam] += w_cam

    w_val = float(weights.get("valence", 0.0))
    if w_val > 0.0 and snap["has_valence"][idx_a] and snap["has_valence"][idx_b]:
        target_val = (1.0 - t) * float(snap["valence"][idx_a]) + t * float(snap["valence"][idx_b])
        has_v = snap["has_valence"]
        val_scores = np.clip(1.0 - np.abs(snap["valence"] - target_val) * 0.5, 0.0, 1.0)
        scores[has_v] += w_val * val_scores[has_v]
        denom[has_v] += w_val

    out = np.where(denom > 1e-6, scores / np.maximum(denom, 1e-6), 0.0)
    if progress_w > 1e-6:
        out = 0.88 * out + 0.12 * (progress_acc / progress_w)

    # Pequeña penalización si faltan embeddings neuronales cuando A y B sí los tienen
    if weights.get("mert", 0.0) > 0.15:
        out = np.where(snap["has_mert"], out, out * 0.88)
    if weights.get("clap", 0.0) > 0.15:
        out = np.where(snap["has_clap"], out, out * 0.90)
    if weights.get("e5", 0.0) > 0.20:
        out = np.where(snap["has_e5"], out, out * 0.85)

    out = np.where(valid_mask, out, -1.0)
    return out.astype(np.float32, copy=False)


def _format_step_item(
    snap: Dict[str, Any],
    idx: int,
    position_index: int,
    role: str,
    progress_pct: float,
    step_from_prev: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    tr = snap["tracks"][idx]
    return {
        "track_id": tr["id"],
        "position_index": position_index,
        "role": role,
        "progress_pct": round(progress_pct, 1),
        "title": tr["title"],
        "artist": tr["artist"],
        "album": tr["album"],
        "genre": tr["genre"],
        "macro_genre": tr["macro_genre"],
        "year": tr["year"],
        "duration_sec": tr["duration_sec"],
        "bpm": tr["bpm"],
        "camelot_code": tr["camelot_code"],
        "musical_key": tr["musical_key"],
        "energy": float(snap["energy"][idx]),
        "brightness": float(snap["brightness"][idx]),
        "lufs": tr["lufs"],
        "lyric_valence": tr["lyric_valence"],
        "macro_theme": tr["macro_theme"],
        "user_play_count": tr["user_play_count"],
        "user_rating": tr["user_rating"],
        "step_from_prev": step_from_prev,
    }


def compute_track_transition(
    start_track_id: int,
    end_track_id: int,
    steps: int = 5,
    mode: str = "hybrid",
    avoid_same_artist: bool = True,
    excluded_track_ids: Optional[List[int]] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Calcula una transición musical de `steps` pistas puente entre A y B."""
    t0 = time.perf_counter()
    if int(start_track_id) == int(end_track_id):
        raise ValueError("La canción de origen y la de destino deben ser distintas.")
    if mode not in MODE_BASE_WEIGHTS:
        raise ValueError(f"Modo de transición desconocido: {mode}")

    snap = _snapshot_store.get_snapshot(db_path=db_path)
    id_to_idx: Dict[int, int] = snap["id_to_idx"]
    if int(start_track_id) not in id_to_idx:
        raise KeyError(f"La canción origen (id={start_track_id}) no existe o no está analizada.")
    if int(end_track_id) not in id_to_idx:
        raise KeyError(f"La canción destino (id={end_track_id}) no existe o no está analizada.")

    idx_a = id_to_idx[int(start_track_id)]
    idx_b = id_to_idx[int(end_track_id)]
    n = int(snap["n"])

    excluded_set: Set[int] = {int(start_track_id), int(end_track_id)}
    if excluded_track_ids:
        excluded_set.update(int(x) for x in excluded_track_ids)

    valid_mask = np.ones(n, dtype=np.bool_)
    for ex_id in excluded_set:
        ex_idx = id_to_idx.get(ex_id)
        if ex_idx is not None:
            valid_mask[ex_idx] = False

    available_indices = np.flatnonzero(valid_mask)
    actual_steps = min(int(steps), len(available_indices))

    weights, modalities_used = _resolve_active_weights(snap, idx_a, idx_b, mode)
    direct_diag = _pairwise_coherence(snap, idx_a, idx_b, weights)
    direct_similarity = float(direct_diag["overall_coherence"])

    bridge_indices: List[int] = []
    if actual_steps > 0:
        pool_k = min(90, len(available_indices))
        step_candidates: List[List[Tuple[int, float]]] = []
        for k in range(actual_steps):
            t_k = (k + 1) / (actual_steps + 1)
            wp_scores = _compute_waypoint_scores(snap, idx_a, idx_b, t_k, weights, valid_mask)
            if pool_k == len(available_indices):
                top_local = available_indices[np.argsort(-wp_scores[available_indices])]
            else:
                part = np.argpartition(-wp_scores, pool_k - 1)[:pool_k]
                top_local = part[np.argsort(-wp_scores[part])]
            step_candidates.append([(int(idx), float(wp_scores[idx])) for idx in top_local if valid_mask[idx]])

        # Beam Search / Viterbi con ancho 32 optimizando trayectoria + enlaces adyacentes
        beam_width = 32
        start_art = snap["artist_norms"][idx_a]
        end_art = snap["artist_norms"][idx_b]
        # Estado: (score_acumulado, lista_indices, set_indices, set_artistas)
        beams: List[Tuple[float, List[int], Set[int], Set[str]]] = [
            (0.0, [], {idx_a, idx_b}, {start_art, end_art})
        ]

        pair_cache: Dict[Tuple[int, int], float] = {}

        def _get_pair_score(u: int, v: int) -> float:
            key = (u, v) if u < v else (v, u)
            cached = pair_cache.get(key)
            if cached is not None:
                return cached
            val = float(_pairwise_coherence(snap, u, v, weights)["overall_coherence"])
            pair_cache[key] = val
            return val

        for k in range(actual_steps):
            cands = step_candidates[k]
            next_beams: List[Tuple[float, List[int], Set[int], Set[str]]] = []
            is_last = k == (actual_steps - 1)

            for acc_score, path, used_set, used_artists in beams:
                prev_idx = path[-1] if path else idx_a
                prev_alb = snap["album_norms"][prev_idx]

                for cand_idx, wp_sc in cands:
                    if cand_idx in used_set:
                        continue
                    pair_sc = _get_pair_score(prev_idx, cand_idx)
                    step_score = 0.52 * wp_sc + 0.48 * pair_sc

                    cand_art = snap["artist_norms"][cand_idx]
                    if avoid_same_artist:
                        if cand_art and cand_art in used_artists:
                            step_score -= 0.42
                        elif snap["album_norms"][cand_idx] and snap["album_norms"][cand_idx] == prev_alb:
                            step_score -= 0.06

                    if is_last:
                        end_pair_sc = _get_pair_score(cand_idx, idx_b)
                        step_score += 0.48 * end_pair_sc

                    new_used = set(used_set)
                    new_used.add(cand_idx)
                    new_artists = set(used_artists)
                    if cand_art:
                        new_artists.add(cand_art)
                    next_beams.append((acc_score + step_score, path + [cand_idx], new_used, new_artists))

            if not next_beams:
                break
            next_beams.sort(key=lambda b: b[0], reverse=True)
            beams = next_beams[:beam_width]

        if beams:
            bridge_indices = beams[0][1]

    sequence_indices = [idx_a] + bridge_indices + [idx_b]
    total_count = len(sequence_indices)

    items: List[Dict[str, Any]] = []
    step_coherences: List[float] = []
    total_duration = 0.0

    for pos, idx in enumerate(sequence_indices):
        role = "start" if pos == 0 else ("end" if pos == total_count - 1 else "bridge")
        progress_pct = (pos / max(1, total_count - 1)) * 100.0
        diag = None
        if pos > 0:
            diag = _pairwise_coherence(snap, sequence_indices[pos - 1], idx, weights)
            step_coherences.append(float(diag["overall_coherence"]))
        total_duration += float(snap["tracks"][idx]["duration_sec"] or 0.0)
        items.append(
            _format_step_item(
                snap=snap,
                idx=idx,
                position_index=pos,
                role=role,
                progress_pct=progress_pct,
                step_from_prev=diag,
            )
        )

    mean_coh = sum(step_coherences) / len(step_coherences) if step_coherences else direct_similarity
    min_coh = min(step_coherences) if step_coherences else direct_similarity
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "start_track_id": int(start_track_id),
        "end_track_id": int(end_track_id),
        "requested_steps": int(steps),
        "actual_steps": len(bridge_indices),
        "mode": mode,
        "avoid_same_artist": bool(avoid_same_artist),
        "direct_similarity": round(direct_similarity, 4),
        "mean_step_coherence": round(mean_coh, 4),
        "min_step_coherence": round(min_coh, 4),
        "total_duration_sec": round(total_duration, 1),
        "modalities_used": modalities_used,
        "execution_time_ms": round(elapsed_ms, 1),
        "items": items,
    }


def find_most_dissimilar_track(
    track_id: int,
    mode: str = "hybrid",
    avoid_same_artist: bool = True,
    excluded_track_ids: Optional[List[int]] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Encuentra la canción más distinta de la biblioteca respecto a `track_id`."""
    if mode not in MODE_BASE_WEIGHTS:
        raise ValueError(f"Modo de transición desconocido: {mode}")

    snap = _snapshot_store.get_snapshot(db_path=db_path)
    n = int(snap["n"])
    if n < 2:
        raise ValueError("Se necesitan al menos 2 canciones analizadas para buscar una opuesta.")

    id_to_idx: Dict[int, int] = snap["id_to_idx"]
    if int(track_id) not in id_to_idx:
        raise KeyError(f"La canción de referencia (id={track_id}) no existe o no está analizada.")

    idx_src = id_to_idx[int(track_id)]
    base = dict(MODE_BASE_WEIGHTS[mode])

    active: Dict[str, float] = {}
    modalities_used: List[str] = ["DSP Acústico"]

    if snap["has_mert"][idx_src] and base["mert"] > 0:
        active["mert"] = base["mert"]
        modalities_used.insert(0, "MERT 1024D")
    if snap["has_clap"][idx_src] and base["clap"] > 0:
        active["clap"] = base["clap"]
        modalities_used.insert(1 if "MERT 1024D" in modalities_used else 0, "CLAP 512D")

    active["dsp"] = max(base["dsp"], 0.12)

    if snap["has_e5"][idx_src] and base["e5"] > 0:
        active["e5"] = base["e5"]
        modalities_used.append("Letras E5")
    if snap["bpm"][idx_src] > 0 and base["bpm"] > 0:
        active["bpm"] = base["bpm"]
        modalities_used.append("BPM")
    if _parse_camelot(snap["camelot_codes"][idx_src]) is not None and base["camelot"] > 0:
        active["camelot"] = base["camelot"]
        modalities_used.append("Rueda Camelot")
    if snap["has_valence"][idx_src] and base["valence"] > 0:
        active["valence"] = base["valence"]
        modalities_used.append("Valencia Lírica")

    total_w = sum(active.values())
    weights = {k: v / max(total_w, 1e-8) for k, v in active.items()}

    sim_acc = np.zeros(n, dtype=np.float32)
    denom = np.zeros(n, dtype=np.float32)

    w_dsp = float(weights.get("dsp", 0.14))
    sim_dsp = np.clip((snap["dsp_norm"] @ snap["dsp_norm"][idx_src] + 1.0) * 0.5, 0.0, 1.0)
    sim_acc += w_dsp * sim_dsp
    denom += w_dsp

    for key, mat_key, has_key in (
        ("mert", "mert_norm", "has_mert"),
        ("clap", "clap_norm", "has_clap"),
        ("e5", "e5_norm", "has_e5"),
    ):
        w = float(weights.get(key, 0.0))
        if w <= 0.0:
            continue
        has_arr = snap[has_key]
        if not has_arr[idx_src]:
            continue
        mat = snap[mat_key]
        src_vec = mat[idx_src].astype(np.float32)
        sim_v = np.clip((mat.astype(np.float32) @ src_vec + 1.0) * 0.5, 0.0, 1.0)
        sim_acc[has_arr] += w * sim_v[has_arr]
        denom[has_arr] += w

    w_bpm = float(weights.get("bpm", 0.0))
    if w_bpm > 0.0 and snap["bpm"][idx_src] > 0.0:
        src_bpm = float(snap["bpm"][idx_src])
        bpm_arr = snap["bpm"]
        valid_bpm = bpm_arr > 0.0
        rel_1 = np.abs(bpm_arr - src_bpm) / np.maximum(bpm_arr, src_bpm, dtype=np.float32)
        rel_2 = np.abs(bpm_arr * 2.0 - src_bpm) / np.maximum(bpm_arr * 2.0, src_bpm, dtype=np.float32)
        rel_h = np.abs(bpm_arr * 0.5 - src_bpm) / np.maximum(bpm_arr * 0.5, src_bpm, dtype=np.float32)
        best_rel = np.minimum(rel_1, np.minimum(rel_2, rel_h))
        bpm_scores = np.exp(-((best_rel / 0.14) ** 2)).astype(np.float32)
        sim_acc[valid_bpm] += w_bpm * bpm_scores[valid_bpm]
        denom[valid_bpm] += w_bpm

    w_cam = float(weights.get("camelot", 0.0))
    src_cam = snap["camelot_codes"][idx_src]
    if w_cam > 0.0 and _parse_camelot(src_cam) is not None:
        cam_scores = np.zeros(n, dtype=np.float32)
        has_cam = np.zeros(n, dtype=np.bool_)
        for i, code in enumerate(snap["camelot_codes"]):
            if _parse_camelot(code) is not None:
                sc, _ = _camelot_compatibility(src_cam, code)
                cam_scores[i] = sc
                has_cam[i] = True
        sim_acc[has_cam] += w_cam * cam_scores[has_cam]
        denom[has_cam] += w_cam

    w_val = float(weights.get("valence", 0.0))
    if w_val > 0.0 and snap["has_valence"][idx_src]:
        src_val = float(snap["valence"][idx_src])
        has_v = snap["has_valence"]
        val_scores = np.clip(1.0 - np.abs(snap["valence"] - src_val) * 0.5, 0.0, 1.0)
        sim_acc[has_v] += w_val * val_scores[has_v]
        denom[has_v] += w_val

    avg_sim = np.where(denom > 1e-6, sim_acc / np.maximum(denom, 1e-6), 0.5).astype(np.float32)
    effective_sim = avg_sim.copy()

    # Evitar falsos opuestos por pistas sin embeddings neuronales cuando la referencia sí los tiene
    src_has_neural = bool(snap["has_mert"][idx_src] or snap["has_clap"][idx_src])
    cand_has_neural = snap["has_mert"] | snap["has_clap"]
    if src_has_neural and np.any(cand_has_neural & (np.arange(n) != idx_src)):
        effective_sim = np.where(cand_has_neural, effective_sim, effective_sim + 0.15)

    valid_mask = np.ones(n, dtype=np.bool_)
    valid_mask[idx_src] = False

    if excluded_track_ids:
        masked_with_excl = valid_mask.copy()
        for ex_id in excluded_track_ids:
            ex_idx = id_to_idx.get(int(ex_id))
            if ex_idx is not None:
                masked_with_excl[ex_idx] = False
        if np.any(masked_with_excl):
            valid_mask = masked_with_excl

    if avoid_same_artist:
        src_art = snap["artist_norms"][idx_src]
        diff_art_mask = valid_mask & np.array(
            [bool(a != src_art) for a in snap["artist_norms"]],
            dtype=np.bool_,
        )
        if np.any(diff_art_mask):
            valid_mask = diff_art_mask

    candidates = np.flatnonzero(valid_mask)
    if len(candidates) == 0:
        raise ValueError("No hay otras canciones disponibles para seleccionar como opuesta.")

    best_idx = int(candidates[int(np.argmin(effective_sim[candidates]))])
    return {
        "track": _to_picker_item(snap, best_idx),
        "similarity": round(float(avg_sim[best_idx]), 4),
        "mode": mode,
        "modalities_used": modalities_used,
    }
