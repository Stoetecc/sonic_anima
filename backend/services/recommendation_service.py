"""Motor Híbrido de Descubrimiento y Recomendaciones Musicales (Last.fm + MERT/CLAP + Plex).

Combina:
1. Grafo colaborativo oficial de Last.fm API v2 (`artist.getSimilar`, `track.getSimilar`,
   `artist.getTopAlbums`, `artist.getTopTracks`) + señal opcional de estación `recommended`.
2. Similitud acústica local multi-semilla en memoria (MERT-v1-330M 1024D + LAION-CLAP 512D)
   sobre vectores L2-normalizados cacheados en `.projection_cache/acoustic_taste_vectors_v1.npz`.
3. Cruce tolerante de 3 niveles (Artistas, Álbumes canónicos sin sufijos de edición y Pistas)
   separando candidatos "En tu librería (sin escuchar / joyas olvidadas)" de "Fuera de tu librería".
4. Gestión de feedback (Descartar, Posponer, Wishlist) con reconciliación automática contra nuevos
   archivos escaneados en la biblioteca y exportación directa de listas `.m3u8`.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import urllib.parse

import httpx
import numpy as np

from config import (
    CLAP_EMBEDDING_DIM,
    DB_PATH,
    LASTFM_API_KEY,
    LASTFM_RATE_LIMIT_SEC,
    MERT_EMBEDDING_DIM,
    MUSICBRAINZ_USER_AGENT,
    PROJECTION_CACHE_DIR,
)
from database import (
    _extract_lead_artist_variants,
    build_local_tracks_matcher_index,
    get_app_setting,
    get_db_connection,
    get_db_file_stamp,
    match_track_in_index,
    normalize_lastfm_text,
    set_app_setting,
)
from services.external_enrichment import GENERIC_GENRES
from services.http_loop_utils import LoopSafeAsyncRateLimiter
from services.preview_resolver_service import (
    _is_preview_url_expired,
    build_external_music_links,
    preview_resolver_service,
)

logger = logging.getLogger("sonic_anima.recommendations")

LASTFM_API_BASE = "https://ws.audioscrobbler.com/2.0/"
ACOUSTIC_CACHE_FILE = PROJECTION_CACHE_DIR / "acoustic_taste_vectors_v2.npz"

_GENERIC_ENTITY_NAMES: Set[str] = set(GENERIC_GENRES) | {
    "unknown artist",
    "unknown album",
    "artista desconocido",
    "album desconocido",
    "various artists",
    "varios artistas",
    "va",
    "v a",
    "musica",
    "música",
    "sin titulo",
    "sin título",
    "untitled",
    "no album",
    "default",
}


def make_recommendation_entity_key(
    entity_type: str,
    artist: str,
    title: str = "",
    album: str = "",
) -> str:
    et = (entity_type or "track").strip().lower()
    art_variants = _extract_lead_artist_variants(artist)
    lead_art = art_variants[-1] if art_variants else artist
    a_norm = normalize_lastfm_text(lead_art, strip_editions=True) or normalize_lastfm_text(artist)
    if et == "artist":
        return f"artist::{a_norm}"
    if et == "album":
        al_norm = normalize_lastfm_text(album or title, strip_editions=True) or normalize_lastfm_text(album or title)
        return f"album::{a_norm}::{al_norm}"
    t_norm = normalize_lastfm_text(title, strip_editions=True) or normalize_lastfm_text(title)
    return f"track::{a_norm}::{t_norm}"


def _canonical_lead_artist_norm(artist: str) -> str:
    variants = _extract_lead_artist_variants(artist)
    # Preferir el primer artista limpio (sin "; Segundo Artista" ni "feat.")
    for cand in reversed(variants):
        norm = normalize_lastfm_text(cand, strip_editions=True)
        if norm:
            return norm
    return normalize_lastfm_text(artist, strip_editions=False)


def _canonical_album_norm(album: str) -> str:
    return normalize_lastfm_text(album, strip_editions=True) or normalize_lastfm_text(album, strip_editions=False)


def _canonical_title_norm(title: str) -> str:
    return normalize_lastfm_text(title, strip_editions=True) or normalize_lastfm_text(title, strip_editions=False)


def _parse_iso_days_ago(iso_str: Optional[str], now_utc: datetime) -> Optional[float]:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_str))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (now_utc - dt).total_seconds() / 86400.0)
    except Exception:
        return None


# =============================================================================
# 1. Caché en Memoria de Vectores Acústicos L2-Normalizados (MERT + CLAP)
# =============================================================================


class _AcousticTasteVectorStore:
    """Mantiene en RAM matrices compactas float16 de MERT (1024D) y CLAP (512D) L2-normalizadas."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._signature: Tuple[int, int] = (-1, -1)
        self.track_ids: np.ndarray = np.empty(0, dtype=np.int32)
        self.id_to_idx: Dict[int, int] = {}
        self.mert_norm: np.ndarray = np.empty((0, MERT_EMBEDDING_DIM), dtype=np.float16)
        self.clap_norm: np.ndarray = np.empty((0, CLAP_EMBEDDING_DIM), dtype=np.float16)
        self.has_mert: np.ndarray = np.empty(0, dtype=np.bool_)
        self.has_clap: np.ndarray = np.empty(0, dtype=np.bool_)

    def _get_db_signature(self) -> Tuple[int, int]:
        with get_db_connection(DB_PATH) as conn:
            row = conn.execute(
                "SELECT COUNT(id), COALESCE(MAX(id), 0) FROM tracks WHERE status = 'COMPLETED';"
            ).fetchone()
            return (int(row[0] or 0), int(row[1] or 0)) if row else (0, 0)

    def invalidate(self) -> None:
        with self._lock:
            self._signature = (-1, -1)

    def ensure_loaded(self) -> None:
        sig = self._get_db_signature()
        with self._lock:
            if sig == self._signature and (sig[0] == 0 or len(self.track_ids) > 0):
                return

            if sig[0] == 0:
                self.track_ids = np.empty(0, dtype=np.int32)
                self.id_to_idx = {}
                self.mert_norm = np.empty((0, MERT_EMBEDDING_DIM), dtype=np.float16)
                self.clap_norm = np.empty((0, CLAP_EMBEDDING_DIM), dtype=np.float16)
                self.has_mert = np.empty(0, dtype=np.bool_)
                self.has_clap = np.empty(0, dtype=np.bool_)
                self._signature = sig
                return

            # Intentar carga ultrarrápida (~45 ms) desde caché .npz en disco
            if ACOUSTIC_CACHE_FILE.exists():
                try:
                    with np.load(ACOUSTIC_CACHE_FILE, allow_pickle=False) as data:
                        cached_sig = tuple(int(x) for x in data["signature"].tolist())
                        if cached_sig == sig:
                            self.track_ids = data["track_ids"].astype(np.int32, copy=False)
                            self.mert_norm = data["mert_norm"].astype(np.float16, copy=False)
                            self.clap_norm = data["clap_norm"].astype(np.float16, copy=False)
                            self.has_mert = data["has_mert"].astype(np.bool_, copy=False)
                            self.has_clap = data["has_clap"].astype(np.bool_, copy=False)
                            self.id_to_idx = {int(tid): i for i, tid in enumerate(self.track_ids.tolist())}
                            self._signature = sig
                            return
                except Exception as exc:
                    logger.warning("Reconstruyendo caché acústica de recomendaciones (%s)", exc)

            # Construir desde SQLite leyendo únicamente ID y BLOBs binarios
            t0 = time.perf_counter()
            with get_db_connection(DB_PATH) as conn:
                rows = conn.execute(
                    """
                    SELECT id, mert_embedding_blob, deep_embedding_blob
                    FROM tracks
                    WHERE status = 'COMPLETED'
                    ORDER BY id ASC;
                    """
                ).fetchall()

            n = len(rows)
            ids = np.zeros(n, dtype=np.int32)
            mert_mat = np.zeros((n, MERT_EMBEDDING_DIM), dtype=np.float32)
            clap_mat = np.zeros((n, CLAP_EMBEDDING_DIM), dtype=np.float32)
            has_m = np.zeros(n, dtype=np.bool_)
            has_c = np.zeros(n, dtype=np.bool_)

            for i, r in enumerate(rows):
                ids[i] = int(r[0])
                mb = r[1]
                if mb and len(mb) == MERT_EMBEDDING_DIM * 4:
                    vec_m = np.frombuffer(mb, dtype=np.float32)
                    norm_m = float(np.linalg.norm(vec_m))
                    if norm_m > 1e-6 and np.isfinite(norm_m):
                        mert_mat[i] = vec_m
                        has_m[i] = True
                cb = r[2]
                if cb and len(cb) == CLAP_EMBEDDING_DIM * 4:
                    vec_c = np.frombuffer(cb, dtype=np.float32)
                    norm_c = float(np.linalg.norm(vec_c))
                    if norm_c > 1e-6 and np.isfinite(norm_c):
                        clap_mat[i] = vec_c
                        has_c[i] = True

            # Centrado de media global (elimina anisotropía / cono compartido de MERT y CLAP) + L2 norm
            if int(np.sum(has_m)) >= 8:
                mean_m = np.mean(mert_mat[has_m], axis=0, dtype=np.float32)
                mert_mat[has_m] = mert_mat[has_m] - mean_m
            if np.any(has_m):
                norms_m = np.linalg.norm(mert_mat[has_m], axis=1, keepdims=True)
                mert_mat[has_m] = mert_mat[has_m] / np.maximum(norms_m, 1e-6)

            if int(np.sum(has_c)) >= 8:
                mean_c = np.mean(clap_mat[has_c], axis=0, dtype=np.float32)
                clap_mat[has_c] = clap_mat[has_c] - mean_c
            if np.any(has_c):
                norms_c = np.linalg.norm(clap_mat[has_c], axis=1, keepdims=True)
                clap_mat[has_c] = clap_mat[has_c] / np.maximum(norms_c, 1e-6)

            self.track_ids = ids
            self.mert_norm = mert_mat.astype(np.float16)
            self.clap_norm = clap_mat.astype(np.float16)
            self.has_mert = has_m
            self.has_clap = has_c
            self.id_to_idx = {int(tid): i for i, tid in enumerate(ids.tolist())}
            self._signature = sig

            try:
                PROJECTION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                old_v1 = PROJECTION_CACHE_DIR / "acoustic_taste_vectors_v1.npz"
                if old_v1.exists():
                    try:
                        old_v1.unlink()
                    except Exception:
                        pass
                tmp_path = ACOUSTIC_CACHE_FILE.with_suffix(".tmp.npz")
                np.savez(
                    tmp_path,
                    signature=np.array(sig, dtype=np.int64),
                    track_ids=self.track_ids,
                    mert_norm=self.mert_norm,
                    clap_norm=self.clap_norm,
                    has_mert=self.has_mert,
                    has_clap=self.has_clap,
                )
                tmp_path.replace(ACOUSTIC_CACHE_FILE)
            except Exception as exc:
                logger.warning("No se pudo persistir acoustic_taste_vectors_v2.npz: %s", exc)

            logger.info(
                "Índice vectorial acústico para recomendaciones listo: %d pistas en %.2fs",
                n,
                time.perf_counter() - t0,
            )

    def score_against_seeds(
        self,
        seed_track_weights: List[Tuple[int, float]],
    ) -> Tuple[Dict[int, float], Dict[int, int]]:
        """
        Calcula para cada pista completada su afinidad acústica [0..1] frente a las semillas del usuario
        usando similitud multi-semilla (top-3 vecinos favoritos) para preservar gustos multi-género.
        Devuelve (afinidad_por_track_id, seed_track_id_mas_cercano_por_track_id).
        """
        self.ensure_loaded()
        n = len(self.track_ids)
        if n == 0 or not seed_track_weights:
            return ({}, {})

        valid_seeds: List[Tuple[int, int, float]] = []
        for tid, w in seed_track_weights:
            idx = self.id_to_idx.get(int(tid))
            if idx is not None and (self.has_mert[idx] or self.has_clap[idx]):
                valid_seeds.append((int(tid), idx, float(w)))
            if len(valid_seeds) >= 55:
                break

        if not valid_seeds:
            return ({}, {})

        seed_ids = np.array([s[0] for s in valid_seeds], dtype=np.int32)
        seed_indices = np.array([s[1] for s in valid_seeds], dtype=np.int32)
        seed_w = np.array([s[2] for s in valid_seeds], dtype=np.float32)
        seed_w = np.clip(seed_w / max(1e-6, float(np.max(seed_w))), 0.65, 1.0)

        k = len(seed_indices)
        sim_total = np.zeros((n, k), dtype=np.float32)
        weight_denom = np.zeros((n, k), dtype=np.float32)

        seed_has_m = self.has_mert[seed_indices]
        if np.any(seed_has_m) and np.any(self.has_mert):
            m_all = self.mert_norm.astype(np.float32)
            m_seeds = m_all[seed_indices]
            sim_m = m_all @ m_seeds.T
            mask_m = np.outer(self.has_mert, seed_has_m)
            sim_total += np.where(mask_m, sim_m * 0.60, 0.0)
            weight_denom += np.where(mask_m, 0.60, 0.0)

        seed_has_c = self.has_clap[seed_indices]
        if np.any(seed_has_c) and np.any(self.has_clap):
            c_all = self.clap_norm.astype(np.float32)
            c_seeds = c_all[seed_indices]
            sim_c = c_all @ c_seeds.T
            mask_c = np.outer(self.has_clap, seed_has_c)
            sim_total += np.where(mask_c, sim_c * 0.40, 0.0)
            weight_denom += np.where(mask_c, 0.40, 0.0)

        valid_pair = weight_denom > 0.0
        raw_cos = np.where(valid_pair, sim_total / np.maximum(weight_denom, 1e-6), -1.0)
        # Ponderar suavemente por la importancia de la semilla sin distorsionar el coseno
        weighted_cos = raw_cos * (0.88 + 0.12 * seed_w[None, :])

        # Ignorar auto-similitud exacta sobre las propias semillas
        for col_idx, row_idx in enumerate(seed_indices.tolist()):
            weighted_cos[row_idx, col_idx] = -1.0

        best_col = np.argmax(weighted_cos, axis=1)
        top_k = min(3, k)
        if top_k > 1:
            part = np.partition(weighted_cos, k - top_k, axis=1)[:, -top_k:]
            mean_top = np.mean(np.maximum(part, 0.0), axis=1)
        else:
            mean_top = np.maximum(weighted_cos[:, 0], 0.0)

        # Con centrado de media (>=8 pistas), curva estrictamente monótona sin saturación prematura
        if n >= 8:
            scaled = np.power(np.clip((mean_top - 0.04) / (0.97 - 0.04), 0.0, 0.999), 0.85)
        else:
            scaled = np.clip((mean_top - 0.25) / (0.98 - 0.25), 0.0, 1.0)

        scores_map: Dict[int, float] = {}
        closest_seed_map: Dict[int, int] = {}
        tids_list = self.track_ids.tolist()
        scaled_list = scaled.tolist()
        best_col_list = best_col.tolist()
        max_row_cos = weighted_cos[np.arange(n), best_col].tolist()

        for i in range(n):
            if max_row_cos[i] <= 0.0:
                continue
            tid = int(tids_list[i])
            scores_map[tid] = float(scaled_list[i])
            closest_seed_map[tid] = int(seed_ids[best_col_list[i]])

        return (scores_map, closest_seed_map)


_acoustic_store = _AcousticTasteVectorStore()


# =============================================================================
# 2. Índice Ligero en Memoria del Catálogo Local (Artistas, Álbumes y Pistas)
# =============================================================================


class _LocalCatalogCache:
    """Mantiene un snapshot ligero de metadatos locales validado por huella de archivo DB."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._built_at: float = 0.0
        self._db_stamp: Optional[tuple] = None
        self._snapshot: Optional[Dict[str, Any]] = None

    def invalidate(self) -> None:
        with self._lock:
            self._built_at = 0.0
            self._db_stamp = None
            self._snapshot = None

    def get_snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        cur_stamp = get_db_file_stamp(DB_PATH)
        with self._lock:
            if self._snapshot is not None and (
                (now - self._built_at) < 6.0
                or (cur_stamp == self._db_stamp and (now - self._built_at) < 120.0)
            ):
                return self._snapshot

        snap = self._build_snapshot()
        with self._lock:
            self._snapshot = snap
            self._built_at = time.monotonic()
            self._db_stamp = get_db_file_stamp(DB_PATH)
        return snap

    def _build_snapshot(self) -> Dict[str, Any]:
        with get_db_connection(DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT
                    t.id,
                    t.title,
                    t.artist,
                    t.album,
                    t.genre,
                    COALESCE(t.macro_genre, '') AS macro_genre,
                    COALESCE(t.clean_subgenres_json, '[]') AS clean_subgenres_json,
                    t.year,
                    t.disc_number,
                    t.track_number,
                    t.file_path,
                    t.file_name,
                    t.camelot_code,
                    t.is_instrumental,
                    COALESCE(t.user_play_count, 0) AS user_play_count,
                    t.last_played_at,
                    COALESCE(t.user_rating, 0.0) AS user_rating,
                    COALESCE(t.plex_view_count, 0) AS plex_view_count,
                    t.plex_last_viewed_at,
                    t.file_added_at,
                    t.scalar_metrics_json,
                    CASE WHEN c.status = 'FOUND' THEN 1 ELSE 0 END AS has_artwork
                FROM tracks t
                LEFT JOIN track_artwork_cache c ON c.track_id = t.id
                WHERE t.status = 'COMPLETED'
                ORDER BY t.id ASC;
                """
            ).fetchall()

        tracks_by_id: Dict[int, Dict[str, Any]] = {}
        artists_by_norm: Dict[str, Dict[str, Any]] = {}
        albums_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
        albums_by_artist: Dict[str, List[Tuple[str, Tuple[str, str]]]] = {}

        for r in rows:
            tid = int(r["id"])
            artist_raw = str(r["artist"] or "").strip()
            title_raw = str(r["title"] or "").strip() or Path(str(r["file_name"] or "")).stem
            album_raw = str(r["album"] or "").strip()
            genre_raw = str(r["genre"] or "").strip()
            if not genre_raw or genre_raw.lower() in _GENERIC_ENTITY_NAMES:
                try:
                    subg = json.loads(str(r["clean_subgenres_json"] or "[]"))
                    if isinstance(subg, list) and subg:
                        genre_raw = str(subg[0]).strip()
                except Exception:
                    pass
                if not genre_raw:
                    genre_raw = str(r["macro_genre"] or "").strip()
            year_val = int(r["year"]) if r["year"] else None
            plays = int(r["user_play_count"] or 0)
            plex_plays = int(r["plex_view_count"] or 0)
            rating = float(r["user_rating"] or 0.0)
            has_art = bool(r["has_artwork"])

            duration_sec = 0.0
            bpm = 0.0
            sm_raw = r["scalar_metrics_json"]
            if sm_raw and sm_raw != "{}":
                try:
                    sm = json.loads(sm_raw)
                    duration_sec = float(sm.get("duration_sec") or 0.0)
                    bpm = float(sm.get("bpm") or 0.0)
                except Exception:
                    pass

            art_norm = _canonical_lead_artist_norm(artist_raw)
            alb_norm = _canonical_album_norm(album_raw) if album_raw else ""
            tit_norm = _canonical_title_norm(title_raw)

            tr_info = {
                "id": tid,
                "title": title_raw,
                "title_norm": tit_norm,
                "artist": artist_raw,
                "artist_norm": art_norm,
                "album": album_raw,
                "album_norm": alb_norm,
                "genre": genre_raw,
                "year": year_val,
                "disc_number": int(r["disc_number"] or 1),
                "track_number": int(r["track_number"] or 0),
                "duration_sec": round(duration_sec, 1),
                "bpm": round(bpm, 1),
                "camelot_code": str(r["camelot_code"] or ""),
                "is_instrumental": bool(r["is_instrumental"]),
                "file_path": str(r["file_path"] or ""),
                "user_play_count": plays,
                "last_played_at": r["last_played_at"],
                "user_rating": rating,
                "plex_view_count": plex_plays,
                "plex_last_viewed_at": r["plex_last_viewed_at"],
                "file_added_at": r["file_added_at"],
                "has_artwork": has_art,
            }
            tracks_by_id[tid] = tr_info

            if (
                art_norm
                and artist_raw.lower() not in _GENERIC_ENTITY_NAMES
                and art_norm not in _GENERIC_ENTITY_NAMES
            ):
                a_entry = artists_by_norm.get(art_norm)
                if a_entry is None:
                    lead_variants = _extract_lead_artist_variants(artist_raw)
                    disp_art = lead_variants[1] if len(lead_variants) > 1 else artist_raw
                    a_entry = {
                        "artist": disp_art,
                        "artist_norm": art_norm,
                        "genre": genre_raw if genre_raw.lower() not in _GENERIC_ENTITY_NAMES else "",
                        "track_ids": [],
                        "total_tracks": 0,
                        "unheard_tracks": 0,
                        "unheard_strict_tracks": 0,
                        "total_plays": 0,
                        "plex_plays": 0,
                        "max_rating": 0.0,
                        "artwork_track_id": tid,
                        "has_artwork_confirmed": has_art,
                        "albums": set(),
                    }
                    artists_by_norm[art_norm] = a_entry

                a_entry["track_ids"].append(tid)
                a_entry["total_tracks"] += 1
                if plays == 0:
                    a_entry["unheard_tracks"] += 1
                    if plex_plays == 0:
                        a_entry["unheard_strict_tracks"] += 1
                a_entry["total_plays"] += plays
                a_entry["plex_plays"] += plex_plays
                if rating > a_entry["max_rating"]:
                    a_entry["max_rating"] = rating
                if not a_entry["genre"] and genre_raw.lower() not in _GENERIC_ENTITY_NAMES:
                    a_entry["genre"] = genre_raw
                if has_art and not a_entry["has_artwork_confirmed"]:
                    a_entry["artwork_track_id"] = tid
                    a_entry["has_artwork_confirmed"] = True
                if alb_norm:
                    a_entry["albums"].add(alb_norm)

                if (
                    alb_norm
                    and album_raw.lower() not in _GENERIC_ENTITY_NAMES
                    and alb_norm not in _GENERIC_ENTITY_NAMES
                ):
                    akey = (art_norm, alb_norm)
                    al_entry = albums_by_key.get(akey)
                    if al_entry is None:
                        al_entry = {
                            "artist": a_entry["artist"],
                            "artist_norm": art_norm,
                            "album": album_raw,
                            "album_norm": alb_norm,
                            "genre": genre_raw if genre_raw.lower() not in GENERIC_GENRES else "",
                            "year": year_val,
                            "track_ids": [],
                            "total_tracks": 0,
                            "unheard_tracks": 0,
                            "unheard_strict_tracks": 0,
                            "total_plays": 0,
                            "plex_plays": 0,
                            "max_rating": 0.0,
                            "rating_sum": 0.0,
                            "rated_count": 0,
                            "duration_sec": 0.0,
                            "artwork_track_id": tid,
                            "has_artwork_confirmed": has_art,
                            "last_played_at": None,
                        }
                        albums_by_key[akey] = al_entry
                        albums_by_artist.setdefault(art_norm, []).append((alb_norm, akey))

                    al_entry["track_ids"].append(tid)
                    al_entry["total_tracks"] += 1
                    al_entry["duration_sec"] += duration_sec
                    if plays == 0:
                        al_entry["unheard_tracks"] += 1
                        if plex_plays == 0:
                            al_entry["unheard_strict_tracks"] += 1
                    al_entry["total_plays"] += plays
                    al_entry["plex_plays"] += plex_plays
                    if rating > 0:
                        al_entry["rating_sum"] += rating
                        al_entry["rated_count"] += 1
                        if rating > al_entry["max_rating"]:
                            al_entry["max_rating"] = rating
                    if year_val and not al_entry["year"]:
                        al_entry["year"] = year_val
                    if not al_entry["genre"] and genre_raw.lower() not in GENERIC_GENRES:
                        al_entry["genre"] = genre_raw
                    if has_art and not al_entry["has_artwork_confirmed"]:
                        al_entry["artwork_track_id"] = tid
                        al_entry["has_artwork_confirmed"] = True
                    lp = r["last_played_at"]
                    if lp and (not al_entry["last_played_at"] or str(lp) > str(al_entry["last_played_at"])):
                        al_entry["last_played_at"] = lp

        matcher_index = build_local_tracks_matcher_index(DB_PATH)
        return {
            "tracks_by_id": tracks_by_id,
            "artists_by_norm": artists_by_norm,
            "albums_by_key": albums_by_key,
            "albums_by_artist": albums_by_artist,
            "matcher_index": matcher_index,
        }


_catalog_cache = _LocalCatalogCache()


def invalidate_recommendations_caches(include_acoustic: bool = False) -> None:
    _catalog_cache.invalidate()
    if include_acoustic:
        _acoustic_store.invalidate()


def _match_local_album(
    artist_norm: str,
    album_name: str,
    snap: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Empareja un álbum (exacto canónico o fuzzy >= 0.86 dentro del mismo artista) contra la librería."""
    if not artist_norm or not album_name:
        return None
    alb_norm = _canonical_album_norm(album_name)
    if not alb_norm:
        return None

    albums_by_key: Dict[Tuple[str, str], Dict[str, Any]] = snap["albums_by_key"]
    direct = albums_by_key.get((artist_norm, alb_norm))
    if direct is not None:
        return direct

    candidates = snap["albums_by_artist"].get(artist_norm) or []
    best_key: Optional[Tuple[str, str]] = None
    best_ratio = 0.0
    for cand_norm, akey in candidates:
        if not cand_norm:
            continue
        if alb_norm in cand_norm or cand_norm in alb_norm:
            shorter, longer = (alb_norm, cand_norm) if len(alb_norm) <= len(cand_norm) else (cand_norm, alb_norm)
            if len(shorter) >= 5 and (len(shorter) / max(1, len(longer))) >= 0.70:
                return albums_by_key[akey]
        ratio = SequenceMatcher(None, alb_norm, cand_norm).ratio()
        if ratio >= 0.86 and ratio > best_ratio:
            best_ratio = ratio
            best_key = akey

    return albums_by_key[best_key] if best_key is not None else None


# =============================================================================
# 3. Extracción de Semillas del Perfil de Gusto del Usuario
# =============================================================================


def extract_user_taste_profile(
    seed_window: str = "180d",
    snap: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Extrae semillas ponderadas de artistas y pistas según la ventana temporal elegida:
    - '30d', '90d', '180d', '365d', 'all' o 'plex_favorites'.
    Combina scrobbles reales de `user_scrobbles` con estrellas de Plex (`user_rating >= 4.0`).
    """
    if snap is None:
        snap = _catalog_cache.get_snapshot()

    tracks_by_id: Dict[int, Dict[str, Any]] = snap["tracks_by_id"]
    window = (seed_window or "180d").strip().lower()
    days_map = {"30d": 30, "90d": 90, "180d": 180, "365d": 365}

    artist_scores: Dict[str, float] = {}
    artist_display: Dict[str, str] = {}
    track_scores: Dict[Tuple[str, str], float] = {}
    track_display: Dict[Tuple[str, str], Tuple[str, str]] = {}
    local_seed_tracks: Dict[int, float] = {}

    with get_db_connection(DB_PATH) as conn:
        if window != "plex_favorites":
            if window in days_map:
                min_epoch = int(time.time() - days_map[window] * 86400)
                sc_rows = conn.execute(
                    """
                    SELECT artist, track_title, track_id, COUNT(*) AS cnt
                    FROM user_scrobbles
                    WHERE timestamp_epoch >= ?
                    GROUP BY LOWER(artist), LOWER(track_title)
                    ORDER BY cnt DESC
                    LIMIT 600;
                    """,
                    (min_epoch,),
                ).fetchall()
            else:
                sc_rows = conn.execute(
                    """
                    SELECT artist, track_title, track_id, COUNT(*) AS cnt
                    FROM user_scrobbles
                    GROUP BY LOWER(artist), LOWER(track_title)
                    ORDER BY cnt DESC
                    LIMIT 800;
                    """
                ).fetchall()

            for r in sc_rows:
                art_raw = str(r["artist"] or "").strip()
                tit_raw = str(r["track_title"] or "").strip()
                cnt = int(r["cnt"] or 0)
                if not art_raw or cnt <= 0:
                    continue
                anorm = _canonical_lead_artist_norm(art_raw)
                tnorm = _canonical_title_norm(tit_raw)
                if not anorm:
                    continue
                w = float(np.log1p(cnt))
                artist_scores[anorm] = artist_scores.get(anorm, 0.0) + w
                artist_display.setdefault(anorm, art_raw)
                if tnorm:
                    tkey = (anorm, tnorm)
                    track_scores[tkey] = track_scores.get(tkey, 0.0) + w
                    track_display.setdefault(tkey, (art_raw, tit_raw))
                tid = r["track_id"]
                if tid is not None and int(tid) in tracks_by_id:
                    local_seed_tracks[int(tid)] = local_seed_tracks.get(int(tid), 0.0) + w

    # Integrar pistas 4★ - 5★ de Plex (siempre aportan señal de calidad explícita)
    plex_boost_mult = 3.5 if window == "plex_favorites" else 1.45
    for tid, tr in tracks_by_id.items():
        rating = float(tr["user_rating"] or 0.0)
        if rating >= 4.0:
            anorm = tr["artist_norm"]
            tnorm = tr["title_norm"]
            rw = ((rating - 3.0) ** 1.6) * plex_boost_mult
            if anorm:
                artist_scores[anorm] = artist_scores.get(anorm, 0.0) + rw * 0.55
                artist_display.setdefault(anorm, tr["artist"])
            if anorm and tnorm:
                tkey = (anorm, tnorm)
                track_scores[tkey] = track_scores.get(tkey, 0.0) + rw
                track_display.setdefault(tkey, (tr["artist"], tr["title"]))
            local_seed_tracks[tid] = local_seed_tracks.get(tid, 0.0) + rw

    # Fallback si la ventana temporal reciente está vacía (ej. sin scrobbles en los últimos 30 días)
    if not artist_scores and window != "all":
        return extract_user_taste_profile(seed_window="all", snap=snap)

    # Cold-start fallback: si el usuario aún no tiene scrobbles ni ratings ≥ 4★,
    # usar los artistas más representativos de la biblioteca local como semillas de respaldo.
    if not artist_scores and tracks_by_id:
        art_counts: Dict[str, int] = {}
        art_sample_tids: Dict[str, List[int]] = {}
        for tid, tr in tracks_by_id.items():
            anorm = tr.get("artist_norm") or ""
            if not anorm:
                continue
            art_counts[anorm] = art_counts.get(anorm, 0) + 1
            artist_display.setdefault(anorm, tr.get("artist") or anorm)
            if len(art_sample_tids.setdefault(anorm, [])) < 3:
                art_sample_tids[anorm].append(tid)
        for anorm, cnt in sorted(art_counts.items(), key=lambda kv: kv[1], reverse=True)[:40]:
            artist_scores[anorm] = float(cnt)
            for stid in art_sample_tids.get(anorm, []):
                local_seed_tracks[stid] = local_seed_tracks.get(stid, 0.0) + 1.0

    # Normalizar pesos de artistas [0.15 .. 1.0] con amortiguación logarítmica para que 1 artista no eclipse al resto
    sorted_artists = sorted(artist_scores.items(), key=lambda kv: kv[1], reverse=True)[:120]
    max_art_w = max((v for _, v in sorted_artists), default=1.0)
    norm_artist_weights: Dict[str, float] = {
        anorm: round(0.18 + 0.82 * float(np.sqrt(val / max(1e-6, max_art_w))), 4)
        for anorm, val in sorted_artists
    }

    sorted_tracks = sorted(track_scores.items(), key=lambda kv: kv[1], reverse=True)[:120]
    max_tr_w = max((v for _, v in sorted_tracks), default=1.0)
    norm_track_weights: Dict[Tuple[str, str], float] = {
        tkey: round(0.20 + 0.80 * float(np.sqrt(val / max(1e-6, max_tr_w))), 4)
        for tkey, val in sorted_tracks
    }

    sorted_local_seeds = sorted(local_seed_tracks.items(), key=lambda kv: kv[1], reverse=True)[:60]

    return {
        "seed_window": window,
        "artist_weights": norm_artist_weights,
        "artist_display": artist_display,
        "track_weights": norm_track_weights,
        "track_display": track_display,
        "local_seed_tracks": sorted_local_seeds,
    }


# =============================================================================
# 4. Orquestador Asíncrono de Sincronización del Grafo Colaborativo de Last.fm
# =============================================================================


class LastFmGraphSyncOrchestrator:
    """Sincroniza en segundo plano el grafo de similitud de Last.fm en SQLite con pausa y ETA."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._limiter = LoopSafeAsyncRateLimiter(LASTFM_RATE_LIMIT_SEC)
        self.state: str = "IDLE"  # IDLE, RUNNING, PAUSED, COMPLETED, STOPPED, ERROR
        self.phase: str = "idle"
        self.processed: int = 0
        self.total: int = 0
        self.similar_artists_saved: int = 0
        self.similar_tracks_saved: int = 0
        self.top_releases_saved: int = 0
        self.top_tracks_saved: int = 0
        self.station_tracks_saved: int = 0
        self.current_item: str = ""
        self.avg_query_seconds: Optional[float] = None
        self.eta_seconds: Optional[float] = None
        self.last_error: Optional[str] = None

        self._active_elapsed_accum: float = 0.0
        self._active_tick_start: Optional[float] = None
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._stop_requested: bool = False
        self._worker_thread: Optional[threading.Thread] = None
        self._graph_summary_cache: Optional[Dict[str, int | Optional[str]]] = None
        self._graph_summary_stamp: Optional[tuple] = None
        self._graph_summary_time: float = 0.0

    def _invalidate_graph_summary_cache(self) -> None:
        self._graph_summary_cache = None
        self._graph_summary_stamp = None
        self._graph_summary_time = 0.0

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self.state in ("RUNNING", "PAUSED")

    def _get_api_key(self) -> str:
        from_db = get_app_setting("lastfm_api_key")
        return from_db.strip() if (from_db and from_db.strip()) else LASTFM_API_KEY.strip()

    def _get_username(self) -> str:
        from_db = get_app_setting("lastfm_username")
        return from_db.strip() if (from_db and from_db.strip()) else ""

    def _elapsed_unlocked(self) -> float:
        if self.state == "RUNNING" and self._active_tick_start is not None:
            return round(self._active_elapsed_accum + max(0.0, time.perf_counter() - self._active_tick_start), 1)
        return round(self._active_elapsed_accum, 1)

    def get_graph_summary(self) -> Dict[str, int | Optional[str]]:
        now = time.monotonic()
        cur_stamp = get_db_file_stamp(DB_PATH)
        if self._graph_summary_cache is not None and (
            (now - self._graph_summary_time) < 2.0
            or (cur_stamp == self._graph_summary_stamp and (now - self._graph_summary_time) < 60.0)
        ):
            return dict(self._graph_summary_cache)

        try:
            with get_db_connection(DB_PATH) as conn:
                sim_art = int(conn.execute("SELECT COUNT(*) FROM lastfm_similar_artists;").fetchone()[0])
                seed_art = int(conn.execute("SELECT COUNT(DISTINCT seed_artist_norm) FROM lastfm_similar_artists;").fetchone()[0])
                sim_tr = int(conn.execute("SELECT COUNT(*) FROM lastfm_similar_tracks;").fetchone()[0])
                top_rel = int(conn.execute("SELECT COUNT(*) FROM lastfm_artist_top_releases;").fetchone()[0])
                top_tr = int(conn.execute("SELECT COUNT(*) FROM lastfm_artist_top_tracks;").fetchone()[0])
                st_tr = int(conn.execute("SELECT COUNT(*) FROM lastfm_station_recommendations;").fetchone()[0])
                sync_row = conn.execute(
                    "SELECT value FROM app_settings WHERE key = 'lastfm_rec_graph_last_sync_at';"
                ).fetchone()
                last_sync = str(sync_row[0]) if sync_row and sync_row[0] else None
            res: Dict[str, int | Optional[str]] = {
                "seed_artists_cached": seed_art,
                "similar_artist_links": sim_art,
                "similar_track_links": sim_tr,
                "top_releases_cached": top_rel,
                "top_tracks_cached": top_tr,
                "station_tracks_cached": st_tr,
                "last_graph_sync_at": last_sync,
            }
            self._graph_summary_cache = res
            self._graph_summary_stamp = cur_stamp
            self._graph_summary_time = now
            return dict(res)
        except Exception:
            return {
                "seed_artists_cached": 0,
                "similar_artist_links": 0,
                "similar_track_links": 0,
                "top_releases_cached": 0,
                "top_tracks_cached": 0,
                "station_tracks_cached": 0,
                "last_graph_sync_at": None,
            }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            pct = round((self.processed / self.total) * 100.0, 1) if self.total > 0 else 0.0
            return {
                "state": self.state,
                "is_running": self.state == "RUNNING",
                "is_paused": self.state == "PAUSED",
                "phase": self.phase,
                "processed": self.processed,
                "total": self.total,
                "progress_pct": pct,
                "similar_artists_saved": self.similar_artists_saved,
                "similar_tracks_saved": self.similar_tracks_saved,
                "top_releases_saved": self.top_releases_saved,
                "top_tracks_saved": self.top_tracks_saved,
                "station_tracks_saved": self.station_tracks_saved,
                "current_item": self.current_item,
                "elapsed_seconds": self._elapsed_unlocked(),
                "avg_query_seconds": round(self.avg_query_seconds, 2) if self.avg_query_seconds is not None else None,
                "eta_seconds": round(self.eta_seconds, 1) if self.eta_seconds is not None else None,
                "last_error": self.last_error,
                "has_api_key": bool(self._get_api_key()),
                "username": self._get_username(),
                "graph_summary": self.get_graph_summary(),
            }

    def start_sync(
        self,
        seed_window: str = "180d",
        max_seed_artists: int = 60,
        max_seed_tracks: int = 45,
        include_station: bool = True,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            if self.state == "RUNNING":
                return self.get_status()
            if self.state == "PAUSED":
                return self.resume_sync()

            api_key = self._get_api_key()
            if not api_key:
                raise ValueError("Configura primero tu API Key de Last.fm en Procesamiento > Sincronización Last.fm.")

            self.state = "RUNNING"
            self.phase = "preparing_seeds"
            self.processed = 0
            self.total = 0
            self.similar_artists_saved = 0
            self.similar_tracks_saved = 0
            self.top_releases_saved = 0
            self.top_tracks_saved = 0
            self.station_tracks_saved = 0
            self.current_item = "Analizando tus artistas y pistas de referencia..."
            self.avg_query_seconds = None
            self.eta_seconds = None
            self.last_error = None
            self._active_elapsed_accum = 0.0
            self._active_tick_start = time.perf_counter()
            self._stop_requested = False
            self._pause_event.set()

        self._worker_thread = threading.Thread(
            target=self._run_thread,
            args=(
                api_key,
                self._get_username(),
                seed_window,
                max(10, min(150, int(max_seed_artists))),
                max(0, min(150, int(max_seed_tracks))),
                bool(include_station),
                bool(force_refresh),
            ),
            daemon=True,
            name="LastFmGraphSyncThread",
        )
        self._worker_thread.start()
        return self.get_status()

    def pause_sync(self) -> Dict[str, Any]:
        with self._lock:
            if self.state == "RUNNING":
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "PAUSED"
                self._pause_event.clear()
        return self.get_status()

    def resume_sync(self) -> Dict[str, Any]:
        with self._lock:
            if self.state == "PAUSED":
                self._active_tick_start = time.perf_counter()
                self.state = "RUNNING"
                self._pause_event.set()
        return self.get_status()

    def stop_sync(self) -> Dict[str, Any]:
        with self._lock:
            self._stop_requested = True
            self._pause_event.set()
            if self.state in ("RUNNING", "PAUSED"):
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "STOPPED"
                self.phase = "idle"
        return self.get_status()

    def _record_step_timing(self, step_sec: float) -> None:
        with self._lock:
            self.processed += 1
            if step_sec > 0:
                alpha = 0.25
                self.avg_query_seconds = (
                    step_sec
                    if self.avg_query_seconds is None
                    else (alpha * step_sec + (1.0 - alpha) * self.avg_query_seconds)
                )
            rem = max(0, self.total - self.processed)
            self.eta_seconds = rem * (self.avg_query_seconds or 0.35)

    def _run_thread(
        self,
        api_key: str,
        username: str,
        seed_window: str,
        max_seed_artists: int,
        max_seed_tracks: int,
        include_station: bool,
        force_refresh: bool,
    ) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(
                self._async_pipeline(
                    api_key=api_key,
                    username=username,
                    seed_window=seed_window,
                    max_seed_artists=max_seed_artists,
                    max_seed_tracks=max_seed_tracks,
                    include_station=include_station,
                    force_refresh=force_refresh,
                )
            )
        finally:
            loop.close()

    async def _call_lfm(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        full = {k: str(v) for k, v in params.items() if v is not None}
        full["api_key"] = api_key
        full["format"] = "json"
        full["autocorrect"] = "1"
        url = f"{LASTFM_API_BASE}?{urllib.parse.urlencode(full)}"

        for attempt in range(3):
            await self._limiter.acquire()
            try:
                resp = await client.get(url)
                if resp.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    return {}
                data = resp.json()
                if isinstance(data, dict) and data.get("error"):
                    err_code = int(data.get("error") or 0)
                    if err_code in (10, 26):
                        raise ValueError(f"API Key de Last.fm inválida o suspendida ({data.get('message')}).")
                    return {}
                return data if isinstance(data, dict) else {}
            except ValueError:
                raise
            except Exception:
                if attempt == 2:
                    return {}
                await asyncio.sleep(1.0)
        return {}

    async def _async_pipeline(
        self,
        api_key: str,
        username: str,
        seed_window: str,
        max_seed_artists: int,
        max_seed_tracks: int,
        include_station: bool,
        force_refresh: bool,
    ) -> None:
        try:
            snap = await asyncio.to_thread(_catalog_cache.get_snapshot)
            taste = await asyncio.to_thread(extract_user_taste_profile, seed_window, snap)

            seed_artists_ordered = list(taste["artist_weights"].keys())[:max_seed_artists]
            seed_tracks_ordered = list(taste["track_weights"].keys())[:max_seed_tracks]

            # Filtrar semillas ya frescas en caché (< 14 días) salvo force_refresh
            cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
            fresh_sim_artists: Set[str] = set()
            fresh_top_releases: Set[str] = set()
            fresh_sim_tracks: Set[Tuple[str, str]] = set()

            if not force_refresh:
                with get_db_connection(DB_PATH) as conn:
                    fresh_sim_artists = {
                        str(r[0])
                        for r in conn.execute(
                            "SELECT DISTINCT seed_artist_norm FROM lastfm_similar_artists WHERE fetched_at >= ?;",
                            (cutoff_iso,),
                        ).fetchall()
                    }
                    fresh_top_releases = {
                        str(r[0])
                        for r in conn.execute(
                            "SELECT DISTINCT artist_norm FROM lastfm_artist_top_releases WHERE fetched_at >= ?;",
                            (cutoff_iso,),
                        ).fetchall()
                    }
                    fresh_sim_tracks = {
                        (str(r[0]), str(r[1]))
                        for r in conn.execute(
                            "SELECT DISTINCT seed_artist_norm, seed_title_norm FROM lastfm_similar_tracks WHERE fetched_at >= ?;",
                            (cutoff_iso,),
                        ).fetchall()
                    }

            artists_to_query_sim = [a for a in seed_artists_ordered if a not in fresh_sim_artists]
            tracks_to_query_sim = [t for t in seed_tracks_ordered if t not in fresh_sim_tracks]

            # Para álbumes/temas destacados, consultar tanto tus semillas como artistas locales con pistas sin oír
            local_artists_with_unheard = [
                anorm
                for anorm, info in snap["artists_by_norm"].items()
                if info["unheard_tracks"] > 0 and info["total_plays"] > 0
            ][:35]
            release_targets_raw = list(dict.fromkeys(seed_artists_ordered[:45] + local_artists_with_unheard))
            artists_to_query_top = [a for a in release_targets_raw if a not in fresh_top_releases]

            station_steps = 1 if (include_station and username) else 0
            total_steps = len(artists_to_query_sim) + len(artists_to_query_top) + len(tracks_to_query_sim) + station_steps

            with self._lock:
                self.total = max(1, total_steps)
                self.processed = 0

            async with httpx.AsyncClient(
                headers={"User-Agent": MUSICBRAINZ_USER_AGENT},
                timeout=14.0,
                follow_redirects=True,
                limits=httpx.Limits(max_keepalive_connections=6, max_connections=10),
            ) as client:
                # Fase 1: Artistas similares (`artist.getSimilar`)
                with self._lock:
                    self.phase = "similar_artists"

                discovered_unheard_local_artists: List[str] = []
                for anorm in artists_to_query_sim:
                    self._pause_event.wait()
                    if self._stop_requested:
                        break
                    disp_art = taste["artist_display"].get(anorm) or snap["artists_by_norm"].get(anorm, {}).get("artist") or anorm
                    with self._lock:
                        self.current_item = f"Artistas similares: {disp_art}"

                    t0 = time.perf_counter()
                    data = await self._call_lfm(
                        client,
                        api_key,
                        {"method": "artist.getsimilar", "artist": disp_art, "limit": 65},
                    )
                    raw_list = ((data.get("similarartists") or {}).get("artist")) or []
                    if isinstance(raw_list, dict):
                        raw_list = [raw_list]

                    now_iso = datetime.now(timezone.utc).isoformat()
                    batch_rows: List[Tuple[str, str, str, str, float, str]] = []
                    for item in raw_list:
                        if not isinstance(item, dict):
                            continue
                        sim_name = str(item.get("name") or "").strip()
                        if not sim_name:
                            continue
                        sim_norm = _canonical_lead_artist_norm(sim_name)
                        if not sim_norm or sim_norm == anorm:
                            continue
                        try:
                            mscore = max(0.0, min(1.0, float(item.get("match") or 0.0)))
                        except (TypeError, ValueError):
                            mscore = 0.0
                        if mscore <= 0.02:
                            continue
                        batch_rows.append((anorm, disp_art, sim_norm, sim_name, mscore, now_iso))

                        # Si este artista similar existe en la biblioteca local con 0 escuchas, anotarlo para traer sus top tracks/albums
                        loc_a = snap["artists_by_norm"].get(sim_norm)
                        if loc_a and loc_a["total_plays"] == 0 and sim_norm not in fresh_top_releases:
                            if sim_norm not in discovered_unheard_local_artists and len(discovered_unheard_local_artists) < 25:
                                discovered_unheard_local_artists.append(sim_norm)

                    if batch_rows:
                        def _save_sim_art(rows_to_save: List[tuple]) -> int:
                            with get_db_connection(DB_PATH) as conn:
                                conn.executemany(
                                    """
                                    INSERT INTO lastfm_similar_artists (
                                        seed_artist_norm, seed_artist, similar_artist_norm, similar_artist, match_score, fetched_at
                                    ) VALUES (?, ?, ?, ?, ?, ?)
                                    ON CONFLICT(seed_artist_norm, similar_artist_norm) DO UPDATE SET
                                        match_score = excluded.match_score,
                                        similar_artist = excluded.similar_artist,
                                        fetched_at = excluded.fetched_at;
                                    """,
                                    rows_to_save,
                                )
                                conn.commit()
                            return len(rows_to_save)

                        saved_cnt = await asyncio.to_thread(_save_sim_art, batch_rows)
                        with self._lock:
                            self.similar_artists_saved += saved_cnt
                            self._invalidate_graph_summary_cache()

                    self._record_step_timing(time.perf_counter() - t0)

                # Añadir artistas vírgenes locales recién descubiertos a la cola de top releases/tracks
                for extra_a in discovered_unheard_local_artists:
                    if extra_a not in artists_to_query_top:
                        artists_to_query_top.append(extra_a)
                        with self._lock:
                            self.total += 1

                # Fase 2: Top Álbumes + Top Tracks por artista (`artist.getTopAlbums` + `artist.getTopTracks`)
                with self._lock:
                    self.phase = "artist_top_catalog"

                for anorm in artists_to_query_top:
                    self._pause_event.wait()
                    if self._stop_requested:
                        break
                    disp_art = (
                        taste["artist_display"].get(anorm)
                        or snap["artists_by_norm"].get(anorm, {}).get("artist")
                        or anorm
                    )
                    with self._lock:
                        self.current_item = f"Discografía destacada: {disp_art}"

                    t0 = time.perf_counter()
                    alb_data = await self._call_lfm(
                        client,
                        api_key,
                        {"method": "artist.gettopalbums", "artist": disp_art, "limit": 20},
                    )
                    tr_data = await self._call_lfm(
                        client,
                        api_key,
                        {"method": "artist.gettoptracks", "artist": disp_art, "limit": 15},
                    )

                    raw_albs = ((alb_data.get("topalbums") or {}).get("album")) or []
                    if isinstance(raw_albs, dict):
                        raw_albs = [raw_albs]
                    raw_trs = ((tr_data.get("toptracks") or {}).get("track")) or []
                    if isinstance(raw_trs, dict):
                        raw_trs = [raw_trs]

                    now_iso = datetime.now(timezone.utc).isoformat()
                    alb_rows: List[tuple] = []
                    for rank_idx, alb in enumerate(raw_albs, start=1):
                        if not isinstance(alb, dict):
                            continue
                        al_name = str(alb.get("name") or "").strip()
                        if not al_name or al_name.lower() in ("(null)", "null", "unknown"):
                            continue
                        al_norm = _canonical_album_norm(al_name)
                        if not al_norm:
                            continue
                        try:
                            pc = int(alb.get("playcount") or 0)
                        except (TypeError, ValueError):
                            pc = 0
                        alb_rows.append((anorm, disp_art, al_norm, al_name, pc, rank_idx, now_iso))

                    tr_rows: List[tuple] = []
                    for rank_idx, tr in enumerate(raw_trs, start=1):
                        if not isinstance(tr, dict):
                            continue
                        t_name = str(tr.get("name") or "").strip()
                        t_norm = _canonical_title_norm(t_name)
                        if not t_norm:
                            continue
                        try:
                            pc = int(tr.get("playcount") or 0)
                            lis = int(tr.get("listeners") or 0)
                        except (TypeError, ValueError):
                            pc, lis = 0, 0
                        tr_rows.append((anorm, disp_art, t_norm, t_name, pc, lis, rank_idx, now_iso))

                    if alb_rows or tr_rows:
                        def _save_top_cat(a_rows: List[tuple], t_rows: List[tuple]) -> Tuple[int, int]:
                            with get_db_connection(DB_PATH) as conn:
                                if a_rows:
                                    conn.executemany(
                                        """
                                        INSERT INTO lastfm_artist_top_releases (
                                            artist_norm, artist_name, album_norm, album_name, playcount, rank, fetched_at
                                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                                        ON CONFLICT(artist_norm, album_norm) DO UPDATE SET
                                            playcount = excluded.playcount,
                                            rank = excluded.rank,
                                            fetched_at = excluded.fetched_at;
                                        """,
                                        a_rows,
                                    )
                                if t_rows:
                                    conn.executemany(
                                        """
                                        INSERT INTO lastfm_artist_top_tracks (
                                            artist_norm, artist_name, title_norm, title_name, playcount, listeners, rank, fetched_at
                                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                        ON CONFLICT(artist_norm, title_norm) DO UPDATE SET
                                            playcount = excluded.playcount,
                                            listeners = excluded.listeners,
                                            rank = excluded.rank,
                                            fetched_at = excluded.fetched_at;
                                        """,
                                        t_rows,
                                    )
                                conn.commit()
                            return (len(a_rows), len(t_rows))

                        na, nt = await asyncio.to_thread(_save_top_cat, alb_rows, tr_rows)
                        with self._lock:
                            self.top_releases_saved += na
                            self.top_tracks_saved += nt
                            self._invalidate_graph_summary_cache()

                    self._record_step_timing(time.perf_counter() - t0)

                # Fase 3: Pistas similares (`track.getSimilar`)
                with self._lock:
                    self.phase = "similar_tracks"

                for tkey in tracks_to_query_sim:
                    self._pause_event.wait()
                    if self._stop_requested:
                        break
                    s_art, s_tit = taste["track_display"].get(tkey, tkey)
                    with self._lock:
                        self.current_item = f"Pistas similares: {s_art} — {s_tit}"

                    t0 = time.perf_counter()
                    data = await self._call_lfm(
                        client,
                        api_key,
                        {"method": "track.getsimilar", "artist": s_art, "track": s_tit, "limit": 35},
                    )
                    raw_sim = ((data.get("similartracks") or {}).get("track")) or []
                    if isinstance(raw_sim, dict):
                        raw_sim = [raw_sim]

                    now_iso = datetime.now(timezone.utc).isoformat()
                    sim_t_rows: List[tuple] = []
                    for st in raw_sim:
                        if not isinstance(st, dict):
                            continue
                        art_obj = st.get("artist")
                        sim_a = str(art_obj.get("name") if isinstance(art_obj, dict) else (art_obj or "")).strip()
                        sim_t = str(st.get("name") or "").strip()
                        if not sim_a or not sim_t:
                            continue
                        sim_anorm = _canonical_lead_artist_norm(sim_a)
                        sim_tnorm = _canonical_title_norm(sim_t)
                        if not sim_anorm or not sim_tnorm or (sim_anorm, sim_tnorm) == tkey:
                            continue
                        try:
                            ms = max(0.0, min(1.0, float(st.get("match") or 0.0)))
                        except (TypeError, ValueError):
                            ms = 0.0
                        if ms <= 0.02:
                            continue
                        sim_t_rows.append((tkey[0], tkey[1], s_art, s_tit, sim_anorm, sim_tnorm, sim_a, sim_t, ms, now_iso))

                    if sim_t_rows:
                        def _save_sim_tr(rows_to_save: List[tuple]) -> int:
                            with get_db_connection(DB_PATH) as conn:
                                conn.executemany(
                                    """
                                    INSERT INTO lastfm_similar_tracks (
                                        seed_artist_norm, seed_title_norm, seed_artist, seed_title,
                                        similar_artist_norm, similar_title_norm, similar_artist, similar_title,
                                        match_score, fetched_at
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    ON CONFLICT(seed_artist_norm, seed_title_norm, similar_artist_norm, similar_title_norm)
                                    DO UPDATE SET
                                        match_score = excluded.match_score,
                                        fetched_at = excluded.fetched_at;
                                    """,
                                    rows_to_save,
                                )
                                conn.commit()
                            return len(rows_to_save)

                        saved_st = await asyncio.to_thread(_save_sim_tr, sim_t_rows)
                        with self._lock:
                            self.similar_tracks_saved += saved_st
                            self._invalidate_graph_summary_cache()

                    self._record_step_timing(time.perf_counter() - t0)

                # Fase 4 (Opcional, no bloqueante): Estación `recommended` de Last.fm
                if station_steps > 0 and not self._stop_requested:
                    with self._lock:
                        self.phase = "recommended_station"
                        self.current_item = f"Consultando radio recomendada de {username}..."
                    t0 = time.perf_counter()
                    try:
                        st_url = f"https://www.last.fm/player/station/user/{urllib.parse.quote(username)}/recommended"
                        st_resp = await client.get(st_url, headers={"Accept": "application/json"}, timeout=6.5)
                        if st_resp.status_code == 200:
                            st_json = st_resp.json()
                            playlist = (st_json.get("playlist") if isinstance(st_json, dict) else None) or []
                            now_iso = datetime.now(timezone.utc).isoformat()
                            st_rows: List[tuple] = []
                            for p in playlist:
                                if not isinstance(p, dict):
                                    continue
                                artists_arr = p.get("artists")
                                if isinstance(artists_arr, list) and artists_arr and isinstance(artists_arr[0], dict):
                                    p_art = str(artists_arr[0].get("name") or "").strip()
                                else:
                                    p_art = str(p.get("artist") or "").strip()
                                p_tit = str(p.get("name") or p.get("title") or "").strip()
                                if not p_art or not p_tit:
                                    continue
                                pa_norm = _canonical_lead_artist_norm(p_art)
                                pt_norm = _canonical_title_norm(p_tit)
                                if not pa_norm or not pt_norm:
                                    continue
                                dur = int(p.get("duration") or 0)
                                st_rows.append(("recommended", pa_norm, pt_norm, p_art, p_tit, dur, now_iso))

                            if st_rows:
                                def _save_station(rows_to_save: List[tuple]) -> int:
                                    with get_db_connection(DB_PATH) as conn:
                                        conn.executemany(
                                            """
                                            INSERT INTO lastfm_station_recommendations (
                                                station_type, artist_norm, title_norm, artist, title, duration_sec, seen_count, fetched_at
                                            ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                                            ON CONFLICT(station_type, artist_norm, title_norm) DO UPDATE SET
                                                seen_count = lastfm_station_recommendations.seen_count + 1,
                                                fetched_at = excluded.fetched_at;
                                            """,
                                            rows_to_save,
                                        )
                                        conn.commit()
                                    return len(rows_to_save)

                                scnt = await asyncio.to_thread(_save_station, st_rows)
                                with self._lock:
                                    self.station_tracks_saved += scnt
                                    self._invalidate_graph_summary_cache()
                    except Exception as st_exc:
                        logger.debug("Estación opcional recommended no disponible: %s", st_exc)
                    self._record_step_timing(time.perf_counter() - t0)

            if not self._stop_requested:
                set_app_setting("lastfm_rec_graph_last_sync_at", datetime.now(timezone.utc).isoformat())

            with self._lock:
                self._invalidate_graph_summary_cache()
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "STOPPED" if self._stop_requested else "COMPLETED"
                self.phase = "completed" if not self._stop_requested else "idle"
                self.current_item = "Grafo de recomendaciones actualizado" if not self._stop_requested else ""
                self.eta_seconds = 0.0

        except Exception as exc:
            logger.exception("Error sincronizando grafo de recomendaciones Last.fm: %s", exc)
            with self._lock:
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "ERROR"
                self.phase = "error"
                self.last_error = str(exc)


lastfm_graph_sync_orchestrator = LastFmGraphSyncOrchestrator()


# =============================================================================
# 5. Feedback, Wishlist y Reconciliación Automática contra Biblioteca Local
# =============================================================================


def _load_active_feedback_maps() -> Tuple[Set[str], Dict[str, Dict[str, Any]]]:
    """Devuelve (claves_ocultas_por_dismiss_o_snooze, mapa_wishlist_y_acquired)."""
    now_iso = datetime.now(timezone.utc).isoformat()
    hidden: Set[str] = set()
    wish_map: Dict[str, Dict[str, Any]] = {}
    with get_db_connection(DB_PATH) as conn:
        rows = conn.execute("SELECT * FROM recommendation_feedback;").fetchall()
    for r in rows:
        ekey = str(r["entity_key"])
        st = str(r["status"] or "")
        if st == "dismissed":
            hidden.add(ekey)
        elif st == "snoozed":
            sn_until = str(r["snoozed_until"] or "")
            if not sn_until or sn_until > now_iso:
                hidden.add(ekey)
        elif st in ("wishlist", "acquired"):
            wish_map[ekey] = dict(r)
    return (hidden, wish_map)


def reconcile_wishlist_with_library(snap: Optional[Dict[str, Any]] = None) -> int:
    """
    Cruza automáticamente todos los ítems pendientes en `wishlist` contra el catálogo local.
    Si el usuario ha añadido el tema, álbum o artista a su biblioteca, lo marca como `acquired`
    y enlaza su `local_track_id` para reproducirlo o verlo en la Galaxia 3D.
    """
    if snap is None:
        snap = _catalog_cache.get_snapshot()

    with get_db_connection(DB_PATH) as conn:
        pending = conn.execute(
            "SELECT entity_key, entity_type, artist, title, album FROM recommendation_feedback WHERE status = 'wishlist';"
        ).fetchall()

    if not pending:
        return 0

    now_iso = datetime.now(timezone.utc).isoformat()
    updates: List[Tuple[Optional[int], str, str]] = []
    matcher_index = snap["matcher_index"]
    artists_by_norm = snap["artists_by_norm"]

    for r in pending:
        ekey = str(r["entity_key"])
        etype = str(r["entity_type"] or "track")
        art = str(r["artist"] or "")
        tit = str(r["title"] or "")
        alb = str(r["album"] or "")
        anorm = _canonical_lead_artist_norm(art)

        matched_tid: Optional[int] = None
        if etype == "track":
            matched_tid = match_track_in_index(art, tit, matcher_index)
        elif etype == "album":
            loc_alb = _match_local_album(anorm, alb or tit, snap)
            if loc_alb and loc_alb["track_ids"]:
                matched_tid = int(loc_alb["artwork_track_id"] or loc_alb["track_ids"][0])
        elif etype == "artist":
            loc_art = artists_by_norm.get(anorm)
            if loc_art and loc_art["track_ids"]:
                matched_tid = int(loc_art["artwork_track_id"] or loc_art["track_ids"][0])

        if matched_tid is not None:
            updates.append((matched_tid, now_iso, ekey))

    if updates:
        with get_db_connection(DB_PATH) as conn:
            conn.executemany(
                "UPDATE recommendation_feedback SET status = 'acquired', local_track_id = ?, updated_at = ? WHERE entity_key = ?;",
                updates,
            )
            conn.commit()
    return len(updates)


def set_recommendation_feedback(
    entity_type: str,
    status: str,
    artist: str,
    title: str = "",
    album: str = "",
    entity_key: Optional[str] = None,
    cover_url: str = "",
    local_track_id: Optional[int] = None,
    notes: str = "",
    reason_summary: str = "",
    snooze_days: int = 30,
) -> Dict[str, Any]:
    et = (entity_type or "track").strip().lower()
    if et not in ("track", "album", "artist"):
        et = "track"
    st = (status or "wishlist").strip().lower()
    ekey = entity_key.strip() if (entity_key and entity_key.strip()) else make_recommendation_entity_key(et, artist, title, album)

    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat()

    if st in ("clear", "none", "delete"):
        with get_db_connection(DB_PATH) as conn:
            conn.execute("DELETE FROM recommendation_feedback WHERE entity_key = ?;", (ekey,))
            conn.commit()
        return {"entity_key": ekey, "status": "cleared"}

    if st not in ("wishlist", "acquired", "dismissed", "snoozed"):
        raise ValueError(f"Estado de feedback no soportado: {st}")

    snoozed_until = (now_utc + timedelta(days=max(1, int(snooze_days)))).isoformat() if st == "snoozed" else None
    links = build_external_music_links(artist=artist, title=title, album=album)

    with get_db_connection(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO recommendation_feedback (
                entity_key, entity_type, status, artist, title, album,
                cover_url, local_track_id, notes, reason_summary,
                external_links_json, snoozed_until, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(entity_key) DO UPDATE SET
                status = excluded.status,
                cover_url = CASE WHEN excluded.cover_url != '' THEN excluded.cover_url ELSE recommendation_feedback.cover_url END,
                local_track_id = COALESCE(excluded.local_track_id, recommendation_feedback.local_track_id),
                notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE recommendation_feedback.notes END,
                reason_summary = CASE WHEN excluded.reason_summary != '' THEN excluded.reason_summary ELSE recommendation_feedback.reason_summary END,
                external_links_json = excluded.external_links_json,
                snoozed_until = excluded.snoozed_until,
                updated_at = excluded.updated_at;
            """,
            (
                ekey,
                et,
                st,
                artist.strip(),
                title.strip(),
                album.strip(),
                cover_url.strip(),
                local_track_id,
                notes.strip(),
                reason_summary.strip(),
                json.dumps(links, ensure_ascii=False),
                snoozed_until,
                now_iso,
                now_iso,
            ),
        )
        conn.commit()

    return {"entity_key": ekey, "entity_type": et, "status": st, "external_links": links}


def list_wishlist_items(include_acquired: bool = True, include_dismissed: bool = False) -> Dict[str, Any]:
    snap = _catalog_cache.get_snapshot()
    newly_reconciled = reconcile_wishlist_with_library(snap)

    allowed_statuses = ["wishlist"]
    if include_acquired:
        allowed_statuses.append("acquired")
    if include_dismissed:
        allowed_statuses.extend(["dismissed", "snoozed"])

    placeholders = ",".join("?" for _ in allowed_statuses)
    with get_db_connection(DB_PATH) as conn:
        rows = conn.execute(
            f"SELECT * FROM recommendation_feedback WHERE status IN ({placeholders}) ORDER BY CASE WHEN status = 'wishlist' THEN 0 WHEN status = 'acquired' THEN 1 ELSE 2 END, updated_at DESC;",
            tuple(allowed_statuses),
        ).fetchall()
        counts_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM recommendation_feedback GROUP BY status;"
        ).fetchall()

    counts = {str(r["status"]): int(r["cnt"] or 0) for r in counts_rows}
    items: List[Dict[str, Any]] = []
    for r in rows:
        et = str(r["entity_type"] or "track")
        art = str(r["artist"] or "")
        tit = str(r["title"] or "")
        alb = str(r["album"] or "")
        anorm = _canonical_lead_artist_norm(art)
        loc_tid = int(r["local_track_id"]) if r["local_track_id"] is not None else None
        track_ids: List[int] = []
        artwork_tid = loc_tid

        if et == "album":
            loc_alb = _match_local_album(anorm, alb or tit, snap)
            if loc_alb:
                track_ids = list(loc_alb["track_ids"])
                artwork_tid = int(loc_alb["artwork_track_id"])
        elif et == "artist":
            loc_art = snap["artists_by_norm"].get(anorm)
            if loc_art:
                track_ids = list(loc_art["track_ids"][:50])
                artwork_tid = int(loc_art["artwork_track_id"])
        elif loc_tid and loc_tid in snap["tracks_by_id"]:
            track_ids = [loc_tid]

        links = json.loads(r["external_links_json"] or "{}") or build_external_music_links(art, tit, alb)
        links.pop("spotify", None)
        if not links.get("deezer"):
            links["deezer"] = build_external_music_links(art, tit, alb)["deezer"]
        items.append(
            {
                "entity_key": str(r["entity_key"]),
                "entity_type": et,
                "status": str(r["status"]),
                "artist": art,
                "title": tit,
                "album": alb,
                "cover_url": str(r["cover_url"] or ""),
                "artwork_track_id": artwork_tid,
                "local_track_id": loc_tid,
                "track_ids": track_ids,
                "notes": str(r["notes"] or ""),
                "reason_summary": str(r["reason_summary"] or ""),
                "external_links": links,
                "created_at": str(r["created_at"] or ""),
                "updated_at": str(r["updated_at"] or ""),
            }
        )

    return {
        "newly_reconciled": newly_reconciled,
        "wishlist_count": counts.get("wishlist", 0),
        "acquired_count": counts.get("acquired", 0),
        "dismissed_count": counts.get("dismissed", 0) + counts.get("snoozed", 0),
        "items": items,
    }


# =============================================================================
# 6. Motor Principal de Recomendaciones (Local Sin Escuchar + Externo)
# =============================================================================


def _load_cached_external_previews() -> Dict[str, Dict[str, str]]:
    """Carga portadas y previews vigentes ya resueltos en caché para pintarlos al vuelo sin esperar red."""
    out: Dict[str, Dict[str, str]] = {}
    try:
        with get_db_connection(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT cache_key, preview_url, cover_url FROM external_preview_cache WHERE cover_url != '' OR preview_url != '';"
            ).fetchall()
        for r in rows:
            purl = str(r["preview_url"] or "")
            if purl and _is_preview_url_expired(purl):
                purl = ""
            out[str(r["cache_key"])] = {
                "preview_url": purl,
                "cover_url": str(r["cover_url"] or ""),
            }
    except Exception:
        pass
    return out


def _load_cached_album_tracklists() -> Dict[str, List[Dict[str, Any]]]:
    """Carga los tracklists cacheados de álbumes externos para medir cobertura local por pista."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    try:
        with get_db_connection(DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT cache_key, tracklist_json
                FROM external_preview_cache
                WHERE entity_type = 'album'
                  AND tracklist_json IS NOT NULL
                  AND tracklist_json != ''
                  AND tracklist_json != '[]';
                """
            ).fetchall()
        for r in rows:
            try:
                tl = json.loads(str(r["tracklist_json"]))
            except Exception:
                continue
            if isinstance(tl, list) and tl:
                out[str(r["cache_key"])] = tl
    except Exception:
        pass
    return out


def _load_scrobbled_albums_index() -> Tuple[Set[Tuple[str, str]], Dict[str, List[str]]]:
    """Construye un índice de álbumes ya escuchados en `user_scrobbles` por (artista, álbum)."""
    exact_set: Set[Tuple[str, str]] = set()
    by_artist: Dict[str, List[str]] = {}
    seen_by_artist: Dict[str, Set[str]] = {}
    try:
        with get_db_connection(DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT artist, album
                FROM user_scrobbles
                WHERE album IS NOT NULL AND TRIM(album) != ''
                GROUP BY LOWER(artist), LOWER(album);
                """
            ).fetchall()
        for r in rows:
            an = _canonical_lead_artist_norm(str(r["artist"] or ""))
            aln = _canonical_album_norm(str(r["album"] or ""))
            if (
                not an
                or not aln
                or an in _GENERIC_ENTITY_NAMES
                or aln in _GENERIC_ENTITY_NAMES
            ):
                continue
            exact_set.add((an, aln))
            seen = seen_by_artist.setdefault(an, set())
            if aln not in seen:
                seen.add(aln)
                by_artist.setdefault(an, []).append(aln)
    except Exception:
        return (set(), {})
    return (exact_set, by_artist)


def _has_scrobbled_album(
    artist_norm: str,
    album_norm: str,
    scrobbled_exact: Set[Tuple[str, str]],
    scrobbled_by_artist: Dict[str, List[str]],
) -> bool:
    """Comprueba si el álbum ya fue scrobbleado (exacto o tolerante dentro del mismo artista)."""
    if not artist_norm or not album_norm:
        return False
    if (artist_norm, album_norm) in scrobbled_exact:
        return True
    for cand_norm in scrobbled_by_artist.get(artist_norm) or []:
        if album_norm in cand_norm or cand_norm in album_norm:
            shorter, longer = (album_norm, cand_norm) if len(album_norm) <= len(cand_norm) else (cand_norm, album_norm)
            if len(shorter) >= 5 and (len(shorter) / max(1, len(longer))) >= 0.70:
                return True
        if SequenceMatcher(None, album_norm, cand_norm).ratio() >= 0.86:
            return True
    return False


def _is_external_album_owned_or_heard(
    artist_norm: str,
    artist_names: Tuple[str, ...],
    album_name: str,
    album_norm: str,
    entity_key: str,
    snap: Dict[str, Any],
    cached_tracklists: Dict[str, List[Dict[str, Any]]],
    scrobbled_exact: Set[Tuple[str, str]],
    scrobbled_by_artist: Dict[str, List[str]],
) -> bool:
    """Determina si un lanzamiento externo ya está en la librería local o ya fue escuchado en scrobbles."""
    if _match_local_album(artist_norm, album_name, snap) is not None:
        return True

    if _has_scrobbled_album(artist_norm, album_norm, scrobbled_exact, scrobbled_by_artist):
        return True

    matcher_index = snap["matcher_index"]
    fallback_artist = next((a for a in artist_names if a), artist_norm)
    tl = cached_tracklists.get(entity_key)
    if tl:
        tl_total = len(tl)
        tl_local = sum(
            1
            for t in tl
            if isinstance(t, dict)
            and match_track_in_index(
                str(t.get("artist") or fallback_artist),
                str(t.get("title") or ""),
                matcher_index,
            )
            is not None
        )
        if tl_total <= 2 and tl_local == tl_total:
            return True
        if tl_total >= 3:
            if (tl_local / tl_total) >= 0.70:
                return True
            return False

    seen_artists: Set[str] = set()
    for cand_artist in artist_names:
        cand = str(cand_artist or "").strip()
        if not cand or cand in seen_artists:
            continue
        seen_artists.add(cand)
        if match_track_in_index(cand, album_name, matcher_index) is not None:
            return True

    return False


def compute_recommendations(
    scope: str = "local",
    category: str = "all",
    seed_window: str = "180d",
    social_weight: float = 0.60,
    max_plays: int = 0,
    require_unheard_plex: bool = False,
    forgotten_days: int = 365,
    search: str = "",
    limit: int = 72,
) -> Dict[str, Any]:
    """
    Calcula recomendaciones explicables combinando el grafo de Last.fm con similitud acústica MERT+CLAP.
    - scope='local': contrasta con pistas/álbumes/artistas que SÍ están en tu biblioteca pero sin escuchar.
    - scope='external': sugiere artistas, álbumes y temas recomendados que NO están en tu biblioteca.
    """
    t0 = time.perf_counter()
    sc = "external" if (scope or "").strip().lower() == "external" else "local"
    cat = (category or "all").strip().lower()
    if cat not in ("all", "artists", "albums", "tracks", "forgotten"):
        cat = "all"

    w_social_req = max(0.0, min(1.0, float(social_weight)))
    snap = _catalog_cache.get_snapshot()
    tracks_by_id: Dict[int, Dict[str, Any]] = snap["tracks_by_id"]
    artists_by_norm: Dict[str, Dict[str, Any]] = snap["artists_by_norm"]
    albums_by_key: Dict[Tuple[str, str], Dict[str, Any]] = snap["albums_by_key"]
    matcher_index = snap["matcher_index"]

    taste = extract_user_taste_profile(seed_window=seed_window, snap=snap)
    seed_artist_weights: Dict[str, float] = taste["artist_weights"]
    seed_artist_display: Dict[str, str] = taste["artist_display"]
    seed_track_weights: Dict[Tuple[str, str], float] = taste["track_weights"]
    seed_track_display: Dict[Tuple[str, str], Tuple[str, str]] = taste["track_display"]

    hidden_keys, wish_map = _load_active_feedback_maps()

    # Leer tablas del grafo Last.fm desde SQLite
    sim_artist_acc: Dict[str, Dict[str, Any]] = {}
    sim_track_acc: Dict[Tuple[str, str], Dict[str, Any]] = {}
    top_releases_by_artist: Dict[str, List[Dict[str, Any]]] = {}
    top_tracks_rank_by_artist: Dict[str, Dict[str, int]] = {}
    station_set: Set[Tuple[str, str]] = set()
    station_items: List[Dict[str, Any]] = []

    with get_db_connection(DB_PATH) as conn:
        sa_rows = conn.execute(
            "SELECT seed_artist_norm, seed_artist, similar_artist_norm, similar_artist, match_score FROM lastfm_similar_artists;"
        ).fetchall()
        st_rows = conn.execute(
            "SELECT seed_artist_norm, seed_title_norm, seed_artist, seed_title, similar_artist_norm, similar_title_norm, similar_artist, similar_title, match_score FROM lastfm_similar_tracks;"
        ).fetchall()
        rel_rows = conn.execute(
            "SELECT artist_norm, artist_name, album_norm, album_name, playcount, rank FROM lastfm_artist_top_releases ORDER BY artist_norm, rank ASC;"
        ).fetchall()
        tt_rows = conn.execute(
            "SELECT artist_norm, title_norm, rank FROM lastfm_artist_top_tracks;"
        ).fetchall()
        rad_rows = conn.execute(
            "SELECT artist_norm, title_norm, artist, title, duration_sec, seen_count FROM lastfm_station_recommendations;"
        ).fetchall()

    for r in sa_rows:
        s_norm = str(r["seed_artist_norm"])
        sw = seed_artist_weights.get(s_norm)
        if sw is None:
            continue
        t_norm = str(r["similar_artist_norm"])
        ms = float(r["match_score"] or 0.0)
        contrib = sw * ms
        entry = sim_artist_acc.get(t_norm)
        if entry is None:
            entry = {
                "artist": str(r["similar_artist"] or t_norm),
                "raw_score": 0.0,
                "max_match": 0.0,
                "seeds": [],
            }
            sim_artist_acc[t_norm] = entry
        entry["raw_score"] += contrib
        if ms > entry["max_match"]:
            entry["max_match"] = ms
        s_disp = seed_artist_display.get(s_norm) or str(r["seed_artist"] or s_norm)
        entry["seeds"].append((contrib, s_disp))

    # Normalizar puntuación colaborativa de artistas con curva cóncava suave
    max_sa_raw = max((e["raw_score"] for e in sim_artist_acc.values()), default=0.0)
    for t_norm, entry in sim_artist_acc.items():
        entry["seeds"].sort(key=lambda x: x[0], reverse=True)
        seen_s: List[str] = []
        for _, sname in entry["seeds"]:
            if sname not in seen_s:
                seen_s.append(sname)
            if len(seen_s) >= 4:
                break
        entry["seed_names"] = seen_s
        entry["seed_count"] = len(entry["seeds"])
        norm_social = float(np.sqrt(entry["raw_score"] / max(1e-6, max_sa_raw))) if max_sa_raw > 0 else 0.0
        entry["social_norm"] = min(1.0, 0.72 * norm_social + 0.28 * entry["max_match"])

    for r in st_rows:
        s_key = (str(r["seed_artist_norm"]), str(r["seed_title_norm"]))
        sw = seed_track_weights.get(s_key) or (seed_artist_weights.get(s_key[0], 0.0) * 0.65)
        if sw <= 0.0:
            continue
        t_key = (str(r["similar_artist_norm"]), str(r["similar_title_norm"]))
        ms = float(r["match_score"] or 0.0)
        contrib = sw * ms
        entry = sim_track_acc.get(t_key)
        if entry is None:
            entry = {
                "artist": str(r["similar_artist"]),
                "title": str(r["similar_title"]),
                "raw_score": 0.0,
                "max_match": 0.0,
                "seeds": [],
            }
            sim_track_acc[t_key] = entry
        entry["raw_score"] += contrib
        if ms > entry["max_match"]:
            entry["max_match"] = ms
        s_art, s_tit = seed_track_display.get(s_key, (str(r["seed_artist"]), str(r["seed_title"])))
        entry["seeds"].append((contrib, f"{s_tit} ({s_art})"))

    max_st_raw = max((e["raw_score"] for e in sim_track_acc.values()), default=0.0)
    for t_key, entry in sim_track_acc.items():
        entry["seeds"].sort(key=lambda x: x[0], reverse=True)
        seen_st: List[str] = []
        for _, lbl in entry["seeds"]:
            if lbl not in seen_st:
                seen_st.append(lbl)
            if len(seen_st) >= 3:
                break
        entry["seed_labels"] = seen_st
        entry["seed_count"] = len(entry["seeds"])
        norm_st = float(np.sqrt(entry["raw_score"] / max(1e-6, max_st_raw))) if max_st_raw > 0 else 0.0
        entry["social_norm"] = min(1.0, 0.70 * norm_st + 0.30 * entry["max_match"])

    for r in rel_rows:
        anorm = str(r["artist_norm"])
        top_releases_by_artist.setdefault(anorm, []).append(
            {
                "artist_name": str(r["artist_name"] or ""),
                "album_norm": str(r["album_norm"]),
                "album_name": str(r["album_name"]),
                "playcount": int(r["playcount"] or 0),
                "rank": int(r["rank"] or 99),
            }
        )

    for r in tt_rows:
        top_tracks_rank_by_artist.setdefault(str(r["artist_norm"]), {})[str(r["title_norm"])] = int(r["rank"] or 99)

    for r in rad_rows:
        rk = (str(r["artist_norm"]), str(r["title_norm"]))
        station_set.add(rk)
        station_items.append(dict(r))

    graph_has_data = bool(sim_artist_acc or sim_track_acc or top_releases_by_artist)
    # Si el grafo aún no se ha sincronizado, no penalizar candidatos puramente acústicos
    w_social = w_social_req if graph_has_data else 0.0
    w_acoustic = 1.0 - w_social

    graph_summary = lastfm_graph_sync_orchestrator.get_graph_summary()
    unheard_tracks_total = sum(1 for t in tracks_by_id.values() if t["user_play_count"] == 0)
    unheard_artists_total = sum(1 for a in artists_by_norm.values() if a["total_plays"] == 0)
    unheard_albums_total = sum(1 for al in albums_by_key.values() if al["total_plays"] == 0)

    search_q = search.strip().lower()

    def _matches_search(card: Dict[str, Any]) -> bool:
        if not search_q:
            return True
        haystack = " ".join(
            [
                str(card.get("artist") or ""),
                str(card.get("title") or ""),
                str(card.get("album") or ""),
                str(card.get("genre") or ""),
                str(card.get("reason_primary") or ""),
                str(card.get("reason_secondary") or ""),
            ]
        ).lower()
        return search_q in haystack

    # =========================================================================
    # MODO LOCAL: En tu biblioteca pero sin escuchar / joyas olvidadas
    # =========================================================================
    if sc == "local":
        acoustic_scores, closest_seed_map = _acoustic_store.score_against_seeds(taste["local_seed_tracks"])
        now_utc = datetime.now(timezone.utc)

        def _is_eligible_unheard(tr: Dict[str, Any]) -> bool:
            if tr["is_instrumental"] and tr["duration_sec"] < 45:
                return False
            if tr["user_play_count"] > max_plays:
                return False
            if require_unheard_plex and tr["plex_view_count"] > 0:
                return False
            return True

        # 1) ARTISTAS SIN ESTRENAR (total_plays <= max_plays)
        artist_cards: List[Dict[str, Any]] = []
        for anorm, ainfo in artists_by_norm.items():
            if ainfo["total_plays"] > max_plays:
                continue
            if require_unheard_plex and ainfo["plex_plays"] > 0:
                continue
            ekey = f"artist::{anorm}"
            if ekey in hidden_keys:
                continue

            sim_info = sim_artist_acc.get(anorm)
            soc_score = float(sim_info["social_norm"]) if sim_info else 0.0

            tr_ac_vals = [acoustic_scores.get(tid, 0.0) for tid in ainfo["track_ids"] if tid in acoustic_scores]
            tr_ac_vals.sort(reverse=True)
            ac_score = float(np.mean(tr_ac_vals[:4])) if tr_ac_vals else 0.0

            if soc_score < 0.05 and ac_score < 0.35:
                continue

            # Elegir mejor pista de entrada (priorizando Top #1-5 en Last.fm o máxima afinidad acústica)
            tt_ranks = top_tracks_rank_by_artist.get(anorm, {})
            best_tid = ainfo["artwork_track_id"]
            best_starter_val = -1.0
            for tid in ainfo["track_ids"]:
                tr = tracks_by_id[tid]
                if tr["duration_sec"] > 0 and tr["duration_sec"] < 55:
                    continue
                r_idx = tt_ranks.get(tr["title_norm"], 50)
                rank_bonus = max(0.0, (16 - r_idx) / 15.0) * 0.45 if r_idx <= 15 else 0.0
                val = acoustic_scores.get(tid, 0.0) * 0.55 + rank_bonus
                if val > best_starter_val:
                    best_starter_val = val
                    best_tid = tid

            combined = w_social * soc_score + w_acoustic * ac_score
            if sim_info and sim_info["seed_count"] >= 3:
                combined = min(1.0, combined + 0.06)

            starter_tr = tracks_by_id[best_tid]
            seed_names = sim_info["seed_names"][:3] if sim_info else []
            if seed_names:
                reason_p = f"Similar en Last.fm a {', '.join(seed_names)}"
            else:
                closest_tid = closest_seed_map.get(best_tid)
                c_tr = tracks_by_id.get(closest_tid) if closest_tid else None
                reason_p = (
                    f"Afinidad acústica con «{c_tr['title']}» ({c_tr['artist']})"
                    if c_tr
                    else "Descubrimiento acústico sin estrenar en tu librería"
                )

            reason_s = (
                f"{ainfo['unheard_tracks']} pistas sin escuchar en disco · "
                f"Tema sugerido: «{starter_tr['title']}»"
                + (f" · {round(ac_score * 100)}% acústico" if ac_score > 0 else "")
            )

            card = {
                "entity_key": ekey,
                "scope": "local",
                "entity_type": "artist",
                "badge_kind": "unheard_artist",
                "artist": ainfo["artist"],
                "title": starter_tr["title"],
                "album": starter_tr["album"],
                "genre": ainfo["genre"] or starter_tr["genre"],
                "year": starter_tr["year"],
                "duration_sec": starter_tr["duration_sec"],
                "score": round(combined * 100.0, 1),
                "social_score": round(soc_score * 100.0, 1),
                "acoustic_score": round(ac_score * 100.0, 1),
                "reason_primary": reason_p,
                "reason_secondary": reason_s,
                "similar_to": seed_names,
                "artwork_track_id": ainfo["artwork_track_id"],
                "cover_url": "",
                "preview_url": "",
                "representative_track_id": best_tid,
                "track_ids": ainfo["track_ids"][:40],
                "total_tracks": ainfo["total_tracks"],
                "unheard_tracks": ainfo["unheard_tracks"],
                "user_play_count": ainfo["total_plays"],
                "plex_view_count": ainfo["plex_plays"],
                "user_rating": ainfo["max_rating"],
                "last_played_at": None,
                "wishlist_status": (wish_map.get(ekey) or {}).get("status"),
                "external_links": {},
            }
            if _matches_search(card):
                artist_cards.append(card)

        artist_cards.sort(key=lambda c: c["score"], reverse=True)

        # 2) ÁLBUMES PENDIENTES (de artistas ya escuchados o recomendados por Last.fm)
        album_cards: List[Dict[str, Any]] = []
        for (anorm, alnorm), alinfo in albums_by_key.items():
            if alinfo["total_tracks"] < 3:
                continue
            unheard_cnt = alinfo["unheard_strict_tracks"] if require_unheard_plex else alinfo["unheard_tracks"]
            if unheard_cnt < max(2, int(np.ceil(alinfo["total_tracks"] * 0.60))):
                continue
            if max_plays == 0 and alinfo["total_plays"] > max(2, alinfo["total_tracks"] // 3):
                continue

            ekey = f"album::{anorm}::{alnorm}"
            if ekey in hidden_keys:
                continue

            ainfo = artists_by_norm.get(anorm)
            artist_total_plays = ainfo["total_plays"] if ainfo else 0
            seed_art_w = seed_artist_weights.get(anorm, 0.0)
            sim_info = sim_artist_acc.get(anorm)

            # Comprobar si este álbum figura entre los Top Releases de Last.fm para ese artista
            lfm_rank: Optional[int] = None
            for rel in top_releases_by_artist.get(anorm, []):
                rel_norm = rel["album_norm"]
                if rel_norm == alnorm or (
                    min(len(rel_norm), len(alnorm)) >= 5
                    and (rel_norm in alnorm or alnorm in rel_norm or SequenceMatcher(None, rel_norm, alnorm).ratio() >= 0.86)
                ):
                    lfm_rank = rel["rank"]
                    break

            rank_boost = max(0.0, (12 - lfm_rank) / 11.0) * 0.28 if (lfm_rank and lfm_rank <= 11) else 0.0
            known_artist_social = min(1.0, seed_art_w * 0.82 + rank_boost + (0.12 if artist_total_plays >= 15 else 0.0))
            sim_artist_social = min(1.0, (sim_info["social_norm"] if sim_info else 0.0) + rank_boost * 0.6)
            soc_score = max(known_artist_social, sim_artist_social)

            alb_ac_vals = [acoustic_scores.get(tid, 0.0) for tid in alinfo["track_ids"] if tid in acoustic_scores]
            alb_ac_vals.sort(reverse=True)
            ac_score = float(np.mean(alb_ac_vals[:4])) if alb_ac_vals else 0.0

            if soc_score < 0.08 and ac_score < 0.38:
                continue

            unheard_ratio = unheard_cnt / max(1, alinfo["total_tracks"])
            w_alb_soc = w_social_req if (graph_has_data or artist_total_plays > 0) else 0.0
            combined = (w_alb_soc * soc_score + (1.0 - w_alb_soc) * ac_score) * (0.88 + 0.12 * unheard_ratio)

            # Elegir primera pista sin escuchar (o con mayor afinidad) para reproducir al instante
            unheard_tids = [
                tid for tid in alinfo["track_ids"] if _is_eligible_unheard(tracks_by_id[tid])
            ] or alinfo["track_ids"]
            rep_tid = max(unheard_tids, key=lambda tid: acoustic_scores.get(tid, 0.0))

            seed_names = sim_info["seed_names"][:3] if sim_info else []
            if artist_total_plays > 0:
                reason_p = (
                    f"Has escuchado a {alinfo['artist']} ({artist_total_plays} scrobbles), "
                    f"pero tienes este álbum con {unheard_cnt}/{alinfo['total_tracks']} sin oír"
                )
            elif seed_names:
                reason_p = f"Álbum completo en disco · Similar en Last.fm a {', '.join(seed_names)}"
            else:
                reason_p = f"Álbum completo sin estrenar ({unheard_cnt}/{alinfo['total_tracks']} pistas)"

            rank_tag = f"Top #{lfm_rank} álbum del artista en Last.fm · " if lfm_rank and lfm_rank <= 15 else ""
            reason_s = f"{rank_tag}{round(ac_score * 100)}% afinidad acústica" + (
                f" · {alinfo['year']}" if alinfo["year"] else ""
            )

            card = {
                "entity_key": ekey,
                "scope": "local",
                "entity_type": "album",
                "badge_kind": "pending_album",
                "artist": alinfo["artist"],
                "title": tracks_by_id[rep_tid]["title"],
                "album": alinfo["album"],
                "genre": alinfo["genre"],
                "year": alinfo["year"],
                "duration_sec": round(alinfo["duration_sec"], 1),
                "score": round(min(99.9, combined * 100.0), 1),
                "social_score": round(soc_score * 100.0, 1),
                "acoustic_score": round(ac_score * 100.0, 1),
                "reason_primary": reason_p,
                "reason_secondary": reason_s,
                "similar_to": seed_names,
                "artwork_track_id": alinfo["artwork_track_id"],
                "cover_url": "",
                "preview_url": "",
                "representative_track_id": rep_tid,
                "track_ids": unheard_tids,
                "total_tracks": alinfo["total_tracks"],
                "unheard_tracks": unheard_cnt,
                "user_play_count": alinfo["total_plays"],
                "plex_view_count": alinfo["plex_plays"],
                "user_rating": alinfo["max_rating"],
                "last_played_at": alinfo["last_played_at"],
                "wishlist_status": (wish_map.get(ekey) or {}).get("status"),
                "external_links": {},
            }
            if _matches_search(card):
                album_cards.append(card)

        # Limitar máximo 2 álbumes por mismo artista para mantener variedad tipo Last.fm Pro
        album_cards.sort(key=lambda c: c["score"], reverse=True)
        diversified_albums: List[Dict[str, Any]] = []
        per_artist_alb_cnt: Dict[str, int] = {}
        for c in album_cards:
            ak = _canonical_lead_artist_norm(c["artist"])
            if per_artist_alb_cnt.get(ak, 0) >= 2:
                continue
            per_artist_alb_cnt[ak] = per_artist_alb_cnt.get(ak, 0) + 1
            diversified_albums.append(c)
        album_cards = diversified_albums

        # 3) PISTAS RECOMENDADAS SIN ESCUCHAR
        track_candidates: List[Dict[str, Any]] = []
        for tid, tr in tracks_by_id.items():
            if not _is_eligible_unheard(tr):
                continue
            anorm = tr["artist_norm"]
            tnorm = tr["title_norm"]
            if not anorm or not tnorm or anorm in _GENERIC_ENTITY_NAMES:
                continue
            ekey = f"track::{anorm}::{tnorm}"
            if ekey in hidden_keys:
                continue

            tkey = (anorm, tnorm)
            st_info = sim_track_acc.get(tkey)
            sa_info = sim_artist_acc.get(anorm)
            in_station = tkey in station_set
            tt_rank = top_tracks_rank_by_artist.get(anorm, {}).get(tnorm)
            known_art_w = seed_artist_weights.get(anorm, 0.0)

            soc_track = st_info["social_norm"] if st_info else 0.0
            soc_art = (sa_info["social_norm"] * 0.78) if sa_info else (known_art_w * 0.72)
            rank_bonus = max(0.0, (12 - tt_rank) / 12.0) * 0.24 if (tt_rank and tt_rank <= 12) else 0.0
            station_bonus = 0.28 if in_station else 0.0
            soc_score = min(1.0, max(soc_track, soc_art) + rank_bonus + station_bonus)

            ac_score = acoustic_scores.get(tid, 0.0)
            if soc_score < 0.10 and ac_score < 0.45:
                continue

            combined = w_social * soc_score + w_acoustic * ac_score
            seed_names = sa_info["seed_names"][:3] if sa_info else []

            if in_station:
                reason_p = "Recomendada directamente por tu radio personalizada de Last.fm"
            elif st_info and st_info["seed_labels"]:
                reason_p = f"Pista similar en Last.fm a {', '.join(st_info['seed_labels'][:2])}"
            elif tt_rank and tt_rank <= 10 and known_art_w > 0:
                reason_p = f"Top #{tt_rank} de {tr['artist']} en Last.fm y aún sin escuchar en tu librería"
            elif seed_names:
                reason_p = f"De artista similar a {', '.join(seed_names)}"
            else:
                closest_tid = closest_seed_map.get(tid)
                c_tr = tracks_by_id.get(closest_tid) if closest_tid else None
                reason_p = (
                    f"Vecina acústica directa de «{c_tr['title']}» ({c_tr['artist']})"
                    if c_tr
                    else "Alta afinidad acústica MERT/CLAP con tu perfil"
                )

            closest_tid = closest_seed_map.get(tid)
            c_tr = tracks_by_id.get(closest_tid) if closest_tid else None
            reason_s_parts: List[str] = []
            if ac_score > 0:
                reason_s_parts.append(f"{round(ac_score * 100)}% afinidad acústica")
            if c_tr and "Vecina acústica" not in reason_p:
                reason_s_parts.append(f"suena cercano a «{c_tr['title']}»")
            if tr["album"] and not reason_s_parts and tr["album"].strip().lower() != tr["title"].strip().lower():
                reason_s_parts.append(f"álbum «{tr['album']}»")

            card = {
                "entity_key": ekey,
                "scope": "local",
                "entity_type": "track",
                "badge_kind": "recommended_track",
                "artist": tr["artist"],
                "title": tr["title"],
                "album": tr["album"],
                "genre": tr["genre"],
                "year": tr["year"],
                "duration_sec": tr["duration_sec"],
                "score": round(min(99.9, combined * 100.0), 1),
                "social_score": round(soc_score * 100.0, 1),
                "acoustic_score": round(ac_score * 100.0, 1),
                "reason_primary": reason_p,
                "reason_secondary": " · ".join(reason_s_parts),
                "similar_to": seed_names,
                "artwork_track_id": tid,
                "cover_url": "",
                "preview_url": "",
                "representative_track_id": tid,
                "track_ids": [tid],
                "total_tracks": 1,
                "unheard_tracks": 1 if tr["user_play_count"] == 0 else 0,
                "user_play_count": tr["user_play_count"],
                "plex_view_count": tr["plex_view_count"],
                "user_rating": tr["user_rating"],
                "last_played_at": tr["last_played_at"],
                "wishlist_status": (wish_map.get(ekey) or {}).get("status"),
                "external_links": {},
            }
            if _matches_search(card):
                track_candidates.append(card)

        track_candidates.sort(key=lambda c: c["score"], reverse=True)
        track_cards: List[Dict[str, Any]] = []
        per_artist_tr_cnt: Dict[str, int] = {}
        for c in track_candidates:
            ak = _canonical_lead_artist_norm(c["artist"])
            if per_artist_tr_cnt.get(ak, 0) >= 2:
                continue
            per_artist_tr_cnt[ak] = per_artist_tr_cnt.get(ak, 0) + 1
            track_cards.append(c)
            if len(track_cards) >= 240:
                break

        # 4) JOYAS OLVIDADAS (Solo favoritas reales > forgotten_days sin sonar; las inéditas van en Pistas recomendadas)
        forgotten_candidates: List[Dict[str, Any]] = []
        min_days = max(30, int(forgotten_days))
        for tid, tr in tracks_by_id.items():
            if tr["is_instrumental"] and tr["duration_sec"] < 45:
                continue
            anorm = tr["artist_norm"]
            tnorm = tr["title_norm"]
            if not anorm or not tnorm or anorm in _GENERIC_ENTITY_NAMES:
                continue
            ekey = f"track::{anorm}::{tnorm}"
            if ekey in hidden_keys:
                continue

            plays = tr["user_play_count"]
            plex_views = tr["plex_view_count"]
            rating = tr["user_rating"]
            days_lfm = _parse_iso_days_ago(tr["last_played_at"], now_utc)
            days_plex = _parse_iso_days_ago(tr["plex_last_viewed_at"], now_utc)
            effective_days = min([d for d in (days_lfm, days_plex) if d is not None], default=None)
            ac_score = acoustic_scores.get(tid, 0.0)

            # Solo pistas queridas (4★-5★ o >=4 scrobbles) que llevas mucho tiempo sin escuchar
            if (rating >= 4.0 or plays >= 4) and effective_days is not None and effective_days >= min_days:
                age_factor = min(1.0, effective_days / (min_days * 2.0))
                fav_factor = min(1.0, (rating / 5.0) * 0.65 + min(1.0, np.log1p(plays) / 3.5) * 0.35)
                f_score = 0.55 * fav_factor + 0.25 * age_factor + 0.20 * ac_score
                months = max(1, int(round(effective_days / 30.0)))
                stats_parts: List[str] = []
                if plays > 0:
                    stats_parts.append(f"{plays} {'scrobble' if plays == 1 else 'scrobbles'}")
                elif plex_views > 0:
                    stats_parts.append(f"{plex_views} {'reproducción' if plex_views == 1 else 'reproducciones'} en Plex")
                if rating > 0:
                    stats_parts.append(f"{rating:.1f}★ en Plex")
                stats_suffix = f" ({' · '.join(stats_parts)})" if stats_parts else ""
                reason_p = f"Hace {months} {'mes' if months == 1 else 'meses'} que no la escuchas{stats_suffix}"
                reason_s = (
                    f"{round(ac_score * 100)}% afinidad acústica MERT+CLAP con tu perfil actual"
                    if ac_score >= 0.35
                    else "Favorita de tu historial lista para redescubrir"
                )
            else:
                continue

            card = {
                "entity_key": ekey,
                "scope": "local",
                "entity_type": "track",
                "badge_kind": "forgotten_gem",
                "artist": tr["artist"],
                "title": tr["title"],
                "album": tr["album"],
                "genre": tr["genre"],
                "year": tr["year"],
                "duration_sec": tr["duration_sec"],
                "score": round(min(99.9, f_score * 100.0), 1),
                "social_score": round(min(100.0, plays * 5.0), 1),
                "acoustic_score": round(ac_score * 100.0, 1),
                "reason_primary": reason_p,
                "reason_secondary": reason_s,
                "similar_to": [],
                "artwork_track_id": tid,
                "cover_url": "",
                "preview_url": "",
                "representative_track_id": tid,
                "track_ids": [tid],
                "total_tracks": 1,
                "unheard_tracks": 1 if (plays == 0 and plex_views == 0) else 0,
                "user_play_count": plays,
                "plex_view_count": tr["plex_view_count"],
                "user_rating": rating,
                "last_played_at": tr["last_played_at"],
                "wishlist_status": (wish_map.get(ekey) or {}).get("status"),
                "external_links": {},
            }
            if _matches_search(card):
                forgotten_candidates.append(card)

        forgotten_candidates.sort(key=lambda c: c["score"], reverse=True)
        forgotten_cards: List[Dict[str, Any]] = []
        per_art_fg: Dict[str, int] = {}
        for c in forgotten_candidates:
            ak = _canonical_lead_artist_norm(c["artist"])
            if per_art_fg.get(ak, 0) >= 2:
                continue
            per_art_fg[ak] = per_art_fg.get(ak, 0) + 1
            forgotten_cards.append(c)
            if len(forgotten_cards) >= 180:
                break

        # Mezcla equilibrada estilo Last.fm Pro cuando category == 'all'
        interleaved_all: List[Dict[str, Any]] = []
        buckets = [album_cards, artist_cards, track_cards, forgotten_cards]
        max_len = max((len(b) for b in buckets), default=0)
        seen_all_keys: Set[str] = set()
        for i in range(max_len):
            for b in buckets:
                if i < len(b):
                    item = b[i]
                    if item["entity_key"] not in seen_all_keys:
                        seen_all_keys.add(item["entity_key"])
                        interleaved_all.append(item)

        selected_map = {
            "all": interleaved_all,
            "artists": artist_cards,
            "albums": album_cards,
            "tracks": track_cards,
            "forgotten": forgotten_cards,
        }
        selected_items = selected_map[cat][: max(1, min(200, int(limit)))]

        return {
            "scope": "local",
            "category": cat,
            "seed_window": taste["seed_window"],
            "graph_synced": graph_has_data,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "counts_by_category": {
                "all": len(interleaved_all),
                "artists": len(artist_cards),
                "albums": len(album_cards),
                "tracks": len(track_cards),
                "forgotten": len(forgotten_cards),
            },
            "library_kpis": {
                "total_tracks": len(tracks_by_id),
                "unheard_tracks": unheard_tracks_total,
                "unheard_albums": unheard_albums_total,
                "unheard_artists": unheard_artists_total,
                "wishlist_pending": sum(1 for v in wish_map.values() if v.get("status") == "wishlist"),
                "wishlist_acquired": sum(1 for v in wish_map.values() if v.get("status") == "acquired"),
                **graph_summary,
            },
            "items": selected_items,
        }

    # =========================================================================
    # MODO EXTERNO: Recomendaciones de Last.fm que NO están en tu biblioteca
    # =========================================================================
    ext_previews = _load_cached_external_previews()
    cached_album_tracklists = _load_cached_album_tracklists()
    scrobbled_alb_exact, scrobbled_alb_by_artist = _load_scrobbled_albums_index()

    # Amortiguación IDF ligera para reducir sesgo hacia artistas "hub" hiperconectados
    ext_artist_cards: List[Dict[str, Any]] = []
    for anorm, sim_info in sim_artist_acc.items():
        if anorm in artists_by_norm:
            continue
        ekey = f"artist::{anorm}"
        if ekey in hidden_keys:
            continue

        deg_idf = 1.0 / math.log2(2.0 + max(0, int(sim_info["seed_count"]) - 1) * 0.35)
        consensus_bonus = min(0.16, max(0, sim_info["seed_count"] - 1) * 0.035) * deg_idf
        score_norm = min(0.999, sim_info["social_norm"] * 0.86 + consensus_bonus)
        disp_artist = sim_info["artist"]
        seed_names = sim_info["seed_names"][:3]
        prev_info = ext_previews.get(ekey, {})

        card = {
            "entity_key": ekey,
            "scope": "external",
            "entity_type": "artist",
            "badge_kind": "external_artist",
            "artist": disp_artist,
            "title": "",
            "album": "",
            "genre": "",
            "year": None,
            "duration_sec": 0.0,
            "score": round(score_norm * 100.0, 1),
            "social_score": round(sim_info["social_norm"] * 100.0, 1),
            "acoustic_score": 0.0,
            "reason_primary": f"Similar en Last.fm a {', '.join(seed_names)}" if seed_names else "Recomendado por Last.fm",
            "reason_secondary": f"Ausente en tu biblioteca · Coincide con {sim_info['seed_count']} de tus artistas base",
            "similar_to": seed_names,
            "artwork_track_id": None,
            "cover_url": prev_info.get("cover_url", ""),
            "preview_url": prev_info.get("preview_url", ""),
            "representative_track_id": None,
            "track_ids": [],
            "total_tracks": 0,
            "unheard_tracks": 0,
            "user_play_count": 0,
            "plex_view_count": 0,
            "user_rating": 0.0,
            "last_played_at": None,
            "wishlist_status": (wish_map.get(ekey) or {}).get("status"),
            "external_links": build_external_music_links(artist=disp_artist),
        }
        if _matches_search(card):
            ext_artist_cards.append(card)

    ext_artist_cards.sort(key=lambda c: c["score"], reverse=True)

    # 2) ÁLBUMES EXTERNOS (discos top de tus artistas favoritos que NO tienes en disco — caso "Northlane - Singularity")
    ext_album_cards: List[Dict[str, Any]] = []
    for anorm, rel_list in top_releases_by_artist.items():
        seed_w = seed_artist_weights.get(anorm, 0.0)
        sim_a = sim_artist_acc.get(anorm)
        base_w = max(seed_w, (sim_a["social_norm"] * 0.85) if sim_a else 0.0)
        if base_w < 0.22:
            continue

        loc_art = artists_by_norm.get(anorm)
        art_plays = loc_art["total_plays"] if loc_art else 0

        added_for_artist = 0
        for rel in rel_list:
            if rel["rank"] > 6 or added_for_artist >= 2:
                break
            al_norm = rel["album_norm"]
            ekey = f"album::{anorm}::{al_norm}"
            if ekey in hidden_keys:
                continue
            disp_art = (loc_art["artist"] if loc_art else "") or rel["artist_name"] or (sim_a["artist"] if sim_a else anorm)
            if _is_external_album_owned_or_heard(
                artist_norm=anorm,
                artist_names=(disp_art, rel["artist_name"]),
                album_name=rel["album_name"],
                album_norm=al_norm,
                entity_key=ekey,
                snap=snap,
                cached_tracklists=cached_album_tracklists,
                scrobbled_exact=scrobbled_alb_exact,
                scrobbled_by_artist=scrobbled_alb_by_artist,
            ):
                continue

            rank_factor = max(0.35, 1.0 - (rel["rank"] - 1) * 0.11)
            score_norm = min(0.999, base_w * 0.72 + rank_factor * 0.28)
            prev_info = ext_previews.get(ekey, {})
            seed_names = sim_a["seed_names"][:3] if sim_a else []

            if art_plays > 0 or seed_w > 0:
                reason_p = f"Escuchas a {disp_art}, pero este lanzamiento no está en tu biblioteca"
            elif seed_names:
                reason_p = f"Álbum esencial · Similar a {', '.join(seed_names)}"
            else:
                reason_p = f"Álbum destacado de {disp_art} en Last.fm"

            reason_s = f"Top #{rel['rank']} de {disp_art} en Last.fm" + (
                f" · {rel['playcount']:,} reproducciones globales".replace(",", ".") if rel["playcount"] > 0 else ""
            )

            card = {
                "entity_key": ekey,
                "scope": "external",
                "entity_type": "album",
                "badge_kind": "external_album",
                "artist": disp_art,
                "title": "",
                "album": rel["album_name"],
                "genre": loc_art["genre"] if loc_art else "",
                "year": None,
                "duration_sec": 0.0,
                "score": round(score_norm * 100.0, 1),
                "social_score": round(score_norm * 100.0, 1),
                "acoustic_score": 0.0,
                "reason_primary": reason_p,
                "reason_secondary": reason_s,
                "similar_to": seed_names,
                "artwork_track_id": None,
                "cover_url": prev_info.get("cover_url", ""),
                "preview_url": prev_info.get("preview_url", ""),
                "representative_track_id": None,
                "track_ids": [],
                "total_tracks": 0,
                "unheard_tracks": 0,
                "user_play_count": 0,
                "plex_view_count": 0,
                "user_rating": 0.0,
                "last_played_at": None,
                "wishlist_status": (wish_map.get(ekey) or {}).get("status"),
                "external_links": build_external_music_links(artist=disp_art, album=rel["album_name"]),
            }
            if _matches_search(card):
                ext_album_cards.append(card)
                added_for_artist += 1

    ext_album_cards.sort(key=lambda c: c["score"], reverse=True)

    # 3) PISTAS EXTERNAS (de `track.getSimilar` + estación `recommended` ausentes en tu biblioteca)
    ext_track_candidates: List[Dict[str, Any]] = []
    seen_ext_tracks: Set[Tuple[str, str]] = set()

    for (anorm, tnorm), st_info in sim_track_acc.items():
        if match_track_in_index(st_info["artist"], st_info["title"], matcher_index) is not None:
            continue
        ekey = f"track::{anorm}::{tnorm}"
        if ekey in hidden_keys:
            continue
        seen_ext_tracks.add((anorm, tnorm))
        in_st = (anorm, tnorm) in station_set
        score_norm = min(0.999, st_info["social_norm"] * 0.86 + (0.12 if in_st else 0.0) + min(0.10, (st_info["seed_count"] - 1) * 0.03))
        prev_info = ext_previews.get(ekey, {})
        sa_info = sim_artist_acc.get(anorm)
        seed_names = sa_info["seed_names"][:3] if sa_info else []

        card = {
            "entity_key": ekey,
            "scope": "external",
            "entity_type": "track",
            "badge_kind": "external_track",
            "artist": st_info["artist"],
            "title": st_info["title"],
            "album": "",
            "genre": "",
            "year": None,
            "duration_sec": 0.0,
            "score": round(score_norm * 100.0, 1),
            "social_score": round(st_info["social_norm"] * 100.0, 1),
            "acoustic_score": 0.0,
            "reason_primary": (
                f"Similar en Last.fm a {', '.join(st_info['seed_labels'][:2])}"
                if st_info["seed_labels"]
                else "Pista recomendada por Last.fm"
            ),
            "reason_secondary": "No está en tu librería · Escucha preview oficial de 30s",
            "similar_to": seed_names,
            "artwork_track_id": None,
            "cover_url": prev_info.get("cover_url", ""),
            "preview_url": prev_info.get("preview_url", ""),
            "representative_track_id": None,
            "track_ids": [],
            "total_tracks": 0,
            "unheard_tracks": 0,
            "user_play_count": 0,
            "plex_view_count": 0,
            "user_rating": 0.0,
            "last_played_at": None,
            "wishlist_status": (wish_map.get(ekey) or {}).get("status"),
            "external_links": build_external_music_links(artist=st_info["artist"], title=st_info["title"]),
        }
        if _matches_search(card):
            ext_track_candidates.append(card)

    for rad in station_items:
        rk = (str(rad["artist_norm"]), str(rad["title_norm"]))
        if rk in seen_ext_tracks:
            continue
        if match_track_in_index(str(rad["artist"]), str(rad["title"]), matcher_index) is not None:
            continue
        ekey = f"track::{rk[0]}::{rk[1]}"
        if ekey in hidden_keys:
            continue
        seen_cnt = max(1, int(rad.get("seen_count") or 1))
        station_score = round(min(92.0, 74.0 + 4.5 * math.log1p(seen_cnt)), 1)
        prev_info = ext_previews.get(ekey, {})
        card = {
            "entity_key": ekey,
            "scope": "external",
            "entity_type": "track",
            "badge_kind": "external_track",
            "artist": str(rad["artist"]),
            "title": str(rad["title"]),
            "album": "",
            "genre": "",
            "year": None,
            "duration_sec": float(rad.get("duration_sec") or 0),
            "score": station_score,
            "social_score": station_score,
            "acoustic_score": 0.0,
            "reason_primary": "Sugerida en tu radio personalizada de Last.fm",
            "reason_secondary": "No está en tu librería · Escucha preview oficial de 30s",
            "similar_to": [],
            "artwork_track_id": None,
            "cover_url": prev_info.get("cover_url", ""),
            "preview_url": prev_info.get("preview_url", ""),
            "representative_track_id": None,
            "track_ids": [],
            "total_tracks": 0,
            "unheard_tracks": 0,
            "user_play_count": 0,
            "plex_view_count": 0,
            "user_rating": 0.0,
            "last_played_at": None,
            "wishlist_status": (wish_map.get(ekey) or {}).get("status"),
            "external_links": build_external_music_links(artist=str(rad["artist"]), title=str(rad["title"])),
        }
        if _matches_search(card):
            ext_track_candidates.append(card)

    ext_track_candidates.sort(key=lambda c: c["score"], reverse=True)
    ext_track_cards: List[Dict[str, Any]] = []
    per_art_ext_tr: Dict[str, int] = {}
    for c in ext_track_candidates:
        ak = _canonical_lead_artist_norm(c["artist"])
        if per_art_ext_tr.get(ak, 0) >= 2:
            continue
        per_art_ext_tr[ak] = per_art_ext_tr.get(ak, 0) + 1
        ext_track_cards.append(c)
        if len(ext_track_cards) >= 200:
            break

    ext_all: List[Dict[str, Any]] = []
    ext_buckets = [ext_artist_cards, ext_album_cards, ext_track_cards]
    max_ext_l = max((len(b) for b in ext_buckets), default=0)
    seen_ext_k: Set[str] = set()
    for i in range(max_ext_l):
        for b in ext_buckets:
            if i < len(b) and b[i]["entity_key"] not in seen_ext_k:
                seen_ext_k.add(b[i]["entity_key"])
                ext_all.append(b[i])

    ext_map = {
        "all": ext_all,
        "artists": ext_artist_cards,
        "albums": ext_album_cards,
        "tracks": ext_track_cards,
        "forgotten": [],
    }
    selected_ext = ext_map[cat][: max(1, min(200, int(limit)))]

    return {
        "scope": "external",
        "category": cat,
        "seed_window": taste["seed_window"],
        "graph_synced": graph_has_data,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "counts_by_category": {
            "all": len(ext_all),
            "artists": len(ext_artist_cards),
            "albums": len(ext_album_cards),
            "tracks": len(ext_track_cards),
            "forgotten": 0,
        },
        "library_kpis": {
            "total_tracks": len(tracks_by_id),
            "unheard_tracks": unheard_tracks_total,
            "unheard_albums": unheard_albums_total,
            "unheard_artists": unheard_artists_total,
            "wishlist_pending": sum(1 for v in wish_map.values() if v.get("status") == "wishlist"),
            "wishlist_acquired": sum(1 for v in wish_map.values() if v.get("status") == "acquired"),
            **graph_summary,
        },
        "items": selected_ext,
    }


# =============================================================================
# 7. Detalle Profundo de Álbum / Artista (Local + Tracklist Oficial con Previews)
# =============================================================================


async def get_recommendation_entity_detail(
    scope: str,
    entity_type: str,
    artist: str,
    title: str = "",
    album: str = "",
    track_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Devuelve el detalle y tracklist completo de una pista, álbum o artista:
    - Si es local: pistas reales en SQLite listas para streaming completo y valoración Plex.
    - Si es externo: resuelve tracklist oficial + previews de 30s (Deezer/iTunes) y cruza cada
      canción contra la biblioteca local por si el usuario ya posee pistas sueltas.
    """
    sc = (scope or "local").strip().lower()
    et = (entity_type or "album").strip().lower()
    snap = await asyncio.to_thread(_catalog_cache.get_snapshot)
    anorm = _canonical_lead_artist_norm(artist)
    matcher_index = snap["matcher_index"]
    tracks_by_id = snap["tracks_by_id"]

    if sc == "local":
        if et == "track":
            loc_tr = tracks_by_id.get(int(track_id)) if track_id is not None else None
            if loc_tr is None:
                matched_tid = match_track_in_index(artist, title, matcher_index)
                loc_tr = tracks_by_id.get(matched_tid) if matched_tid is not None else None
            tr_artist = loc_tr["artist"] if loc_tr else artist
            tr_title = loc_tr["title"] if loc_tr else title
            tr_album = loc_tr["album"] if loc_tr else album
            return {
                "scope": "local",
                "entity_type": "track",
                "artist": tr_artist,
                "album": tr_album,
                "year": loc_tr["year"] if loc_tr else None,
                "artwork_track_id": loc_tr["id"] if loc_tr else None,
                "cover_url": "",
                "external_links": build_external_music_links(artist=tr_artist, title=tr_title, album=tr_album),
                "tracks": (
                    [
                        {
                            "track_number": loc_tr["track_number"] or 1,
                            "disc_number": loc_tr["disc_number"],
                            "title": loc_tr["title"],
                            "artist": loc_tr["artist"],
                            "album": loc_tr["album"],
                            "duration_sec": loc_tr["duration_sec"],
                            "local_track_id": loc_tr["id"],
                            "user_play_count": loc_tr["user_play_count"],
                            "plex_view_count": loc_tr["plex_view_count"],
                            "user_rating": loc_tr["user_rating"],
                            "preview_url": "",
                        }
                    ]
                    if loc_tr
                    else []
                ),
            }

        if et == "album":
            loc_alb = _match_local_album(anorm, album or title, snap)
            tids = loc_alb["track_ids"] if loc_alb else []
            ordered = sorted(
                (tracks_by_id[tid] for tid in tids if tid in tracks_by_id),
                key=lambda t: (t["disc_number"], t["track_number"] or 999, t["title"]),
            )
            return {
                "scope": "local",
                "entity_type": "album",
                "artist": loc_alb["artist"] if loc_alb else artist,
                "album": loc_alb["album"] if loc_alb else album,
                "year": loc_alb["year"] if loc_alb else None,
                "artwork_track_id": loc_alb["artwork_track_id"] if loc_alb else None,
                "cover_url": "",
                "external_links": build_external_music_links(artist=artist, album=album or title),
                "tracks": [
                    {
                        "track_number": tr["track_number"] or idx,
                        "disc_number": tr["disc_number"],
                        "title": tr["title"],
                        "artist": tr["artist"],
                        "album": tr["album"],
                        "duration_sec": tr["duration_sec"],
                        "local_track_id": tr["id"],
                        "user_play_count": tr["user_play_count"],
                        "plex_view_count": tr["plex_view_count"],
                        "user_rating": tr["user_rating"],
                        "preview_url": "",
                    }
                    for idx, tr in enumerate(ordered, start=1)
                ],
            }

        loc_art = snap["artists_by_norm"].get(anorm)
        tids = loc_art["track_ids"] if loc_art else []
        ordered = sorted(
            (tracks_by_id[tid] for tid in tids if tid in tracks_by_id),
            key=lambda t: (0 if t["user_play_count"] == 0 else 1, -(t["user_rating"] or 0.0), t["album"], t["track_number"] or 999),
        )[:80]
        return {
            "scope": "local",
            "entity_type": "artist",
            "artist": loc_art["artist"] if loc_art else artist,
            "album": "",
            "year": None,
            "artwork_track_id": loc_art["artwork_track_id"] if loc_art else None,
            "cover_url": "",
            "external_links": build_external_music_links(artist=artist),
            "tracks": [
                {
                    "track_number": idx,
                    "disc_number": 1,
                    "title": tr["title"],
                    "artist": tr["artist"],
                    "album": tr["album"],
                    "duration_sec": tr["duration_sec"],
                    "local_track_id": tr["id"],
                    "user_play_count": tr["user_play_count"],
                    "plex_view_count": tr["plex_view_count"],
                    "user_rating": tr["user_rating"],
                    "preview_url": "",
                }
                for idx, tr in enumerate(ordered, start=1)
            ],
        }

    # Scope externo -> resolver en Deezer / iTunes + enriquecer cruce local por pista
    resolved = await preview_resolver_service.resolve_preview(
        entity_type=et,
        artist=artist,
        title=title,
        album=album,
    )
    # Fallback para Singles de 1 pista consultados como 'album' cuyo título en tiendas figura como pista individual
    if et == "album" and not (resolved.get("tracklist") or []) and not resolved.get("preview_url"):
        clean_single_title = (album or title).replace(" - Single", "").replace(" - EP", "").strip()
        if clean_single_title:
            single_fallback = await preview_resolver_service.resolve_preview(
                entity_type="track",
                artist=artist,
                title=clean_single_title,
                album=album,
            )
            if single_fallback.get("preview_url") or single_fallback.get("cover_url"):
                resolved = single_fallback
    enriched_tracks: List[Dict[str, Any]] = []
    for idx, rt in enumerate(resolved.get("tracklist") or [], start=1):
        t_art = str(rt.get("artist") or artist)
        t_tit = str(rt.get("title") or "")
        matched_tid = match_track_in_index(t_art, t_tit, matcher_index)
        loc_tr = tracks_by_id.get(matched_tid) if matched_tid is not None else None
        enriched_tracks.append(
            {
                "track_number": int(rt.get("track_number") or idx),
                "disc_number": int(rt.get("disc_number") or 1),
                "title": t_tit,
                "artist": t_art,
                "album": str(rt.get("album") or resolved.get("album") or album),
                "duration_sec": float(rt.get("duration_sec") or 0),
                "local_track_id": matched_tid,
                "user_play_count": loc_tr["user_play_count"] if loc_tr else 0,
                "plex_view_count": loc_tr["plex_view_count"] if loc_tr else 0,
                "user_rating": loc_tr["user_rating"] if loc_tr else 0.0,
                "preview_url": str(rt.get("preview_url") or ""),
            }
        )

    # Si era una pista individual sin tracklist, devolver esa pista como único elemento
    if not enriched_tracks and (resolved.get("title") or title):
        t_tit = str(resolved.get("title") or title)
        matched_tid = match_track_in_index(artist, t_tit, matcher_index)
        loc_tr = tracks_by_id.get(matched_tid) if matched_tid is not None else None
        enriched_tracks.append(
            {
                "track_number": 1,
                "disc_number": 1,
                "title": t_tit,
                "artist": str(resolved.get("artist") or artist),
                "album": str(resolved.get("album") or album),
                "duration_sec": float(resolved.get("duration_sec") or 0),
                "local_track_id": matched_tid,
                "user_play_count": loc_tr["user_play_count"] if loc_tr else 0,
                "plex_view_count": loc_tr["plex_view_count"] if loc_tr else 0,
                "user_rating": loc_tr["user_rating"] if loc_tr else 0.0,
                "preview_url": str(resolved.get("preview_url") or ""),
            }
        )

    return {
        "scope": "external",
        "entity_type": et,
        "artist": str(resolved.get("artist") or artist),
        "album": str(resolved.get("album") or album),
        "year": resolved.get("release_year"),
        "artwork_track_id": None,
        "cover_url": str(resolved.get("cover_url") or ""),
        "preview_url": str(resolved.get("preview_url") or ""),
        "source": str(resolved.get("source") or ""),
        "external_links": resolved.get("external_links") or build_external_music_links(artist=artist, title=title, album=album),
        "tracks": enriched_tracks,
    }


def build_recommendations_m3u8(track_ids: List[int]) -> str:
    """Genera el contenido de una lista de reproducción `.m3u8` (UTF-8) con rutas locales reales."""
    snap = _catalog_cache.get_snapshot()
    tracks_by_id = snap["tracks_by_id"]
    lines = ["#EXTM3U"]
    seen: Set[int] = set()
    for tid in track_ids:
        t_int = int(tid)
        if t_int in seen:
            continue
        seen.add(t_int)
        tr = tracks_by_id.get(t_int)
        if not tr or not tr["file_path"]:
            continue
        dur = int(round(tr["duration_sec"] or -1))
        lines.append(f"#EXTINF:{dur},{tr['artist']} - {tr['title']}")
        lines.append(tr["file_path"])
    return "\n".join(lines) + "\n"
