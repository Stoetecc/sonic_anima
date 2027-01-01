"""Motor de Recomendaciones "New Releases" (Out Now & Coming Soon) estilo Last.fm.

Cruza el perfil de escuchas reales del usuario (scrobbles de Last.fm + valoraciones 4★–5★ en Plex)
y el grafo colaborativo de artistas similares (`lastfm_similar_artists`) con los catálogos públicos
oficiales de Deezer e iTunes/Apple Music para descubrir:
1. `Out Now`: lanzamientos recientes (álbumes, EPs y singles) publicados en los últimos meses.
2. `Coming Soon`: próximos lanzamientos confirmados / pre-orders con fecha futura (`release_date > hoy`).

Incluye deduplicación canónica entre plataformas, verificación estricta de identidad de artista
para evitar homónimos falsos, cruce automático contra la biblioteca local (mostrando si ya posees
el álbum/single en disco para reproducirlo completo o iluminarlo en la Galaxia 3D) e integración
con Wishlist y Previews de 30s.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import urllib.parse

import httpx
import numpy as np

from config import DB_PATH, MUSICBRAINZ_USER_AGENT
from services.http_loop_utils import LoopSafeAsyncRateLimiter


class _TransientAPIError(RuntimeError):
    """Error transitorio de red/rate-limit al consultar Deezer o iTunes."""
from database import (
    get_db_connection,
    match_track_in_index,
    normalize_lastfm_text,
    set_app_setting,
)
from services.external_enrichment import AsyncRateLimiter
from services.preview_resolver_service import (
    DEEZER_API_BASE,
    ITUNES_API_BASE,
    _text_similarity,
    build_external_music_links,
)
from services.recommendation_service import (
    _GENERIC_ENTITY_NAMES,
    _canonical_album_norm,
    _canonical_lead_artist_norm,
    _catalog_cache,
    _load_active_feedback_maps,
    _load_cached_external_previews,
    _match_local_album,
    extract_user_taste_profile,
    make_recommendation_entity_key,
)

logger = logging.getLogger("sonic_anima.new_releases")

_RELEASE_SUFFIX_CLEAN_RE = re.compile(
    r"(?i)(?:\s*-\s*(?:single|ep)\b|\s*\[(?:explicit|clean)\]|\s*\((?:explicit|clean)\))"
)
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
_RECORD_TYPE_RANK = {"album": 3, "ep": 2, "single": 1}


def _clean_release_norm(title: str) -> str:
    cleaned = _RELEASE_SUFFIX_CLEAN_RE.sub("", str(title or "")).strip()
    return _canonical_album_norm(cleaned) or _canonical_album_norm(title)


def _clean_single_track_title(title: str) -> str:
    cleaned = _RELEASE_SUFFIX_CLEAN_RE.sub("", str(title or "")).strip()
    return cleaned or str(title or "").strip()


def _normalize_iso_date(raw_date: str) -> Optional[str]:
    txt = str(raw_date or "").strip()
    if not txt:
        return None
    m = _ISO_DATE_RE.match(txt)
    if not m:
        return None
    yyyy, mm, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if yyyy < 1950 or yyyy > 2100:
        return None
    # Descartar fechas comodín "YYYY-01-01" de catálogos antiguos re-subidos cuando no son del año actual/futuro
    try:
        date(yyyy, mm, dd)
    except ValueError:
        return None
    return f"{yyyy:04d}-{mm:02d}-{dd:02d}"


def _is_strict_artist_match(target_artist: str, candidate_artist: str) -> bool:
    t_norm = _canonical_lead_artist_norm(target_artist)
    c_norm = _canonical_lead_artist_norm(candidate_artist)
    if not t_norm or not c_norm:
        return False
    if t_norm == c_norm:
        return True
    # Permitir diferencias mínimas de puntuación/artículos en nombres largos (>= 6 caracteres)
    if min(len(t_norm), len(c_norm)) >= 6:
        return SequenceMatcher(None, t_norm, c_norm).ratio() >= 0.93
    return False


def _infer_itunes_record_type(collection_name: str, track_count: int) -> str:
    low = (collection_name or "").strip().lower()
    if low.endswith("- single") or " - single " in low:
        return "single"
    if low.endswith("- ep") or " - ep " in low or low.endswith(" ep"):
        return "ep"
    if track_count > 0:
        if track_count <= 2:
            return "single"
        if track_count <= 6:
            return "ep"
    return "album"


def _is_junk_compilation_title(title: str) -> bool:
    low = (title or "").strip().lower()
    if not low:
        return True
    junk_markers = (
        "karaoke",
        "tribute to ",
        "8-bit ",
        "lullaby renditions",
        "piano tribute",
    )
    return any(tok in low for tok in junk_markers)


_NEW_RELEASES_CACHE_VERSION = "2"


def _ensure_disambig_cache_v2() -> None:
    """Purga una única vez cachés previas sin desambiguación de homónimos (v1 -> v2)."""
    try:
        with get_db_connection(DB_PATH) as conn:
            row = conn.execute(
                "SELECT value FROM app_settings WHERE key = 'new_releases_cache_version';"
            ).fetchone()
            if row and str(row[0] or "") == _NEW_RELEASES_CACHE_VERSION:
                return
            conn.execute("DELETE FROM artist_recent_releases;")
            conn.execute("DELETE FROM artist_releases_sync_state;")
            now_iso = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES ('new_releases_cache_version', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at;
                """,
                (_NEW_RELEASES_CACHE_VERSION, now_iso),
            )
            conn.commit()
    except Exception as exc:
        logger.debug("No se pudo verificar versión de caché New Releases: %s", exc)


def _genre_family(genre: str) -> Optional[str]:
    g = (genre or "").strip().lower()
    if not g or g in _GENERIC_ENTITY_NAMES:
        return None
    if any(
        tok in g
        for tok in (
            "metal",
            "rock",
            "punk",
            "hardcore",
            "grunge",
            "shoegaze",
            "emo",
            "alternative",
            "indie",
            "goth",
            "post-",
            "djent",
            "doom",
            "sludge",
            "thrash",
            "death",
            "black",
            "progressive",
        )
    ):
        return "rock_metal"
    if any(tok in g for tok in ("hip-hop", "hip hop", "rap", "trap", "drill", "r&b", "rnb", "soul", "funk")):
        return "hiphop"
    if any(
        tok in g
        for tok in (
            "electronic",
            "electro",
            "techno",
            "house",
            "trance",
            "dubstep",
            "drum & bass",
            "drum and bass",
            "dnb",
            "idm",
            "synth",
            "ambient",
            "edm",
            "dance",
        )
    ):
        return "electronic"
    if any(tok in g for tok in ("latin", "reggaeton", "urbano", "salsa", "bachata", "corrido", "flamenco")):
        return "latin"
    if any(tok in g for tok in ("jazz", "blues", "fusion", "bossa")):
        return "jazz"
    if any(tok in g for tok in ("classical", "orchestra", "symphon", "chamber", "opera", "baroque", "soundtrack")):
        return "classical"
    if any(tok in g for tok in ("folk", "country", "americana", "bluegrass", "acoustic", "singer/songwriter")):
        return "folk_country"
    if "pop" in g:
        return "pop"
    return None


# =============================================================================
# 1. Selección de Artistas Candidatos ("Recommended For You")
# =============================================================================


def _collect_recommended_release_artists(
    seed_window: str = "180d",
    max_scrobbled_artists: int = 55,
    max_similar_artists: int = 55,
    snap: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Construye el conjunto de artistas candidatos para New Releases combinando:
    1) Artistas escuchados/valorados por el usuario ("Has escuchado a X antes").
    2) Artistas similares del grafo colaborativo de Last.fm ("Similar a A, B y C").
    """
    if snap is None:
        snap = _catalog_cache.get_snapshot()

    taste = extract_user_taste_profile(seed_window=seed_window, snap=snap)
    seed_artist_weights: Dict[str, float] = taste["artist_weights"]
    seed_artist_display: Dict[str, str] = taste["artist_display"]
    artists_by_norm: Dict[str, Dict[str, Any]] = snap["artists_by_norm"]

    # Contar scrobbles históricos totales por artista + pistas/álbumes ancla en `user_scrobbles`
    scrobble_counts_by_norm: Dict[str, int] = {}
    scrobble_display_by_norm: Dict[str, str] = {}
    scrobble_tracks_by_norm: Dict[str, List[str]] = {}
    scrobble_albums_by_norm: Dict[str, List[str]] = {}
    with get_db_connection(DB_PATH) as conn:
        sc_rows = conn.execute(
            """
            SELECT artist, track_title, MAX(album) AS album, COUNT(*) AS cnt
            FROM user_scrobbles
            GROUP BY LOWER(artist), LOWER(track_title)
            ORDER BY cnt DESC
            LIMIT 2500;
            """
        ).fetchall()
        sa_rows = conn.execute(
            """
            SELECT seed_artist_norm, seed_artist, similar_artist_norm, similar_artist, match_score
            FROM lastfm_similar_artists;
            """
        ).fetchall()
        lfm_top_tr_rows = conn.execute(
            """
            SELECT artist_norm, title_name
            FROM lastfm_artist_top_tracks
            ORDER BY rank ASC;
            """
        ).fetchall()
        lfm_top_al_rows = conn.execute(
            """
            SELECT artist_norm, album_name
            FROM lastfm_artist_top_releases
            ORDER BY rank ASC;
            """
        ).fetchall()

    for r in sc_rows:
        art_raw = str(r["artist"] or "").strip()
        cnt = int(r["cnt"] or 0)
        if not art_raw or cnt <= 0:
            continue
        anorm = _canonical_lead_artist_norm(art_raw)
        if not anorm or anorm in _GENERIC_ENTITY_NAMES:
            continue
        scrobble_counts_by_norm[anorm] = scrobble_counts_by_norm.get(anorm, 0) + cnt
        scrobble_display_by_norm.setdefault(anorm, art_raw)
        tit_raw = str(r["track_title"] or "").strip()
        if tit_raw:
            tr_bucket = scrobble_tracks_by_norm.setdefault(anorm, [])
            if len(tr_bucket) < 4 and tit_raw not in tr_bucket:
                tr_bucket.append(tit_raw)
        alb_raw = str(r["album"] or "").strip()
        if alb_raw and alb_raw.lower() not in _GENERIC_ENTITY_NAMES:
            al_bucket = scrobble_albums_by_norm.setdefault(anorm, [])
            if len(al_bucket) < 4 and alb_raw not in al_bucket:
                al_bucket.append(alb_raw)

    lfm_top_tracks_by_norm: Dict[str, List[str]] = {}
    for r in lfm_top_tr_rows:
        an = str(r["artist_norm"])
        tname = str(r["title_name"] or "").strip()
        if tname:
            lst = lfm_top_tracks_by_norm.setdefault(an, [])
            if len(lst) < 3 and tname not in lst:
                lst.append(tname)

    lfm_top_albums_by_norm: Dict[str, List[str]] = {}
    for r in lfm_top_al_rows:
        an = str(r["artist_norm"])
        aname = str(r["album_name"] or "").strip()
        if aname:
            lst = lfm_top_albums_by_norm.setdefault(an, [])
            if len(lst) < 3 and aname not in lst:
                lst.append(aname)

    candidates: Dict[str, Dict[str, Any]] = {}

    # A) Artistas propios del usuario (semillas de ventana activa + artistas locales escuchados)
    own_ranked: List[Tuple[str, float]] = list(seed_artist_weights.items())
    seen_own: Set[str] = {k for k, _ in own_ranked}
    for anorm, ainfo in artists_by_norm.items():
        if anorm in seen_own or anorm in _GENERIC_ENTITY_NAMES:
            continue
        plays = int(ainfo.get("total_plays") or 0)
        rating = float(ainfo.get("max_rating") or 0.0)
        if plays > 0 or rating >= 4.0:
            fallback_w = min(0.75, 0.20 + 0.12 * float(np.log1p(plays)) + (0.20 if rating >= 4.0 else 0.0))
            own_ranked.append((anorm, fallback_w))
            seen_own.add(anorm)

    own_ranked.sort(key=lambda kv: kv[1], reverse=True)
    for anorm, weight in own_ranked[: max(10, int(max_scrobbled_artists))]:
        if anorm in _GENERIC_ENTITY_NAMES:
            continue
        loc_info = artists_by_norm.get(anorm)
        disp = (
            (loc_info["artist"] if loc_info else "")
            or seed_artist_display.get(anorm)
            or scrobble_display_by_norm.get(anorm)
            or anorm
        )
        total_scrobbles = max(
            scrobble_counts_by_norm.get(anorm, 0),
            int(loc_info["total_plays"]) if loc_info else 0,
        )
        max_rating = float(loc_info["max_rating"]) if loc_info else 0.0
        candidates[anorm] = {
            "artist_norm": anorm,
            "artist_name": disp,
            "origin": "scrobbled",
            "affinity": round(min(1.0, float(weight)), 4),
            "user_scrobbles": total_scrobbles,
            "max_rating": max_rating,
            "similar_seeds": [],
        }

    # B) Artistas similares del grafo colaborativo Last.fm
    sim_acc: Dict[str, Dict[str, Any]] = {}
    for r in sa_rows:
        s_norm = str(r["seed_artist_norm"])
        sw = seed_artist_weights.get(s_norm)
        if sw is None:
            # Si no está en la ventana corta pero el usuario sí lo ha escuchado, darle peso suave
            if s_norm in scrobble_counts_by_norm:
                sw = 0.28
            else:
                continue
        t_norm = str(r["similar_artist_norm"])
        if not t_norm or t_norm in _GENERIC_ENTITY_NAMES:
            continue
        ms = float(r["match_score"] or 0.0)
        if ms <= 0.05:
            continue
        contrib = sw * ms
        entry = sim_acc.get(t_norm)
        if entry is None:
            entry = {
                "artist_name": str(r["similar_artist"] or t_norm),
                "raw_score": 0.0,
                "max_match": 0.0,
                "seeds": [],
            }
            sim_acc[t_norm] = entry
        entry["raw_score"] += contrib
        if ms > entry["max_match"]:
            entry["max_match"] = ms
        s_disp = (
            seed_artist_display.get(s_norm)
            or scrobble_display_by_norm.get(s_norm)
            or str(r["seed_artist"] or s_norm)
        )
        entry["seeds"].append((contrib, s_disp))

    max_sim_raw = max((e["raw_score"] for e in sim_acc.values()), default=0.0)
    sim_ranked: List[Tuple[str, float, List[str], str]] = []
    for t_norm, entry in sim_acc.items():
        entry["seeds"].sort(key=lambda x: x[0], reverse=True)
        seed_names: List[str] = []
        for _, sname in entry["seeds"]:
            if sname not in seed_names:
                seed_names.append(sname)
            if len(seed_names) >= 3:
                break
        norm_soc = float(np.sqrt(entry["raw_score"] / max(1e-6, max_sim_raw))) if max_sim_raw > 0 else 0.0
        affinity = min(0.96, 0.70 * norm_soc + 0.30 * entry["max_match"])

        # Si ya era un artista escuchado por el usuario, enriquecerle las semillas similares por contexto extra
        if t_norm in candidates:
            candidates[t_norm]["similar_seeds"] = seed_names
            continue

        # Comprobar si en realidad el usuario ya tiene scrobbles de este artista aunque no estuviera en top N
        existing_plays = scrobble_counts_by_norm.get(t_norm, 0)
        loc_info = artists_by_norm.get(t_norm)
        if loc_info:
            existing_plays = max(existing_plays, int(loc_info.get("total_plays") or 0))
        if existing_plays > 0:
            disp_known = (
                (loc_info["artist"] if loc_info else "")
                or scrobble_display_by_norm.get(t_norm)
                or entry["artist_name"]
            )
            candidates[t_norm] = {
                "artist_norm": t_norm,
                "artist_name": disp_known,
                "origin": "scrobbled",
                "affinity": round(max(0.45, affinity), 4),
                "user_scrobbles": existing_plays,
                "max_rating": float(loc_info["max_rating"]) if loc_info else 0.0,
                "similar_seeds": seed_names,
            }
        else:
            sim_ranked.append((t_norm, affinity, seed_names, entry["artist_name"]))

    sim_ranked.sort(key=lambda x: x[1], reverse=True)
    for t_norm, affinity, seed_names, disp_name in sim_ranked[: max(0, int(max_similar_artists))]:
        loc_info = artists_by_norm.get(t_norm)
        disp = (loc_info["artist"] if loc_info else "") or disp_name
        candidates[t_norm] = {
            "artist_norm": t_norm,
            "artist_name": disp,
            "origin": "similar",
            "affinity": round(affinity, 4),
            "user_scrobbles": 0,
            "max_rating": float(loc_info["max_rating"]) if loc_info else 0.0,
            "similar_seeds": seed_names,
        }

    # Enriquecer cada candidato con pistas/álbumes ancla y géneros esperados para desambiguar homónimos
    tracks_by_id: Dict[int, Dict[str, Any]] = snap["tracks_by_id"]
    for anorm, cand in candidates.items():
        anchor_tracks: List[str] = []
        anchor_albums: List[str] = []
        expected_genres: List[str] = []

        for t in scrobble_tracks_by_norm.get(anorm, []):
            if t not in anchor_tracks:
                anchor_tracks.append(t)
        for a in scrobble_albums_by_norm.get(anorm, []):
            if a not in anchor_albums:
                anchor_albums.append(a)

        loc_info = artists_by_norm.get(anorm)
        if loc_info:
            for tid in loc_info.get("track_ids") or []:
                tr = tracks_by_id.get(tid)
                if not tr:
                    continue
                tit = str(tr.get("title") or "").strip()
                alb = str(tr.get("album") or "").strip()
                gen = str(tr.get("genre") or "").strip()
                if tit and tit not in anchor_tracks and len(anchor_tracks) < 4:
                    anchor_tracks.append(tit)
                if alb and alb.lower() not in _GENERIC_ENTITY_NAMES and alb not in anchor_albums and len(anchor_albums) < 4:
                    anchor_albums.append(alb)
                if gen and gen.lower() not in _GENERIC_ENTITY_NAMES and gen not in expected_genres and len(expected_genres) < 4:
                    expected_genres.append(gen)

        for t in lfm_top_tracks_by_norm.get(anorm, []):
            if t not in anchor_tracks:
                anchor_tracks.append(t)
        for a in lfm_top_albums_by_norm.get(anorm, []):
            if a not in anchor_albums:
                anchor_albums.append(a)

        if not expected_genres and cand.get("similar_seeds"):
            for seed_name in cand["similar_seeds"]:
                s_norm = _canonical_lead_artist_norm(seed_name)
                s_info = artists_by_norm.get(s_norm)
                if s_info and s_info.get("genre"):
                    sg = str(s_info["genre"]).strip()
                    if sg and sg.lower() not in _GENERIC_ENTITY_NAMES and sg not in expected_genres:
                        expected_genres.append(sg)

        cand["anchor_tracks"] = anchor_tracks[:3]
        cand["anchor_albums"] = anchor_albums[:3]
        cand["expected_genres"] = expected_genres[:4]

    return candidates


# =============================================================================
# 2. Orquestador Asíncrono de Escaneo de Lanzamientos (Deezer + iTunes)
# =============================================================================


class NewReleasesSyncOrchestrator:
    """Consulta en paralelo controlado los últimos lanzamientos y pre-orders (`Coming Soon`) por artista."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._deezer_limiter = LoopSafeAsyncRateLimiter(0.14)
        self._itunes_limiter = LoopSafeAsyncRateLimiter(3.1)
        self.state: str = "IDLE"  # IDLE, RUNNING, COMPLETED, STOPPED, ERROR
        self.processed: int = 0
        self.total: int = 0
        self.releases_saved: int = 0
        self.upcoming_saved: int = 0
        self.current_artist: str = ""
        self.last_error: Optional[str] = None
        self._started_at: Optional[float] = None
        self._stop_requested: bool = False
        self._worker_thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self.state == "RUNNING"

    def get_cache_summary(self) -> Dict[str, Any]:
        today_iso = datetime.now().date().isoformat()
        cutoff_365 = (datetime.now().date() - timedelta(days=365)).isoformat()
        try:
            with get_db_connection(DB_PATH) as conn:
                artists_checked = int(
                    conn.execute("SELECT COUNT(*) FROM artist_releases_sync_state;").fetchone()[0]
                )
                out_now_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM artist_recent_releases WHERE release_date <= ? AND release_date >= ?;",
                        (today_iso, cutoff_365),
                    ).fetchone()[0]
                )
                upcoming_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM artist_recent_releases WHERE release_date > ?;",
                        (today_iso,),
                    ).fetchone()[0]
                )
                row_sync = conn.execute(
                    "SELECT value FROM app_settings WHERE key = 'new_releases_last_sync_at';"
                ).fetchone()
                last_sync = str(row_sync[0]) if row_sync and row_sync[0] else None
            return {
                "artists_checked": artists_checked,
                "out_now_cached": out_now_cnt,
                "upcoming_cached": upcoming_cnt,
                "last_sync_at": last_sync,
            }
        except Exception:
            return {
                "artists_checked": 0,
                "out_now_cached": 0,
                "upcoming_cached": 0,
                "last_sync_at": None,
            }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            pct = round((self.processed / self.total) * 100.0, 1) if self.total > 0 else 0.0
            elapsed = (
                round(max(0.0, time.perf_counter() - self._started_at), 1)
                if (self.state == "RUNNING" and self._started_at is not None)
                else 0.0
            )
            snapshot = {
                "state": self.state,
                "is_running": self.state == "RUNNING",
                "processed": self.processed,
                "total": self.total,
                "progress_pct": pct,
                "releases_saved": self.releases_saved,
                "upcoming_saved": self.upcoming_saved,
                "current_artist": self.current_artist,
                "elapsed_seconds": elapsed,
                "last_error": self.last_error,
            }
        summary = self.get_cache_summary()
        snapshot.update(summary)
        return snapshot

    def stop_sync(self) -> Dict[str, Any]:
        with self._lock:
            self._stop_requested = True
            if self.state == "RUNNING":
                self.state = "STOPPED"
                self.current_artist = ""
        return self.get_status()

    def start_sync(
        self,
        seed_window: str = "180d",
        max_artists: int = 90,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            if self.state == "RUNNING":
                return self.get_status()
            self.state = "RUNNING"
            self.processed = 0
            self.total = 0
            self.releases_saved = 0
            self.upcoming_saved = 0
            self.current_artist = "Seleccionando artistas de tu perfil..."
            self.last_error = None
            self._started_at = time.perf_counter()
            self._stop_requested = False

        self._worker_thread = threading.Thread(
            target=self._run_thread,
            args=(seed_window, max(12, min(160, int(max_artists))), bool(force_refresh)),
            daemon=True,
            name="NewReleasesSyncThread",
        )
        self._worker_thread.start()
        return self.get_status()

    def _run_thread(self, seed_window: str, max_artists: int, force_refresh: bool) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._async_scan(seed_window, max_artists, force_refresh))
        finally:
            loop.close()

    async def _get_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        limiter: LoopSafeAsyncRateLimiter,
    ) -> Optional[Dict[str, Any]]:
        for attempt in range(3):
            await limiter.acquire()
            try:
                resp = await client.get(url)
                if resp.status_code in (403, 429, 500, 502, 503, 504):
                    if attempt == 2:
                        raise _TransientAPIError(f"HTTP {resp.status_code} en {url}")
                    await asyncio.sleep(1.5 * (2 ** attempt))
                    continue
                if resp.status_code == 404:
                    return None
                if resp.status_code != 200:
                    raise _TransientAPIError(f"HTTP {resp.status_code} en {url}")
                data = resp.json()
                return data if isinstance(data, dict) else None
            except _TransientAPIError:
                raise
            except Exception as exc:
                if attempt == 2:
                    raise _TransientAPIError(f"Error de red en {url}: {exc}") from exc
                await asyncio.sleep(0.8 * (attempt + 1))
        return None

    async def _fetch_artist_releases_deezer(
        self,
        client: httpx.AsyncClient,
        cand: Dict[str, Any],
        min_date_iso: str,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        artist_name = str(cand.get("artist_name") or "")
        clean_q = artist_name.replace('"', "").strip()
        s_url = f"{DEEZER_API_BASE}/search/artist?q={urllib.parse.quote(clean_q)}&limit=8"
        s_data = await self._get_json(client, s_url, self._deezer_limiter)

        exact_matches: List[Dict[str, Any]] = []
        for item in (s_data or {}).get("data") or []:
            if isinstance(item, dict) and item.get("id") and _is_strict_artist_match(artist_name, str(item.get("name") or "")):
                exact_matches.append(item)

        if not exact_matches:
            return ([], False)

        has_homonyms = len(exact_matches) > 1
        matched_art: Optional[Dict[str, Any]] = None

        # Si hay múltiples perfiles homónimos en Deezer, intentar localizar el correcto mediante álbum/pista ancla
        anchor_albums: List[str] = list(cand.get("anchor_albums") or [])
        anchor_tracks: List[str] = list(cand.get("anchor_tracks") or [])
        if has_homonyms and (anchor_albums or anchor_tracks):
            if anchor_albums:
                q_alb = f"{clean_q} {anchor_albums[0]}".strip()
                a_data = await self._get_json(
                    client,
                    f"{DEEZER_API_BASE}/search/album?q={urllib.parse.quote(q_alb)}&limit=5",
                    self._deezer_limiter,
                )
                for alb in (a_data or {}).get("data") or []:
                    if not isinstance(alb, dict):
                        continue
                    alb_art = alb.get("artist") or {}
                    if (
                        alb_art.get("id")
                        and _is_strict_artist_match(artist_name, str(alb_art.get("name") or ""))
                        and _text_similarity(anchor_albums[0], str(alb.get("title") or "")) >= 0.72
                    ):
                        matched_art = {"id": alb_art["id"], "name": alb_art.get("name") or artist_name}
                        break
            if matched_art is None and anchor_tracks:
                q_tr = f"{clean_q} {anchor_tracks[0]}".strip()
                t_data = await self._get_json(
                    client,
                    f"{DEEZER_API_BASE}/search?q={urllib.parse.quote(q_tr)}&limit=5",
                    self._deezer_limiter,
                )
                for tr in (t_data or {}).get("data") or []:
                    if not isinstance(tr, dict):
                        continue
                    tr_art = tr.get("artist") or {}
                    if (
                        tr_art.get("id")
                        and _is_strict_artist_match(artist_name, str(tr_art.get("name") or ""))
                        and _text_similarity(anchor_tracks[0], str(tr.get("title") or "")) >= 0.72
                    ):
                        matched_art = {"id": tr_art["id"], "name": tr_art.get("name") or artist_name}
                        break

        if matched_art is None:
            matched_art = exact_matches[0]

        art_id = int(matched_art["id"])
        art_disp = str(matched_art.get("name") or artist_name)
        al_url = f"{DEEZER_API_BASE}/artist/{art_id}/albums?limit=30"
        al_data = await self._get_json(client, al_url, self._deezer_limiter)
        out: List[Dict[str, Any]] = []
        for alb in (al_data or {}).get("data") or []:
            if not isinstance(alb, dict):
                continue
            rdate = _normalize_iso_date(str(alb.get("release_date") or ""))
            if not rdate or rdate < min_date_iso:
                continue
            title = str(alb.get("title") or "").strip()
            if _is_junk_compilation_title(title):
                continue
            rtype_raw = str(alb.get("record_type") or "album").strip().lower()
            if rtype_raw == "compile":
                continue
            rtype = rtype_raw if rtype_raw in ("album", "ep", "single") else "album"
            cover = str(alb.get("cover_big") or alb.get("cover_medium") or "")
            out.append(
                {
                    "artist_name": art_disp,
                    "release_title": title,
                    "release_date": rdate,
                    "record_type": rtype,
                    "cover_url": cover,
                    "track_count": 0,
                    "fans": int(alb.get("fans") or 0),
                    "source": "deezer",
                    "external_url": str(alb.get("link") or ""),
                }
            )
        return (out, has_homonyms)

    async def _fetch_artist_releases_itunes(
        self,
        client: httpx.AsyncClient,
        cand: Dict[str, Any],
        min_date_iso: str,
    ) -> Tuple[List[Dict[str, Any]], bool, bool]:
        artist_name = str(cand.get("artist_name") or "")
        s_url = (
            f"{ITUNES_API_BASE}/search?term={urllib.parse.quote(artist_name)}"
            f"&media=music&entity=musicArtist&limit=8"
        )
        s_data = await self._get_json(client, s_url, self._itunes_limiter)

        exact_matches: List[Dict[str, Any]] = []
        for item in (s_data or {}).get("results") or []:
            if not isinstance(item, dict) or not item.get("artistId"):
                continue
            if _is_strict_artist_match(artist_name, str(item.get("artistName") or "")):
                exact_matches.append(item)

        has_homonyms = len(exact_matches) > 1
        matched_id: Optional[int] = None
        matched_name = artist_name
        is_verified_by_anchor = False

        anchor_tracks: List[str] = list(cand.get("anchor_tracks") or [])
        anchor_albums: List[str] = list(cand.get("anchor_albums") or [])

        # Priorizar verificación mediante pistas/álbumes ancla cuando haya homónimos o anclas conocidas
        if has_homonyms or anchor_tracks or anchor_albums:
            queries: List[Tuple[str, str, str]] = []
            if anchor_tracks:
                queries.append(("song", anchor_tracks[0], "trackName"))
            if anchor_albums:
                queries.append(("album", anchor_albums[0], "collectionName"))
            if len(queries) < 2 and len(anchor_tracks) > 1:
                queries.append(("song", anchor_tracks[1], "trackName"))

            for entity_kind, anchor_txt, field_name in queries[:2]:
                term = f"{artist_name} {anchor_txt}".strip()
                q_url = (
                    f"{ITUNES_API_BASE}/search?term={urllib.parse.quote(term)}"
                    f"&media=music&entity={entity_kind}&limit=6"
                )
                q_data = await self._get_json(client, q_url, self._itunes_limiter)
                for res in (q_data or {}).get("results") or []:
                    if not isinstance(res, dict) or not res.get("artistId"):
                        continue
                    if (
                        _is_strict_artist_match(artist_name, str(res.get("artistName") or ""))
                        and _text_similarity(anchor_txt, str(res.get(field_name) or "")) >= 0.72
                    ):
                        matched_id = int(res["artistId"])
                        matched_name = str(res.get("artistName") or artist_name)
                        is_verified_by_anchor = True
                        break
                if is_verified_by_anchor:
                    break

        if not matched_id and exact_matches:
            if has_homonyms:
                expected_families = {
                    fam
                    for g in (cand.get("expected_genres") or [])
                    for fam in (_genre_family(g),)
                    if fam is not None
                }
                if expected_families:
                    for item in exact_matches:
                        cand_fam = _genre_family(str(item.get("primaryGenreName") or ""))
                        if cand_fam and cand_fam in expected_families:
                            matched_id = int(item["artistId"])
                            matched_name = str(item.get("artistName") or artist_name)
                            break
                if not matched_id and len(exact_matches) >= 3:
                    return ([], False, True)
            if not matched_id:
                matched_id = int(exact_matches[0]["artistId"])
                matched_name = str(exact_matches[0].get("artistName") or artist_name)

        if not matched_id:
            return ([], False, has_homonyms)

        l_url = f"{ITUNES_API_BASE}/lookup?id={matched_id}&entity=album&sort=recent&limit=18"
        l_data = await self._get_json(client, l_url, self._itunes_limiter)
        out: List[Dict[str, Any]] = []
        for col in (l_data or {}).get("results") or []:
            if not isinstance(col, dict) or col.get("wrapperType") != "collection":
                continue
            if int(col.get("artistId") or 0) != matched_id:
                continue
            rdate = _normalize_iso_date(str(col.get("releaseDate") or ""))
            if not rdate or rdate < min_date_iso:
                continue
            col_name = str(col.get("collectionName") or "").strip()
            if _is_junk_compilation_title(col_name):
                continue
            tcount = int(col.get("trackCount") or 0)
            rtype = _infer_itunes_record_type(col_name, tcount)
            art100 = str(col.get("artworkUrl100") or "")
            cover = art100.replace("100x100bb", "320x320bb") if art100 else ""
            out.append(
                {
                    "artist_name": matched_name,
                    "release_title": col_name,
                    "release_date": rdate,
                    "record_type": rtype,
                    "cover_url": cover,
                    "track_count": tcount,
                    "fans": 0,
                    "source": "itunes",
                    "external_url": str(col.get("collectionViewUrl") or ""),
                }
            )
        return (out, is_verified_by_anchor, has_homonyms)

    async def _scan_single_artist(
        self,
        client: httpx.AsyncClient,
        cand: Dict[str, Any],
        min_date_iso: str,
    ) -> List[Dict[str, Any]]:
        artist_norm = str(cand["artist_norm"])
        artist_name = str(cand["artist_name"])

        dz_res, it_res = await asyncio.gather(
            self._fetch_artist_releases_deezer(client, cand, min_date_iso),
            self._fetch_artist_releases_itunes(client, cand, min_date_iso),
            return_exceptions=True,
        )
        dz_failed = isinstance(dz_res, Exception)
        it_failed = isinstance(it_res, Exception)
        if dz_failed and it_failed:
            raise _TransientAPIError(f"Fallaron Deezer e iTunes para {artist_name}: {dz_res} | {it_res}")
        if dz_failed:
            logger.debug("Deezer falló para %s (se usará solo iTunes sin borrar si falla): %s", artist_name, dz_res)
            dz_items, dz_has_homonyms = [], False
        else:
            dz_items, dz_has_homonyms = dz_res
        if it_failed:
            logger.debug("iTunes falló para %s (se usará solo Deezer): %s", artist_name, it_res)
            it_items, it_verified, it_has_homonyms = [], False, False
        else:
            it_items, it_verified, it_has_homonyms = it_res

        # Filtrar contaminación de perfiles homónimos en Deezer (ej. muchos artistas compartiendo el mismo ID)
        is_ambiguous = dz_has_homonyms or it_has_homonyms
        dz_looks_polluted = (len(dz_items) >= 6 and len(it_items) <= 2) or (
            len(dz_items) >= 8 and len(dz_items) > max(1, len(it_items)) * 3
        )
        if (is_ambiguous and it_verified) or dz_looks_polluted:
            it_norms = {_clean_release_norm(x["release_title"]) for x in it_items}
            dz_items = [
                x for x in dz_items if _clean_release_norm(x["release_title"]) in it_norms
            ]
        elif is_ambiguous and not it_verified and not it_items and len(dz_items) > 4:
            dz_items = []

        # Deduplicar canónicamente entre Deezer e iTunes priorizando formato mayor (album > ep > single)
        merged: Dict[str, Dict[str, Any]] = {}
        for raw in dz_items + it_items:
            rnorm = _clean_release_norm(raw["release_title"])
            if not rnorm or rnorm in _GENERIC_ENTITY_NAMES:
                continue
            existing = merged.get(rnorm)
            if existing is None:
                merged[rnorm] = {
                    "artist_norm": artist_norm,
                    "artist_name": artist_name,
                    "release_norm": rnorm,
                    **raw,
                }
            else:
                old_rank = _RECORD_TYPE_RANK.get(existing["record_type"], 1)
                new_rank = _RECORD_TYPE_RANK.get(raw["record_type"], 1)
                if new_rank > old_rank:
                    # El álbum completo reemplaza al single homónimo previo
                    existing["release_title"] = raw["release_title"]
                    existing["record_type"] = raw["record_type"]
                    existing["release_date"] = raw["release_date"]
                elif new_rank == old_rank:
                    # Preferir título limpio sin sufijo '- Single' si existe
                    if " - single" in existing["release_title"].lower() and " - single" not in raw["release_title"].lower():
                        existing["release_title"] = raw["release_title"]
                    # Si uno tiene fecha futura (pre-order) o más precisa, conservar la más reciente/exacta
                    if raw["release_date"] > existing["release_date"]:
                        existing["release_date"] = raw["release_date"]
                if not existing["cover_url"] and raw["cover_url"]:
                    existing["cover_url"] = raw["cover_url"]
                if raw["track_count"] > existing["track_count"]:
                    existing["track_count"] = raw["track_count"]
                if raw["fans"] > existing["fans"]:
                    existing["fans"] = raw["fans"]
                if existing["source"] != raw["source"]:
                    existing["source"] = "deezer+itunes"
                if not existing["external_url"] and raw["external_url"]:
                    existing["external_url"] = raw["external_url"]

        return list(merged.values())

    async def _async_scan(self, seed_window: str, max_artists: int, force_refresh: bool) -> None:
        try:
            await asyncio.to_thread(_ensure_disambig_cache_v2)
            snap = await asyncio.to_thread(_catalog_cache.get_snapshot)
            half = max(10, max_artists // 2)
            cand_map = await asyncio.to_thread(
                _collect_recommended_release_artists,
                seed_window,
                half + 10,
                half,
                snap,
            )

            ordered_cands = sorted(
                cand_map.values(),
                key=lambda c: (1 if c["origin"] == "scrobbled" else 0, c["affinity"]),
                reverse=True,
            )[:max_artists]

            # Filtrar artistas ya comprobados en las últimas 24h salvo force_refresh
            fresh_cutoff_iso = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
            already_fresh: Set[str] = set()
            if not force_refresh:
                with get_db_connection(DB_PATH) as conn:
                    already_fresh = {
                        str(r[0])
                        for r in conn.execute(
                            "SELECT artist_norm FROM artist_releases_sync_state WHERE last_checked_at >= ?;",
                            (fresh_cutoff_iso,),
                        ).fetchall()
                    }

            targets = [c for c in ordered_cands if c["artist_norm"] not in already_fresh]
            with self._lock:
                self.total = max(1, len(targets))
                self.processed = 0
                if not targets:
                    self.state = "COMPLETED"
                    self.current_artist = "Catálogo de lanzamientos al día"
                    return

            # Ventana de captura: últimos 400 días + cualquier fecha futura (`Coming Soon`)
            min_date_iso = (datetime.now().date() - timedelta(days=400)).isoformat()
            today_iso = datetime.now().date().isoformat()

            async with httpx.AsyncClient(
                headers={"User-Agent": MUSICBRAINZ_USER_AGENT, "Accept": "application/json"},
                timeout=10.0,
                follow_redirects=True,
                limits=httpx.Limits(max_keepalive_connections=8, max_connections=12),
            ) as client:
                # Procesar en micro-lotes de 3 artistas en paralelo para respuesta rápida sin saturar APIs
                batch_size = 3
                for start_idx in range(0, len(targets), batch_size):
                    if self._stop_requested:
                        break
                    chunk = targets[start_idx : start_idx + batch_size]
                    with self._lock:
                        self.current_artist = ", ".join(c["artist_name"] for c in chunk)

                    results = await asyncio.gather(
                        *(
                            self._scan_single_artist(
                                client,
                                c,
                                min_date_iso,
                            )
                            for c in chunk
                        ),
                        return_exceptions=True,
                    )

                    now_iso = datetime.now(timezone.utc).isoformat()
                    release_rows: List[tuple] = []
                    state_rows: List[Tuple[str, str, str]] = []
                    upcoming_delta = 0

                    for cand, res in zip(chunk, results):
                        anorm = cand["artist_norm"]
                        aname = cand["artist_name"]
                        if isinstance(res, Exception):
                            logger.debug("Fallo escaneando lanzamientos de %s: %s", aname, res)
                            continue
                        state_rows.append((anorm, aname, now_iso))
                        for rel in res:
                            if rel["release_date"] > today_iso:
                                upcoming_delta += 1
                            release_rows.append(
                                (
                                    rel["artist_norm"],
                                    rel["artist_name"],
                                    rel["release_norm"],
                                    rel["release_title"],
                                    rel["release_date"],
                                    rel["record_type"],
                                    rel["cover_url"],
                                    "",
                                    int(rel["track_count"] or 0),
                                    int(rel["fans"] or 0),
                                    rel["source"],
                                    rel["external_url"],
                                    now_iso,
                                )
                            )

                    if state_rows or release_rows:
                        def _persist_batch(
                            r_rows: List[tuple],
                            s_rows: List[Tuple[str, str, str]],
                        ) -> int:
                            with get_db_connection(DB_PATH) as conn:
                                if s_rows:
                                    conn.executemany(
                                        "DELETE FROM artist_recent_releases WHERE artist_norm = ?;",
                                        [(anorm,) for anorm, _, _ in s_rows],
                                    )
                                if r_rows:
                                    conn.executemany(
                                        """
                                        INSERT INTO artist_recent_releases (
                                            artist_norm, artist_name, release_norm, release_title,
                                            release_date, record_type, cover_url, preview_url,
                                            track_count, fans, source, external_url, fetched_at
                                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                        ON CONFLICT(artist_norm, release_norm) DO UPDATE SET
                                            artist_name = excluded.artist_name,
                                            release_title = excluded.release_title,
                                            release_date = excluded.release_date,
                                            record_type = excluded.record_type,
                                            cover_url = CASE WHEN excluded.cover_url != '' THEN excluded.cover_url ELSE artist_recent_releases.cover_url END,
                                            track_count = MAX(artist_recent_releases.track_count, excluded.track_count),
                                            fans = MAX(artist_recent_releases.fans, excluded.fans),
                                            source = excluded.source,
                                            external_url = CASE WHEN excluded.external_url != '' THEN excluded.external_url ELSE artist_recent_releases.external_url END,
                                            fetched_at = excluded.fetched_at;
                                        """,
                                        r_rows,
                                    )
                                if s_rows:
                                    conn.executemany(
                                        """
                                        INSERT INTO artist_releases_sync_state (artist_norm, artist_name, last_checked_at)
                                        VALUES (?, ?, ?)
                                        ON CONFLICT(artist_norm) DO UPDATE SET
                                            artist_name = excluded.artist_name,
                                            last_checked_at = excluded.last_checked_at;
                                        """,
                                        s_rows,
                                    )
                                conn.commit()
                            return len(r_rows)

                        saved_cnt = await asyncio.to_thread(_persist_batch, release_rows, state_rows)
                        with self._lock:
                            self.releases_saved += saved_cnt
                            self.upcoming_saved += upcoming_delta

                    with self._lock:
                        self.processed = min(self.total, self.processed + len(chunk))

            if not self._stop_requested:
                set_app_setting("new_releases_last_sync_at", datetime.now(timezone.utc).isoformat())

            with self._lock:
                self.state = "STOPPED" if self._stop_requested else "COMPLETED"
                self.current_artist = "" if self._stop_requested else "Nuevos lanzamientos actualizados"

        except Exception as exc:
            logger.exception("Error escaneando New Releases: %s", exc)
            with self._lock:
                self.state = "ERROR"
                self.last_error = str(exc)


new_releases_sync_orchestrator = NewReleasesSyncOrchestrator()


# =============================================================================
# 3. Consulta y Ranking Explicable de New Releases (Out Now & Coming Soon)
# =============================================================================


def compute_new_releases(
    release_tab: str = "out_now",
    source_filter: str = "all",
    record_types: str = "all",
    recency_days: int = 120,
    sort_by: str = "release_date",
    seed_window: str = "180d",
    hide_in_library: bool = False,
    search: str = "",
    limit: int = 84,
) -> Dict[str, Any]:
    """
    Calcula la cuadrícula personalizada de New Releases estilo Last.fm:
    - `release_tab`: 'out_now' (publicados <= hoy) o 'coming_soon' (futuros > hoy).
    - `source_filter`: 'all' (Recommended For You), 'scrobbled' (Solo mis artistas), 'similar' (Artistas similares).
    - `record_types`: 'all', 'albums_eps', 'albums', 'singles'.
    - `sort_by`: 'release_date' o 'affinity'.
    """
    t0 = time.perf_counter()
    _ensure_disambig_cache_v2()
    tab = "coming_soon" if (release_tab or "").strip().lower() == "coming_soon" else "out_now"
    src_f = (source_filter or "all").strip().lower()
    if src_f not in ("all", "scrobbled", "similar"):
        src_f = "all"
    rtype_f = (record_types or "all").strip().lower()
    if rtype_f not in ("all", "albums_eps", "albums", "singles"):
        rtype_f = "all"
    sort_mode = "affinity" if (sort_by or "").strip().lower() == "affinity" else "release_date"
    window_days = max(14, min(730, int(recency_days or 120)))

    snap = _catalog_cache.get_snapshot()
    tracks_by_id = snap["tracks_by_id"]
    matcher_index = snap["matcher_index"]
    cand_artists = _collect_recommended_release_artists(
        seed_window=seed_window,
        max_scrobbled_artists=85,
        max_similar_artists=85,
        snap=snap,
    )

    hidden_keys, wish_map = _load_active_feedback_maps()
    ext_previews = _load_cached_external_previews()

    today_dt = datetime.now().date()
    today_iso = today_dt.isoformat()
    min_out_now_iso = (today_dt - timedelta(days=window_days)).isoformat()

    with get_db_connection(DB_PATH) as conn:
        rel_rows = conn.execute(
            """
            SELECT artist_norm, artist_name, release_norm, release_title,
                   release_date, record_type, cover_url, preview_url,
                   track_count, fans, source, external_url
            FROM artist_recent_releases
            WHERE release_date >= ?
            ORDER BY release_date DESC;
            """,
            (min_out_now_iso,),
        ).fetchall()

    search_q = search.strip().lower()
    allowed_rtypes: Optional[Set[str]] = None
    if rtype_f == "albums_eps":
        allowed_rtypes = {"album", "ep"}
    elif rtype_f == "albums":
        allowed_rtypes = {"album"}
    elif rtype_f == "singles":
        allowed_rtypes = {"single"}

    out_now_items: List[Dict[str, Any]] = []
    coming_soon_items: List[Dict[str, Any]] = []
    per_artist_out_cnt: Dict[str, int] = {}

    for r in rel_rows:
        anorm = str(r["artist_norm"])
        art_meta = cand_artists.get(anorm)
        if art_meta is None:
            continue

        origin = art_meta["origin"]  # 'scrobbled' | 'similar'
        if src_f == "scrobbled" and origin != "scrobbled":
            continue
        if src_f == "similar" and origin != "similar":
            continue

        rtype = str(r["record_type"] or "album").lower()
        if allowed_rtypes is not None and rtype not in allowed_rtypes:
            continue

        rdate = str(r["release_date"] or "")
        is_upcoming = rdate > today_iso
        rel_title = str(r["release_title"] or "").strip()
        disp_artist = art_meta["artist_name"] or str(r["artist_name"] or "")

        # Determinar tipo de entidad para reproducción / Wishlist / Drawer
        entity_type = "track" if rtype == "single" else "album"
        clean_track_tit = _clean_single_track_title(rel_title) if entity_type == "track" else ""
        ekey = make_recommendation_entity_key(
            entity_type=entity_type,
            artist=disp_artist,
            title=clean_track_tit,
            album=rel_title if entity_type == "album" else "",
        )
        if ekey in hidden_keys:
            continue

        # Cruce contra biblioteca local (¿Ya tienes este álbum o single en tu servidor/NAS?)
        in_library = False
        artwork_tid: Optional[int] = None
        rep_tid: Optional[int] = None
        local_tids: List[int] = []
        user_rating = 0.0
        local_plays = 0

        loc_alb = _match_local_album(anorm, rel_title, snap)
        if loc_alb and loc_alb["track_ids"]:
            in_library = True
            local_tids = list(loc_alb["track_ids"])
            artwork_tid = int(loc_alb["artwork_track_id"] or local_tids[0])
            rep_tid = artwork_tid
            user_rating = float(loc_alb.get("max_rating") or 0.0)
            local_plays = int(loc_alb.get("total_plays") or 0)
        elif rtype == "single":
            matched_tid = match_track_in_index(disp_artist, clean_track_tit, matcher_index)
            if matched_tid is not None and matched_tid in tracks_by_id:
                in_library = True
                tr_obj = tracks_by_id[matched_tid]
                local_tids = [matched_tid]
                artwork_tid = matched_tid
                rep_tid = matched_tid
                user_rating = float(tr_obj.get("user_rating") or 0.0)
                local_plays = int(tr_obj.get("user_play_count") or 0)

        if hide_in_library and in_library:
            continue

        # Construir motivo estilo Last.fm ("You've scrobbled X before" / "Similar to A, B and C")
        similar_seeds: List[str] = list(art_meta.get("similar_seeds") or [])
        scrobbles_cnt = int(art_meta.get("user_scrobbles") or 0)
        art_rating = float(art_meta.get("max_rating") or 0.0)

        if origin == "scrobbled":
            if scrobbles_cnt > 0:
                reason_primary = (
                    f"Has escuchado a {disp_artist} antes "
                    f"({scrobbles_cnt} {'scrobble' if scrobbles_cnt == 1 else 'scrobbles'})"
                )
            elif art_rating >= 4.0:
                reason_primary = f"Artista favorito en tu biblioteca ({art_rating:.1f}★ en Plex)"
            else:
                reason_primary = f"Has escuchado a {disp_artist} en tu biblioteca"
        else:
            if len(similar_seeds) >= 2:
                reason_primary = f"Similar a {', '.join(similar_seeds[:-1])} y {similar_seeds[-1]}"
            elif len(similar_seeds) == 1:
                reason_primary = f"Similar a {similar_seeds[0]}"
            else:
                reason_primary = "Recomendado según tu grafo de Last.fm"

        # Calcular días relativos y motivo secundario
        try:
            rel_dt = date.fromisoformat(rdate)
            delta_days = (rel_dt - today_dt).days
        except ValueError:
            delta_days = 0

        type_es = "Álbum" if rtype == "album" else ("EP" if rtype == "ep" else "Single")
        tcount = int(r["track_count"] or 0)
        tracks_lbl = f" · {tcount} pistas" if tcount > 1 else ""
        if is_upcoming:
            days_txt = "Sale mañana" if delta_days == 1 else f"Lanzamiento en {delta_days} días"
            reason_secondary = f"{type_es} próximo{tracks_lbl} · {days_txt}"
        else:
            age_days = abs(delta_days)
            recency_bonus = max(0.0, 1.0 - (age_days / max(30.0, float(window_days)))) * 0.22
            if in_library:
                reason_secondary = f"✓ Ya en tu librería ({len(local_tids)} pistas)"
            else:
                reason_secondary = f"{type_es}{tracks_lbl} · Ausente en tu librería"

        if is_upcoming:
            recency_bonus = 0.16

        score_val = round(min(99.9, (art_meta["affinity"] * 0.80 + recency_bonus) * 100.0), 1)

        prev_cached = ext_previews.get(ekey) or ext_previews.get(f"album::{anorm}::{r['release_norm']}") or {}
        cover_url = str(r["cover_url"] or prev_cached.get("cover_url") or "")
        preview_url = str(r["preview_url"] or prev_cached.get("preview_url") or "")

        links = build_external_music_links(
            artist=disp_artist,
            title=clean_track_tit if entity_type == "track" else "",
            album=rel_title if entity_type == "album" else "",
        )
        ext_url = str(r["external_url"] or "")
        if "deezer.com" in ext_url:
            links["deezer"] = ext_url
        elif "apple.com" in ext_url:
            links["apple_music"] = ext_url

        item_dict = {
            "entity_key": ekey,
            "scope": "local" if in_library else "external",
            "entity_type": entity_type,
            "record_type": rtype,
            "release_status": "coming_soon" if is_upcoming else "out_now",
            "origin": origin,
            "artist": disp_artist,
            "title": clean_track_tit if entity_type == "track" else rel_title,
            "album": rel_title,
            "release_date": rdate,
            "days_from_today": delta_days,
            "track_count": len(local_tids) if in_library else tcount,
            "score": score_val,
            "reason_primary": reason_primary,
            "reason_secondary": reason_secondary,
            "similar_to": similar_seeds[:3],
            "in_library": in_library,
            "artwork_track_id": artwork_tid,
            "representative_track_id": rep_tid,
            "track_ids": local_tids,
            "user_play_count": local_plays,
            "user_rating": user_rating,
            "cover_url": cover_url,
            "preview_url": preview_url,
            "wishlist_status": (wish_map.get(ekey) or {}).get("status"),
            "external_links": links,
        }

        if search_q:
            haystack = f"{disp_artist} {rel_title} {reason_primary} {rtype}".lower()
            if search_q not in haystack:
                continue

        if is_upcoming:
            coming_soon_items.append(item_dict)
        else:
            # Limitar máx. 2 lanzamientos recientes por artista para evitar que una reedición masiva acapare el feed
            if per_artist_out_cnt.get(anorm, 0) >= 2:
                continue
            per_artist_out_cnt[anorm] = per_artist_out_cnt.get(anorm, 0) + 1
            out_now_items.append(item_dict)

    # Ordenación de Out Now y Coming Soon
    if sort_mode == "affinity":
        out_now_items.sort(key=lambda x: (x["score"], x["release_date"]), reverse=True)
        coming_soon_items.sort(key=lambda x: (-x["score"], x["release_date"]))
    else:
        out_now_items.sort(key=lambda x: (x["release_date"], x["score"]), reverse=True)
        coming_soon_items.sort(key=lambda x: (x["release_date"], -x["score"]))

    lim = max(1, min(200, int(limit)))
    active_items = coming_soon_items[:lim] if tab == "coming_soon" else out_now_items[:lim]
    sync_status = new_releases_sync_orchestrator.get_status()

    return {
        "release_tab": tab,
        "source_filter": src_f,
        "record_types": rtype_f,
        "recency_days": window_days,
        "sort_by": sort_mode,
        "seed_window": seed_window,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "out_now_count": len(out_now_items),
        "coming_soon_count": len(coming_soon_items),
        "candidate_artists_count": len(cand_artists),
        "sync_status": sync_status,
        "items": active_items,
        "coming_soon_preview": coming_soon_items[:6],
    }
