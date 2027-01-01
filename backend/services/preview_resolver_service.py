"""Servicio oficial de resolución de Previews de 30s, Tracklists y Enlaces Legales Externos.

Utiliza exclusivamente APIs públicas oficiales sin autenticación ni evasión de DRM:
- Primaria: API pública de Deezer (`https://api.deezer.com/search/...`) -> Previews MP3 30s, portadas y tracklist.
- Fallback: iTunes Search API (`https://itunes.apple.com/search?...`) -> Previews AAC 30s, portadas y tracklist.

Incluye:
- Caché persistente en SQLite (`external_preview_cache`) con detección automática de caducidad de tokens
  firmados (`exp=...` en URLs CDN de Deezer) para refrescar URLs de audio sin devolver enlaces 403.
- Generador de enlaces directos oficiales para escucha completa en plataformas de streaming y compra
  lossless con etiquetas oficiales (Bandcamp, Qobuz Download Store, 7digital, HDtracks).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional
import urllib.parse

import httpx

from config import DB_PATH, MUSICBRAINZ_USER_AGENT
from database import get_db_connection, normalize_lastfm_text
from services.http_loop_utils import LoopSafeAsyncClientPool, LoopSafeAsyncRateLimiter

logger = logging.getLogger("sonic_anima.preview_resolver")

DEEZER_API_BASE = "https://api.deezer.com"
ITUNES_API_BASE = "https://itunes.apple.com"

_EXP_PARAM_RE = re.compile(r"(?:exp=|expiration=)(\d{9,12})")


def build_external_music_links(
    artist: str,
    title: str = "",
    album: str = "",
) -> Dict[str, str]:
    """Construye enlaces directos de búsqueda oficial en tiendas lossless y servicios de streaming."""
    parts = [p.strip() for p in (artist, title or album) if p and p.strip()]
    query_str = " ".join(parts) if parts else (artist or "").strip()
    q = urllib.parse.quote_plus(query_str)
    q_path = urllib.parse.quote(query_str)

    art_q = urllib.parse.quote_plus((artist or "").strip())
    lfm_artist = urllib.parse.quote_plus((artist or "").strip())
    if title and title.strip():
        lfm_url = f"https://www.last.fm/music/{lfm_artist}/_/{urllib.parse.quote_plus(title.strip())}"
    elif album and album.strip():
        lfm_url = f"https://www.last.fm/music/{lfm_artist}/{urllib.parse.quote_plus(album.strip())}"
    else:
        lfm_url = f"https://www.last.fm/music/{lfm_artist}"

    return {
        # Tiendas Lossless / FLAC con tags oficiales
        "bandcamp": f"https://bandcamp.com/search?q={q}",
        "qobuz_store": f"https://www.qobuz.com/es-es/shop?q={q}",
        "sevendigital": f"https://es.7digital.com/search?q={q}",
        "hdtracks": f"https://www.hdtracks.com/#/search?q={q_path}",
        # Plataformas de Streaming completo
        "deezer": f"https://www.deezer.com/search/{q_path}",
        "tidal": f"https://listen.tidal.com/search?q={q}",
        "youtube_music": f"https://music.youtube.com/search?q={q}",
        "apple_music": f"https://music.apple.com/es/search?term={q}",
        "lastfm": lfm_url if art_q else f"https://www.last.fm/search?q={q}",
    }


def _is_preview_url_expired(url: str) -> bool:
    """Detecta si una URL de preview firmada (ej. CDN de Deezer con hdnea=exp=...) ha expirado."""
    if not url:
        return False
    m = _EXP_PARAM_RE.search(url)
    if not m:
        return False
    try:
        exp_ts = int(m.group(1))
        # Margen de seguridad de 90 segundos antes de expiración real
        return time.time() >= (exp_ts - 90)
    except ValueError:
        return False


def _has_expired_tracklist_previews(tracklist: List[Dict[str, Any]]) -> bool:
    for tr in tracklist:
        purl = str(tr.get("preview_url") or "")
        if purl and _is_preview_url_expired(purl):
            return True
    return False


def _make_cache_key(entity_type: str, artist: str, title: str = "", album: str = "") -> str:
    et = (entity_type or "track").strip().lower()
    a_norm = normalize_lastfm_text(artist, strip_editions=True) or normalize_lastfm_text(artist)
    if et == "artist":
        return f"artist::{a_norm}"
    if et == "album":
        al_norm = normalize_lastfm_text(album or title, strip_editions=True) or normalize_lastfm_text(album or title)
        return f"album::{a_norm}::{al_norm}"
    t_norm = normalize_lastfm_text(title, strip_editions=True) or normalize_lastfm_text(title)
    return f"track::{a_norm}::{t_norm}"


def _text_similarity(a: str, b: str) -> float:
    na = normalize_lastfm_text(a, strip_editions=True) or normalize_lastfm_text(a)
    nb = normalize_lastfm_text(b, strip_editions=True) or normalize_lastfm_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
        ratio = len(shorter) / max(1, len(longer))
        if ratio >= 0.70 or (
            len(shorter) >= 5
            and ratio >= 0.55
            and re.search(rf"(?:^|\b){re.escape(shorter)}(?:\b|$)", longer)
        ):
            return 0.90
    return SequenceMatcher(None, na, nb).ratio()


class ExternalPreviewResolverService:
    """Resuelve previews oficiales de 30s, portadas externas y tracklists con caché SQLite."""

    def __init__(self) -> None:
        self._deezer_limiter = LoopSafeAsyncRateLimiter(0.18)
        self._itunes_limiter = LoopSafeAsyncRateLimiter(3.1)
        self._client_pool = LoopSafeAsyncClientPool(
            lambda: httpx.AsyncClient(
                headers={"User-Agent": MUSICBRAINZ_USER_AGENT, "Accept": "application/json"},
                timeout=10.0,
                follow_redirects=True,
                limits=httpx.Limits(max_keepalive_connections=6, max_connections=10),
            )
        )
        self._last_request_had_error: bool = False

    async def _get_client(self) -> httpx.AsyncClient:
        return await self._client_pool.get_client()

    async def close(self) -> None:
        await self._client_pool.close_current_loop_client()

    def _read_cache(self, cache_key: str, ttl_days: int = 14) -> Optional[Dict[str, Any]]:
        try:
            with get_db_connection(DB_PATH) as conn:
                row = conn.execute(
                    "SELECT * FROM external_preview_cache WHERE cache_key = ?;",
                    (cache_key,),
                ).fetchone()
            if not row:
                return None

            fetched_iso = str(row["fetched_at"] or "")
            if fetched_iso:
                try:
                    dt = datetime.fromisoformat(fetched_iso)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    # Entradas vacías (miss) expiran a las 12 horas para permitir reintento
                    max_age = timedelta(days=ttl_days) if (row["preview_url"] or row["cover_url"]) else timedelta(hours=12)
                    if (datetime.now(timezone.utc) - dt) > max_age:
                        return None
                except ValueError:
                    pass

            preview_url = str(row["preview_url"] or "")
            if preview_url and _is_preview_url_expired(preview_url):
                return None

            tracklist = json.loads(row["tracklist_json"] or "[]")
            if tracklist and _has_expired_tracklist_previews(tracklist):
                return None

            links = json.loads(row["external_links_json"] or "{}")
            links.pop("spotify", None)
            if not links.get("deezer"):
                links["deezer"] = build_external_music_links(
                    artist=str(row["artist"] or ""),
                    title=str(row["title"] or ""),
                    album=str(row["album"] or ""),
                )["deezer"]
            return {
                "cache_key": str(row["cache_key"]),
                "entity_type": str(row["entity_type"]),
                "artist": str(row["artist"] or ""),
                "title": str(row["title"] or ""),
                "album": str(row["album"] or ""),
                "preview_url": preview_url,
                "cover_url": str(row["cover_url"] or ""),
                "duration_sec": int(row["duration_sec"] or 0),
                "release_year": int(row["release_year"]) if row["release_year"] is not None else None,
                "source": str(row["source"] or ""),
                "tracklist": tracklist,
                "external_links": links,
                "cached": True,
            }
        except Exception as exc:
            logger.debug("Error leyendo external_preview_cache (%s): %s", cache_key, exc)
            return None

    def _write_cache(self, payload: Dict[str, Any]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with get_db_connection(DB_PATH) as conn:
                conn.execute(
                    """
                    INSERT INTO external_preview_cache (
                        cache_key, entity_type, artist, title, album,
                        preview_url, cover_url, duration_sec, release_year,
                        source, tracklist_json, external_links_json, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        preview_url = excluded.preview_url,
                        cover_url = excluded.cover_url,
                        duration_sec = excluded.duration_sec,
                        release_year = excluded.release_year,
                        source = excluded.source,
                        tracklist_json = excluded.tracklist_json,
                        external_links_json = excluded.external_links_json,
                        fetched_at = excluded.fetched_at;
                    """,
                    (
                        str(payload["cache_key"]),
                        str(payload.get("entity_type") or "track"),
                        str(payload.get("artist") or ""),
                        str(payload.get("title") or ""),
                        str(payload.get("album") or ""),
                        str(payload.get("preview_url") or ""),
                        str(payload.get("cover_url") or ""),
                        int(payload.get("duration_sec") or 0),
                        payload.get("release_year"),
                        str(payload.get("source") or ""),
                        json.dumps(payload.get("tracklist") or [], ensure_ascii=False),
                        json.dumps(payload.get("external_links") or {}, ensure_ascii=False),
                        now_iso,
                    ),
                )
                conn.commit()
        except Exception as exc:
            logger.debug("No se pudo guardar external_preview_cache: %s", exc)

    async def _get_json(self, url: str) -> Optional[Dict[str, Any]]:
        limiter = self._itunes_limiter if "itunes.apple.com" in url else self._deezer_limiter
        for attempt in range(3):
            await limiter.acquire()
            try:
                client = await self._get_client()
                resp = await client.get(url)
                if resp.status_code in (403, 429, 500, 502, 503, 504):
                    if attempt < 2:
                        await asyncio.sleep(1.5 * (2 ** attempt))
                        continue
                    self._last_request_had_error = True
                    return None
                if resp.status_code == 404:
                    return None
                if resp.status_code != 200:
                    self._last_request_had_error = True
                    return None
                data = resp.json()
                return data if isinstance(data, dict) else None
            except Exception as exc:
                if attempt < 2:
                    await asyncio.sleep(0.8 * (attempt + 1))
                    continue
                self._last_request_had_error = True
                logger.debug("Fallo consultando API pública (%s): %s", url, exc)
                return None
        return None

    # =========================================================================
    # Resolución de Pista Individual (Deezer -> iTunes)
    # =========================================================================

    async def _resolve_track_deezer(self, artist: str, title: str, album: str = "") -> Optional[Dict[str, Any]]:
        clean_art = artist.replace('"', "").strip()
        clean_tit = title.replace('"', "").strip()
        q = f'artist:"{clean_art}" track:"{clean_tit}"'
        url = f"{DEEZER_API_BASE}/search?q={urllib.parse.quote(q)}&limit=8"
        data = await self._get_json(url)
        items = (data or {}).get("data") or []
        if not items:
            q_loose = f"{clean_art} {clean_tit}"
            data = await self._get_json(f"{DEEZER_API_BASE}/search?q={urllib.parse.quote(q_loose)}&limit=8")
            items = (data or {}).get("data") or []

        best_item: Optional[Dict[str, Any]] = None
        best_score = 0.0
        for it in items:
            if not isinstance(it, dict):
                continue
            it_art = str((it.get("artist") or {}).get("name") or "")
            it_tit = str(it.get("title") or "")
            art_sim = _text_similarity(artist, it_art)
            tit_sim = _text_similarity(title, it_tit)
            if art_sim < 0.65 or tit_sim < 0.60:
                continue
            has_preview_bonus = 0.08 if it.get("preview") else 0.0
            score = (0.50 * art_sim) + (0.50 * tit_sim) + has_preview_bonus
            if score > best_score:
                best_score = score
                best_item = it

        if not best_item:
            return None

        alb_obj = best_item.get("album") or {}
        cover = str(alb_obj.get("cover_big") or alb_obj.get("cover_medium") or "")
        return {
            "artist": str((best_item.get("artist") or {}).get("name") or artist),
            "title": str(best_item.get("title") or title),
            "album": str(alb_obj.get("title") or album or ""),
            "preview_url": str(best_item.get("preview") or ""),
            "cover_url": cover,
            "duration_sec": int(best_item.get("duration") or 0),
            "release_year": None,
            "source": "deezer",
            "deezer_link": str(best_item.get("link") or ""),
        }

    async def _resolve_track_itunes(self, artist: str, title: str, album: str = "") -> Optional[Dict[str, Any]]:
        term = f"{artist} {title}".strip()
        url = f"{ITUNES_API_BASE}/search?term={urllib.parse.quote(term)}&media=music&entity=song&limit=8"
        data = await self._get_json(url)
        results = (data or {}).get("results") or []
        best_item: Optional[Dict[str, Any]] = None
        best_score = 0.0
        for it in results:
            if not isinstance(it, dict):
                continue
            it_art = str(it.get("artistName") or "")
            it_tit = str(it.get("trackName") or "")
            art_sim = _text_similarity(artist, it_art)
            tit_sim = _text_similarity(title, it_tit)
            if art_sim < 0.65 or tit_sim < 0.60:
                continue
            has_prev = 0.08 if it.get("previewUrl") else 0.0
            score = (0.50 * art_sim) + (0.50 * tit_sim) + has_prev
            if score > best_score:
                best_score = score
                best_item = it

        if not best_item:
            return None

        art100 = str(best_item.get("artworkUrl100") or "")
        cover = art100.replace("100x100bb", "320x320bb") if art100 else ""
        rel_date = str(best_item.get("releaseDate") or "")
        year = int(rel_date[:4]) if len(rel_date) >= 4 and rel_date[:4].isdigit() else None
        dur_ms = int(best_item.get("trackTimeMillis") or 0)
        return {
            "artist": str(best_item.get("artistName") or artist),
            "title": str(best_item.get("trackName") or title),
            "album": str(best_item.get("collectionName") or album or ""),
            "preview_url": str(best_item.get("previewUrl") or ""),
            "cover_url": cover,
            "duration_sec": round(dur_ms / 1000) if dur_ms > 0 else 0,
            "release_year": year,
            "source": "itunes",
            "apple_link": str(best_item.get("trackViewUrl") or ""),
        }

    # =========================================================================
    # Resolución de Álbum + Tracklist Completo (Deezer -> iTunes)
    # =========================================================================

    async def _resolve_album_deezer(self, artist: str, album: str) -> Optional[Dict[str, Any]]:
        clean_art = artist.replace('"', "").strip()
        clean_alb = album.replace('"', "").strip()
        q = f'artist:"{clean_art}" album:"{clean_alb}"'
        data = await self._get_json(f"{DEEZER_API_BASE}/search/album?q={urllib.parse.quote(q)}&limit=6")
        items = (data or {}).get("data") or []
        if not items:
            q_loose = f"{clean_art} {clean_alb}"
            data = await self._get_json(f"{DEEZER_API_BASE}/search/album?q={urllib.parse.quote(q_loose)}&limit=6")
            items = (data or {}).get("data") or []

        best_alb: Optional[Dict[str, Any]] = None
        best_score = 0.0
        for it in items:
            if not isinstance(it, dict):
                continue
            it_art = str((it.get("artist") or {}).get("name") or "")
            it_alb = str(it.get("title") or "")
            art_sim = _text_similarity(artist, it_art)
            alb_sim = _text_similarity(album, it_alb)
            if art_sim < 0.65 or alb_sim < 0.58:
                continue
            score = (0.48 * art_sim) + (0.52 * alb_sim)
            if score > best_score:
                best_score = score
                best_alb = it

        if not best_alb or not best_alb.get("id"):
            return None

        alb_id = int(best_alb["id"])
        alb_detail = await self._get_json(f"{DEEZER_API_BASE}/album/{alb_id}")
        raw_tracks = ((alb_detail or {}).get("tracks") or {}).get("data") or []
        if not raw_tracks:
            tr_resp = await self._get_json(f"{DEEZER_API_BASE}/album/{alb_id}/tracks?limit=50")
            raw_tracks = (tr_resp or {}).get("data") or []

        rel_date = str((alb_detail or {}).get("release_date") or "")
        year = int(rel_date[:4]) if len(rel_date) >= 4 and rel_date[:4].isdigit() else None
        cover = str(
            (alb_detail or {}).get("cover_big")
            or best_alb.get("cover_big")
            or best_alb.get("cover_medium")
            or ""
        )

        tracklist: List[Dict[str, Any]] = []
        first_preview = ""
        for idx, tr in enumerate(raw_tracks, start=1):
            if not isinstance(tr, dict):
                continue
            purl = str(tr.get("preview") or "")
            if purl and not first_preview:
                first_preview = purl
            tracklist.append(
                {
                    "track_number": int(tr.get("track_position") or idx),
                    "disc_number": int(tr.get("disk_number") or 1),
                    "title": str(tr.get("title") or ""),
                    "artist": str((tr.get("artist") or {}).get("name") or artist),
                    "duration_sec": int(tr.get("duration") or 0),
                    "preview_url": purl,
                }
            )

        return {
            "artist": str((best_alb.get("artist") or {}).get("name") or artist),
            "title": tracklist[0]["title"] if tracklist else "",
            "album": str(best_alb.get("title") or album),
            "preview_url": first_preview,
            "cover_url": cover,
            "duration_sec": sum(int(t.get("duration_sec") or 0) for t in tracklist),
            "release_year": year,
            "source": "deezer",
            "tracklist": tracklist,
            "deezer_link": str(best_alb.get("link") or ""),
        }

    async def _resolve_album_itunes(self, artist: str, album: str) -> Optional[Dict[str, Any]]:
        term = f"{artist} {album}".strip()
        data = await self._get_json(
            f"{ITUNES_API_BASE}/search?term={urllib.parse.quote(term)}&media=music&entity=album&limit=6"
        )
        results = (data or {}).get("results") or []
        best_col: Optional[Dict[str, Any]] = None
        best_score = 0.0
        for it in results:
            if not isinstance(it, dict):
                continue
            art_sim = _text_similarity(artist, str(it.get("artistName") or ""))
            alb_sim = _text_similarity(album, str(it.get("collectionName") or ""))
            if art_sim < 0.65 or alb_sim < 0.58:
                continue
            score = (0.48 * art_sim) + (0.52 * alb_sim)
            if score > best_score:
                best_score = score
                best_col = it

        if not best_col or not best_col.get("collectionId"):
            return None

        col_id = int(best_col["collectionId"])
        lookup = await self._get_json(f"{ITUNES_API_BASE}/lookup?id={col_id}&entity=song&limit=60")
        l_items = (lookup or {}).get("results") or []

        art100 = str(best_col.get("artworkUrl100") or "")
        cover = art100.replace("100x100bb", "320x320bb") if art100 else ""
        rel_date = str(best_col.get("releaseDate") or "")
        year = int(rel_date[:4]) if len(rel_date) >= 4 and rel_date[:4].isdigit() else None

        tracklist: List[Dict[str, Any]] = []
        first_preview = ""
        for tr in l_items:
            if not isinstance(tr, dict) or tr.get("wrapperType") != "track":
                continue
            purl = str(tr.get("previewUrl") or "")
            if purl and not first_preview:
                first_preview = purl
            dur_ms = int(tr.get("trackTimeMillis") or 0)
            tracklist.append(
                {
                    "track_number": int(tr.get("trackNumber") or (len(tracklist) + 1)),
                    "disc_number": int(tr.get("discNumber") or 1),
                    "title": str(tr.get("trackName") or ""),
                    "artist": str(tr.get("artistName") or artist),
                    "duration_sec": round(dur_ms / 1000) if dur_ms > 0 else 0,
                    "preview_url": purl,
                }
            )

        return {
            "artist": str(best_col.get("artistName") or artist),
            "title": tracklist[0]["title"] if tracklist else "",
            "album": str(best_col.get("collectionName") or album),
            "preview_url": first_preview,
            "cover_url": cover,
            "duration_sec": sum(int(t.get("duration_sec") or 0) for t in tracklist),
            "release_year": year,
            "source": "itunes",
            "tracklist": tracklist,
            "apple_link": str(best_col.get("collectionViewUrl") or ""),
        }

    # =========================================================================
    # Resolución de Artista + Top Tracks Reproducibles (Deezer -> iTunes)
    # =========================================================================

    async def _resolve_artist_deezer(self, artist: str) -> Optional[Dict[str, Any]]:
        clean_art = artist.replace('"', "").strip()
        data = await self._get_json(f"{DEEZER_API_BASE}/search/artist?q={urllib.parse.quote(clean_art)}&limit=5")
        items = (data or {}).get("data") or []
        best_art: Optional[Dict[str, Any]] = None
        best_sim = 0.0
        for it in items:
            if not isinstance(it, dict):
                continue
            sim = _text_similarity(artist, str(it.get("name") or ""))
            if sim >= 0.72 and sim > best_sim:
                best_sim = sim
                best_art = it

        if not best_art or not best_art.get("id"):
            return None

        art_id = int(best_art["id"])
        top_data = await self._get_json(f"{DEEZER_API_BASE}/artist/{art_id}/top?limit=12")
        raw_tracks = (top_data or {}).get("data") or []

        tracklist: List[Dict[str, Any]] = []
        first_preview = ""
        for idx, tr in enumerate(raw_tracks, start=1):
            if not isinstance(tr, dict):
                continue
            purl = str(tr.get("preview") or "")
            if purl and not first_preview:
                first_preview = purl
            alb_title = str((tr.get("album") or {}).get("title") or "")
            tracklist.append(
                {
                    "track_number": idx,
                    "disc_number": 1,
                    "title": str(tr.get("title") or ""),
                    "artist": str((tr.get("artist") or {}).get("name") or best_art.get("name") or artist),
                    "album": alb_title,
                    "duration_sec": int(tr.get("duration") or 0),
                    "preview_url": purl,
                }
            )

        cover = str(best_art.get("picture_big") or best_art.get("picture_medium") or "")
        return {
            "artist": str(best_art.get("name") or artist),
            "title": tracklist[0]["title"] if tracklist else "",
            "album": tracklist[0].get("album", "") if tracklist else "",
            "preview_url": first_preview,
            "cover_url": cover,
            "duration_sec": tracklist[0]["duration_sec"] if tracklist else 0,
            "release_year": None,
            "source": "deezer",
            "tracklist": tracklist,
            "deezer_link": str(best_art.get("link") or ""),
        }

    async def _resolve_artist_itunes(self, artist: str) -> Optional[Dict[str, Any]]:
        data = await self._get_json(
            f"{ITUNES_API_BASE}/search?term={urllib.parse.quote(artist)}&media=music&entity=song&limit=12"
        )
        results = (data or {}).get("results") or []
        tracklist: List[Dict[str, Any]] = []
        cover = ""
        first_preview = ""
        seen_titles: set = set()
        for tr in results:
            if not isinstance(tr, dict):
                continue
            it_art = str(tr.get("artistName") or "")
            if _text_similarity(artist, it_art) < 0.72:
                continue
            tit = str(tr.get("trackName") or "")
            tnorm = normalize_lastfm_text(tit, strip_editions=True)
            if not tnorm or tnorm in seen_titles:
                continue
            seen_titles.add(tnorm)
            purl = str(tr.get("previewUrl") or "")
            if purl and not first_preview:
                first_preview = purl
            if not cover and tr.get("artworkUrl100"):
                cover = str(tr["artworkUrl100"]).replace("100x100bb", "320x320bb")
            dur_ms = int(tr.get("trackTimeMillis") or 0)
            tracklist.append(
                {
                    "track_number": len(tracklist) + 1,
                    "disc_number": 1,
                    "title": tit,
                    "artist": it_art or artist,
                    "album": str(tr.get("collectionName") or ""),
                    "duration_sec": round(dur_ms / 1000) if dur_ms > 0 else 0,
                    "preview_url": purl,
                }
            )

        if not tracklist:
            return None

        return {
            "artist": tracklist[0]["artist"],
            "title": tracklist[0]["title"],
            "album": tracklist[0].get("album", ""),
            "preview_url": first_preview,
            "cover_url": cover,
            "duration_sec": tracklist[0]["duration_sec"],
            "release_year": None,
            "source": "itunes",
            "tracklist": tracklist,
        }

    # =========================================================================
    # Fachada Pública de Resolución
    # =========================================================================

    async def resolve_preview(
        self,
        entity_type: str,
        artist: str,
        title: str = "",
        album: str = "",
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Resuelve preview oficial de 30s, portada externa, tracklist y enlaces legales."""
        et = (entity_type or "track").strip().lower()
        if et not in ("track", "album", "artist"):
            et = "track"

        cache_key = _make_cache_key(et, artist, title=title, album=album)
        if not force_refresh:
            cached = await asyncio.to_thread(self._read_cache, cache_key)
            if cached is not None:
                return cached

        self._last_request_had_error = False
        links = build_external_music_links(artist=artist, title=title, album=album)
        resolved: Optional[Dict[str, Any]] = None

        if et == "album":
            target_album = album or title
            resolved = await self._resolve_album_deezer(artist, target_album)
            if not resolved or not resolved.get("preview_url"):
                it_res = await self._resolve_album_itunes(artist, target_album)
                if it_res and (not resolved or it_res.get("preview_url")):
                    resolved = it_res
        elif et == "artist":
            resolved = await self._resolve_artist_deezer(artist)
            if not resolved or not resolved.get("preview_url"):
                it_res = await self._resolve_artist_itunes(artist)
                if it_res and (not resolved or it_res.get("preview_url")):
                    resolved = it_res
        else:
            resolved = await self._resolve_track_deezer(artist, title, album=album)
            if not resolved or not resolved.get("preview_url"):
                it_res = await self._resolve_track_itunes(artist, title, album=album)
                if it_res and (not resolved or it_res.get("preview_url")):
                    resolved = it_res

        if resolved:
            if resolved.get("deezer_link"):
                links["deezer"] = str(resolved["deezer_link"])
            if resolved.get("apple_link"):
                links["apple_music"] = str(resolved["apple_link"])
            payload = {
                "cache_key": cache_key,
                "entity_type": et,
                "artist": resolved.get("artist") or artist,
                "title": resolved.get("title") or title,
                "album": resolved.get("album") or album,
                "preview_url": resolved.get("preview_url") or "",
                "cover_url": resolved.get("cover_url") or "",
                "duration_sec": int(resolved.get("duration_sec") or 0),
                "release_year": resolved.get("release_year"),
                "source": resolved.get("source") or "",
                "tracklist": resolved.get("tracklist") or [],
                "external_links": links,
                "cached": False,
            }
        else:
            payload = {
                "cache_key": cache_key,
                "entity_type": et,
                "artist": artist,
                "title": title,
                "album": album,
                "preview_url": "",
                "cover_url": "",
                "duration_sec": 0,
                "release_year": None,
                "source": "not_found",
                "tracklist": [],
                "external_links": links,
                "cached": False,
            }

        if resolved or not self._last_request_had_error:
            await asyncio.to_thread(self._write_cache, payload)
        return payload


preview_resolver_service = ExternalPreviewResolverService()
