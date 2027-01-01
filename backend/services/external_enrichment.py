"""Servicio desacoplado de enriquecimiento de metadatos musicales (MusicBrainz + Last.fm).

Arquitectura preparada para la tarea TASK-002:
- Rate Limiting estricto (1 req/s MusicBrainz, 4-5 req/s Last.fm) con Token/Time Throttle y backoff.
- Optimización por Álbum / Release-Group: consulta única para el disco completo y aplicación a sus pistas.
- Convivencia y Trazabilidad de Tags: preserva origen Local (ID3/Vorbis), IA Neural (CLAP) y Online (MB/Last.fm).
- Caché persistente en disco para álbumes y artistas ya consultados.
- Orquestador en segundo plano (EnrichmentOrchestrator) con soporte de Pausa, Reanudación y Progreso en vivo.
- Consulta puntual individual para inspección de canciones en tiempo real.
"""

import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import urllib.parse
import httpx

from config import (
    ENRICHMENT_CACHE_DIR,
    LASTFM_API_KEY,
    LASTFM_RATE_LIMIT_SEC,
    MUSICBRAINZ_RATE_LIMIT_SEC,
    MUSICBRAINZ_USER_AGENT,
)
from services.http_loop_utils import LoopSafeAsyncClientPool, LoopSafeAsyncRateLimiter
from database import (
    fetch_track_by_id,
    fetch_tracks_for_enrichment,
    get_app_setting,
    get_db_connection,
    get_enrichment_summary,
    save_track_enrichment_atomic,
)

logger = logging.getLogger(__name__)

# Palabras y etiquetas no deseadas comúnmente encontradas en tags comunitarios
DISCARD_TAGS: Set[str] = {
    "seen live",
    "favorite",
    "favorites",
    "my favorite",
    "favourite",
    "owned",
    "albums i own",
    "spotify",
    "itunes",
    "check out",
    "loved",
    "all",
    "misc",
    "various",
    "tracks",
    "songs",
    "good",
    "great",
    "beautiful",
    "classic",
    "awesome",
}

GENERIC_GENRES: Set[str] = {
    "",
    "unknown",
    "other",
    "none",
    "general",
    "music",
    "varios",
    "various",
    "soundtrack",
}


AsyncRateLimiter = LoopSafeAsyncRateLimiter


_ALBUM_CACHE_HIT_TTL_SEC = 90 * 86400.0
_ALBUM_CACHE_MISS_TTL_SEC = 24 * 3600.0


class AlbumDiskCache:
    """Caché persistente en disco con TTL para resultados a nivel de Álbum (evita consultas repetidas)."""

    def __init__(self, cache_dir: Path = ENRICHMENT_CACHE_DIR) -> None:
        self.cache_dir = cache_dir
        self.cache_file = self.cache_dir / "album_cache.json"
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, Any]] = {}
        self._dirty_count = 0
        self._load()

    def _load(self) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            if self.cache_file.exists():
                text = self.cache_file.read_text(encoding="utf-8")
                self._data = json.loads(text)
        except Exception as exc:
            logger.warning("No se pudo cargar la caché de álbumes: %s", exc)
            self._data = {}

    def _normalize_key(self, artist: str, album: str) -> str:
        a = re.sub(r"\s+", " ", (artist or "").strip().lower())
        b = re.sub(r"\s+", " ", (album or "").strip().lower())
        return f"{a}:::{b}"

    def get(self, artist: str, album: str) -> Optional[Dict[str, Any]]:
        if not artist or not album:
            return None
        key = self._normalize_key(artist, album)
        with self._lock:
            entry = self._data.get(key)
            if not isinstance(entry, dict):
                return None
            cached_at = entry.get("_cached_at")
            is_miss = entry.get("status") == "not_found"
            if cached_at is None:
                # Expirar entradas negativas antiguas sin timestamp (posible envenenamiento 503 previo)
                if is_miss:
                    return None
                return entry
            try:
                age = time.time() - float(cached_at)
            except (TypeError, ValueError):
                return None if is_miss else entry
            ttl = _ALBUM_CACHE_MISS_TTL_SEC if is_miss else _ALBUM_CACHE_HIT_TTL_SEC
            if age > ttl:
                return None
            return entry

    def set(self, artist: str, album: str, value: Dict[str, Any]) -> None:
        if not artist or not album:
            return
        key = self._normalize_key(artist, album)
        stored = dict(value)
        stored["_cached_at"] = time.time()
        with self._lock:
            self._data[key] = stored
            self._dirty_count += 1
            if self._dirty_count >= 25:
                self._save_unlocked()

    def _save_unlocked(self) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            temp_file = self.cache_file.with_suffix(".tmp")
            temp_file.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
            temp_file.replace(self.cache_file)
            self._dirty_count = 0
        except Exception as exc:
            logger.warning("Error guardando album_cache.json: %s", exc)

    def flush(self) -> None:
        with self._lock:
            if self._dirty_count > 0:
                self._save_unlocked()


class ExternalMusicEnrichmentService:
    """Adaptador desacoplado para consultar metadatos musicales en servicios gratuitos online."""

    def __init__(self) -> None:
        self.mb_limiter = LoopSafeAsyncRateLimiter(MUSICBRAINZ_RATE_LIMIT_SEC)
        self.lastfm_limiter = LoopSafeAsyncRateLimiter(LASTFM_RATE_LIMIT_SEC)
        self.album_cache = AlbumDiskCache()
        self._client_pool = LoopSafeAsyncClientPool(
            lambda: httpx.AsyncClient(
                headers={"User-Agent": MUSICBRAINZ_USER_AGENT},
                timeout=10.0,
                limits=httpx.Limits(max_keepalive_connections=8, max_connections=12),
            )
        )

    async def get_http_client(self) -> httpx.AsyncClient:
        """Obtiene o reutiliza un cliente HTTP asíncrono por event loop con soporte Keep-Alive."""
        return await self._client_pool.get_client()

    async def close_client(self) -> None:
        """Cierra el cliente HTTP del event loop activo limpiamente."""
        await self._client_pool.close_current_loop_client()

    def get_lastfm_api_key(self) -> str:
        """Obtiene la API key de Last.fm desde SQLite o variables de entorno."""
        from_db = get_app_setting("lastfm_api_key")
        if from_db and from_db.strip():
            return from_db.strip()
        return LASTFM_API_KEY.strip()

    @staticmethod
    def _clean_tag(tag: str) -> str:
        return re.sub(r"\s+", " ", tag.strip().title())

    # =========================================================================
    # Adaptador MusicBrainz (Álbum / Release-Group y Pistas)
    # =========================================================================

    async def lookup_musicbrainz_album(
        self,
        artist: str,
        album: str,
    ) -> Dict[str, Any]:
        """
        Consulta a MusicBrainz a nivel de Álbum (Release Group).
        Devuelve géneros, tags comunitarios, año de primer lanzamiento y MBID del álbum.
        """
        if not artist or not album or artist.lower() in GENERIC_GENRES or album.lower() in GENERIC_GENRES:
            return {"status": "skipped", "reason": "Faltan etiquetas válidas de artista o álbum"}

        cached = self.album_cache.get(artist, album)
        if cached is not None:
            return cached

        # 1. Consulta a Release-Group
        clean_artist = artist.replace('"', '\\"')
        clean_album = album.replace('"', '\\"')
        query_str = f'artist:"{clean_artist}" AND releasegroup:"{clean_album}"'
        url = f"https://musicbrainz.org/ws/2/release-group/?query={urllib.parse.quote(query_str)}&fmt=json&limit=3"

        result = await self._exec_musicbrainz_query(url)
        if result is None:
            return {"status": "error", "source": "MusicBrainz", "genres": [], "tags": []}
        recordings_or_items = result.get("release-groups", [])

        # 2. Si release-group no devuelve nada, intentar con release directo
        if not recordings_or_items:
            rel_query = f'artist:"{clean_artist}" AND release:"{clean_album}"'
            rel_url = f"https://musicbrainz.org/ws/2/release/?query={urllib.parse.quote(rel_query)}&fmt=json&limit=3"
            rel_res = await self._exec_musicbrainz_query(rel_url)
            if rel_res is None:
                return {"status": "error", "source": "MusicBrainz", "genres": [], "tags": []}
            recordings_or_items = rel_res.get("releases", [])

        if not recordings_or_items:
            not_found = {"status": "not_found", "source": "MusicBrainz", "genres": [], "tags": []}
            self.album_cache.set(artist, album, not_found)
            return not_found

        top = recordings_or_items[0]
        parsed = self._parse_musicbrainz_entity(top, entity_type="album")
        self.album_cache.set(artist, album, parsed)
        return parsed

    async def lookup_musicbrainz_track(
        self,
        artist: str,
        title: str,
        album: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Consulta a MusicBrainz para una pista individual específica."""
        if not artist or not title or artist.lower() in GENERIC_GENRES or title.lower() in GENERIC_GENRES:
            return {"status": "skipped", "reason": "Faltan etiquetas base de artista/título"}

        query_parts = [f'artist:"{artist.replace(chr(34), "")}"', f'recording:"{title.replace(chr(34), "")}"']
        if album and album.lower() not in GENERIC_GENRES:
            query_parts.append(f'release:"{album.replace(chr(34), "")}"')

        encoded_q = urllib.parse.quote(" AND ".join(query_parts))
        url = f"https://musicbrainz.org/ws/2/recording/?query={encoded_q}&fmt=json&limit=3"

        data = await self._exec_musicbrainz_query(url)
        if data is None:
            return {"status": "error", "source": "MusicBrainz", "genres": [], "tags": []}
        recordings = data.get("recordings", [])
        if not recordings:
            return {"status": "not_found", "source": "MusicBrainz", "genres": [], "tags": []}

        top = recordings[0]
        return self._parse_musicbrainz_entity(top, entity_type="recording")

    async def _exec_musicbrainz_query(self, url: str) -> Optional[Dict[str, Any]]:
        """Ejecuta una petición GET a MusicBrainz con rate limit, cliente Keep-Alive y reintentos automáticos."""
        for attempt in range(3):
            await self.mb_limiter.acquire()
            try:
                client = await self.get_http_client()
                resp = await client.get(url)
                if resp.status_code in (429, 503):
                    if attempt < 2:
                        wait_sec = 2.5 * (attempt + 1)
                        logger.info("MusicBrainz rate limit alcanzado (%s). Reintentando en %.1fs...", resp.status_code, wait_sec)
                        await asyncio.sleep(wait_sec)
                        continue
                    return None
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPError as err:
                if attempt == 2:
                    logger.warning("Fallo consultando MusicBrainz tras 3 intentos: %s", err)
                    return None
                await asyncio.sleep(1.5)
            except Exception as exc:
                logger.warning("Error inesperado en consulta MusicBrainz: %s", exc)
                return None
        return None

    def _parse_musicbrainz_entity(self, entity: Dict[str, Any], entity_type: str) -> Dict[str, Any]:
        """Extrae géneros, tags comunitarios, año de lanzamiento y MBID de una entidad MusicBrainz."""
        raw_tags = entity.get("tags", [])
        raw_genres = entity.get("genres", [])

        extracted_genres: List[str] = []
        extracted_tags: List[Dict[str, Any]] = []

        # Procesar géneros oficiales de MusicBrainz
        for g in raw_genres:
            if isinstance(g, dict) and g.get("name"):
                name = self._clean_tag(g["name"])
                if name.lower() not in DISCARD_TAGS and name not in extracted_genres:
                    extracted_genres.append(name)

        # Procesar tags comunitarios
        for t in raw_tags:
            if isinstance(t, dict) and t.get("name"):
                name = self._clean_tag(t["name"])
                cnt = int(t.get("count", 1))
                if name.lower() not in DISCARD_TAGS:
                    extracted_tags.append({"name": name, "count": cnt, "source": "musicbrainz"})
                    # Si no teníamos géneros oficiales, los primeros tags con conteo alto suelen ser géneros
                    if len(extracted_genres) < 3 and name not in extracted_genres:
                        extracted_genres.append(name)

        # Extraer año (YYYY-MM-DD o YYYY)
        raw_date = entity.get("first-release-date") or entity.get("date") or ""
        year: Optional[int] = None
        if len(raw_date) >= 4 and raw_date[:4].isdigit():
            y_val = int(raw_date[:4])
            if 1900 <= y_val <= 2099:
                year = y_val

        primary_genre = extracted_genres[0] if extracted_genres else None

        return {
            "status": "ENRICHED" if (extracted_genres or extracted_tags or year) else "NOT_FOUND",
            "source": "MusicBrainz",
            "entity_type": entity_type,
            "mbid": entity.get("id"),
            "matched_title": entity.get("title"),
            "primary_genre": primary_genre,
            "genres": extracted_genres[:5],
            "tags": extracted_tags[:10],
            "year": year,
        }

    # =========================================================================
    # Adaptador Last.fm (Tags Comunitarios y Estilos)
    # =========================================================================

    async def lookup_lastfm_tags(
        self,
        artist: str,
        title: Optional[str] = None,
        album: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Consulta a Last.fm para obtener las etiquetas comunitarias más votadas.
        Si title está presente, consulta track.getTopTags; si no, album.getTopTags o artist.getTopTags.
        """
        api_key = self.get_lastfm_api_key()
        if not api_key:
            return {"status": "skipped", "reason": "No hay API Key de Last.fm configurada"}

        if not artist or artist.lower() in GENERIC_GENRES:
            return {"status": "skipped", "reason": "Artista inválido o genérico"}

        params: Dict[str, str] = {
            "api_key": api_key,
            "format": "json",
            "autocorrect": "1",
        }

        if title and title.lower() not in GENERIC_GENRES:
            params["method"] = "track.getTopTags"
            params["artist"] = artist
            params["track"] = title
        elif album and album.lower() not in GENERIC_GENRES:
            params["method"] = "album.getTopTags"
            params["artist"] = artist
            params["album"] = album
        else:
            params["method"] = "artist.getTopTags"
            params["artist"] = artist

        encoded_params = urllib.parse.urlencode(params)
        url = f"https://ws.audioscrobbler.com/2.0/?{encoded_params}"

        for attempt in range(3):
            await self.lastfm_limiter.acquire()
            try:
                client = await self.get_http_client()
                resp = await client.get(url)
                if resp.status_code in (429, 500, 502, 503, 504):
                    if attempt < 2:
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    return {"status": "error", "http_status": resp.status_code}
                if resp.status_code != 200:
                    return {"status": "error", "http_status": resp.status_code}
                data = resp.json()
                if isinstance(data, dict) and data.get("error"):
                    err_code = int(data.get("error") or 0)
                    if err_code in (11, 16, 29) and attempt < 2:
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    return {"status": "error", "error_code": err_code, "message": str(data.get("message") or "")}
                toptags = data.get("toptags", {}).get("tag", [])
                if isinstance(toptags, dict):
                    toptags = [toptags]

                cleaned_tags: List[Dict[str, Any]] = []
                for t in toptags:
                    if isinstance(t, dict) and t.get("name"):
                        t_name = self._clean_tag(t["name"])
                        cnt = int(t.get("count", 0))
                        if t_name.lower() not in DISCARD_TAGS:
                            cleaned_tags.append({"name": t_name, "weight": cnt, "source": "lastfm"})

                # Deducir posibles géneros desde el top de tags
                inferred_genres = [t["name"] for t in cleaned_tags[:4]]

                return {
                    "status": "ENRICHED" if cleaned_tags else "NOT_FOUND",
                    "source": "Last.fm",
                    "method": params.get("method"),
                    "primary_genre": inferred_genres[0] if inferred_genres else None,
                    "genres": inferred_genres,
                    "tags": cleaned_tags[:15],
                }
            except Exception as exc:
                if attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                return {"status": "error", "message": str(exc)}
        return {"status": "error"}

    # =========================================================================
    # Constructor de Procedencia y Síntesis Multiorigen
    # =========================================================================

    def build_provenance_payload(
        self,
        local_track: Dict[str, Any],
        mb_data: Optional[Dict[str, Any]] = None,
        lastfm_data: Optional[Dict[str, Any]] = None,
        override_genre: bool = False,
        override_year: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[str], Optional[int]]:
        """
        Construye el payload completo de convivencia de tags respetando cada origen:
        - Local (ID3/Vorbis original)
        - Neural CLAP (Zero-Shot si existe)
        - Online MusicBrainz
        - Online Last.fm
        Determina además el effective_genre y effective_year resultantes.
        """
        local_genre = (local_track.get("genre") or "").strip()
        local_year = local_track.get("year")
        try:
            local_year = int(local_year) if (local_year and int(local_year) > 0) else None
        except Exception:
            local_year = None

        existing_meta = local_track.get("external_metadata") or {}
        existing_prov = existing_meta.get("provenance", {})

        provenance: Dict[str, Any] = {
            "local": {
                "genre": local_genre,
                "year": local_year,
                "title": local_track.get("title", ""),
                "artist": local_track.get("artist", ""),
                "album": local_track.get("album", ""),
            },
            "neural_clap": existing_prov.get("neural_clap") or existing_meta.get("neural_clap") or {},
            "online_musicbrainz": mb_data or existing_prov.get("online_musicbrainz") or {},
            "online_lastfm": lastfm_data or existing_prov.get("online_lastfm") or {},
        }

        # Determinar género efectivo
        mb_genre = (mb_data or {}).get("primary_genre")
        lastfm_genre = (lastfm_data or {}).get("primary_genre")
        online_genre = mb_genre or lastfm_genre

        effective_genre: Optional[str] = None
        source_genre_used: str = "none"

        is_local_generic = (not local_genre) or (local_genre.lower() in GENERIC_GENRES)

        if override_genre and online_genre:
            effective_genre = online_genre
            source_genre_used = "online_musicbrainz" if mb_genre else "online_lastfm"
        elif not is_local_generic:
            effective_genre = local_genre
            source_genre_used = "local"
        elif online_genre:
            effective_genre = online_genre
            source_genre_used = "online_musicbrainz" if mb_genre else "online_lastfm"
        else:
            effective_genre = local_genre or "Unknown"
            source_genre_used = "local" if local_genre else "none"

        # Determinar año efectivo
        online_year = (mb_data or {}).get("year")
        effective_year: Optional[int] = local_year

        if override_year and online_year:
            effective_year = online_year
        elif (not local_year or local_year == 0) and online_year:
            effective_year = online_year

        # Unificar etiquetas combinadas para el TrackInspectorPanel
        all_tags: List[Dict[str, Any]] = []
        seen_tag_names: Set[str] = set()

        if local_genre and not is_local_generic:
            all_tags.append({"name": local_genre, "source": "local", "weight": 100})
            seen_tag_names.add(local_genre.lower())

        if mb_data and mb_data.get("tags"):
            for t in mb_data["tags"]:
                name = t.get("name", "")
                if name and name.lower() not in seen_tag_names:
                    all_tags.append(t)
                    seen_tag_names.add(name.lower())

        if lastfm_data and lastfm_data.get("tags"):
            for t in lastfm_data["tags"]:
                name = t.get("name", "")
                if name and name.lower() not in seen_tag_names:
                    all_tags.append(t)
                    seen_tag_names.add(name.lower())

        mb_id = (mb_data or {}).get("mbid")
        mb_kind = "release-group" if (mb_data or {}).get("entity_type") == "album" else "recording"
        payload: Dict[str, Any] = {
            "status": "ENRICHED" if (mb_data or lastfm_data) else "NOT_ENRICHED",
            "last_lookup_at": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance,
            "effective": {
                "genre": effective_genre,
                "year": effective_year,
                "source_used": source_genre_used,
            },
            "combined_tags": all_tags[:20],
            "mbid": mb_id,
            "musicbrainz_url": f"https://musicbrainz.org/{mb_kind}/{mb_id}" if mb_id else None,
        }

        return payload, effective_genre, effective_year


# =============================================================================
# Orquestador Asíncrono de Enriquecimiento en Segundo Plano
# =============================================================================

class EnrichmentOrchestrator:
    """Gestiona el enriquecimiento masivo por lotes con soporte de pausa/parada y progreso en vivo."""

    def __init__(self, service: ExternalMusicEnrichmentService) -> None:
        self.service = service
        self._lock = threading.Lock()
        self.state: str = "IDLE"  # IDLE, RUNNING, PAUSED, COMPLETED, STOPPED, ERROR
        self.mode: str = "UNENRICHED_ONLY"
        self.total_candidates: int = 0
        self.processed_tracks: int = 0
        self.enriched_tracks: int = 0
        self.failed_tracks: int = 0
        self.cached_albums_hit: int = 0
        self.api_calls_musicbrainz: int = 0
        self.api_calls_lastfm: int = 0
        self.current_artist: Optional[str] = None
        self.current_album: Optional[str] = None
        self.current_track: Optional[str] = None
        self.tracks_per_sec: float = 0.0
        self.last_error: Optional[str] = None

        self._pause_event = threading.Event()
        self._pause_event.set()
        self._stop_requested = False
        self._worker_thread: Optional[threading.Thread] = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self.state in ("RUNNING", "PAUSED", "STOPPING")

    def get_status(self) -> Dict[str, Any]:
        """Obtiene una foto instantánea del estado de ejecución y métricas de progreso."""
        with self._lock:
            snapshot = {
                "state": self.state,
                "mode": self.mode,
                "total_candidates": self.total_candidates,
                "processed_tracks": self.processed_tracks,
                "enriched_tracks": self.enriched_tracks,
                "failed_tracks": self.failed_tracks,
                "cached_albums_hit": self.cached_albums_hit,
                "api_calls_musicbrainz": self.api_calls_musicbrainz,
                "api_calls_lastfm": self.api_calls_lastfm,
                "current_artist": self.current_artist,
                "current_album": self.current_album,
                "current_track": self.current_track,
                "tracks_per_sec": self.tracks_per_sec,
                "last_error": self.last_error,
            }
        snapshot["has_lastfm_key"] = bool(self.service.get_lastfm_api_key())
        snapshot["library_summary"] = get_enrichment_summary()
        return snapshot

    def start_enrichment(
        self,
        mode: str = "UNENRICHED_ONLY",
        max_tracks: Optional[int] = None,
        override_genre: bool = False,
        override_year: bool = False,
    ) -> Dict[str, Any]:
        """Inicia el proceso de enriquecimiento en segundo plano."""
        with self._lock:
            if self.state in ("RUNNING", "SCANNING"):
                raise RuntimeError("Ya hay un proceso de enriquecimiento en curso.")

            if self.state == "PAUSED":
                self.state = "RUNNING"
                self._pause_event.set()
                return self.get_status()

            self.state = "RUNNING"
            self.mode = mode
            self.total_candidates = 0
            self.processed_tracks = 0
            self.enriched_tracks = 0
            self.failed_tracks = 0
            self.cached_albums_hit = 0
            self.api_calls_musicbrainz = 0
            self.api_calls_lastfm = 0
            self.current_artist = None
            self.current_album = None
            self.current_track = None
            self.tracks_per_sec = 0.0
            self.last_error = None
            self._stop_requested = False
            self._pause_event.set()

        self._worker_thread = threading.Thread(
            target=self._run_async_worker,
            args=(mode, max_tracks, override_genre, override_year),
            daemon=True,
            name="EnrichmentWorkerThread",
        )
        self._worker_thread.start()
        return self.get_status()

    def pause_enrichment(self) -> Dict[str, Any]:
        """Pausa temporalmente el proceso de enriquecimiento sin perder progreso."""
        with self._lock:
            if self.state == "RUNNING":
                self.state = "PAUSED"
                self._pause_event.clear()
        return self.get_status()

    def resume_enrichment(self) -> Dict[str, Any]:
        """Reanuda el proceso pausado."""
        with self._lock:
            if self.state == "PAUSED":
                self.state = "RUNNING"
                self._pause_event.set()
        return self.get_status()

    def stop_enrichment(self) -> Dict[str, Any]:
        """Detiene de forma limpia el proceso de enriquecimiento."""
        with self._lock:
            self._stop_requested = True
            self._pause_event.set()
            if self.state in ("RUNNING", "PAUSED"):
                self.state = "STOPPED"
        return self.get_status()

    def _run_async_worker(
        self,
        mode: str,
        max_tracks: Optional[int],
        override_genre: bool,
        override_year: bool,
    ) -> None:
        """Punto de entrada del hilo worker que ejecuta el bucle de eventos asyncio."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(
                self._async_enrichment_loop(mode, max_tracks, override_genre, override_year)
            )
        finally:
            self.service.album_cache.flush()
            try:
                loop.run_until_complete(self.service.close_client())
            except Exception:
                pass
            loop.close()

    async def _async_enrichment_loop(
        self,
        mode: str,
        max_tracks: Optional[int],
        override_genre: bool,
        override_year: bool,
    ) -> None:
        """Bucle principal de enriquecimiento con agrupación de álbumes, consultas concurrentes y commits por lote."""
        start_time = time.perf_counter()
        try:
            candidates = fetch_tracks_for_enrichment(mode=mode, limit=max_tracks)
            with self._lock:
                self.total_candidates = len(candidates)

            if not candidates:
                with self._lock:
                    self.state = "COMPLETED"
                return

            # Agrupar canciones por Álbum / Artista para maximizar la tasa de acierto de caché
            groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
            for tr in candidates:
                art = (tr.get("artist") or "").strip()
                alb = (tr.get("album") or "").strip()
                groups.setdefault((art, alb), []).append(tr)

            with get_db_connection() as db_conn:
                uncommitted_tracks = 0
                for (artist, album), track_list in groups.items():
                    if self._stop_requested:
                        break
                    self._pause_event.wait()

                    with self._lock:
                        self.current_artist = artist or "Desconocido"
                        self.current_album = album or "Desconocido"

                    # Estrategia Álbum / Release-Group si el álbum y artista son específicos
                    album_mb_data: Optional[Dict[str, Any]] = None
                    album_lastfm_data: Optional[Dict[str, Any]] = None

                    is_album_queryable = (
                        artist
                        and album
                        and artist.lower() not in GENERIC_GENRES
                        and album.lower() not in GENERIC_GENRES
                    )

                    if is_album_queryable:
                        cached_album = self.service.album_cache.get(artist, album)
                        has_lastfm = bool(self.service.get_lastfm_api_key())
                        if cached_album:
                            album_mb_data = cached_album
                            with self._lock:
                                self.cached_albums_hit += 1
                            if has_lastfm:
                                try:
                                    lfm_res = await self.service.lookup_lastfm_tags(artist=artist, album=album)
                                    if isinstance(lfm_res, dict) and lfm_res.get("status") == "ENRICHED":
                                        album_lastfm_data = lfm_res
                                        with self._lock:
                                            self.api_calls_lastfm += 1
                                except Exception:
                                    pass
                        else:
                            # Concurrencia entre MusicBrainz y Last.fm vía asyncio.gather
                            tasks = [self.service.lookup_musicbrainz_album(artist, album)]
                            if has_lastfm:
                                tasks.append(self.service.lookup_lastfm_tags(artist=artist, album=album))

                            results = await asyncio.gather(*tasks, return_exceptions=True)
                            mb_res = results[0]
                            if isinstance(mb_res, Exception):
                                logger.warning("Fallo en lookup MB álbum (%s - %s): %s", artist, album, mb_res)
                            else:
                                album_mb_data = mb_res
                            with self._lock:
                                self.api_calls_musicbrainz += 1

                            if has_lastfm and len(results) > 1:
                                lfm_res = results[1]
                                if isinstance(lfm_res, Exception):
                                    logger.warning("Fallo en lookup Last.fm álbum (%s - %s): %s", artist, album, lfm_res)
                                else:
                                    album_lastfm_data = lfm_res
                                with self._lock:
                                    self.api_calls_lastfm += 1

                    # Procesar cada pista del álbum
                    for tr in track_list:
                        if self._stop_requested:
                            break
                        self._pause_event.wait()

                        t_id = tr["id"]
                        title = (tr.get("title") or tr.get("file_name") or "").strip()
                        with self._lock:
                            self.current_track = title

                        mb_track_data = album_mb_data
                        lastfm_track_data = album_lastfm_data

                        # Si el álbum no tenía tags o era pista suelta, consultar a nivel de pista
                        # (si MusicBrainz devolvió error 503/red a nivel de álbum y Last.fm ya enriqueció el álbum,
                        # evitar bombardear MusicBrainz pista a pista durante una caída/limitación activa).
                        mb_album_errored = isinstance(mb_track_data, dict) and mb_track_data.get("status") == "error"
                        lastfm_album_enriched = isinstance(lastfm_track_data, dict) and lastfm_track_data.get("status") == "ENRICHED"
                        needs_track_lookup = (
                            (not mb_track_data or mb_track_data.get("status") != "ENRICHED")
                            and not (mb_album_errored and lastfm_album_enriched)
                            and artist
                            and artist.lower() not in GENERIC_GENRES
                            and title
                            and title.lower() not in GENERIC_GENRES
                        )

                        if needs_track_lookup:
                            has_lastfm = bool(self.service.get_lastfm_api_key())
                            track_tasks = [
                                self.service.lookup_musicbrainz_track(
                                    artist=artist,
                                    title=title,
                                    album=album if album and album.lower() not in GENERIC_GENRES else None,
                                )
                            ]
                            if has_lastfm:
                                track_tasks.append(
                                    self.service.lookup_lastfm_tags(
                                        artist=artist,
                                        title=title,
                                    )
                                )

                            t_results = await asyncio.gather(*track_tasks, return_exceptions=True)
                            mb_t_res = t_results[0]
                            if isinstance(mb_t_res, Exception):
                                logger.warning("Fallo en lookup MB pista (%s - %s): %s", artist, title, mb_t_res)
                            else:
                                mb_track_data = mb_t_res
                            with self._lock:
                                self.api_calls_musicbrainz += 1

                            if has_lastfm and len(t_results) > 1:
                                lfm_t_res = t_results[1]
                                if isinstance(lfm_t_res, Exception):
                                    logger.warning("Fallo en lookup Last.fm pista (%s - %s): %s", artist, title, lfm_t_res)
                                else:
                                    lastfm_track_data = lfm_t_res
                                with self._lock:
                                    self.api_calls_lastfm += 1

                        # Construir payload multiorigen
                        meta_payload, eff_genre, eff_year = self.service.build_provenance_payload(
                            local_track=tr,
                            mb_data=mb_track_data,
                            lastfm_data=lastfm_track_data,
                            override_genre=override_genre,
                            override_year=override_year,
                        )

                        # Persistencia atómica en SQLite con transacción agrupada
                        save_track_enrichment_atomic(
                            track_id=t_id,
                            external_metadata=meta_payload,
                            effective_genre=eff_genre,
                            effective_year=eff_year,
                            override_genre=override_genre,
                            override_year=override_year,
                            conn=db_conn,
                            auto_commit=False,
                        )
                        uncommitted_tracks += 1

                        is_enriched = meta_payload.get("status") == "ENRICHED"
                        elapsed = max(0.1, time.perf_counter() - start_time)

                        with self._lock:
                            self.processed_tracks += 1
                            if is_enriched:
                                self.enriched_tracks += 1
                            self.tracks_per_sec = round(self.processed_tracks / elapsed, 2)

                    # Commit por álbum o cada 15 pistas para evitar sobrecarga de transacciones en disco
                    if uncommitted_tracks >= 15 or not self._stop_requested:
                        db_conn.commit()
                        uncommitted_tracks = 0

                if uncommitted_tracks > 0:
                    db_conn.commit()
                    uncommitted_tracks = 0

            with self._lock:
                self.state = "STOPPED" if self._stop_requested else "COMPLETED"
                self.current_track = None
                self.current_artist = None
                self.current_album = None

        except Exception as exc:
            logger.exception("Error durante enriquecimiento online: %s", exc)
            with self._lock:
                self.state = "ERROR"
                self.last_error = str(exc)

    async def enrich_single_track(
        self,
        track_id: int,
        override_genre: bool = False,
        override_year: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Enriquece una única canción bajo demanda y devuelve su detalle actualizado al instante."""
        tr = fetch_track_by_id(track_id)
        if not tr:
            return None

        artist = (tr.get("artist") or "").strip()
        album = (tr.get("album") or "").strip()
        title = (tr.get("title") or tr.get("file_name") or "").strip()

        # 1. Intentar Álbum primero si existe
        mb_data: Optional[Dict[str, Any]] = None
        lastfm_data: Optional[Dict[str, Any]] = None

        has_lastfm = bool(self.service.get_lastfm_api_key())
        if artist and album and artist.lower() not in GENERIC_GENRES and album.lower() not in GENERIC_GENRES:
            tasks = [self.service.lookup_musicbrainz_album(artist, album)]
            if has_lastfm:
                tasks.append(self.service.lookup_lastfm_tags(artist=artist, album=album))
            results = await asyncio.gather(*tasks, return_exceptions=True)
            if not isinstance(results[0], Exception):
                mb_data = results[0]
            if has_lastfm and len(results) > 1 and not isinstance(results[1], Exception):
                lastfm_data = results[1]

        # 2. Si el álbum no dio tags, buscar por grabación individual
        if not mb_data or mb_data.get("status") != "ENRICHED":
            track_tasks = [
                self.service.lookup_musicbrainz_track(
                    artist=artist,
                    title=title,
                    album=album if album and album.lower() not in GENERIC_GENRES else None,
                )
            ]
            if has_lastfm:
                track_tasks.append(
                    self.service.lookup_lastfm_tags(
                        artist=artist,
                        title=title,
                        album=album if album and album.lower() not in GENERIC_GENRES else None,
                    )
                )
            results = await asyncio.gather(*track_tasks, return_exceptions=True)
            if not isinstance(results[0], Exception):
                mb_data = results[0]
            if has_lastfm and len(results) > 1 and not isinstance(results[1], Exception):
                lastfm_data = results[1]

        payload, eff_genre, eff_year = self.service.build_provenance_payload(
            local_track=tr,
            mb_data=mb_data,
            lastfm_data=lastfm_data,
            override_genre=override_genre,
            override_year=override_year,
        )

        save_track_enrichment_atomic(
            track_id=track_id,
            external_metadata=payload,
            effective_genre=eff_genre,
            effective_year=eff_year,
            override_genre=override_genre,
            override_year=override_year,
        )

        self.service.album_cache.flush()
        return fetch_track_by_id(track_id)


# Instancias globales singleton
external_enrichment_service = ExternalMusicEnrichmentService()
enrichment_orchestrator = EnrichmentOrchestrator(external_enrichment_service)
