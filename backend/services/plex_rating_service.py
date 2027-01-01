"""Servicio de sincronización e importación de valoraciones por estrellas desde Plex Media Server.

Implementa la tarea TASK-039:
- Soporte Dual:
  1) API HTTP Local de Plex (`URL` + `X-Plex-Token`, modo recomendado para servidor en LAN).
  2) Lectura directa de `com.plexapp.plugins.library.db` en modo SQLite Read-Only (con copia temporal ante bloqueos WAL/SMB).
- Conversión exacta de escala Plex (0..10) a estrellas estándar (0.0..5.0★).
- Importación informativa de `view_count` (`plex_view_count`) y `last_viewed_at` (`plex_last_viewed_at`) sin interferir con Last.fm.
- Cruce prioritario por ruta exacta/canónica (con traducción UNC <-> unidad local) y fallback por metadatos.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.parse

import httpx

from config import MUSICBRAINZ_USER_AGENT
from services.http_loop_utils import LoopSafeAsyncClientPool
from config import DEFAULT_PLEX_SERVER_URL as _CFG_DEFAULT_PLEX_SERVER_URL
from database import (
    build_local_plex_matcher_index,
    get_app_setting,
    get_local_track_traza_id,
    get_plex_summary,
    get_track_plex_info,
    match_plex_track_in_index,
    normalize_lastfm_text,
    normalize_plex_path,
    recalculate_and_relink_plex_stats,
    replace_plex_ratings_snapshot,
    set_app_setting,
    update_track_user_rating,
)

logger = logging.getLogger("sonic_anima.plex_sync")

DEFAULT_PLEX_SERVER_URL = _CFG_DEFAULT_PLEX_SERVER_URL


def _plex_rating_to_stars(raw_rating: Any) -> float:
    """Convierte la escala interna de Plex (0..10) a estrellas (0.0..5.0)."""
    if raw_rating is None or raw_rating == "":
        return 0.0
    try:
        val = float(raw_rating)
    except (TypeError, ValueError):
        return 0.0
    if val <= 0.0:
        return 0.0
    return round(max(0.0, min(10.0, val)) / 2.0, 2)


def _stars_to_plex_rating(stars: float) -> int:
    """Convierte estrellas (0.0..5.0) al entero de escala Plex (-1 para limpiar, 1..10 para puntuar)."""
    clamped = max(0.0, min(5.0, float(stars or 0.0)))
    if clamped <= 0.0:
        return -1
    return max(1, min(10, int(round(clamped * 2.0))))


def _extract_rating_key_from_plex_key(plex_key: str) -> Optional[str]:
    """Extrae el ratingKey numérico desde claves almacenadas en formato API o SQLite."""
    raw = str(plex_key or "").strip()
    if not raw:
        return None
    parts = raw.split(":", 2)
    if len(parts) >= 2 and parts[1].strip().isdigit():
        return parts[1].strip()
    if (
        len(parts) >= 2
        and parts[0].strip().isdigit()
        and ("://" in parts[1] or parts[1].startswith("com.plexapp"))
    ):
        return parts[0].strip()
    if raw.isdigit():
        return raw
    return None


def _normalize_plex_timestamp(raw_val: Any) -> Optional[str]:
    """Normaliza timestamp epoch o fecha SQL de Plex a ISO-8601 UTC."""
    if raw_val is None or raw_val == "":
        return None
    if isinstance(raw_val, (int, float)):
        ts = int(raw_val)
        if ts <= 0:
            return None
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    raw_str = str(raw_val).strip()
    if not raw_str:
        return None
    if raw_str.isdigit():
        ts = int(raw_str)
        if ts <= 0:
            return None
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    try:
        parsed = datetime.fromisoformat(raw_str.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.isoformat()
    except ValueError:
        return raw_str


def _extract_plex_file_path(track_obj: Dict[str, Any]) -> str:
    """Extrae la ruta del archivo físico desde la estructura JSON Media/Part de Plex."""
    media_list = track_obj.get("Media") or []
    if isinstance(media_list, dict):
        media_list = [media_list]
    for media in media_list:
        if not isinstance(media, dict):
            continue
        parts = media.get("Part") or []
        if isinstance(parts, dict):
            parts = [parts]
        for part in parts:
            if isinstance(part, dict):
                f_path = str(part.get("file") or "").strip()
                if f_path:
                    return f_path
    return ""


def _open_plex_sqlite_readonly(db_path_str: str) -> tuple[sqlite3.Connection, Optional[tempfile.TemporaryDirectory]]:
    """
    Abre `com.plexapp.plugins.library.db` en modo read-only.
    Si hay bloqueo WAL o error de apertura sobre SMB, copia la BD a un directorio temporal.
    """
    db_path = Path(db_path_str.strip().strip('"'))
    if not db_path.exists() or not db_path.is_file():
        raise FileNotFoundError(f"No se encontró la base de datos SQLite de Plex en: {db_path}")

    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=6.0)
        conn.row_factory = sqlite3.Row
        conn.execute("SELECT COUNT(*) FROM metadata_items LIMIT 1;").fetchone()
        return conn, None
    except (sqlite3.OperationalError, OSError, ValueError):
        tmp_dir = tempfile.TemporaryDirectory(prefix="plex_ro_copy_")
        try:
            tmp_db = Path(tmp_dir.name) / db_path.name
            shutil.copy2(db_path, tmp_db)
            for suffix in ("-wal", "-shm"):
                side_file = Path(f"{db_path}{suffix}")
                if side_file.exists():
                    try:
                        shutil.copy2(side_file, Path(f"{tmp_db}{suffix}"))
                    except OSError:
                        pass
            conn = sqlite3.connect(f"{tmp_db.as_uri()}?mode=ro", uri=True, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("SELECT COUNT(*) FROM metadata_items LIMIT 1;").fetchone()
            return conn, tmp_dir
        except Exception:
            tmp_dir.cleanup()
            raise


class PlexRatingService:
    """Cliente dual (API HTTP Local + SQLite Read-Only) para importar estrellas de Plex."""

    def __init__(self) -> None:
        self._client_pool = LoopSafeAsyncClientPool(
            lambda: httpx.AsyncClient(
                headers={
                    "User-Agent": MUSICBRAINZ_USER_AGENT,
                    "Accept": "application/json",
                },
                timeout=20.0,
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            )
        )
        self._music_sections_cache: Optional[Tuple[str, float, List[str]]] = None

    def get_source_mode(self) -> str:
        val = (get_app_setting("plex_source_mode") or "api").strip().lower()
        return "sqlite" if val == "sqlite" else "api"

    def get_server_url(self) -> str:
        val = (get_app_setting("plex_server_url") or DEFAULT_PLEX_SERVER_URL).strip().rstrip("/")
        return val or DEFAULT_PLEX_SERVER_URL

    def get_token(self) -> str:
        return (get_app_setting("plex_token") or "").strip()

    def get_db_path(self) -> str:
        return (get_app_setting("plex_db_path") or "").strip()

    def is_configured(self, source_mode: Optional[str] = None) -> bool:
        mode = (source_mode or self.get_source_mode()).lower()
        if mode == "sqlite":
            return bool(self.get_db_path())
        return bool(self.get_server_url() and self.get_token())

    async def get_http_client(self) -> httpx.AsyncClient:
        return await self._client_pool.get_client()

    async def close_client(self) -> None:
        await self._client_pool.close_current_loop_client()

    async def _request_plex_json(
        self,
        server_url: str,
        token: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        base = server_url.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            base = f"http://{base}"
        url = f"{base}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"

        headers = {
            "X-Plex-Token": token.strip(),
            "Accept": "application/json",
        }
        client = await self.get_http_client()
        for attempt in range(3):
            try:
                resp = await client.get(url, headers=headers)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as exc:
                if attempt >= 2:
                    raise
                await asyncio.sleep(0.8 * (attempt + 1))
                continue
            if resp.status_code in (502, 503, 504) and attempt < 2:
                await asyncio.sleep(0.8 * (attempt + 1))
                continue
            if resp.status_code == 401:
                raise ValueError("Token X-Plex-Token inválido o no autorizado (HTTP 401).")
            if resp.status_code == 404:
                raise ValueError(f"Endpoint de Plex no encontrado ({path}, HTTP 404).")
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {}
        return {}

    async def test_connection(
        self,
        source_mode: Optional[str] = None,
        server_url: Optional[str] = None,
        token: Optional[str] = None,
        db_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Prueba la conexión con Plex mediante API HTTP o SQLite read-only."""
        mode = (source_mode or self.get_source_mode()).lower()
        if mode == "sqlite":
            target_db = (db_path if db_path is not None else self.get_db_path()).strip()
            if not target_db:
                raise ValueError("Especifica la ruta al archivo com.plexapp.plugins.library.db.")

            def _probe_sqlite() -> Dict[str, Any]:
                conn, tmp_dir = _open_plex_sqlite_readonly(target_db)
                try:
                    row = conn.execute(
                        """
                        SELECT
                            COUNT(DISTINCT mi.id) AS total_tracks,
                            COUNT(DISTINCT CASE WHEN mis.rating IS NOT NULL AND mis.rating > 0 THEN mi.id ELSE NULL END) AS rated_tracks
                        FROM metadata_items mi
                        LEFT JOIN metadata_item_settings mis ON mis.guid = mi.guid
                        WHERE mi.metadata_type = 10;
                        """
                    ).fetchone()
                    total_tr = int(row["total_tracks"] or 0) if row else 0
                    rated_tr = int(row["rated_tracks"] or 0) if row else 0
                    return {
                        "ok": True,
                        "mode": "sqlite",
                        "total_tracks": total_tr,
                        "rated_tracks": rated_tr,
                        "message": f"SQLite accesible ({total_tr:,} pistas, {rated_tr:,} valoradas con estrellas).",
                    }
                finally:
                    conn.close()
                    if tmp_dir is not None:
                        tmp_dir.cleanup()

            return await asyncio.to_thread(_probe_sqlite)

        target_url = (server_url if server_url is not None else self.get_server_url()).strip().rstrip("/")
        target_token = (token if token is not None else self.get_token()).strip()
        if not target_url:
            raise ValueError("Especifica la URL del servidor Plex (ej. http://127.0.0.1:32400).")
        if not target_token:
            raise ValueError("Especifica tu X-Plex-Token para autenticar con el servidor Plex.")

        data = await self._request_plex_json(target_url, target_token, "/library/sections")
        mc = data.get("MediaContainer") or {}
        raw_dirs = mc.get("Directory") or []
        if isinstance(raw_dirs, dict):
            raw_dirs = [raw_dirs]
        music_sections = [
            {"key": str(d.get("key") or ""), "title": str(d.get("title") or "Música")}
            for d in raw_dirs
            if isinstance(d, dict) and str(d.get("type") or "").lower() == "artist"
        ]
        server_name = str(mc.get("friendlyName") or mc.get("title1") or "Plex Media Server")
        if not music_sections:
            return {
                "ok": True,
                "mode": "api",
                "server_name": server_name,
                "music_sections": [],
                "message": f"Conectado a {server_name}, pero no se detectaron bibliotecas musicales (type='artist').",
            }
        sec_names = ", ".join(s["title"] for s in music_sections)
        return {
            "ok": True,
            "mode": "api",
            "server_name": server_name,
            "music_sections": music_sections,
            "message": f"Conectado a {server_name}. Bibliotecas musicales: {sec_names}.",
        }

    async def fetch_ratings_from_api(
        self,
        server_url: Optional[str] = None,
        token: Optional[str] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Descarga todas las pistas valoradas o reproducidas de bibliotecas musicales vía API HTTP."""
        target_url = (server_url if server_url is not None else self.get_server_url()).strip().rstrip("/")
        target_token = (token if token is not None else self.get_token()).strip()
        if not target_url or not target_token:
            raise ValueError("Configura primero la URL y el X-Plex-Token de Plex.")

        sec_data = await self._request_plex_json(target_url, target_token, "/library/sections")
        mc = sec_data.get("MediaContainer") or {}
        raw_dirs = mc.get("Directory") or []
        if isinstance(raw_dirs, dict):
            raw_dirs = [raw_dirs]

        music_sections = [
            str(d.get("key") or "").strip()
            for d in raw_dirs
            if isinstance(d, dict) and str(d.get("type") or "").lower() == "artist" and d.get("key")
        ]
        if not music_sections:
            raise ValueError("No se encontraron secciones de música (type='artist') en Plex.")

        items: List[Dict[str, Any]] = []
        total_scanned = 0
        rated_found = 0
        page_size = 1000

        for sec_key in music_sections:
            start = 0
            while True:
                if stop_check and stop_check():
                    break
                page_data = await self._request_plex_json(
                    target_url,
                    target_token,
                    f"/library/sections/{sec_key}/all",
                    params={
                        "type": 10,
                        "X-Plex-Container-Start": start,
                        "X-Plex-Container-Size": page_size,
                    },
                )
                page_mc = page_data.get("MediaContainer") or {}
                raw_meta = page_mc.get("Metadata") or []
                if isinstance(raw_meta, dict):
                    raw_meta = [raw_meta]
                if not raw_meta:
                    break

                total_scanned += len(raw_meta)
                for tr in raw_meta:
                    if not isinstance(tr, dict):
                        continue
                    stars = _plex_rating_to_stars(tr.get("userRating"))
                    try:
                        view_cnt = max(0, int(tr.get("viewCount") or 0))
                    except (TypeError, ValueError):
                        view_cnt = 0

                    if stars <= 0.0 and view_cnt <= 0:
                        continue
                    if stars > 0.0:
                        rated_found += 1

                    rating_key = str(tr.get("ratingKey") or "").strip()
                    guid = str(tr.get("guid") or "").strip()
                    file_path = _extract_plex_file_path(tr)
                    base_key = rating_key or guid
                    if not base_key:
                        continue
                    plex_key = f"{sec_key}:{base_key}:{file_path}" if file_path else f"{sec_key}:{base_key}"

                    items.append(
                        {
                            "plex_key": plex_key,
                            "file_path": file_path,
                            "artist": str(tr.get("grandparentTitle") or tr.get("originalTitle") or "").strip(),
                            "album": str(tr.get("parentTitle") or "").strip(),
                            "track_title": str(tr.get("title") or "").strip(),
                            "user_rating": stars,
                            "view_count": view_cnt,
                            "last_viewed_at": _normalize_plex_timestamp(tr.get("lastViewedAt")),
                        }
                    )

                if progress_cb:
                    progress_cb(total_scanned, rated_found)

                total_size = int(page_mc.get("totalSize") or 0)
                returned_size = int(page_mc.get("size") or len(raw_meta))
                start += returned_size
                if returned_size < page_size or (total_size > 0 and start >= total_size):
                    break

        return {
            "items": items,
            "tracks_scanned": total_scanned,
            "rated_tracks_found": rated_found,
        }

    def fetch_ratings_from_sqlite(
        self,
        db_path: Optional[str] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Lee pistas valoradas o reproducidas desde com.plexapp.plugins.library.db en modo read-only."""
        target_db = (db_path if db_path is not None else self.get_db_path()).strip()
        if not target_db:
            raise ValueError("Configura primero la ruta al archivo SQLite de Plex.")

        conn, tmp_dir = _open_plex_sqlite_readonly(target_db)
        try:
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM metadata_items WHERE metadata_type = 10;"
            ).fetchone()
            total_scanned = int(count_row["cnt"] or 0) if count_row else 0

            rows = conn.execute(
                """
                SELECT
                    mi.id AS item_id,
                    COALESCE(mi.guid, CAST(mi.id AS TEXT)) AS plex_key,
                    COALESCE(mi.title, '') AS track_title,
                    COALESCE(alb.title, '') AS album_title,
                    COALESCE(art.title, '') AS artist_title,
                    MAX(COALESCE(mis.rating, 0.0)) AS max_raw_rating,
                    MAX(COALESCE(mis.view_count, 0)) AS max_views,
                    MAX(mis.last_viewed_at) AS max_last_viewed,
                    MIN(mp.file) AS file_path
                FROM metadata_items mi
                LEFT JOIN metadata_items alb ON alb.id = mi.parent_id
                LEFT JOIN metadata_items art ON art.id = alb.parent_id
                LEFT JOIN media_items md ON md.metadata_item_id = mi.id
                LEFT JOIN media_parts mp ON mp.media_item_id = md.id
                JOIN metadata_item_settings mis ON mis.guid = mi.guid
                WHERE mi.metadata_type = 10
                  AND (COALESCE(mis.rating, 0.0) > 0.0 OR COALESCE(mis.view_count, 0) > 0)
                GROUP BY mi.id;
                """
            ).fetchall()

            items: List[Dict[str, Any]] = []
            rated_found = 0
            for r in rows:
                stars = _plex_rating_to_stars(r["max_raw_rating"])
                view_cnt = max(0, int(r["max_views"] or 0))
                if stars <= 0.0 and view_cnt <= 0:
                    continue
                if stars > 0.0:
                    rated_found += 1
                file_path = str(r["file_path"] or "").strip()
                raw_key = str(r["plex_key"] or r["item_id"] or "").strip()
                plex_key = f"{r['item_id']}:{raw_key}:{file_path}"
                items.append(
                    {
                        "plex_key": plex_key,
                        "file_path": file_path,
                        "artist": str(r["artist_title"] or "").strip(),
                        "album": str(r["album_title"] or "").strip(),
                        "track_title": str(r["track_title"] or "").strip(),
                        "user_rating": stars,
                        "view_count": view_cnt,
                        "last_viewed_at": _normalize_plex_timestamp(r["max_last_viewed"]),
                    }
                )

            if progress_cb:
                progress_cb(total_scanned, rated_found)

            return {
                "items": items,
                "tracks_scanned": total_scanned,
                "rated_tracks_found": rated_found,
            }
        finally:
            conn.close()
            if tmp_dir is not None:
                tmp_dir.cleanup()

    @staticmethod
    def _score_plex_candidate(
        local_path_info: Dict[str, str],
        local_artist: str,
        local_album: str,
        local_title: str,
        cand_file: str,
        cand_artist: str,
        cand_album: str,
        cand_title: str,
    ) -> int:
        c_info = normalize_plex_path(cand_file)
        if local_path_info["canonical"] and c_info["canonical"] == local_path_info["canonical"]:
            return 100
        if local_path_info["drive_equiv"] and c_info["drive_equiv"] == local_path_info["drive_equiv"]:
            return 95
        if local_path_info["tail2"] and c_info["tail2"] == local_path_info["tail2"]:
            return 80

        loc_art_norm = normalize_lastfm_text(local_artist.split(";", 1)[0], strip_editions=False)
        cand_art_norm = normalize_lastfm_text(cand_artist.split(";", 1)[0], strip_editions=False)
        loc_title_norm = normalize_lastfm_text(local_title, strip_editions=True)
        cand_title_norm = normalize_lastfm_text(cand_title, strip_editions=True)
        loc_album_norm = normalize_lastfm_text(local_album, strip_editions=True)
        cand_album_norm = normalize_lastfm_text(cand_album, strip_editions=True)

        same_artist = bool(
            loc_art_norm
            and cand_art_norm
            and (loc_art_norm == cand_art_norm or loc_art_norm in cand_art_norm or cand_art_norm in loc_art_norm)
        )
        same_title = bool(loc_title_norm and cand_title_norm and loc_title_norm == cand_title_norm)
        same_album = bool(loc_album_norm and cand_album_norm and loc_album_norm == cand_album_norm)

        if local_path_info["filename"] and c_info["filename"] == local_path_info["filename"]:
            if same_artist or not loc_art_norm or not cand_art_norm:
                return 70
            return 30

        if same_artist and same_album and same_title:
            return 60
        if same_artist and same_title:
            return 45
        return 0

    def _find_rating_key_in_sqlite(self, track_info: Dict[str, Any]) -> Optional[Tuple[str, str]]:
        """Busca el metadata_items.id (ratingKey) en com.plexapp.plugins.library.db read-only."""
        db_path = self.get_db_path()
        if not db_path:
            return None
        p_info = normalize_plex_path(track_info.get("file_path") or "")
        filename = p_info.get("filename") or ""
        title = str(track_info.get("title") or "").strip()
        if not filename and not title:
            return None

        conn, tmp_dir = _open_plex_sqlite_readonly(db_path)
        try:
            candidates: List[sqlite3.Row] = []
            if filename:
                candidates = conn.execute(
                    """
                    SELECT
                        mi.id AS item_id,
                        COALESCE(mi.guid, CAST(mi.id AS TEXT)) AS guid,
                        COALESCE(mi.title, '') AS track_title,
                        COALESCE(alb.title, '') AS album_title,
                        COALESCE(art.title, '') AS artist_title,
                        COALESCE(mp.file, '') AS file_path
                    FROM media_parts mp
                    JOIN media_items md ON md.id = mp.media_item_id
                    JOIN metadata_items mi ON mi.id = md.metadata_item_id
                    LEFT JOIN metadata_items alb ON alb.id = mi.parent_id
                    LEFT JOIN metadata_items art ON art.id = alb.parent_id
                    WHERE mi.metadata_type = 10
                      AND LOWER(mp.file) LIKE ?
                    LIMIT 25;
                    """,
                    (f"%{filename}",),
                ).fetchall()
            if not candidates and title:
                candidates = conn.execute(
                    """
                    SELECT
                        mi.id AS item_id,
                        COALESCE(mi.guid, CAST(mi.id AS TEXT)) AS guid,
                        COALESCE(mi.title, '') AS track_title,
                        COALESCE(alb.title, '') AS album_title,
                        COALESCE(art.title, '') AS artist_title,
                        COALESCE(mp.file, '') AS file_path
                    FROM metadata_items mi
                    LEFT JOIN metadata_items alb ON alb.id = mi.parent_id
                    LEFT JOIN metadata_items art ON art.id = alb.parent_id
                    LEFT JOIN media_items md ON md.metadata_item_id = mi.id
                    LEFT JOIN media_parts mp ON mp.media_item_id = md.id
                    WHERE mi.metadata_type = 10
                      AND LOWER(mi.title) = LOWER(?)
                    LIMIT 25;
                    """,
                    (title,),
                ).fetchall()

            best_score = 0
            best_res: Optional[Tuple[str, str]] = None
            for row in candidates:
                score = self._score_plex_candidate(
                    p_info,
                    str(track_info.get("artist") or ""),
                    str(track_info.get("album") or ""),
                    title,
                    str(row["file_path"] or ""),
                    str(row["artist_title"] or ""),
                    str(row["album_title"] or ""),
                    str(row["track_title"] or ""),
                )
                if score > best_score:
                    best_score = score
                    item_id = str(row["item_id"])
                    guid = str(row["guid"] or item_id)
                    fpath = str(row["file_path"] or "")
                    best_res = (item_id, f"{item_id}:{guid}:{fpath}")
            return best_res if best_score >= 45 else None
        except Exception as exc:
            logger.debug("Lookup SQLite de ratingKey omitido: %s", exc)
            return None
        finally:
            conn.close()
            if tmp_dir is not None:
                tmp_dir.cleanup()

    async def _plex_http_json_once(
        self,
        client: httpx.AsyncClient,
        server_url: str,
        token: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        base = server_url.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            base = f"http://{base}"
        url = f"{base}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        resp = await client.get(
            url,
            headers={"X-Plex-Token": token.strip(), "Accept": "application/json"},
        )
        if resp.status_code == 401:
            raise ValueError("Token X-Plex-Token inválido o no autorizado (HTTP 401).")
        if resp.status_code == 404:
            raise ValueError(f"Endpoint de Plex no encontrado ({path}, HTTP 404).")
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else {}

    async def _find_rating_key_in_api(
        self,
        client: httpx.AsyncClient,
        server_url: str,
        token: str,
        track_info: Dict[str, Any],
    ) -> Optional[Tuple[str, str]]:
        """Busca el ratingKey de una pista en las bibliotecas musicales vía API HTTP de Plex."""
        now_mono = time.monotonic()
        music_sections: List[str] = []
        if (
            self._music_sections_cache is not None
            and self._music_sections_cache[0] == server_url
            and (now_mono - self._music_sections_cache[1]) < 300.0
        ):
            music_sections = list(self._music_sections_cache[2])
        else:
            sec_data = await self._plex_http_json_once(client, server_url, token, "/library/sections")
            mc = sec_data.get("MediaContainer") or {}
            raw_dirs = mc.get("Directory") or []
            if isinstance(raw_dirs, dict):
                raw_dirs = [raw_dirs]
            music_sections = [
                str(d.get("key") or "").strip()
                for d in raw_dirs
                if isinstance(d, dict) and str(d.get("type") or "").lower() == "artist" and d.get("key")
            ]
            if music_sections:
                self._music_sections_cache = (server_url, now_mono, list(music_sections))
        if not music_sections:
            return None

        p_info = normalize_plex_path(track_info.get("file_path") or "")
        local_title = str(track_info.get("title") or "").strip()
        local_artist = str(track_info.get("artist") or "").strip()
        local_album = str(track_info.get("album") or "").strip()
        lead_artist = local_artist.split(";", 1)[0].strip()

        best_score = 0
        best_res: Optional[Tuple[str, str]] = None

        search_queries: List[Dict[str, Any]] = []
        if local_title:
            search_queries.append({"type": 10, "title": local_title, "X-Plex-Container-Start": 0, "X-Plex-Container-Size": 50})
        if lead_artist:
            search_queries.append({"type": 10, "artist.title": lead_artist, "X-Plex-Container-Start": 0, "X-Plex-Container-Size": 250})

        for sec_key in music_sections:
            for q_params in search_queries:
                page_data = await self._plex_http_json_once(
                    client,
                    server_url,
                    token,
                    f"/library/sections/{sec_key}/all",
                    params=q_params,
                )
                raw_meta = (page_data.get("MediaContainer") or {}).get("Metadata") or []
                if isinstance(raw_meta, dict):
                    raw_meta = [raw_meta]
                for tr in raw_meta:
                    if not isinstance(tr, dict):
                        continue
                    rk = str(tr.get("ratingKey") or "").strip()
                    if not rk.isdigit():
                        continue
                    cand_file = _extract_plex_file_path(tr)
                    cand_artist = str(tr.get("grandparentTitle") or tr.get("originalTitle") or "").strip()
                    cand_album = str(tr.get("parentTitle") or "").strip()
                    cand_title = str(tr.get("title") or "").strip()
                    score = self._score_plex_candidate(
                        p_info,
                        local_artist,
                        local_album,
                        local_title,
                        cand_file,
                        cand_artist,
                        cand_album,
                        cand_title,
                    )
                    if score > best_score:
                        best_score = score
                        canonical_key = f"{sec_key}:{rk}:{cand_file}" if cand_file else f"{sec_key}:{rk}"
                        best_res = (rk, canonical_key)
                if best_score >= 95:
                    return best_res
        return best_res if best_score >= 45 else None

    async def set_track_rating(self, track_id: int, stars: float) -> Dict[str, Any]:
        """
        Actualiza la valoración (0.0..5.0★) en SQLite local y la sincroniza en vivo
        con Plex Media Server mediante `PUT /:/rate`.
        """
        track_info = await asyncio.to_thread(get_track_plex_info, track_id)
        if not track_info:
            raise KeyError(f"Pista con ID {track_id} no encontrada.")

        clean_stars = round(max(0.0, min(5.0, float(stars))), 1)
        plex_rating_val = _stars_to_plex_rating(clean_stars)

        rating_key: Optional[str] = None
        resolved_plex_key: Optional[str] = None
        for entry in track_info.get("plex_entries") or []:
            rk = _extract_rating_key_from_plex_key(str(entry.get("plex_key") or ""))
            if rk:
                rating_key = rk
                resolved_plex_key = str(entry.get("plex_key") or "")
                break

        server_url = self.get_server_url()
        token = self.get_token()
        plex_synced = False
        sync_note = ""

        if server_url and token:
            try:
                if not rating_key and self.get_db_path():
                    sqlite_match = await asyncio.to_thread(self._find_rating_key_in_sqlite, track_info)
                    if sqlite_match:
                        rating_key, resolved_plex_key = sqlite_match

                async with httpx.AsyncClient(
                    headers={"User-Agent": MUSICBRAINZ_USER_AGENT, "Accept": "application/json"},
                    timeout=httpx.Timeout(connect=3.0, read=6.0, write=6.0, pool=3.0),
                ) as client:
                    if not rating_key:
                        api_match = await self._find_rating_key_in_api(client, server_url, token, track_info)
                        if api_match:
                            rating_key, resolved_plex_key = api_match

                    if rating_key:
                        base = server_url.strip().rstrip("/")
                        if not base.startswith(("http://", "https://")):
                            base = f"http://{base}"
                        resp = await client.put(
                            f"{base}/:/rate",
                            params={
                                "key": str(rating_key),
                                "identifier": "com.plexapp.plugins.library",
                                "rating": int(plex_rating_val),
                            },
                            headers={"X-Plex-Token": token.strip(), "Accept": "application/json"},
                        )
                        if resp.status_code == 401:
                            raise ValueError("Token X-Plex-Token inválido o no autorizado (HTTP 401).")
                        resp.raise_for_status()
                        plex_synced = True
                        sync_note = (
                            f"Valoración eliminada en Plex (0★)."
                            if clean_stars <= 0.0
                            else f"Sincronizada con Plex ({clean_stars:.1f}★)."
                        )
                    else:
                        sync_note = "Guardada en local; no se localizó la pista en Plex."
            except Exception as exc:
                logger.warning("No se pudo enviar PUT /:/rate a Plex para track %s: %s", track_id, exc)
                sync_note = f"Guardada en local; error al sincronizar con Plex ({exc})."
        else:
            sync_note = "Guardada en local (configura URL y X-Plex-Token de Plex para enviar estrellas)."

        await asyncio.to_thread(
            update_track_user_rating,
            track_id,
            clean_stars,
            resolved_plex_key,
            track_info.get("file_path") or "",
            track_info.get("artist") or "",
            track_info.get("album") or "",
            track_info.get("title") or "",
        )

        traza_synced = False
        try:
            from services.traza_sync_service import traza_sync_service

            if traza_sync_service.is_configured():
                traza_tid = await asyncio.to_thread(get_local_track_traza_id, track_id)
                tz_res = await traza_sync_service.push_rating(
                    stars=clean_stars,
                    traza_track_id=traza_tid,
                    plex_rating_key=rating_key,
                    file_path=str(track_info.get("file_path") or ""),
                    artist_name=str(track_info.get("artist") or ""),
                    track_title=str(track_info.get("title") or ""),
                    album_title=str(track_info.get("album") or ""),
                    propagate_to_plex=(not plex_synced),
                )
                traza_synced = int(tz_res.get("updated") or 0) > 0
                if not plex_synced and traza_synced:
                    results = tz_res.get("results") or []
                    if results and results[0].get("syncedToPlex"):
                        plex_synced = True
                        sync_note = "Valoración sincronizada vía Traza → Plex."
        except Exception as tz_exc:
            logger.warning("No se pudo propagar valoración a Traza (track_id=%s): %s", track_id, tz_exc)

        return {
            "track_id": int(track_id),
            "user_rating": clean_stars,
            "plex_synced": plex_synced,
            "traza_synced": traza_synced,
            "plex_rating_key": rating_key,
            "message": sync_note,
        }


class PlexSyncOrchestrator:
    """Orquestador en segundo plano para importar valoraciones de Plex y cruzarlas con SQLite."""

    def __init__(self, service: PlexRatingService) -> None:
        self.service = service
        self._lock = threading.RLock()
        self.state: str = "IDLE"  # IDLE, RUNNING, COMPLETED, STOPPED, ERROR
        self.source_mode: str = "api"
        self.phase: str = "idle"  # idle, fetching, matching, saving, relinking, completed
        self.tracks_scanned: int = 0
        self.rated_tracks_found: int = 0
        self.tracks_matched: int = 0
        self.matched_by_path: int = 0
        self.matched_by_metadata: int = 0
        self.last_error: Optional[str] = None

        self._active_elapsed_accum: float = 0.0
        self._active_tick_start: Optional[float] = None
        self._stop_requested: bool = False
        self._worker_thread: Optional[threading.Thread] = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self.state == "RUNNING"

    def _current_elapsed_unlocked(self) -> float:
        if self.state == "RUNNING" and self._active_tick_start is not None:
            return round(self._active_elapsed_accum + max(0.0, time.perf_counter() - self._active_tick_start), 1)
        return round(self._active_elapsed_accum, 1)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            snapshot = {
                "state": self.state,
                "source_mode": self.service.get_source_mode(),
                "phase": self.phase,
                "tracks_scanned": self.tracks_scanned,
                "rated_tracks_found": self.rated_tracks_found,
                "tracks_matched": self.tracks_matched,
                "matched_by_path": self.matched_by_path,
                "matched_by_metadata": self.matched_by_metadata,
                "elapsed_seconds": self._current_elapsed_unlocked(),
                "last_error": self.last_error,
            }
        mode = str(snapshot["source_mode"])
        snapshot["is_configured"] = self.service.is_configured(mode)
        snapshot["server_url"] = self.service.get_server_url()
        snapshot["has_token"] = bool(self.service.get_token())
        snapshot["db_path"] = self.service.get_db_path()
        snapshot["summary"] = get_plex_summary()
        return snapshot

    def _validate_and_prepare(self, source_mode: Optional[str] = None) -> str:
        mode = (source_mode or self.service.get_source_mode()).strip().lower()
        mode = "sqlite" if mode == "sqlite" else "api"
        if mode == "sqlite":
            if not self.service.get_db_path():
                raise ValueError("Configura primero la ruta al archivo SQLite de Plex (com.plexapp.plugins.library.db).")
        else:
            if not self.service.get_server_url():
                raise ValueError("Configura primero la URL del servidor Plex.")
            if not self.service.get_token():
                raise ValueError("Configura primero el X-Plex-Token de Plex.")

        self.state = "RUNNING"
        self.source_mode = mode
        self.phase = "fetching"
        self.tracks_scanned = 0
        self.rated_tracks_found = 0
        self.tracks_matched = 0
        self.matched_by_path = 0
        self.matched_by_metadata = 0
        self.last_error = None
        self._active_elapsed_accum = 0.0
        self._active_tick_start = time.perf_counter()
        self._stop_requested = False
        return mode

    def start_sync(self, source_mode: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if self.state == "RUNNING":
                raise RuntimeError("Ya hay una sincronización de Plex en curso.")
            mode = self._validate_and_prepare(source_mode)

        self._worker_thread = threading.Thread(
            target=self._run_worker_loop,
            args=(mode,),
            daemon=True,
            name="PlexSyncWorkerThread",
        )
        self._worker_thread.start()
        return self.get_status()

    def run_sync_blocking(self, source_mode: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if self.state == "RUNNING":
                return self.get_status()
            mode = self._validate_and_prepare(source_mode)
        self._run_worker_loop(mode)
        return self.get_status()

    def stop_sync(self) -> Dict[str, Any]:
        with self._lock:
            self._stop_requested = True
            if self.state == "RUNNING":
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "STOPPED"
                self.phase = "idle"
        return self.get_status()

    def relink_only(self) -> Dict[str, Any]:
        with self._lock:
            if self.state == "RUNNING":
                raise RuntimeError("Espera a que finalice la sincronización activa de Plex antes de re-vincular.")
            self.phase = "relinking"
        res = recalculate_and_relink_plex_stats(relink_orphans=True)
        with self._lock:
            self.tracks_matched = int(res.get("matched_plex_items") or 0)
            self.matched_by_path = int(res.get("matched_by_path") or 0)
            self.matched_by_metadata = int(res.get("matched_by_metadata") or 0)
            if self.state != "ERROR":
                self.phase = "completed"
        return self.get_status()

    def _run_worker_loop(self, mode: str) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._async_sync_pipeline(mode))
        finally:
            try:
                loop.run_until_complete(self.service.close_client())
            except Exception:
                pass
            loop.close()

    async def _async_sync_pipeline(self, mode: str) -> None:
        try:
            def _on_progress(scanned: int, rated: int) -> None:
                with self._lock:
                    self.tracks_scanned = scanned
                    self.rated_tracks_found = rated

            if mode == "sqlite":
                fetch_res = await asyncio.to_thread(
                    self.service.fetch_ratings_from_sqlite,
                    None,
                    _on_progress,
                )
            else:
                fetch_res = await self.service.fetch_ratings_from_api(
                    progress_cb=_on_progress,
                    stop_check=lambda: self._stop_requested,
                )

            if self._stop_requested:
                with self._lock:
                    if self._active_tick_start is not None:
                        self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                        self._active_tick_start = None
                    self.state = "STOPPED"
                    self.phase = "idle"
                return

            items = fetch_res.get("items") or []
            with self._lock:
                self.tracks_scanned = int(fetch_res.get("tracks_scanned") or 0)
                self.rated_tracks_found = int(fetch_res.get("rated_tracks_found") or 0)
                self.phase = "matching"

            matcher_index = await asyncio.to_thread(build_local_plex_matcher_index)
            matched_total = 0
            by_path = 0
            by_meta = 0
            for it in items:
                tid, method = match_plex_track_in_index(
                    str(it.get("file_path") or ""),
                    str(it.get("artist") or ""),
                    str(it.get("album") or ""),
                    str(it.get("track_title") or ""),
                    matcher_index,
                )
                it["track_id"] = tid
                it["match_method"] = method
                if tid is not None:
                    matched_total += 1
                    if method.startswith("path"):
                        by_path += 1
                    elif method.startswith("metadata"):
                        by_meta += 1

            with self._lock:
                self.tracks_matched = matched_total
                self.matched_by_path = by_path
                self.matched_by_metadata = by_meta
                self.phase = "saving"

            await asyncio.to_thread(replace_plex_ratings_snapshot, items)
            set_app_setting("plex_last_sync_at", datetime.now(timezone.utc).isoformat())

            with self._lock:
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "COMPLETED"
                self.phase = "completed"

        except Exception as exc:
            logger.exception("Error durante sincronización Plex: %s", exc)
            with self._lock:
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "ERROR"
                self.phase = "idle"
                self.last_error = str(exc)


plex_rating_service = PlexRatingService()
plex_sync_orchestrator = PlexSyncOrchestrator(plex_rating_service)
