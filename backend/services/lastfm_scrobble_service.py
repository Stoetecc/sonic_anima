"""Servicio de sincronización e ingesta del historial de Last.fm (Scrobbles).

Implementa la tarea TASK-016 (actualizado TASK-039 sin Loved Tracks):
- Cliente HTTP Keep-Alive asíncrono para Last.fm API v2 (user.getRecentTracks).
- Sincronización incremental (from=last_uts+1) y completa con pausa, reanudación, parada y ETA en vivo.
- Matching tolerante de 3 niveles contra el catálogo local de SQLite con re-vinculación de huérfanos.
- Recálculo atómico de user_play_count y last_played_at en la tabla tracks.
"""

from __future__ import annotations

import asyncio
import calendar
from datetime import datetime, timezone
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import urllib.parse

import httpx

from config import LASTFM_API_KEY, LASTFM_RATE_LIMIT_SEC, MUSICBRAINZ_USER_AGENT
from services.http_loop_utils import LoopSafeAsyncClientPool, LoopSafeAsyncRateLimiter

_LFM_KEY_REDACT_RE = re.compile(r"(api_key=)[^&\s'\"]+", re.IGNORECASE)


def _redact_api_key(text: Any) -> str:
    return _LFM_KEY_REDACT_RE.sub(r"\1***", str(text or ""))
from database import (
    build_local_plex_matcher_index,
    build_local_tracks_matcher_index,
    get_app_setting,
    get_lastfm_max_scrobble_epoch,
    get_lastfm_summary,
    get_traza_track_id_map,
    match_plex_track_in_index,
    match_track_in_index,
    recalculate_and_relink_lastfm_stats,
    reconcile_lastfm_scrobbles_window,
    save_lastfm_scrobbles_batch,
    save_traza_resolved_track_ids,
    set_app_setting,
)
from services.external_enrichment import AsyncRateLimiter
from services.traza_sync_service import traza_sync_service

logger = logging.getLogger("sonic_anima.lastfm_sync")

LASTFM_API_BASE = "https://ws.audioscrobbler.com/2.0/"
_TRANSIENT_LFM_ERRORS = {8, 11, 16, 29}
_FATAL_LFM_ERRORS = {
    6: "Usuario de Last.fm no encontrado.",
    10: "API Key de Last.fm inválida.",
    17: "El perfil de Last.fm es privado o requiere autenticación para leer escuchas recientes.",
    26: "API Key de Last.fm suspendida.",
}


def _epoch_to_iso(uts: int) -> str:
    return datetime.fromtimestamp(int(uts), tz=timezone.utc).isoformat()


def _subtract_calendar_months(dt: datetime, months: int) -> datetime:
    """Resta exactamente N meses de calendario ajustando el día al fin de mes si procede."""
    clamped_months = max(1, min(120, int(months)))
    total_months = (dt.year * 12 + (dt.month - 1)) - clamped_months
    target_year, target_month_zero = divmod(total_months, 12)
    target_month = target_month_zero + 1
    last_day = calendar.monthrange(target_year, target_month)[1]
    target_day = min(dt.day, last_day)
    return dt.replace(year=target_year, month=target_month, day=target_day)


def _extract_lfm_name(val: Any) -> str:
    if isinstance(val, dict):
        return str(val.get("name") or val.get("#text") or "").strip()
    return str(val or "").strip()


class LastFmScrobbleService:
    """Cliente asíncrono paginado para la API de usuario de Last.fm."""

    def __init__(self) -> None:
        self.rate_limiter = LoopSafeAsyncRateLimiter(LASTFM_RATE_LIMIT_SEC)
        self._client_pool = LoopSafeAsyncClientPool(
            lambda: httpx.AsyncClient(
                headers={"User-Agent": MUSICBRAINZ_USER_AGENT},
                timeout=18.0,
                limits=httpx.Limits(max_keepalive_connections=6, max_connections=10),
            )
        )

    def get_api_key(self) -> str:
        from_db = get_app_setting("lastfm_api_key")
        if from_db and from_db.strip():
            return from_db.strip()
        return LASTFM_API_KEY.strip()

    def get_username(self) -> str:
        from_db = get_app_setting("lastfm_username")
        return from_db.strip() if from_db else ""

    def is_scrobble_source_configured(self) -> bool:
        if traza_sync_service.is_configured():
            return True
        return bool(self.get_api_key()) and bool(self.get_username())

    async def get_http_client(self) -> httpx.AsyncClient:
        return await self._client_pool.get_client()

    async def close_client(self) -> None:
        await self._client_pool.close_current_loop_client()

    async def _request_lastfm(self, params: Dict[str, Any]) -> Dict[str, Any]:
        api_key = self.get_api_key()
        if not api_key:
            raise ValueError("No hay API Key de Last.fm configurada.")

        full_params = {k: str(v) for k, v in params.items() if v is not None}
        full_params["api_key"] = api_key
        full_params["format"] = "json"
        url = f"{LASTFM_API_BASE}?{urllib.parse.urlencode(full_params)}"

        last_exc: Optional[Exception] = None
        for attempt in range(4):
            await self.rate_limiter.acquire()
            try:
                client = await self.get_http_client()
                resp = await client.get(url)
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait_sec = 1.5 * (attempt + 1)
                    logger.warning("Last.fm HTTP %s. Reintentando en %.1fs...", resp.status_code, wait_sec)
                    await asyncio.sleep(wait_sec)
                    continue

                data = resp.json()
                if isinstance(data, dict) and data.get("error"):
                    err_code = int(data.get("error") or 0)
                    err_msg = str(data.get("message") or "Error desconocido en Last.fm")
                    if err_code in _FATAL_LFM_ERRORS:
                        raise ValueError(f"{_FATAL_LFM_ERRORS[err_code]} ({err_msg})")
                    if err_code in _TRANSIENT_LFM_ERRORS and attempt < 3:
                        wait_sec = 2.0 * (attempt + 1)
                        logger.warning("Last.fm error transitorio %s (%s). Reintentando en %.1fs...", err_code, err_msg, wait_sec)
                        await asyncio.sleep(wait_sec)
                        continue
                    raise RuntimeError(f"Error API Last.fm [{err_code}]: {err_msg}")

                resp.raise_for_status()
                return data
            except (ValueError, RuntimeError):
                raise
            except httpx.HTTPError as err:
                safe_err = _redact_api_key(err)
                last_exc = RuntimeError(safe_err)
                if attempt == 3:
                    raise RuntimeError(f"Error de red consultando Last.fm: {safe_err}") from err
                await asyncio.sleep(1.5 * (attempt + 1))
            except Exception as exc:
                safe_err = _redact_api_key(exc)
                last_exc = RuntimeError(safe_err)
                if attempt == 3:
                    raise RuntimeError(safe_err) from exc
                await asyncio.sleep(1.5 * (attempt + 1))

        raise RuntimeError(f"No se pudo completar la consulta a Last.fm: {_redact_api_key(last_exc)}")

    async def fetch_recent_tracks_page(
        self,
        username: str,
        page: int = 1,
        limit: int = 200,
        from_uts: Optional[int] = None,
        to_uts: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Obtiene una página de scrobbles históricos del usuario."""
        params: Dict[str, Any] = {
            "method": "user.getrecenttracks",
            "user": username,
            "page": page,
            "limit": limit,
        }
        if from_uts is not None and from_uts > 0:
            params["from"] = int(from_uts)
        if to_uts is not None and to_uts > 0:
            params["to"] = int(to_uts)

        data = await self._request_lastfm(params)
        root = data.get("recenttracks") or {}
        attr = root.get("@attr") or {}
        raw_tracks = root.get("track") or []
        if isinstance(raw_tracks, dict):
            raw_tracks = [raw_tracks]

        scrobbles: List[Dict[str, Any]] = []

        for tr in raw_tracks:
            if not isinstance(tr, dict):
                continue
            tr_attr = tr.get("@attr") or {}
            if isinstance(tr_attr, dict) and str(tr_attr.get("nowplaying") or "").lower() == "true":
                continue

            date_obj = tr.get("date") if isinstance(tr.get("date"), dict) else {}
            try:
                uts = int(date_obj.get("uts") or 0)
            except (TypeError, ValueError):
                uts = 0
            if uts <= 0:
                continue

            artist = _extract_lfm_name(tr.get("artist"))
            title = str(tr.get("name") or "").strip()
            album = _extract_lfm_name(tr.get("album"))
            if not artist or not title:
                continue

            iso_ts = _epoch_to_iso(uts)
            scrobbles.append(
                {
                    "artist": artist,
                    "track_title": title,
                    "album": album,
                    "timestamp_epoch": uts,
                    "timestamp_iso": iso_ts,
                }
            )

        return {
            "page": int(attr.get("page") or page),
            "total_pages": max(0, int(attr.get("totalPages") or (1 if scrobbles else 0))),
            "total_items": max(0, int(attr.get("total") or len(scrobbles))),
            "scrobbles": scrobbles,
        }


class LastFmSyncOrchestrator:
    """Orquestador en segundo plano para sincronizar scrobbles y vinculación local."""

    def __init__(self, service: LastFmScrobbleService) -> None:
        self.service = service
        self._lock = threading.RLock()
        self.state: str = "IDLE"  # IDLE, RUNNING, PAUSED, COMPLETED, STOPPED, ERROR
        self.mode: str = "INCREMENTAL"
        self.window_months: Optional[int] = None
        self.phase: str = "idle"  # idle, recent_tracks, relinking, completed
        self.current_page: int = 0
        self.total_pages: int = 0
        self.scrobbles_fetched: int = 0
        self.scrobbles_inserted: int = 0
        self.scrobbles_matched: int = 0
        self.scrobbles_removed: int = 0
        self.items_per_sec: float = 0.0
        self.eta_seconds: Optional[float] = None
        self.last_error: Optional[str] = None

        self._active_elapsed_accum: float = 0.0
        self._active_tick_start: Optional[float] = None
        self._avg_page_sec: float = 0.0
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._stop_requested: bool = False
        self._worker_thread: Optional[threading.Thread] = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self.state in ("RUNNING", "PAUSED")

    def _current_elapsed_unlocked(self) -> float:
        if self.state == "RUNNING" and self._active_tick_start is not None:
            return round(self._active_elapsed_accum + max(0.0, time.perf_counter() - self._active_tick_start), 1)
        return round(self._active_elapsed_accum, 1)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            snapshot = {
                "state": self.state,
                "mode": self.mode,
                "window_months": self.window_months,
                "phase": self.phase,
                "current_page": self.current_page,
                "total_pages": self.total_pages,
                "scrobbles_fetched": self.scrobbles_fetched,
                "scrobbles_inserted": self.scrobbles_inserted,
                "scrobbles_matched": self.scrobbles_matched,
                "scrobbles_removed": self.scrobbles_removed,
                "items_per_sec": round(self.items_per_sec, 1),
                "elapsed_seconds": self._current_elapsed_unlocked(),
                "eta_seconds": round(self.eta_seconds, 1) if self.eta_seconds is not None else None,
                "last_error": self.last_error,
            }
        api_key = self.service.get_api_key()
        username = self.service.get_username()
        summary = get_lastfm_summary()
        traza_enabled = traza_sync_service.is_configured()
        traza_url = traza_sync_service.get_api_url() if traza_enabled else ""
        snapshot.update({
            "has_api_key": bool(api_key),
            "username": username,
            "traza_enabled": traza_enabled,
            "traza_url": traza_url,
            "summary": summary,
        })
        return snapshot

    def _validate_and_prepare(self, mode: str, months: Optional[int] = None) -> Tuple[str, str]:
        api_key = self.service.get_api_key()
        username = self.service.get_username()
        if not traza_sync_service.is_configured():
            if not api_key:
                raise ValueError("Configura Traza o tu API Key de Last.fm.")
            if not username:
                raise ValueError("Configura Traza o tu nombre de usuario de Last.fm.")

        mode_upper = str(mode or "INCREMENTAL").upper()
        self.state = "RUNNING"
        if mode_upper == "RECENT":
            self.mode = "RECENT"
            self.window_months = max(1, min(120, int(months if months is not None else 4)))
        elif mode_upper == "FULL":
            self.mode = "FULL"
            self.window_months = None
        else:
            self.mode = "INCREMENTAL"
            self.window_months = None
        self.phase = "recent_tracks"
        self.current_page = 0
        self.total_pages = 0
        self.scrobbles_fetched = 0
        self.scrobbles_inserted = 0
        self.scrobbles_matched = 0
        self.scrobbles_removed = 0
        self.items_per_sec = 0.0
        self.eta_seconds = None
        self.last_error = None
        self._active_elapsed_accum = 0.0
        self._active_tick_start = time.perf_counter()
        self._avg_page_sec = 0.0
        self._stop_requested = False
        self._pause_event.set()
        return api_key, username

    def start_sync(
        self,
        mode: str = "INCREMENTAL",
        relink_existing: bool = True,
        months: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Lanza la sincronización asíncrona en un hilo dedicado."""
        with self._lock:
            if self.state == "RUNNING":
                raise RuntimeError("Ya hay una sincronización de Last.fm en curso.")
            if self.state == "PAUSED":
                return self.resume_sync()
            _, username = self._validate_and_prepare(mode, months)
            chosen_mode = self.mode
            chosen_months = self.window_months

        self._worker_thread = threading.Thread(
            target=self._run_worker_loop,
            args=(username, chosen_mode, bool(relink_existing), chosen_months),
            daemon=True,
            name="LastFmSyncWorkerThread",
        )
        self._worker_thread.start()
        return self.get_status()

    def run_sync_blocking(
        self,
        mode: str = "INCREMENTAL",
        relink_existing: bool = True,
        months: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Ejecuta la sincronización de forma síncrona (para el Pipeline Unificado)."""
        with self._lock:
            if self.state == "RUNNING":
                return self.get_status()
            _, username = self._validate_and_prepare(mode, months)
            chosen_mode = self.mode
            chosen_months = self.window_months
        self._run_worker_loop(username, chosen_mode, bool(relink_existing), chosen_months)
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
        return self.get_status()

    def relink_only(self) -> Dict[str, Any]:
        """Re-vincula instantáneamente scrobbles huérfanos contra el catálogo local."""
        with self._lock:
            if self.state == "RUNNING":
                raise RuntimeError("Espera a que finalice la sincronización activa antes de re-vincular.")
            self.phase = "relinking"
        recalculate_and_relink_lastfm_stats(relink_orphans=True)
        with self._lock:
            if self.state not in ("PAUSED", "ERROR"):
                self.phase = "completed"
        return self.get_status()

    def _run_worker_loop(
        self,
        username: str,
        mode: str,
        relink_existing: bool,
        window_months: Optional[int] = None,
    ) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(
                self._async_sync_pipeline(username, mode, relink_existing, window_months)
            )
        finally:
            try:
                loop.run_until_complete(self.service.close_client())
            except Exception:
                pass
            try:
                loop.run_until_complete(traza_sync_service.close_client())
            except Exception:
                pass
            loop.close()

    def _record_page_timing(self, page_sec: float, remaining_pages: int) -> None:
        if page_sec <= 0:
            return
        alpha = 0.25
        self._avg_page_sec = page_sec if self._avg_page_sec <= 0 else (alpha * page_sec + (1.0 - alpha) * self._avg_page_sec)
        self.eta_seconds = max(0.0, remaining_pages * self._avg_page_sec)
        elapsed = max(0.2, self._current_elapsed_unlocked())
        self.items_per_sec = self.scrobbles_fetched / elapsed

    def _match_scrobbles(self, items: List[Dict[str, Any]], matcher_index: Dict[str, Any]) -> None:
        for item in items:
            item["track_id"] = match_track_in_index(
                item.get("artist", ""),
                item.get("track_title", ""),
                matcher_index,
            )

    async def _async_sync_pipeline(
        self,
        username: str,
        mode: str,
        relink_existing: bool,
        window_months: Optional[int] = None,
    ) -> None:
        if traza_sync_service.is_configured():
            await self._async_sync_via_traza(mode, relink_existing, window_months)
            return

        any_db_writes = False
        try:
            matcher_index = await asyncio.to_thread(build_local_tracks_matcher_index)

            # 1. Descargar Historial de Scrobbles (user.getRecentTracks)
            if not self._stop_requested:
                from_uts: Optional[int] = None
                to_uts: Optional[int] = None
                if mode == "INCREMENTAL":
                    max_uts = await asyncio.to_thread(get_lastfm_max_scrobble_epoch)
                    if max_uts > 0:
                        from_uts = max_uts + 1
                elif mode == "RECENT":
                    now_utc = datetime.now(timezone.utc)
                    eff_months = max(1, min(120, int(window_months or 4)))
                    from_uts = int(_subtract_calendar_months(now_utc, eff_months).timestamp())
                    to_uts = int(now_utc.timestamp()) + 5
                elif mode == "FULL":
                    to_uts = int(datetime.now(timezone.utc).timestamp()) + 5

                with self._lock:
                    self.phase = "recent_tracks"
                    self.current_page = 0
                    self.total_pages = 0
                    self._avg_page_sec = 0.0
                    self.eta_seconds = None

                scrobble_page = 1
                total_p = 0
                expected_total_items = 0
                completed_all_pages = False
                pending_scrobbles: List[Dict[str, Any]] = []
                fetched_keys: Set[Tuple[int, str, str]] = set()
                collect_keys = mode in ("RECENT", "FULL")

                while not self._stop_requested:
                    self._pause_event.wait()
                    if self._stop_requested:
                        break

                    t0 = time.perf_counter()
                    res = await self.service.fetch_recent_tracks_page(
                        username=username,
                        page=scrobble_page,
                        limit=200,
                        from_uts=from_uts,
                        to_uts=to_uts,
                    )
                    batch_sc = res["scrobbles"]
                    total_p = res["total_pages"]
                    if scrobble_page == 1:
                        expected_total_items = int(res.get("total_items") or 0)

                    if batch_sc:
                        self._match_scrobbles(batch_sc, matcher_index)
                        pending_scrobbles.extend(batch_sc)
                        if collect_keys:
                            for sc in batch_sc:
                                fetched_keys.add(
                                    (
                                        int(sc["timestamp_epoch"]),
                                        str(sc["artist"]).strip(),
                                        str(sc["track_title"]).strip(),
                                    )
                                )

                    if len(pending_scrobbles) >= 1000 or (total_p <= scrobble_page) or not batch_sc:
                        if pending_scrobbles:
                            ins, mat = await asyncio.to_thread(save_lastfm_scrobbles_batch, pending_scrobbles)
                            any_db_writes = True
                            with self._lock:
                                self.scrobbles_inserted += ins
                                self.scrobbles_matched += mat
                            pending_scrobbles.clear()

                    with self._lock:
                        self.scrobbles_fetched += len(batch_sc)
                        self.current_page = scrobble_page
                        self.total_pages = total_p
                        self._record_page_timing(time.perf_counter() - t0, max(0, total_p - scrobble_page))

                    if total_p <= 0 or scrobble_page >= total_p:
                        completed_all_pages = True
                        break
                    if not batch_sc:
                        break
                    scrobble_page += 1

                # Guardar resto pendiente si se detuvo a mitad de lote
                if pending_scrobbles:
                    ins, mat = await asyncio.to_thread(save_lastfm_scrobbles_batch, pending_scrobbles)
                    any_db_writes = True
                    with self._lock:
                        self.scrobbles_inserted += ins
                        self.scrobbles_matched += mat

                # Reconciliar eliminaciones/ediciones dentro de la ventana si el barrido completó sin cortes
                if (
                    collect_keys
                    and not self._stop_requested
                    and completed_all_pages
                    and to_uts is not None
                ):
                    if mode == "FULL":
                        allow_reconcile = (
                            self.scrobbles_fetched > 0
                            and (
                                expected_total_items <= 20
                                or self.scrobbles_fetched >= int(expected_total_items * 0.90)
                            )
                        )
                    else:
                        allow_reconcile = (
                            (expected_total_items == 0 and total_p == 0)
                            or (
                                self.scrobbles_fetched > 0
                                and (
                                    expected_total_items <= 20
                                    or self.scrobbles_fetched >= int(expected_total_items * 0.90)
                                )
                            )
                        )

                    if allow_reconcile:
                        reconcile_from = (from_uts + 1) if from_uts is not None else None
                        reconcile_to = to_uts - 1
                        removed = await asyncio.to_thread(
                            reconcile_lastfm_scrobbles_window,
                            fetched_keys,
                            reconcile_from,
                            reconcile_to,
                        )
                        if removed > 0:
                            any_db_writes = True
                            with self._lock:
                                self.scrobbles_removed = removed

            # 2. Re-vincular huérfanos y recalcular métricas agregadas en tracks
            with self._lock:
                self.phase = "relinking"
                self.eta_seconds = 0.0

            if any_db_writes or relink_existing:
                await asyncio.to_thread(recalculate_and_relink_lastfm_stats, relink_existing)

            if not self._stop_requested:
                set_app_setting("lastfm_last_sync_at", datetime.now(timezone.utc).isoformat())

            with self._lock:
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "STOPPED" if self._stop_requested else "COMPLETED"
                self.phase = "completed" if not self._stop_requested else "idle"
                self.eta_seconds = 0.0

        except Exception as exc:
            logger.exception("Error durante sincronización Last.fm: %s", exc)
            if any_db_writes:
                try:
                    await asyncio.to_thread(recalculate_and_relink_lastfm_stats, False)
                except Exception:
                    pass
            with self._lock:
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "ERROR"
                self.last_error = str(exc)

    async def _async_sync_via_traza(
        self,
        mode: str,
        relink_existing: bool,
        window_months: Optional[int] = None,
    ) -> None:
        any_db_writes = False
        try:
            # 1. Asegurar que Traza haya descargado los últimos scrobbles de Last.fm (con cooldown)
            if not self._stop_requested:
                try:
                    await traza_sync_service.trigger_remote_lastfm_sync(min_freshness_sec=60)
                except Exception as sync_exc:
                    logger.warning("Aviso al refrescar Last.fm en Traza (se continuará con datos existentes): %s", sync_exc)

            matcher_index = await asyncio.to_thread(build_local_tracks_matcher_index)
            plex_matcher = await asyncio.to_thread(build_local_plex_matcher_index)
            traza_id_map = await asyncio.to_thread(get_traza_track_id_map)

            from_uts: Optional[int] = None
            to_uts: Optional[int] = None
            cur_after_id: Optional[int] = None
            collect_keys = mode in ("RECENT", "FULL")

            if mode == "INCREMENTAL":
                raw_cursor = get_app_setting("traza_last_scrobble_id")
                if raw_cursor and str(raw_cursor).isdigit() and int(raw_cursor) > 0:
                    cur_after_id = int(raw_cursor)
                else:
                    max_uts = await asyncio.to_thread(get_lastfm_max_scrobble_epoch)
                    if max_uts > 0:
                        from_uts = max(1, max_uts - (7 * 86400))
            elif mode == "RECENT":
                now_utc = datetime.now(timezone.utc)
                eff_months = max(1, min(120, int(window_months or 4)))
                from_uts = int(_subtract_calendar_months(now_utc, eff_months).timestamp())
                to_uts = int(now_utc.timestamp()) + 5
            elif mode == "FULL":
                to_uts = int(datetime.now(timezone.utc).timestamp()) + 5

            with self._lock:
                self.phase = "recent_tracks"
                self.current_page = 0
                self.total_pages = 0
                self._avg_page_sec = 0.0
                self.eta_seconds = None

            page_num = 0
            completed_all_pages = False
            fetched_keys: Set[Tuple[int, str, str]] = set()
            resolved_traza_links: Dict[int, int] = {}
            max_seen_scrobble_id = cur_after_id or 0

            while not self._stop_requested:
                self._pause_event.wait()
                if self._stop_requested:
                    break

                page_num += 1
                t0 = time.perf_counter()
                res = await traza_sync_service.fetch_scrobbles_page(
                    after_id=cur_after_id,
                    since=from_uts,
                    until=to_uts,
                    limit=1000,
                )
                raw_items = res.get("items") or []
                has_more = bool(res.get("hasMore"))

                batch_to_save: List[Dict[str, Any]] = []
                for item in raw_items:
                    sc_id = int(item.get("scrobbleId") or 0)
                    if sc_id > max_seen_scrobble_id:
                        max_seen_scrobble_id = sc_id
                    uts = int(item.get("startedAt") or 0)
                    tr_obj = item.get("track") or {}
                    artist = str(tr_obj.get("artistName") or "").strip()
                    title = str(tr_obj.get("title") or "").strip()
                    album = str(tr_obj.get("albumTitle") or "").strip()
                    if uts <= 0 or not artist or not title:
                        continue

                    tz_track_id = tr_obj.get("trackId")
                    local_tid = traza_id_map.get(int(tz_track_id)) if tz_track_id is not None else None
                    if local_tid is None and tr_obj.get("plexFilePath"):
                        local_tid, _ = match_plex_track_in_index(
                            str(tr_obj.get("plexFilePath") or ""),
                            artist,
                            album,
                            title,
                            plex_matcher,
                        )
                    if local_tid is None:
                        local_tid = match_track_in_index(artist, title, matcher_index)

                    if local_tid is not None and tz_track_id is not None and int(tz_track_id) not in traza_id_map:
                        resolved_traza_links[int(local_tid)] = int(tz_track_id)
                        traza_id_map[int(tz_track_id)] = int(local_tid)

                    batch_to_save.append(
                        {
                            "traza_scrobble_id": sc_id if sc_id > 0 else None,
                            "track_id": local_tid,
                            "artist": artist,
                            "track_title": title,
                            "album": album,
                            "timestamp_epoch": uts,
                            "timestamp_iso": _epoch_to_iso(uts),
                        }
                    )
                    if collect_keys:
                        fetched_keys.add((uts, artist, title))

                if batch_to_save:
                    ins, mat = await asyncio.to_thread(save_lastfm_scrobbles_batch, batch_to_save)
                    any_db_writes = True
                    with self._lock:
                        self.scrobbles_inserted += ins
                        self.scrobbles_matched += mat

                with self._lock:
                    self.scrobbles_fetched += len(batch_to_save)
                    self.current_page = page_num
                    self.total_pages = page_num + (1 if has_more else 0)
                    self._record_page_timing(time.perf_counter() - t0, 1 if has_more else 0)

                next_after = res.get("nextAfterId")
                if not has_more or not raw_items or not next_after or int(next_after) <= (cur_after_id or 0):
                    completed_all_pages = not has_more
                    break
                cur_after_id = int(next_after)

            if collect_keys and not self._stop_requested and completed_all_pages and to_uts is not None:
                reconcile_from = from_uts if from_uts is not None else None
                reconcile_to = to_uts - 1
                removed = await asyncio.to_thread(
                    reconcile_lastfm_scrobbles_window,
                    fetched_keys,
                    reconcile_from,
                    reconcile_to,
                )
                if removed > 0:
                    any_db_writes = True
                    with self._lock:
                        self.scrobbles_removed = removed

            if resolved_traza_links:
                await asyncio.to_thread(save_traza_resolved_track_ids, resolved_traza_links)

            with self._lock:
                self.phase = "relinking"
                self.eta_seconds = 0.0

            if any_db_writes or relink_existing:
                await asyncio.to_thread(recalculate_and_relink_lastfm_stats, relink_existing)

            if not self._stop_requested:
                if max_seen_scrobble_id > 0:
                    prev_raw = get_app_setting("traza_last_scrobble_id")
                    prev_cur = int(prev_raw) if prev_raw and str(prev_raw).isdigit() else 0
                    if mode == "INCREMENTAL" or max_seen_scrobble_id > prev_cur:
                        set_app_setting("traza_last_scrobble_id", str(max_seen_scrobble_id))

                try:
                    await traza_sync_service.sync_ratings_from_traza()
                except Exception as rat_exc:
                    logger.warning("Aviso sincronizando ratings desde Traza: %s", rat_exc)

                try:
                    await traza_sync_service.push_pending_features_to_traza(force_all=False)
                except Exception as feat_exc:
                    logger.warning("Aviso enviando features pendientes a Traza: %s", feat_exc)

                set_app_setting("lastfm_last_sync_at", datetime.now(timezone.utc).isoformat())

            with self._lock:
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "STOPPED" if self._stop_requested else "COMPLETED"
                self.phase = "completed" if not self._stop_requested else "idle"
                self.eta_seconds = 0.0

        except Exception as exc:
            logger.exception("Error durante sincronización vía Traza: %s", exc)
            if any_db_writes:
                try:
                    await asyncio.to_thread(recalculate_and_relink_lastfm_stats, False)
                except Exception:
                    pass
            with self._lock:
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_tick_start)
                    self._active_tick_start = None
                self.state = "ERROR"
                self.last_error = str(exc)


lastfm_scrobble_service = LastFmScrobbleService()
lastfm_sync_orchestrator = LastFmSyncOrchestrator(lastfm_scrobble_service)
