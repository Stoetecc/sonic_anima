"""Cliente asíncrono para sincronizar scrobbles, valoraciones y features IA con Traza (/api/v1/music/*)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional
import urllib.parse

import httpx

from config import MUSICBRAINZ_USER_AGENT, TRAZA_API_TOKEN, TRAZA_API_URL
from database import (
    apply_traza_track_ratings,
    build_local_tracks_matcher_index,
    export_tracks_features_for_traza,
    get_app_setting,
    get_traza_sync_summary,
    save_traza_resolved_track_ids,
    set_app_setting,
)

from services.http_loop_utils import LoopSafeAsyncClientPool

logger = logging.getLogger("sonic_anima.traza_sync")


class TrazaSyncService:
    """Cliente HTTP Keep-Alive para la API externa `/api/v1/music/*` de Traza."""

    def __init__(self) -> None:
        self._client_pool = LoopSafeAsyncClientPool(
            lambda: httpx.AsyncClient(
                headers={
                    "User-Agent": MUSICBRAINZ_USER_AGENT,
                    "Accept": "application/json",
                },
                timeout=httpx.Timeout(connect=5.0, read=45.0, write=45.0, pool=5.0),
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            )
        )

    def get_api_url(self) -> str:
        from_db = get_app_setting("traza_api_url")
        val = from_db.strip() if (from_db and from_db.strip()) else TRAZA_API_URL.strip()
        return val.rstrip("/")

    def get_api_token(self) -> str:
        from_db = get_app_setting("traza_api_token")
        if from_db is not None and from_db.strip():
            return from_db.strip()
        return TRAZA_API_TOKEN.strip()

    def is_configured(self) -> bool:
        return bool(self.get_api_url()) and bool(self.get_api_token())

    async def get_http_client(self) -> httpx.AsyncClient:
        return await self._client_pool.get_client()

    async def close_client(self) -> None:
        await self._client_pool.close_current_loop_client()

    async def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        override_url: Optional[str] = None,
        override_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        base_url = (override_url.strip().rstrip("/") if override_url else self.get_api_url())
        token = (override_token.strip() if override_token else self.get_api_token())
        if not base_url:
            raise ValueError("Configura primero la URL de Traza.")
        if not token:
            raise ValueError("Configura primero el token API de Traza.")

        clean_params = {k: str(v) for k, v in (params or {}).items() if v is not None}
        qs = f"?{urllib.parse.urlencode(clean_params)}" if clean_params else ""
        url = f"{base_url}{path}{qs}"

        headers = {
            "X-Traza-Token": token,
            "Authorization": f"Bearer {token}",
        }

        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                client = await self.get_http_client()
                resp = await client.request(method, url, headers=headers, json=json_body)
                if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                if resp.status_code == 401:
                    raise ValueError("Token de Traza rechazado (HTTP 401).")
                if resp.status_code >= 400:
                    detail = resp.text[:240]
                    raise RuntimeError(f"Traza respondió HTTP {resp.status_code}: {detail}")
                return resp.json()
            except ValueError:
                raise
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt == 2:
                    raise RuntimeError(f"Error de red conectando con Traza ({base_url}): {exc}") from exc
                await asyncio.sleep(1.0 * (attempt + 1))

        raise RuntimeError(f"No se pudo completar petición a Traza: {last_exc}")

    async def test_connection(
        self,
        url: Optional[str] = None,
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        status = await self._request(
            "GET",
            "/api/v1/music/status",
            override_url=url,
            override_token=token,
        )
        return {
            "ok": True,
            "message": (
                f"Traza conectada: {int(status.get('totalScrobbles') or 0):,} scrobbles · "
                f"{int(status.get('totalTracks') or 0):,} pistas · "
                f"{int(status.get('tracksWithFeatures') or 0):,} con features IA"
            ),
            "status": status,
        }

    async def trigger_remote_lastfm_sync(self, min_freshness_sec: int = 60) -> Dict[str, Any]:
        return await self._request(
            "POST",
            "/api/v1/music/sync",
            json_body={"minFreshnessSec": max(0, int(min_freshness_sec))},
        )

    async def fetch_scrobbles_page(
        self,
        after_id: Optional[int] = None,
        since: Optional[int] = None,
        until: Optional[int] = None,
        limit: int = 1000,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "limit": max(1, min(2000, int(limit))),
            "includeFeatures": "false",
        }
        if after_id is not None and after_id > 0:
            params["afterId"] = int(after_id)
        if since is not None and since > 0:
            params["since"] = int(since)
        if until is not None and until > 0:
            params["until"] = int(until)
        return await self._request("GET", "/api/v1/music/scrobbles", params=params)

    async def fetch_tracks_page(
        self,
        after_id: Optional[int] = None,
        rating_updated_since: Optional[int] = None,
        limit: int = 500,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "limit": max(1, min(1000, int(limit))),
            "includeFeatures": "false",
        }
        if after_id is not None and after_id > 0:
            params["afterId"] = int(after_id)
        if rating_updated_since is not None and rating_updated_since > 0:
            params["ratingUpdatedSince"] = int(rating_updated_since)
        return await self._request("GET", "/api/v1/music/tracks", params=params)

    async def push_features_batch(
        self,
        items: List[Dict[str, Any]],
        model_version: str = "sonic-anima-v2",
        on_unmatched: str = "skip",
    ) -> Dict[str, Any]:
        if not items:
            return {"ok": True, "processed": 0, "matched": 0, "created": 0, "unmatchedCount": 0, "resolved": []}
        return await self._request(
            "POST",
            "/api/v1/music/features/batch",
            json_body={
                "modelVersion": model_version,
                "onUnmatched": on_unmatched,
                "items": items,
            },
        )

    async def push_rating(
        self,
        stars: float,
        traza_track_id: Optional[int] = None,
        plex_rating_key: Optional[str] = None,
        file_path: Optional[str] = None,
        artist_name: Optional[str] = None,
        track_title: Optional[str] = None,
        album_title: Optional[str] = None,
        propagate_to_plex: bool = False,
    ) -> Dict[str, Any]:
        int_stars = max(0, min(5, int(round(float(stars or 0.0)))))
        body: Dict[str, Any] = {
            "rating": int_stars,
            "propagateToPlex": bool(propagate_to_plex),
        }
        if traza_track_id is not None and traza_track_id > 0:
            body["trackId"] = int(traza_track_id)
        if plex_rating_key:
            body["plexRatingKey"] = str(plex_rating_key)
        if file_path:
            body["filePath"] = str(file_path)
        if artist_name:
            body["artistName"] = str(artist_name)
        if track_title:
            body["trackTitle"] = str(track_title)
        if album_title:
            body["albumTitle"] = str(album_title)
        return await self._request("POST", "/api/v1/music/ratings", json_body=body)

    async def sync_ratings_from_traza(self) -> Dict[str, Any]:
        """Sincroniza de forma incremental cambios de valoraciones 0-5★ desde Traza."""
        if not self.is_configured():
            return {"ok": False, "updated": 0, "fetched": 0}

        raw_since = get_app_setting("traza_last_ratings_sync_ts")
        since_ts = int(raw_since) if raw_since and str(raw_since).isdigit() else 0
        next_sync_ts = int(datetime.now(timezone.utc).timestamp())

        after_id: Optional[int] = None
        fetched_items: List[Dict[str, Any]] = []
        while True:
            page = await self.fetch_tracks_page(
                after_id=after_id,
                rating_updated_since=(since_ts if since_ts > 0 else None),
                limit=500,
            )
            batch = page.get("items") or []
            if not batch:
                break
            fetched_items.extend(batch)
            if not page.get("hasMore"):
                break
            after_id = page.get("nextAfterId")
            if not after_id:
                break

        updated = 0
        if fetched_items:
            matcher = await asyncio.to_thread(build_local_tracks_matcher_index)
            updated = await asyncio.to_thread(apply_traza_track_ratings, fetched_items, matcher)

        set_app_setting("traza_last_ratings_sync_ts", str(next_sync_ts))
        return {"ok": True, "fetched": len(fetched_items), "updated": updated}

    async def push_pending_features_to_traza(
        self,
        force_all: bool = False,
        batch_size: int = 500,
    ) -> Dict[str, Any]:
        """Envía por lotes las features acústicas y líricas de Sonic Anima hacia Traza."""
        if not self.is_configured():
            raise ValueError("Configura primero la URL y el token de Traza.")

        updated_since = None if force_all else get_app_setting("traza_last_features_push_at")
        now_iso = datetime.now(timezone.utc).isoformat()
        eff_batch = max(50, min(1000, int(batch_size)))

        offset = 0
        total_sent = 0
        total_matched = 0
        total_unmatched = 0
        resolved_map: Dict[int, int] = {}

        while True:
            batch = await asyncio.to_thread(
                export_tracks_features_for_traza,
                updated_since,
                eff_batch,
                offset,
            )
            if not batch:
                break

            res = await self.push_features_batch(batch)
            total_sent += len(batch)
            total_matched += int(res.get("matched") or 0)
            total_unmatched += int(res.get("unmatchedCount") or 0)

            for entry in res.get("resolved") or []:
                ref = entry.get("clientRef")
                tid = entry.get("trackId")
                if ref is not None and str(ref).isdigit() and tid is not None:
                    resolved_map[int(ref)] = int(tid)

            if len(batch) < eff_batch:
                break
            offset += len(batch)

        if resolved_map:
            await asyncio.to_thread(save_traza_resolved_track_ids, resolved_map)

        set_app_setting("traza_last_features_push_at", now_iso)
        summary = await asyncio.to_thread(get_traza_sync_summary)
        return {
            "ok": True,
            "sent": total_sent,
            "matched": total_matched,
            "unmatched": total_unmatched,
            "linked_tracks": summary.get("linked_tracks", 0),
            "completed_tracks": summary.get("completed_tracks", 0),
        }


traza_sync_service = TrazaSyncService()
