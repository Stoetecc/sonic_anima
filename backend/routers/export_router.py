"""Router FastAPI de exportación estrictamente RO (/api/export/v1/*) para consumidores externos."""

from __future__ import annotations

import asyncio
import hmac
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from config import get_export_api_token
from db.export_repo import (
    fetch_export_album_detail,
    fetch_export_status_counts,
    fetch_export_track_detail,
    search_export_albums,
    search_export_tracks,
)
from routers.export_models import (
    ExportV1AlbumDetailResponse,
    ExportV1AlbumSearchResponse,
    ExportV1StatusResponse,
    ExportV1TrackDetailResponse,
    ExportV1TrackSearchResponse,
)


def require_export_bearer_token(request: Request) -> None:
    """Valida el Bearer token RO de exportación en tiempo constante (`hmac.compare_digest`)."""
    expected_token = get_export_api_token()
    if not expected_token:
        raise HTTPException(
            status_code=503,
            detail=(
                "La API de exportación (/api/export/v1) está deshabilitada porque "
                "SONIC_ANIMA_EXPORT_TOKEN no está configurado."
            ),
        )

    auth_header = (request.headers.get("Authorization") or "").strip()
    parts = auth_header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="Autenticación Bearer requerida.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    provided_token = parts[1].strip()
    if not provided_token or not hmac.compare_digest(
        provided_token.encode("utf-8"),
        expected_token.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=401,
            detail="Token Bearer inválido.",
            headers={"WWW-Authenticate": "Bearer"},
        )


router = APIRouter(
    prefix="/api/export/v1",
    tags=["export-v1"],
    dependencies=[Depends(require_export_bearer_token)],
)


@router.get("/status", response_model=ExportV1StatusResponse)
async def export_v1_status_route() -> Dict[str, Any]:
    """Estado del servicio de exportación RO y conteos básicos de disponibilidad."""
    info = await asyncio.to_thread(fetch_export_status_counts)
    return {
        "status": "ok",
        "service": "sonic-anima",
        "api_version": "v1",
        "export_enabled": True,
        "read_only": True,
        "fts5_available": bool(info["fts5_available"]),
        "counts": info["counts"],
    }


@router.get("/tracks/search", response_model=ExportV1TrackSearchResponse)
async def export_v1_search_tracks_route(
    q: str = Query(default="", description="Búsqueda FTS5 sobre letras/resúmenes y metadatos normalizados."),
    only_analyzed: bool = Query(default=False, description="Si es true, solo devuelve pistas con análisis LLM."),
    macro_theme_id: Optional[int] = Query(default=None),
    language: Optional[str] = Query(default=None),
    updated_since: Optional[str] = Query(default=None, description="Filtra por llm_analyzed_at >= valor ISO."),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    """Búsqueda paginada de pistas con letras y análisis LLM para exportación RO."""
    return await asyncio.to_thread(
        search_export_tracks,
        q,
        only_analyzed,
        macro_theme_id,
        language,
        updated_since,
        limit,
        offset,
    )


@router.get("/tracks/{track_id}", response_model=ExportV1TrackDetailResponse)
async def export_v1_get_track_route(
    track_id: int,
    include_album_story: bool = Query(
        default=False,
        description="Si es true, incluye `full_story` y `story_acts` dentro de `album_profile`.",
    ),
) -> Dict[str, Any]:
    """Detalle completo de letra, análisis LLM y perfil de álbum opcional de una pista."""
    detail = await asyncio.to_thread(
        fetch_export_track_detail,
        track_id,
        include_album_story,
    )
    if not detail:
        raise HTTPException(status_code=404, detail="Pista no encontrada.")
    return detail


@router.get("/albums/search", response_model=ExportV1AlbumSearchResponse)
async def export_v1_search_albums_route(
    q: str = Query(default="", description="Búsqueda por título, artista, resumen o narrativa."),
    macro_theme_id: Optional[int] = Query(default=None),
    narrative_type: Optional[str] = Query(default=None),
    updated_since: Optional[str] = Query(default=None, description="Filtra por llm_analyzed_at >= valor ISO."),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    """Búsqueda paginada de álbumes analizados con `tracks_signature` y `llm_analyzed_at`."""
    return await asyncio.to_thread(
        search_export_albums,
        q,
        macro_theme_id,
        narrative_type,
        updated_since,
        limit,
        offset,
    )


@router.get("/albums/{album_id}", response_model=ExportV1AlbumDetailResponse)
async def export_v1_get_album_route(album_id: int) -> Dict[str, Any]:
    """Perfil narrativo completo de un álbum analizado con sus pistas ordenadas."""
    detail = await asyncio.to_thread(fetch_export_album_detail, album_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Álbum analizado no encontrado.")
    return detail
