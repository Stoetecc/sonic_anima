"""Router FastAPI para utilidades experimentales (duplicados acústicos) (#51, #64)."""

from __future__ import annotations

import asyncio
from typing import Any, Dict

from fastapi import APIRouter

from models import DuplicateScanRequest, DuplicateScanResponse

router = APIRouter(prefix="/api/experiments/duplicates", tags=["experiments"])


@router.post("/scan", response_model=DuplicateScanResponse)
async def scan_acoustic_duplicates_route(payload: DuplicateScanRequest) -> Dict[str, Any]:
    from services.duplicate_detector_service import scan_acoustic_duplicates

    return await asyncio.to_thread(
        scan_acoustic_duplicates,
        payload.space,
        payload.min_similarity,
        payload.max_groups,
        payload.same_artist_only,
        payload.category_filter,
    )
