"""Router FastAPI para sesiones persistentes del Chatbot IA (#57, #64)."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

import database as _db
from models import (
    ChatSessionCreateRequest,
    ChatSessionDetailResponse,
    ChatSessionListResponse,
    ChatSessionPruneRequest,
    ChatSessionPruneResponse,
    ChatSessionSummary,
    ChatSessionUpdateRequest,
)

router = APIRouter(prefix="/api/chat/sessions", tags=["chat-sessions"])


@router.get("", response_model=ChatSessionListResponse)
async def list_chat_sessions_route(
    limit: int = Query(default=50, ge=1, le=200),
    q: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    sessions = await asyncio.to_thread(_db.list_chat_sessions, limit, q)
    return {"sessions": sessions}


@router.post("", response_model=ChatSessionSummary)
async def create_chat_session_route(payload: ChatSessionCreateRequest) -> Dict[str, Any]:
    title = (payload.title or "Nueva conversación").strip() or "Nueva conversación"
    return await asyncio.to_thread(_db.create_chat_session, title)


@router.get("/{session_id}", response_model=ChatSessionDetailResponse)
async def get_chat_session_route(session_id: str) -> Dict[str, Any]:
    detail = await asyncio.to_thread(_db.get_chat_session_detail, session_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Sesión de chat no encontrada.")
    return detail


@router.patch("/{session_id}", response_model=ChatSessionSummary)
async def update_chat_session_route(
    session_id: str,
    payload: ChatSessionUpdateRequest,
) -> Dict[str, Any]:
    updated = await asyncio.to_thread(
        _db.update_chat_session,
        session_id,
        payload.title,
        payload.pinned,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Sesión de chat no encontrada.")
    return updated


@router.delete("/{session_id}")
async def delete_chat_session_route(session_id: str) -> Dict[str, Any]:
    deleted = await asyncio.to_thread(_db.delete_chat_session, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Sesión de chat no encontrada.")
    return {"status": "deleted", "id": session_id}


@router.post("/prune", response_model=ChatSessionPruneResponse)
async def prune_chat_sessions_route(payload: ChatSessionPruneRequest) -> Dict[str, Any]:
    deleted = await asyncio.to_thread(_db.prune_old_chat_sessions, payload.older_than_days)
    return {"deleted_count": deleted, "older_than_days": payload.older_than_days}
