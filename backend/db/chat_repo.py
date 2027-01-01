"""Repositorio de sesiones y mensajes del Chatbot IA (#57) — extraído de database.py (#64).

Todas las conexiones se resuelven vía `database.get_db_connection` para preservar
compatibilidad total con monkeypatches de tests y con `database.DB_PATH`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

import database as _db

def _derive_chat_session_title(raw_text: str, max_len: int = 60) -> str:
    clean = " ".join((raw_text or "").strip().split())
    if not clean:
        return "Nueva conversación"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def _row_to_chat_session_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": str(row["id"]),
        "title": str(row["title"] or "Nueva conversación"),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
        "pinned": bool(int(row["pinned"] or 0)),
        "turn_count": int(row["turn_count"] or 0),
        "last_model": str(row["last_model"] or ""),
    }


def _row_to_chat_message_dict(row: sqlite3.Row) -> Dict[str, Any]:
    def _safe_json(val: Any, fallback: Any) -> Any:
        try:
            return json.loads(val) if val else fallback
        except Exception:
            return fallback

    return {
        "id": str(row["id"]),
        "session_id": str(row["session_id"]),
        "role": str(row["role"]),
        "content": str(row["content"] or ""),
        "query_text": str(row["query_text"] or ""),
        "matched_tracks": _safe_json(row["matched_tracks_json"], []),
        "matched_track_ids": _safe_json(row["matched_track_ids_json"], []),
        "detected_filters": _safe_json(row["detected_filters_json"], {}),
        "retrieval_steps": _safe_json(row["retrieval_steps_json"], []),
        "reasoning": str(row["reasoning"] or ""),
        "used_backend": str(row["used_backend"] or ""),
        "used_model": str(row["used_model"] or ""),
        "latency_ms": float(row["latency_ms"] or 0.0),
        "truncated": bool(int(row["truncated"] or 0)),
        "created_at": str(row["created_at"]),
    }


def create_chat_session(
    title: str = "Nueva conversación",
    session_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    import uuid

    sid = (session_id or "").strip() or str(uuid.uuid4())
    clean_title = _derive_chat_session_title(title)
    now_iso = datetime.now(timezone.utc).isoformat()

    def _write() -> Dict[str, Any]:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (id, title, created_at, updated_at, pinned, turn_count, last_model)
                VALUES (?, ?, ?, ?, 0, 0, '')
                """,
                (sid, clean_title, now_iso, now_iso),
            )
            conn.commit()
            return {
                "id": sid,
                "title": clean_title,
                "created_at": now_iso,
                "updated_at": now_iso,
                "pinned": False,
                "turn_count": 0,
                "last_model": "",
            }

    return _db._run_db_write_with_retry(_write)


def list_chat_sessions(
    limit: int = 50,
    q: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    lim = max(1, min(200, int(limit)))
    query = (q or "").strip()
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        if query:
            like = f"%{query}%"
            rows = conn.execute(
                """
                SELECT id, title, created_at, updated_at, pinned, turn_count, last_model
                FROM chat_sessions
                WHERE title LIKE ?
                   OR EXISTS (
                       SELECT 1 FROM chat_messages cm
                       WHERE cm.session_id = chat_sessions.id
                         AND cm.content LIKE ?
                   )
                ORDER BY pinned DESC, updated_at DESC
                LIMIT ?;
                """,
                (like, like, lim),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, title, created_at, updated_at, pinned, turn_count, last_model
                FROM chat_sessions
                ORDER BY pinned DESC, updated_at DESC
                LIMIT ?;
                """,
                (lim,),
            ).fetchall()
        return [_row_to_chat_session_dict(r) for r in rows]


def get_chat_session_detail(
    session_id: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    sid = (session_id or "").strip()
    if not sid:
        return None
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        s_row = conn.execute(
            """
            SELECT id, title, created_at, updated_at, pinned, turn_count, last_model
            FROM chat_sessions
            WHERE id = ?;
            """,
            (sid,),
        ).fetchone()
        if not s_row:
            return None
        m_rows = conn.execute(
            """
            SELECT id, session_id, role, content, query_text,
                   matched_tracks_json, matched_track_ids_json,
                   detected_filters_json, retrieval_steps_json,
                   reasoning, used_backend, used_model, latency_ms, truncated, created_at
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY created_at ASC, rowid ASC;
            """,
            (sid,),
        ).fetchall()
        data = _row_to_chat_session_dict(s_row)
        data["messages"] = [_row_to_chat_message_dict(m) for m in m_rows]
        return data


def update_chat_session(
    session_id: str,
    title: Optional[str] = None,
    pinned: Optional[bool] = None,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    sid = (session_id or "").strip()
    if not sid:
        return None

    def _write() -> Optional[Dict[str, Any]]:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            existing = conn.execute(
                "SELECT id, title, created_at, updated_at, pinned, turn_count, last_model FROM chat_sessions WHERE id = ?;",
                (sid,),
            ).fetchone()
            if not existing:
                return None
            next_title = _derive_chat_session_title(title) if title is not None else str(existing["title"])
            next_pinned = int(bool(pinned)) if pinned is not None else int(existing["pinned"] or 0)
            now_iso = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                UPDATE chat_sessions
                SET title = ?, pinned = ?, updated_at = ?
                WHERE id = ?;
                """,
                (next_title, next_pinned, now_iso, sid),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT id, title, created_at, updated_at, pinned, turn_count, last_model FROM chat_sessions WHERE id = ?;",
                (sid,),
            ).fetchone()
            return _row_to_chat_session_dict(updated) if updated else None

    return _db._run_db_write_with_retry(_write)


def delete_chat_session(session_id: str, db_path: Optional[Path] = None) -> bool:
    sid = (session_id or "").strip()
    if not sid:
        return False

    def _write() -> bool:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            conn.execute("DELETE FROM chat_messages WHERE session_id = ?;", (sid,))
            cur = conn.execute("DELETE FROM chat_sessions WHERE id = ?;", (sid,))
            conn.commit()
            return cur.rowcount > 0

    return _db._run_db_write_with_retry(_write)


def prune_old_chat_sessions(
    older_than_days: int = 30,
    db_path: Optional[Path] = None,
) -> int:
    from datetime import timedelta

    days = max(1, int(older_than_days))
    cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

    def _write() -> int:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            rows = conn.execute(
                "SELECT id FROM chat_sessions WHERE pinned = 0 AND updated_at < ?;",
                (cutoff_iso,),
            ).fetchall()
            ids = [str(r["id"]) for r in rows]
            if not ids:
                return 0
            placeholders = ",".join("?" for _ in ids)
            conn.execute(f"DELETE FROM chat_messages WHERE session_id IN ({placeholders});", ids)
            cur = conn.execute(f"DELETE FROM chat_sessions WHERE id IN ({placeholders});", ids)
            conn.commit()
            return int(cur.rowcount or 0)

    return _db._run_db_write_with_retry(_write)


def append_chat_message(
    session_id: str,
    role: str,
    content: str,
    *,
    query_text: str = "",
    matched_tracks: Optional[List[Dict[str, Any]]] = None,
    matched_track_ids: Optional[List[int]] = None,
    detected_filters: Optional[Dict[str, Any]] = None,
    retrieval_steps: Optional[List[str]] = None,
    reasoning: str = "",
    used_backend: str = "",
    used_model: str = "",
    latency_ms: float = 0.0,
    truncated: bool = False,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    import uuid

    sid = (session_id or "").strip()
    mid = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    safe_role = "user" if role == "user" else "assistant"
    tracks_json = json.dumps(matched_tracks or [], ensure_ascii=False)
    ids_json = json.dumps(matched_track_ids or [], ensure_ascii=False)
    filters_json = json.dumps(detected_filters or {}, ensure_ascii=False)
    steps_json = json.dumps(retrieval_steps or [], ensure_ascii=False)

    def _write() -> Dict[str, Any]:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            exists = conn.execute("SELECT 1 FROM chat_sessions WHERE id = ?;", (sid,)).fetchone()
            if not exists:
                return {"id": mid, "session_id": sid, "role": safe_role, "content": str(content or ""), "orphaned": True}
            conn.execute(
                """
                INSERT INTO chat_messages (
                    id, session_id, role, content, query_text,
                    matched_tracks_json, matched_track_ids_json,
                    detected_filters_json, retrieval_steps_json,
                    reasoning, used_backend, used_model, latency_ms, truncated, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    mid,
                    sid,
                    safe_role,
                    str(content or ""),
                    str(query_text or ""),
                    tracks_json,
                    ids_json,
                    filters_json,
                    steps_json,
                    str(reasoning or ""),
                    str(used_backend or ""),
                    str(used_model or ""),
                    float(latency_ms or 0.0),
                    1 if truncated else 0,
                    now_iso,
                ),
            )
            conn.execute(
                """
                UPDATE chat_sessions
                SET updated_at = ?,
                    turn_count = turn_count + 1,
                    last_model = CASE WHEN ? != '' THEN ? ELSE last_model END
                WHERE id = ?;
                """,
                (now_iso, str(used_model or ""), str(used_model or ""), sid),
            )
            conn.commit()
            return {
                "id": mid,
                "session_id": sid,
                "role": safe_role,
                "content": str(content or ""),
                "query_text": str(query_text or ""),
                "matched_tracks": matched_tracks or [],
                "matched_track_ids": matched_track_ids or [],
                "detected_filters": detected_filters or {},
                "retrieval_steps": retrieval_steps or [],
                "reasoning": str(reasoning or ""),
                "used_backend": str(used_backend or ""),
                "used_model": str(used_model or ""),
                "latency_ms": float(latency_ms or 0.0),
                "truncated": bool(truncated),
                "created_at": now_iso,
            }

    return _db._run_db_write_with_retry(_write)


