"""Repositorio de caché de carátulas embebidas — extraído de database.py (#64).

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

def fetch_track_file_path_by_id(track_id: int, db_path: Optional[Path] = None) -> Optional[str]:
    """Obtiene únicamente la ruta física de una pista sin deserializar métricas ni embeddings."""
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        row = conn.execute("SELECT file_path FROM tracks WHERE id = ?;", (int(track_id),)).fetchone()
        if not row:
            return None
        return str(row["file_path"] or "").strip()


def get_track_artwork_cache_entry(track_id: int, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Recupera la entrada cacheada de carátula (preview WebP) para un track_id."""
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        row = conn.execute(
            "SELECT * FROM track_artwork_cache WHERE track_id = ?;",
            (int(track_id),),
        ).fetchone()
        return dict(row) if row else None


def upsert_track_artwork_cache(
    track_id: int,
    status: str,
    art_hash: str,
    file_size_bytes: int,
    file_mtime: float,
    width_sm: int,
    height_sm: int,
    width_md: int,
    height_md: int,
    db_path: Optional[Path] = None,
) -> None:
    """Inserta o actualiza la caché de carátula de una pista."""
    now_iso = datetime.now(timezone.utc).isoformat()
    def _write() -> None:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO track_artwork_cache (
                        track_id, status, art_hash, file_size_bytes, file_mtime,
                        width_sm, height_sm, width_md, height_md, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(track_id) DO UPDATE SET
                        status = excluded.status,
                        art_hash = excluded.art_hash,
                        file_size_bytes = excluded.file_size_bytes,
                        file_mtime = excluded.file_mtime,
                        width_sm = excluded.width_sm,
                        height_sm = excluded.height_sm,
                        width_md = excluded.width_md,
                        height_md = excluded.height_md,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        int(track_id),
                        str(status),
                        str(art_hash or ""),
                        int(file_size_bytes or 0),
                        float(file_mtime or 0.0),
                        int(width_sm or 0),
                        int(height_sm or 0),
                        int(width_md or 0),
                        int(height_md or 0),
                        now_iso,
                    ),
                )
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    _db._run_db_write_with_retry(_write)


def upsert_track_artwork_cache_batch(
    entries: Sequence[Tuple[int, str, str, int, float, int, int, int, int, str]],
    db_path: Optional[Path] = None,
) -> None:
    """Inserta o actualiza un lote de entradas de caché de carátulas en una única transacción WAL."""
    if not entries:
        return

    def _write() -> None:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.executemany(
                    """
                    INSERT INTO track_artwork_cache (
                        track_id, status, art_hash, file_size_bytes, file_mtime,
                        width_sm, height_sm, width_md, height_md, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(track_id) DO UPDATE SET
                        status = excluded.status,
                        art_hash = excluded.art_hash,
                        file_size_bytes = excluded.file_size_bytes,
                        file_mtime = excluded.file_mtime,
                        width_sm = excluded.width_sm,
                        height_sm = excluded.height_sm,
                        width_md = excluded.width_md,
                        height_md = excluded.height_md,
                        updated_at = excluded.updated_at;
                    """,
                    entries,
                )
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    _db._run_db_write_with_retry(_write)
    _db.invalidate_library_signature_cache()


def fetch_tracks_for_artwork_precache(
    force_refresh: bool = False,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Devuelve la lista de pistas a procesar en el pre-cacheo masivo de portadas."""
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        if force_refresh:
            rows = conn.execute(
                """
                SELECT id, file_path, title, artist, file_size_bytes
                FROM tracks
                ORDER BY id ASC;
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT t.id, t.file_path, t.title, t.artist, t.file_size_bytes
                FROM tracks t
                LEFT JOIN track_artwork_cache c ON c.track_id = t.id
                WHERE c.track_id IS NULL
                ORDER BY t.id ASC;
                """
            ).fetchall()
        return [dict(r) for r in rows]


def get_artwork_cache_db_summary(db_path: Optional[Path] = None) -> Dict[str, int]:
    """Devuelve estadísticas agregadas de cobertura de caché de carátulas en SQLite."""
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        total_tracks = int(conn.execute("SELECT COUNT(*) FROM tracks;").fetchone()[0])
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS cached_total,
                SUM(CASE WHEN c.status = 'FOUND' THEN 1 ELSE 0 END) AS cached_found,
                SUM(CASE WHEN c.status = 'NONE' THEN 1 ELSE 0 END) AS cached_none,
                COUNT(DISTINCT CASE WHEN c.status = 'FOUND' AND c.art_hash != '' THEN c.art_hash END) AS unique_artworks
            FROM track_artwork_cache c
            INNER JOIN tracks t ON t.id = c.track_id;
            """
        ).fetchone()
        cached_total = int(row["cached_total"] or 0) if row else 0
        cached_found = int(row["cached_found"] or 0) if row else 0
        cached_none = int(row["cached_none"] or 0) if row else 0
        unique_artworks = int(row["unique_artworks"] or 0) if row else 0
        return {
            "total_tracks": total_tracks,
            "cached_total": cached_total,
            "cached_found": cached_found,
            "cached_none": cached_none,
            "pending_tracks": max(0, total_tracks - cached_total),
            "unique_artworks": unique_artworks,
        }


def clear_artwork_cache_table(db_path: Optional[Path] = None) -> None:
    """Elimina todas las entradas registradas en track_artwork_cache."""
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        conn.execute("DELETE FROM track_artwork_cache;")
        conn.commit()
    _db.invalidate_library_signature_cache()


# ---------------------------------------------------------------------------
# Taxonomía Jerárquica de Géneros (2 niveles: Macro-Género + Subgéneros Limpios)
# ---------------------------------------------------------------------------


