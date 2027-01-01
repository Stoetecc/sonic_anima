"""Repositorio estrictamente Read-Only para la API de exportación (/api/export/v1/*).

Abre SQLite siempre en modo `?mode=ro` + `PRAGMA query_only=ON;` para garantizar
físicamente cero escrituras. Resuelve `_db.DB_PATH` dinámicamente para respetar
monkeypatches en pruebas.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Generator, List, Optional, Tuple

import database as _db


def _safe_str_list(raw_json: Any) -> List[str]:
    try:
        parsed = json.loads(raw_json or "[]")
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(x) for x in parsed if x is not None]


def _extract_duration_sec(raw_metrics_json: Any) -> float:
    try:
        metrics = json.loads(raw_metrics_json or "{}")
    except Exception:
        return 0.0
    if not isinstance(metrics, dict):
        return 0.0
    try:
        return round(float(metrics.get("duration_sec") or 0.0), 1)
    except (TypeError, ValueError):
        return 0.0


@contextmanager
def get_ro_db_connection(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    """Abre una conexión SQLite estrictamente de solo lectura (`?mode=ro` + `PRAGMA query_only=ON`)."""
    target = (Path(db_path) if db_path is not None else Path(_db.DB_PATH)).resolve()
    uri = target.as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.execute("PRAGMA query_only=ON;")
        conn.execute("PRAGMA cache_size=-16384;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        yield conn
    finally:
        conn.close()


def fetch_export_status_counts(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Obtiene conteos rápidos de pistas/álbumes exportables en modo RO."""
    with get_ro_db_connection(db_path) as conn:
        completed_tracks = int(
            (conn.execute("SELECT COUNT(*) FROM tracks WHERE status = 'COMPLETED';").fetchone() or [0])[0] or 0
        )
        try:
            tl_row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN lyrics_status IN ('found', 'synced') THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN llm_status = 'analyzed' THEN 1 ELSE 0 END), 0)
                FROM track_lyrics;
                """
            ).fetchone()
            tracks_with_lyrics = int(tl_row[0] or 0) if tl_row else 0
            tracks_llm_analyzed = int(tl_row[1] or 0) if tl_row else 0
        except sqlite3.OperationalError:
            tracks_with_lyrics = 0
            tracks_llm_analyzed = 0

        try:
            albums_llm_analyzed = int(
                (conn.execute("SELECT COUNT(*) FROM lyric_albums WHERE llm_status = 'analyzed';").fetchone() or [0])[0]
                or 0
            )
        except sqlite3.OperationalError:
            albums_llm_analyzed = 0

    return {
        "fts5_available": bool(getattr(_db, "_FTS5_AVAILABLE", False)),
        "counts": {
            "completed_tracks": completed_tracks,
            "tracks_with_lyrics": tracks_with_lyrics,
            "tracks_llm_analyzed": tracks_llm_analyzed,
            "albums_llm_analyzed": albums_llm_analyzed,
        },
    }


def search_export_tracks(
    query: str = "",
    only_analyzed: bool = False,
    macro_theme_id: Optional[int] = None,
    language: Optional[str] = None,
    updated_since: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Búsqueda FTS5 + metadatos normalizados para exportación RO paginada de pistas."""
    q_clean = (query or "").strip()
    lim = max(1, min(200, int(limit)))
    off = max(0, int(offset))

    status_rank_expr = (
        "CASE WHEN tl.llm_status = 'analyzed' THEN 0 "
        "WHEN tl.lyrics_status IN ('found', 'synced') THEN 1 ELSE 2 END"
    )
    order_sql = f"{status_rank_expr} ASC, COALESCE(t.user_play_count, 0) DESC, t.id ASC"

    with get_ro_db_connection(db_path) as conn:
        conn.create_function("es_norm", 1, _db._norm_sort_text)
        conds: List[str] = ["(t.status = 'COMPLETED' OR tl.track_id IS NOT NULL)"]
        params: List[Any] = []
        fts_used = False
        query_param_count = 0

        if q_clean:
            fts_q = _db._sanitize_fts5_query(q_clean)
            if bool(getattr(_db, "_FTS5_AVAILABLE", False)) and fts_q:
                fts_used = True
                raw_tokens = [
                    tok
                    for tok in re.findall(r"[^\W_]+", q_clean)
                    if len(tok) >= 2 or not tok.isascii()
                ][:12]
                meta_parts: List[str] = []
                meta_params: List[str] = []
                for tok in raw_tokens:
                    norm_tok = _db._norm_sort_text(tok)
                    if not norm_tok:
                        continue
                    like_tok = f"%{norm_tok}%"
                    meta_parts.append(
                        "(es_norm(COALESCE(t.title, '')) LIKE ? OR es_norm(COALESCE(t.artist, '')) LIKE ? OR es_norm(COALESCE(t.album, '')) LIKE ?)"
                    )
                    meta_params.extend([like_tok, like_tok, like_tok])

                if meta_parts:
                    conds.append(
                        f"(t.id IN (SELECT track_id FROM track_lyrics_fts WHERE track_lyrics_fts MATCH ?) OR ({' AND '.join(meta_parts)}))"
                    )
                    params.append(fts_q)
                    params.extend(meta_params)
                    query_param_count = 1 + len(meta_params)
                else:
                    conds.append("t.id IN (SELECT track_id FROM track_lyrics_fts WHERE track_lyrics_fts MATCH ?)")
                    params.append(fts_q)
                    query_param_count = 1
            else:
                norm_like = f"%{_db._norm_sort_text(q_clean)}%"
                raw_like = f"%{q_clean}%"
                conds.append(
                    """(
                        es_norm(COALESCE(t.title, '')) LIKE ? OR
                        es_norm(COALESCE(t.artist, '')) LIKE ? OR
                        es_norm(COALESCE(t.album, '')) LIKE ? OR
                        COALESCE(tl.plain_lyrics, '') LIKE ? OR
                        COALESCE(tl.summary, '') LIKE ? OR
                        COALESCE(tl.sub_topics_json, '') LIKE ? OR
                        COALESCE(tl.key_quote, '') LIKE ?
                    )"""
                )
                params.extend([norm_like, norm_like, norm_like, raw_like, raw_like, raw_like, raw_like])
                query_param_count = 7

        if only_analyzed:
            conds.append("tl.llm_status = 'analyzed'")
        if macro_theme_id is not None:
            conds.append("tl.macro_theme_id = ?")
            params.append(int(macro_theme_id))
        if language and language.strip():
            conds.append("LOWER(COALESCE(tl.language, '')) = LOWER(?)")
            params.append(language.strip())
        if updated_since and updated_since.strip():
            conds.append("tl.llm_analyzed_at IS NOT NULL AND tl.llm_analyzed_at >= ?")
            params.append(updated_since.strip())

        where_sql = " AND ".join(conds)

        def _run_query(w_sql: str, w_params: List[Any]) -> Tuple[int, List[sqlite3.Row]]:
            tot_row = conn.execute(
                f"""
                SELECT COUNT(*)
                FROM tracks t
                LEFT JOIN track_lyrics tl ON tl.track_id = t.id
                WHERE {w_sql};
                """,
                w_params,
            ).fetchone()
            total_n = int(tot_row[0] or 0) if tot_row else 0
            if total_n == 0:
                return 0, []

            page_id_rows = conn.execute(
                f"""
                SELECT t.id
                FROM tracks t
                LEFT JOIN track_lyrics tl ON tl.track_id = t.id
                WHERE {w_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?;
                """,
                w_params + [lim, off],
            ).fetchall()
            page_ids = [int(r[0]) for r in page_id_rows]
            if not page_ids:
                return total_n, []

            ph = ",".join("?" for _ in page_ids)
            data_rows = conn.execute(
                f"""
                SELECT
                    t.id,
                    COALESCE(t.partial_hash, '') AS partial_hash,
                    COALESCE(t.title, '') AS title,
                    COALESCE(t.artist, '') AS artist,
                    COALESCE(t.album, '') AS album,
                    t.year,
                    COALESCE(tl.language, '') AS language,
                    COALESCE(tl.lyrics_status, CASE WHEN COALESCE(t.is_instrumental, 0) = 1 THEN 'instrumental' ELSE 'pending' END) AS lyrics_status,
                    COALESCE(tl.llm_status, 'pending') AS llm_status,
                    tl.macro_theme_id,
                    lmt.name AS macro_theme_name,
                    lmt.slug AS macro_theme_slug,
                    lmt.color_hex AS macro_theme_color,
                    COALESCE(tl.sub_topics_json, '[]') AS sub_topics_json,
                    COALESCE(tl.summary, '') AS summary,
                    COALESCE(tl.key_quote, '') AS key_quote,
                    SUBSTR(COALESCE(tl.plain_lyrics, ''), 1, 280) AS lyrics_excerpt,
                    tl.llm_analyzed_at
                FROM tracks t
                LEFT JOIN track_lyrics tl ON tl.track_id = t.id
                LEFT JOIN lyric_macro_themes lmt ON lmt.id = tl.macro_theme_id
                WHERE t.id IN ({ph});
                """,
                page_ids,
            ).fetchall()
            rows_by_id = {int(r["id"]): r for r in data_rows}
            return total_n, [rows_by_id[tid] for tid in page_ids if tid in rows_by_id]

        try:
            total, rows = _run_query(where_sql, params)
        except sqlite3.OperationalError:
            if not fts_used:
                raise
            norm_like = f"%{_db._norm_sort_text(q_clean)}%"
            raw_like = f"%{q_clean}%"
            fallback_conds = conds[1:] + [
                """(
                    es_norm(COALESCE(t.title, '')) LIKE ? OR
                    es_norm(COALESCE(t.artist, '')) LIKE ? OR
                    es_norm(COALESCE(t.album, '')) LIKE ? OR
                    COALESCE(tl.plain_lyrics, '') LIKE ? OR
                    COALESCE(tl.summary, '') LIKE ? OR
                    COALESCE(tl.sub_topics_json, '') LIKE ? OR
                    COALESCE(tl.key_quote, '') LIKE ?
                )"""
            ]
            fallback_params = params[query_param_count:] + [
                norm_like, norm_like, norm_like, raw_like, raw_like, raw_like, raw_like
            ]
            total, rows = _run_query(" AND ".join(fallback_conds), fallback_params)

        items: List[Dict[str, Any]] = []
        for r in rows:
            items.append(
                {
                    "id": int(r["id"]),
                    "partial_hash": str(r["partial_hash"] or ""),
                    "title": str(r["title"] or ""),
                    "artist": str(r["artist"] or ""),
                    "album": str(r["album"] or ""),
                    "year": r["year"],
                    "language": str(r["language"] or ""),
                    "lyrics_status": str(r["lyrics_status"] or "pending"),
                    "llm_status": str(r["llm_status"] or "pending"),
                    "macro_theme": r["macro_theme_name"],
                    "macro_theme_id": r["macro_theme_id"],
                    "macro_theme_slug": r["macro_theme_slug"],
                    "macro_theme_color": r["macro_theme_color"],
                    "sub_topics": _safe_str_list(r["sub_topics_json"]),
                    "summary": str(r["summary"] or ""),
                    "key_quote": str(r["key_quote"] or ""),
                    "lyrics_excerpt": str(r["lyrics_excerpt"] or ""),
                    "llm_analyzed_at": r["llm_analyzed_at"],
                }
            )
        return {"total": total, "limit": lim, "offset": off, "items": items}


def _fetch_export_track_album_profile_conn(
    conn: sqlite3.Connection,
    track_id: int,
    include_album_story: bool,
) -> Optional[Dict[str, Any]]:
    try:
        row = conn.execute(
            """
            SELECT
                la.id AS album_id,
                la.album_name,
                la.artist_name,
                la.year,
                la.macro_theme_id,
                lmt1.name AS macro_theme_name,
                lmt1.slug AS macro_theme_slug,
                lmt1.color_hex AS macro_theme_color,
                la.secondary_macro_theme_id,
                lmt2.name AS secondary_macro_theme_name,
                la.sub_topics_json,
                la.narrative_type,
                la.concept_summary,
                la.narrative_arc,
                la.full_story,
                la.story_acts_json,
                la.emotional_progression,
                la.recurring_motifs_json,
                la.dominant_tone,
                la.album_valence,
                la.cohesion_score,
                la.track_count,
                la.tracks_signature,
                la.llm_analyzed_at,
                alt.track_order,
                alt.role_in_album
            FROM album_lyric_tracks alt
            JOIN lyric_albums la ON la.id = alt.album_id
            LEFT JOIN lyric_macro_themes lmt1 ON lmt1.id = la.macro_theme_id
            LEFT JOIN lyric_macro_themes lmt2 ON lmt2.id = la.secondary_macro_theme_id
            WHERE alt.track_id = ?
              AND la.llm_status = 'analyzed'
            LIMIT 1;
            """,
            (int(track_id),),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if not row:
        return None

    row_keys = set(row.keys())
    return {
        "album_id": int(row["album_id"]),
        "album_name": str(row["album_name"] or ""),
        "artist_name": str(row["artist_name"] or ""),
        "year": row["year"],
        "macro_theme": row["macro_theme_name"],
        "macro_theme_id": row["macro_theme_id"],
        "macro_theme_slug": row["macro_theme_slug"],
        "macro_theme_color": row["macro_theme_color"],
        "secondary_macro_theme": row["secondary_macro_theme_name"],
        "secondary_macro_theme_id": row["secondary_macro_theme_id"],
        "sub_topics": _safe_str_list(row["sub_topics_json"]),
        "narrative_type": str(row["narrative_type"] or "thematic_cycle") if "narrative_type" in row_keys else "thematic_cycle",
        "concept_summary": str(row["concept_summary"] or ""),
        "narrative_arc": str(row["narrative_arc"] or ""),
        "emotional_progression": str(row["emotional_progression"] or ""),
        "recurring_motifs": _safe_str_list(row["recurring_motifs_json"]),
        "dominant_tone": str(row["dominant_tone"] or ""),
        "album_valence": float(row["album_valence"]) if row["album_valence"] is not None else None,
        "cohesion_score": float(row["cohesion_score"]) if row["cohesion_score"] is not None else None,
        "track_count": int(row["track_count"] or 0),
        "track_order": int(row["track_order"] or 0),
        "role_in_album": str(row["role_in_album"] or ""),
        "tracks_signature": str(row["tracks_signature"] or ""),
        "llm_analyzed_at": row["llm_analyzed_at"],
        "full_story": str(row["full_story"] or "") if include_album_story else None,
        "story_acts": _db._parse_story_acts_json(row["story_acts_json"]) if include_album_story else None,
    }


def fetch_export_track_detail(
    track_id: int,
    include_album_story: bool = False,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Detalle completo RO de una pista con letra, análisis LLM y álbum asociado opcional."""
    tid = int(track_id)
    with get_ro_db_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                t.id AS base_track_id,
                COALESCE(t.partial_hash, '') AS partial_hash,
                COALESCE(t.title, '') AS title,
                COALESCE(t.artist, '') AS artist,
                COALESCE(t.album, '') AS album,
                t.year,
                COALESCE(t.genre, '') AS genre,
                COALESCE(t.macro_genre, '') AS macro_genre,
                COALESCE(t.clean_subgenres_json, '[]') AS clean_subgenres_json,
                t.scalar_metrics_json,
                COALESCE(t.is_instrumental, 0) AS is_instrumental,
                tl.track_id AS tl_track_id,
                tl.lyrics_status,
                tl.source,
                tl.language,
                tl.is_synced,
                tl.plain_lyrics,
                tl.synced_lrc,
                tl.lyric_line_count,
                tl.fetched_at,
                tl.llm_status,
                tl.llm_model,
                tl.macro_theme_id,
                lmt.name AS macro_theme_name,
                lmt.slug AS macro_theme_slug,
                lmt.color_hex AS macro_theme_color,
                tl.sub_topics_json,
                tl.summary,
                tl.emotional_tone,
                tl.lyric_valence,
                tl.poetic_density,
                tl.key_quote,
                tl.llm_analyzed_at
            FROM tracks t
            LEFT JOIN track_lyrics tl ON tl.track_id = t.id
            LEFT JOIN lyric_macro_themes lmt ON lmt.id = tl.macro_theme_id
            WHERE t.id = ?;
            """,
            (tid,),
        ).fetchone()
        if not row:
            return None

        album_profile = _fetch_export_track_album_profile_conn(
            conn,
            track_id=tid,
            include_album_story=include_album_story,
        )
        is_inst = bool(int(row["is_instrumental"] or 0))
        common = {
            "id": int(row["base_track_id"]),
            "track_id": int(row["base_track_id"]),
            "partial_hash": str(row["partial_hash"] or ""),
            "title": str(row["title"] or ""),
            "artist": str(row["artist"] or ""),
            "album": str(row["album"] or ""),
            "year": row["year"],
            "genre": str(row["genre"] or ""),
            "macro_genre": str(row["macro_genre"] or ""),
            "clean_subgenres": _db._parse_clean_subgenres_json(row["clean_subgenres_json"]),
            "duration_sec": _extract_duration_sec(row["scalar_metrics_json"]),
            "is_instrumental": is_inst,
            "album_profile": album_profile,
        }

        if row["tl_track_id"] is None:
            status = "instrumental" if is_inst else "pending"
            return {
                **common,
                "lyrics_status": status,
                "language": "",
                "plain_lyrics": "",
                "synced_lrc": "",
                "is_synced": False,
                "lyric_line_count": 0,
                "source": "instrumental_dsp" if is_inst else "",
                "fetched_at": None,
                "llm_status": "skipped" if is_inst else "pending",
                "macro_theme": None,
                "macro_theme_id": None,
                "macro_theme_slug": None,
                "macro_theme_color": None,
                "sub_topics": [],
                "clustered_topics": [],
                "summary": "",
                "emotional_tone": "",
                "lyric_valence": None,
                "poetic_density": None,
                "key_quote": "",
                "llm_model": "",
                "llm_analyzed_at": None,
            }

        try:
            topic_rows = conn.execute(
                """
                SELECT lt.id, lt.name, lt.macro_theme_id, tlt.confidence
                FROM track_lyric_topics tlt
                JOIN lyric_topics lt ON lt.id = tlt.topic_id
                WHERE tlt.track_id = ?
                ORDER BY tlt.confidence DESC, lt.track_count DESC;
                """,
                (tid,),
            ).fetchall()
        except sqlite3.OperationalError:
            topic_rows = []

        return {
            **common,
            "lyrics_status": str(row["lyrics_status"] or "pending"),
            "language": str(row["language"] or ""),
            "plain_lyrics": str(row["plain_lyrics"] or ""),
            "synced_lrc": str(row["synced_lrc"] or ""),
            "is_synced": bool(int(row["is_synced"] or 0)),
            "lyric_line_count": int(row["lyric_line_count"] or 0),
            "source": str(row["source"] or ""),
            "fetched_at": row["fetched_at"],
            "llm_status": str(row["llm_status"] or "pending"),
            "macro_theme": row["macro_theme_name"],
            "macro_theme_id": row["macro_theme_id"],
            "macro_theme_slug": row["macro_theme_slug"],
            "macro_theme_color": row["macro_theme_color"],
            "sub_topics": _safe_str_list(row["sub_topics_json"]),
            "clustered_topics": [
                {
                    "id": int(tr["id"]),
                    "name": str(tr["name"] or ""),
                    "macro_theme_id": tr["macro_theme_id"],
                    "confidence": float(tr["confidence"] or 1.0),
                }
                for tr in topic_rows
            ],
            "summary": str(row["summary"] or ""),
            "emotional_tone": str(row["emotional_tone"] or ""),
            "lyric_valence": float(row["lyric_valence"]) if row["lyric_valence"] is not None else None,
            "poetic_density": float(row["poetic_density"]) if row["poetic_density"] is not None else None,
            "key_quote": str(row["key_quote"] or ""),
            "llm_model": str(row["llm_model"] or ""),
            "llm_analyzed_at": row["llm_analyzed_at"],
        }


def search_export_albums(
    query: str = "",
    macro_theme_id: Optional[int] = None,
    narrative_type: Optional[str] = None,
    updated_since: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Búsqueda paginada RO de álbumes con perfil narrativo analizado."""
    q_clean = (query or "").strip()
    lim = max(1, min(200, int(limit)))
    off = max(0, int(offset))

    with get_ro_db_connection(db_path) as conn:
        conn.create_function("es_norm", 1, _db._norm_sort_text)
        conds: List[str] = ["la.llm_status = 'analyzed'"]
        params: List[Any] = []

        if q_clean:
            norm_like = f"%{_db._norm_sort_text(q_clean)}%"
            raw_like = f"%{q_clean}%"
            conds.append(
                """(
                    es_norm(COALESCE(la.album_name, '')) LIKE ? OR
                    es_norm(COALESCE(la.artist_name, '')) LIKE ? OR
                    COALESCE(la.concept_summary, '') LIKE ? OR
                    COALESCE(la.narrative_arc, '') LIKE ? OR
                    COALESCE(la.full_story, '') LIKE ? OR
                    COALESCE(la.sub_topics_json, '') LIKE ? OR
                    COALESCE(la.recurring_motifs_json, '') LIKE ?
                )"""
            )
            params.extend([norm_like, norm_like, raw_like, raw_like, raw_like, raw_like, raw_like])

        if macro_theme_id is not None:
            conds.append("(la.macro_theme_id = ? OR la.secondary_macro_theme_id = ?)")
            params.extend([int(macro_theme_id), int(macro_theme_id)])

        if narrative_type and narrative_type.strip():
            conds.append("LOWER(COALESCE(la.narrative_type, '')) = LOWER(?)")
            params.append(narrative_type.strip())

        if updated_since and updated_since.strip():
            conds.append("la.llm_analyzed_at IS NOT NULL AND la.llm_analyzed_at >= ?")
            params.append(updated_since.strip())

        where_sql = " AND ".join(conds)
        try:
            tot_row = conn.execute(
                f"SELECT COUNT(*) FROM lyric_albums la WHERE {where_sql};",
                params,
            ).fetchone()
            total = int(tot_row[0] or 0) if tot_row else 0
            if total == 0:
                return {"total": 0, "limit": lim, "offset": off, "items": []}

            rows = conn.execute(
                f"""
                SELECT
                    la.id,
                    la.artist_name,
                    la.album_name,
                    la.year,
                    la.macro_theme_id,
                    lmt1.name AS macro_theme_name,
                    lmt1.slug AS macro_theme_slug,
                    lmt1.color_hex AS macro_theme_color,
                    la.secondary_macro_theme_id,
                    lmt2.name AS secondary_macro_theme_name,
                    la.sub_topics_json,
                    la.narrative_type,
                    la.concept_summary,
                    la.dominant_tone,
                    la.album_valence,
                    la.cohesion_score,
                    la.track_count,
                    la.tracks_signature,
                    la.llm_analyzed_at
                FROM lyric_albums la
                LEFT JOIN lyric_macro_themes lmt1 ON lmt1.id = la.macro_theme_id
                LEFT JOIN lyric_macro_themes lmt2 ON lmt2.id = la.secondary_macro_theme_id
                WHERE {where_sql}
                ORDER BY COALESCE(la.llm_analyzed_at, '') DESC, la.id ASC
                LIMIT ? OFFSET ?;
                """,
                params + [lim, off],
            ).fetchall()
        except sqlite3.OperationalError:
            return {"total": 0, "limit": lim, "offset": off, "items": []}

        items: List[Dict[str, Any]] = []
        for r in rows:
            items.append(
                {
                    "id": int(r["id"]),
                    "artist_name": str(r["artist_name"] or ""),
                    "album_name": str(r["album_name"] or ""),
                    "year": r["year"],
                    "macro_theme": r["macro_theme_name"],
                    "macro_theme_id": r["macro_theme_id"],
                    "macro_theme_slug": r["macro_theme_slug"],
                    "macro_theme_color": r["macro_theme_color"],
                    "secondary_macro_theme": r["secondary_macro_theme_name"],
                    "secondary_macro_theme_id": r["secondary_macro_theme_id"],
                    "sub_topics": _safe_str_list(r["sub_topics_json"]),
                    "narrative_type": str(r["narrative_type"] or "thematic_cycle"),
                    "concept_summary": str(r["concept_summary"] or ""),
                    "dominant_tone": str(r["dominant_tone"] or ""),
                    "album_valence": float(r["album_valence"]) if r["album_valence"] is not None else None,
                    "cohesion_score": float(r["cohesion_score"]) if r["cohesion_score"] is not None else None,
                    "track_count": int(r["track_count"] or 0),
                    "tracks_signature": str(r["tracks_signature"] or ""),
                    "llm_analyzed_at": r["llm_analyzed_at"],
                }
            )
        return {"total": total, "limit": lim, "offset": off, "items": items}


def fetch_export_album_detail(
    album_id: int,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Perfil narrativo completo RO de un álbum analizado y sus pistas enlazadas."""
    aid = int(album_id)
    with get_ro_db_connection(db_path) as conn:
        try:
            row = conn.execute(
                """
                SELECT
                    la.*,
                    lmt1.name AS macro_theme_name,
                    lmt1.slug AS macro_theme_slug,
                    lmt1.color_hex AS macro_theme_color,
                    lmt2.name AS secondary_macro_theme_name,
                    COALESCE(agg.macro_genre, '') AS macro_genre,
                    COALESCE(agg.clean_subgenres_json, '[]') AS clean_subgenres_json
                FROM lyric_albums la
                LEFT JOIN lyric_macro_themes lmt1 ON lmt1.id = la.macro_theme_id
                LEFT JOIN lyric_macro_themes lmt2 ON lmt2.id = la.secondary_macro_theme_id
                LEFT JOIN (
                    SELECT
                        alt.album_id,
                        MAX(CASE WHEN COALESCE(t.macro_genre_id, 0) > 0 THEN t.macro_genre ELSE '' END) AS macro_genre,
                        MAX(CASE WHEN COALESCE(t.macro_genre_id, 0) > 0 THEN t.clean_subgenres_json ELSE '[]' END) AS clean_subgenres_json
                    FROM album_lyric_tracks alt
                    JOIN tracks t ON t.id = alt.track_id
                    WHERE alt.album_id = ?
                    GROUP BY alt.album_id
                ) agg ON agg.album_id = la.id
                WHERE la.id = ?
                  AND la.llm_status = 'analyzed'
                LIMIT 1;
                """,
                (aid, aid),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        if not row:
            return None

        t_rows = conn.execute(
            """
            SELECT
                alt.track_id,
                COALESCE(t.partial_hash, '') AS partial_hash,
                COALESCE(t.title, '') AS title,
                COALESCE(t.artist, '') AS artist,
                alt.track_order,
                COALESCE(alt.role_in_album, '') AS role_in_album,
                tl.macro_theme_id,
                lmt.name AS macro_theme_name,
                COALESCE(tl.summary, '') AS track_summary,
                COALESCE(tl.key_quote, '') AS key_quote,
                COALESCE(tl.emotional_tone, '') AS emotional_tone,
                COALESCE(tl.language, '') AS language,
                tl.llm_analyzed_at
            FROM album_lyric_tracks alt
            JOIN tracks t ON t.id = alt.track_id
            LEFT JOIN track_lyrics tl ON tl.track_id = t.id
            LEFT JOIN lyric_macro_themes lmt ON lmt.id = tl.macro_theme_id
            WHERE alt.album_id = ?
            ORDER BY alt.track_order ASC, alt.track_id ASC;
            """,
            (aid,),
        ).fetchall()

        row_keys = set(row.keys())
        return {
            "id": int(row["id"]),
            "artist_name": str(row["artist_name"] or ""),
            "album_name": str(row["album_name"] or ""),
            "year": row["year"],
            "genre": str(row["genre"] or ""),
            "macro_genre": str(row["macro_genre"] or ""),
            "clean_subgenres": _db._parse_clean_subgenres_json(row["clean_subgenres_json"]),
            "macro_theme": row["macro_theme_name"],
            "macro_theme_id": row["macro_theme_id"],
            "macro_theme_slug": row["macro_theme_slug"],
            "macro_theme_color": row["macro_theme_color"],
            "secondary_macro_theme": row["secondary_macro_theme_name"],
            "secondary_macro_theme_id": row["secondary_macro_theme_id"],
            "sub_topics": _safe_str_list(row["sub_topics_json"]),
            "concept_summary": str(row["concept_summary"] or ""),
            "narrative_arc": str(row["narrative_arc"] or ""),
            "narrative_type": str(row["narrative_type"] or "thematic_cycle") if "narrative_type" in row_keys else "thematic_cycle",
            "full_story": str(row["full_story"] or "") if "full_story" in row_keys else "",
            "story_acts": _db._parse_story_acts_json(row["story_acts_json"]) if "story_acts_json" in row_keys else [],
            "emotional_progression": str(row["emotional_progression"] or ""),
            "recurring_motifs": _safe_str_list(row["recurring_motifs_json"]),
            "dominant_tone": str(row["dominant_tone"] or ""),
            "album_valence": float(row["album_valence"]) if row["album_valence"] is not None else None,
            "cohesion_score": float(row["cohesion_score"]) if row["cohesion_score"] is not None else None,
            "track_count": int(row["track_count"] or 0),
            "tracks_signature": str(row["tracks_signature"] or ""),
            "llm_model": str(row["llm_model"] or ""),
            "llm_analyzed_at": row["llm_analyzed_at"],
            "tracks": [
                {
                    "track_id": int(tr["track_id"]),
                    "partial_hash": str(tr["partial_hash"] or ""),
                    "title": str(tr["title"] or ""),
                    "artist": str(tr["artist"] or ""),
                    "track_order": int(tr["track_order"] or 0),
                    "role_in_album": str(tr["role_in_album"] or ""),
                    "macro_theme": tr["macro_theme_name"],
                    "macro_theme_id": tr["macro_theme_id"],
                    "track_summary": str(tr["track_summary"] or ""),
                    "key_quote": str(tr["key_quote"] or ""),
                    "emotional_tone": str(tr["emotional_tone"] or ""),
                    "language": str(tr["language"] or ""),
                    "llm_analyzed_at": tr["llm_analyzed_at"],
                }
                for tr in t_rows
            ],
        }
