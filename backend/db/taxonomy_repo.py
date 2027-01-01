"""Repositorio de taxonomía jerárquica de géneros — extraído de database.py (#64).

Todas las conexiones se resuelven vía `database.get_db_connection` para preservar
compatibilidad total con monkeypatches de tests y con `database._db.DB_PATH`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

import database as _db

def get_genre_taxonomy_overlay_signature(db_path: Optional[Path] = None) -> Tuple[int, int, str]:
    """Firma ligera para detectar cambios en taxonomía de géneros sin invalidar cachés acústicas."""
    now = time.time()
    eff_path = db_path if db_path is not None else _db.DB_PATH
    use_cache = (eff_path == _db.DB_PATH)
    if (
        use_cache
        and _db._GENRE_TAXONOMY_OVERLAY_SIG_CACHE is not None
        and (now - _db._GENRE_TAXONOMY_OVERLAY_SIG_CACHE_TIME) < 3.0
    ):
        return _db._GENRE_TAXONOMY_OVERLAY_SIG_CACHE

    try:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            row_a = conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(analyzed_at), '') FROM album_genre_taxonomy;"
            ).fetchone()
            row_t = conn.execute(
                "SELECT COUNT(*) FROM tracks WHERE status = 'COMPLETED' AND COALESCE(macro_genre_id, 0) > 0;"
            ).fetchone()
            res = (
                int(row_a[0] or 0) if row_a else 0,
                int(row_t[0] or 0) if row_t else 0,
                str(row_a[1] or "") if row_a else "",
            )
            if use_cache:
                _db._GENRE_TAXONOMY_OVERLAY_SIG_CACHE = res
                _db._GENRE_TAXONOMY_OVERLAY_SIG_CACHE_TIME = now
            return res
    except sqlite3.OperationalError:
        return (0, 0, "")


def fetch_genre_taxonomy_overlay_map(db_path: Optional[Path] = None) -> Dict[int, Dict[str, Any]]:
    """Devuelve el mapa track_id -> taxonomía de género para superponer sobre el Visualizador 3D."""
    result: Dict[int, Dict[str, Any]] = {}
    try:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT id, macro_genre_id, macro_genre, clean_subgenres_json
                FROM tracks
                WHERE status = 'COMPLETED' AND COALESCE(macro_genre_id, 0) > 0;
                """
            ).fetchall()
            for r in rows:
                subg: List[str] = []
                raw_s = r["clean_subgenres_json"]
                if raw_s and raw_s != "[]":
                    try:
                        parsed = json.loads(raw_s)
                        if isinstance(parsed, list):
                            subg = [str(s).strip() for s in parsed if str(s).strip()]
                    except Exception:
                        pass
                result[int(r["id"])] = {
                    "macro_genre_id": int(r["macro_genre_id"] or 0),
                    "macro_genre": str(r["macro_genre"] or ""),
                    "clean_subgenres": subg,
                }
    except sqlite3.OperationalError:
        pass
    return result


def fetch_albums_for_genre_taxonomy(
    limit: Optional[int] = None,
    force: bool = False,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Agrupa pistas COMPLETED por álbum/artista para clasificar su taxonomía de género."""
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        existing_keys: Set[str] = set()
        if not force:
            for r in conn.execute("SELECT album_group_key FROM album_genre_taxonomy;").fetchall():
                existing_keys.add(str(r[0]))

        rows = conn.execute(
            """
            SELECT
                id,
                artist,
                album,
                title,
                genre,
                year,
                macro_genre_id,
                scalar_metrics_json,
                external_metadata_json
            FROM tracks
            WHERE status = 'COMPLETED'
            ORDER BY artist COLLATE NOCASE ASC, album COLLATE NOCASE ASC, id ASC;
            """
        ).fetchall()

    groups: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        artist_raw = str(r["artist"] or "").strip() or "Artista Desconocido"
        album_raw = str(r["album"] or "").strip()
        a_norm, alb_norm = _db.normalize_album_group_key(artist_raw, album_raw)
        g_key = f"{a_norm or 'unknown_artist'}::{alb_norm or '__singles__'}"

        grp = groups.get(g_key)
        if grp is None:
            grp = {
                "album_group_key": g_key,
                "artist": artist_raw,
                "album": album_raw or "Singles / Sin álbum",
                "track_ids": [],
                "has_unclassified": False,
                "raw_genres": [],
                "raw_genres_seen": set(),
                "years": [],
                "sample_titles": [],
                "bpms": [],
                "harmonics": [],
                "dyn_ranges": [],
                "lufs": [],
            }
            groups[g_key] = grp

        grp["track_ids"].append(int(r["id"]))
        if int(r["macro_genre_id"] or 0) <= 0:
            grp["has_unclassified"] = True

        title_raw = str(r["title"] or "").strip()
        if title_raw and len(grp["sample_titles"]) < 8 and title_raw not in grp["sample_titles"]:
            grp["sample_titles"].append(title_raw)

        if r["year"]:
            try:
                yv = int(r["year"])
                if 1900 <= yv <= 2100:
                    grp["years"].append(yv)
            except Exception:
                pass

        raw_g = str(r["genre"] or "").strip()
        if raw_g:
            for part in re.split(r"[;/,|]+", raw_g):
                clean_p = part.strip()
                if clean_p and clean_p.lower() not in grp["raw_genres_seen"]:
                    grp["raw_genres_seen"].add(clean_p.lower())
                    grp["raw_genres"].append(clean_p)

        ext_raw = r["external_metadata_json"]
        if ext_raw and ext_raw != "{}":
            try:
                ext = json.loads(ext_raw)
                for key_tag in ("tags", "genres", "lastfm_tags", "musicbrainz_tags"):
                    vals = ext.get(key_tag)
                    if isinstance(vals, list):
                        for tag in vals[:6]:
                            t_str = str(tag.get("name") if isinstance(tag, dict) else tag).strip()
                            if t_str and t_str.lower() not in grp["raw_genres_seen"]:
                                grp["raw_genres_seen"].add(t_str.lower())
                                grp["raw_genres"].append(t_str)
            except Exception:
                pass

        sm_raw = r["scalar_metrics_json"]
        if sm_raw and sm_raw != "{}":
            try:
                sm = json.loads(sm_raw)
                if sm.get("bpm"):
                    grp["bpms"].append(float(sm["bpm"]))
                if sm.get("harmonic_ratio") is not None:
                    grp["harmonics"].append(float(sm["harmonic_ratio"]))
                if sm.get("dynamic_range_db") is not None:
                    grp["dyn_ranges"].append(float(sm["dynamic_range_db"]))
                if sm.get("lufs_integrated_approx") is not None:
                    grp["lufs"].append(float(sm["lufs_integrated_approx"]))
            except Exception:
                pass

    pending: List[Dict[str, Any]] = []
    for g_key, grp in groups.items():
        if not force and (g_key in existing_keys) and not grp["has_unclassified"]:
            continue
        years = grp.pop("years")
        grp.pop("raw_genres_seen", None)
        grp.pop("has_unclassified", None)
        bpms = grp.pop("bpms")
        harms = grp.pop("harmonics")
        dyns = grp.pop("dyn_ranges")
        lufs = grp.pop("lufs")
        grp["track_count"] = len(grp["track_ids"])
        grp["year"] = int(np.median(years)) if years else None
        grp["raw_genres"] = grp["raw_genres"][:15]
        grp["acoustic_profile"] = {
            "bpm_median": round(float(np.median(bpms)), 1) if bpms else None,
            "harmonic_ratio_median": round(float(np.median(harms)), 2) if harms else None,
            "dynamic_range_db_median": round(float(np.median(dyns)), 1) if dyns else None,
            "lufs_median": round(float(np.median(lufs)), 1) if lufs else None,
        }
        pending.append(grp)
        if limit is not None and limit > 0 and len(pending) >= int(limit):
            break

    return pending


def save_album_genre_taxonomy_atomic(
    album_group_key: str,
    artist: str,
    album: str,
    track_ids: Sequence[int],
    raw_genres: Sequence[str],
    macro_genre_id: int,
    macro_genre: str,
    clean_subgenres: Sequence[str],
    confidence: float = 0.0,
    llm_model: str = "",
    rationale: str = "",
    db_path: Optional[Path] = None,
) -> None:
    """Guarda la taxonomía limpia del álbum y la propaga a sus pistas sin tocar tracks.genre."""
    now_iso = datetime.now(timezone.utc).isoformat()
    clean_subs = [str(s).strip() for s in (clean_subgenres or []) if str(s).strip()][:3]
    clean_raw = [str(g).strip() for g in (raw_genres or []) if str(g).strip()][:15]
    subg_json = json.dumps(clean_subs, ensure_ascii=False)
    raw_json = json.dumps(clean_raw, ensure_ascii=False)
    tid_list = [int(tid) for tid in track_ids if tid is not None]

    def _write() -> None:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO album_genre_taxonomy (
                        album_group_key, artist, album, raw_genres_json,
                        macro_genre_id, macro_genre, clean_subgenres_json,
                        confidence, llm_model, rationale, track_count, analyzed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(album_group_key) DO UPDATE SET
                        artist = excluded.artist,
                        album = excluded.album,
                        raw_genres_json = excluded.raw_genres_json,
                        macro_genre_id = excluded.macro_genre_id,
                        macro_genre = excluded.macro_genre,
                        clean_subgenres_json = excluded.clean_subgenres_json,
                        confidence = excluded.confidence,
                        llm_model = excluded.llm_model,
                        rationale = excluded.rationale,
                        track_count = excluded.track_count,
                        analyzed_at = excluded.analyzed_at;
                    """,
                    (
                        album_group_key,
                        artist,
                        album,
                        raw_json,
                        int(macro_genre_id),
                        macro_genre,
                        subg_json,
                        round(float(confidence or 0.0), 3),
                        llm_model or "",
                        (rationale or "")[:400],
                        len(tid_list),
                        now_iso,
                    ),
                )
                for i in range(0, len(tid_list), 450):
                    chunk = tid_list[i : i + 450]
                    placeholders = ",".join("?" for _ in chunk)
                    conn.execute(
                        f"""
                        UPDATE tracks
                        SET macro_genre_id = ?,
                            macro_genre = ?,
                            clean_subgenres_json = ?
                        WHERE id IN ({placeholders});
                        """,
                        [int(macro_genre_id), macro_genre, subg_json, *chunk],
                    )
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    _db._run_db_write_with_retry(_write)

    _db.invalidate_genre_taxonomy_overlay_cache()


def get_genre_taxonomy_summary(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Devuelve métricas globales y distribución por los 16 Macro-Géneros canónicos."""
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        rows_tr = conn.execute(
            """
            SELECT
                artist,
                album,
                genre,
                COALESCE(macro_genre_id, 0) AS macro_genre_id,
                COALESCE(clean_subgenres_json, '[]') AS clean_subgenres_json
            FROM tracks
            WHERE status = 'COMPLETED';
            """
        ).fetchall()

        album_rows = conn.execute(
            """
            SELECT macro_genre_id, COUNT(*) AS cnt, MAX(analyzed_at) AS last_at
            FROM album_genre_taxonomy
            GROUP BY macro_genre_id;
            """
        ).fetchall()

    total_tracks = len(rows_tr)
    classified_tracks = 0
    raw_distinct: Set[str] = set()
    clean_distinct: Set[str] = set()
    album_keys_total: Set[str] = set()
    album_keys_classified: Set[str] = set()

    track_counts_by_id: Dict[int, int] = {int(g["id"]): 0 for g in _db.CANONICAL_MACRO_GENRES}
    subgenres_by_id: Dict[int, Dict[str, int]] = {int(g["id"]): {} for g in _db.CANONICAL_MACRO_GENRES}

    for r in rows_tr:
        artist_raw = str(r["artist"] or "").strip() or "Artista Desconocido"
        album_raw = str(r["album"] or "").strip()
        a_norm, alb_norm = _db.normalize_album_group_key(artist_raw, album_raw)
        g_key = f"{a_norm or 'unknown_artist'}::{alb_norm or '__singles__'}"
        album_keys_total.add(g_key)

        raw_g = str(r["genre"] or "").strip()
        if raw_g:
            raw_distinct.add(raw_g.lower())

        mid = int(r["macro_genre_id"] or 0)
        if mid > 0 and mid in track_counts_by_id:
            classified_tracks += 1
            album_keys_classified.add(g_key)
            track_counts_by_id[mid] += 1
            raw_s = r["clean_subgenres_json"]
            if raw_s and raw_s != "[]":
                try:
                    subs = json.loads(raw_s)
                    if isinstance(subs, list):
                        for s in subs:
                            s_clean = str(s).strip()
                            if s_clean:
                                clean_distinct.add(s_clean.lower())
                                sub_map = subgenres_by_id[mid]
                                sub_map[s_clean] = sub_map.get(s_clean, 0) + 1
                except Exception:
                    pass

    album_counts_by_id: Dict[int, int] = {}
    last_analyzed_at: Optional[str] = None
    for ar in album_rows:
        mid = int(ar["macro_genre_id"] or 0)
        album_counts_by_id[mid] = int(ar["cnt"] or 0)
        if ar["last_at"] and (last_analyzed_at is None or str(ar["last_at"]) > last_analyzed_at):
            last_analyzed_at = str(ar["last_at"])

    total_albums = len(album_keys_total)
    classified_albums = len(album_keys_classified)

    distribution: List[Dict[str, Any]] = []
    for g in _db.CANONICAL_MACRO_GENRES:
        gid = int(g["id"])
        sub_counts = subgenres_by_id.get(gid, {})
        top_subs = [
            name for name, _cnt in sorted(sub_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        ]
        distribution.append(
            {
                "id": gid,
                "slug": g["slug"],
                "name": g["name"],
                "color_hex": g["color_hex"],
                "description": g["description"],
                "track_count": track_counts_by_id.get(gid, 0),
                "album_count": album_counts_by_id.get(gid, 0),
                "top_subgenres": top_subs,
            }
        )
    distribution.sort(key=lambda item: (-item["track_count"], item["id"]))

    return {
        "total_tracks": total_tracks,
        "classified_tracks": classified_tracks,
        "pending_tracks": max(0, total_tracks - classified_tracks),
        "total_albums": total_albums,
        "classified_albums": classified_albums,
        "pending_albums": max(0, total_albums - classified_albums),
        "raw_distinct_genres": len(raw_distinct),
        "clean_distinct_subgenres": len(clean_distinct),
        "last_analyzed_at": last_analyzed_at,
        "distribution": distribution,
    }


def clear_genre_taxonomy(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Limpia la capa de taxonomía de géneros sin modificar nunca tracks.genre."""
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        conn.execute("DELETE FROM album_genre_taxonomy;")
        conn.execute(
            "UPDATE tracks SET macro_genre_id = 0, macro_genre = '', clean_subgenres_json = '[]' WHERE macro_genre_id != 0 OR macro_genre != '';"
        )
        conn.commit()
    _db.invalidate_genre_taxonomy_overlay_cache()
    return get_genre_taxonomy_summary(db_path)


# ---------------------------------------------------------------------------
# INTEGRACIÓN CON TRAZA (FEATURES ACÚSTICAS, CURSORES Y RATINGS)
# ---------------------------------------------------------------------------


