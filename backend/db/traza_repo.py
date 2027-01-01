"""Repositorio de integración y sincronización Traza — extraído de database.py (#64).

Todas las conexiones se resuelven vía `database.get_db_connection` para preservar
compatibilidad total con monkeypatches de tests y con `database.DB_PATH`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

import database as _db

def _clamp_unit(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return num if num == num else None
    except (TypeError, ValueError):
        return None


def _parse_iso_unix(raw: Any) -> Optional[int]:
    if raw is None or not str(raw).strip():
        return None
    try:
        dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0, int(dt.timestamp()))
    except ValueError:
        return None


def _derive_traza_mood_and_acoustics(
    sm: Dict[str, Any],
    lyric_valence_raw: Any,
    emotional_tone: str,
) -> Dict[str, Any]:
    bpm_neural = _safe_float(sm.get("bpm_neural"))
    bpm_raw = _safe_float(sm.get("bpm"))
    bpm = bpm_neural if (bpm_neural is not None and 30.0 <= bpm_neural <= 400.0) else (
        bpm_raw if (bpm_raw is not None and 10.0 <= bpm_raw <= 400.0) else None
    )

    beat_stab_raw = _safe_float(sm.get("beat_stability"))
    beat_stability = round(_clamp_unit(beat_stab_raw), 4) if beat_stab_raw is not None else None

    lufs_raw = _safe_float(sm.get("lufs_integrated_approx"))
    lufs = round(max(-90.0, min(12.0, lufs_raw)), 3) if lufs_raw is not None else None

    dyn_raw = _safe_float(sm.get("dynamic_range_db"))
    dynamic_range = round(max(0.0, min(80.0, dyn_raw)), 3) if dyn_raw is not None else None

    rms_mean = _safe_float(sm.get("rms_energy_mean"))
    onset_density = _safe_float(sm.get("onset_density_per_sec"))
    perc_ratio = _safe_float(sm.get("percussive_ratio"))
    harm_ratio = _safe_float(sm.get("harmonic_ratio"))
    centroid = _safe_float(sm.get("spectral_centroid_mean"))
    zcr = _safe_float(sm.get("zero_crossing_rate_mean"))
    tonal_mode = _safe_float(sm.get("tonal_mode"))

    lufs_norm = _clamp_unit((lufs + 30.0) / 25.0) if lufs is not None else 0.5
    rms_norm = _clamp_unit(rms_mean * 3.5) if rms_mean is not None else lufs_norm
    onset_norm = _clamp_unit(onset_density / 8.0) if onset_density is not None else lufs_norm
    energy = round(_clamp_unit(0.55 * lufs_norm + 0.25 * rms_norm + 0.20 * onset_norm), 4)

    bpm_norm = _clamp_unit(((bpm if bpm is not None else 110.0) - 60.0) / 110.0)
    perc_val = _clamp_unit(perc_ratio) if perc_ratio is not None else 0.45
    centroid_norm = _clamp_unit(centroid / 4500.0) if centroid is not None else 0.5
    arousal = round(
        _clamp_unit(0.45 * energy + 0.25 * bpm_norm + 0.15 * perc_val + 0.15 * centroid_norm),
        4,
    )

    acoustic_val = 0.5
    if tonal_mode is not None:
        acoustic_val = 0.68 if tonal_mode >= 0.5 else 0.32
    acoustic_val = _clamp_unit(acoustic_val + (centroid_norm - 0.5) * 0.25)

    lyric_val_num = _safe_float(lyric_valence_raw)
    if lyric_val_num is not None:
        # En Sonic Anima lyric_valence está en [-1.0, +1.0]
        lyric_val_norm = _clamp_unit((max(-1.0, min(1.0, lyric_val_num)) + 1.0) * 0.5)
        valence = round(_clamp_unit(0.65 * lyric_val_norm + 0.35 * acoustic_val), 4)
    else:
        valence = round(acoustic_val, 4)

    tempo_fit = 1.0 - min(1.0, abs((bpm if bpm is not None else 118.0) - 118.0) / 70.0)
    stab_fit = beat_stability if beat_stability is not None else 0.5
    danceability = round(_clamp_unit(0.45 * perc_val + 0.30 * stab_fit + 0.25 * tempo_fit), 4)

    harm_val = _clamp_unit(harm_ratio) if harm_ratio is not None else 0.5
    zcr_norm = _clamp_unit((zcr if zcr is not None else 0.08) / 0.25)
    acousticness = round(_clamp_unit(0.65 * harm_val + 0.35 * (1.0 - zcr_norm)), 4)

    if arousal >= 0.65:
        quadrant_mood = "euphoric" if valence >= 0.55 else ("aggressive" if energy >= 0.72 else "intense")
    elif arousal <= 0.40 and energy <= 0.45:
        quadrant_mood = "calm" if valence >= 0.45 else "melancholic"
    else:
        quadrant_mood = "upbeat" if valence >= 0.58 else "focused"

    clean_tone = str(emotional_tone or "").strip()
    moods: List[str] = []
    if clean_tone:
        moods.append(clean_tone)
    if quadrant_mood not in moods:
        moods.append(quadrant_mood)

    return {
        "bpm": round(bpm, 3) if bpm is not None else None,
        "beatStability": beat_stability,
        "energy": energy,
        "valence": valence,
        "arousal": arousal,
        "danceability": danceability,
        "acousticness": acousticness,
        "loudnessLufs": lufs,
        "dynamicRangeDb": dynamic_range,
        "mood": quadrant_mood,
        "moods": moods,
        "extra": {
            "spectralCentroidMean": round(centroid, 2) if centroid is not None else None,
            "onsetDensityPerSec": round(onset_density, 4) if onset_density is not None else None,
            "percussiveRatio": round(perc_val, 4) if perc_ratio is not None else None,
            "harmonicRatio": round(harm_val, 4) if harm_ratio is not None else None,
            "emotionalTone": clean_tone or None,
        },
    }


def get_traza_track_id_map(db_path: Optional[Path] = None) -> Dict[int, int]:
    """Devuelve mapa {traza_track_id: local_track_id} para matching O(1) de scrobbles."""
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        rows = conn.execute(
            "SELECT id, traza_track_id FROM tracks WHERE traza_track_id IS NOT NULL;"
        ).fetchall()
    return {int(r["traza_track_id"]): int(r["id"]) for r in rows if r["traza_track_id"] is not None}


def get_local_track_traza_id(track_id: int, db_path: Optional[Path] = None) -> Optional[int]:
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        row = conn.execute(
            "SELECT traza_track_id FROM tracks WHERE id = ?;",
            (int(track_id),),
        ).fetchone()
    if row and row["traza_track_id"] is not None:
        return int(row["traza_track_id"])
    return None


def save_traza_resolved_track_ids(
    resolved_map: Dict[int, int],
    db_path: Optional[Path] = None,
) -> int:
    """Persiste {local_track_id: traza_track_id} tras un push batch a Traza."""
    if not resolved_map:
        return 0
    pairs = [(int(traza_id), int(local_id)) for local_id, traza_id in resolved_map.items()]

    def _write() -> int:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            before = conn.total_changes
            conn.executemany(
                "UPDATE tracks SET traza_track_id = ? WHERE id = ? AND COALESCE(traza_track_id, 0) != ?;",
                [(tz, loc, tz) for tz, loc in pairs],
            )
            conn.commit()
            return max(0, conn.total_changes - before)

    return _db._run_db_write_with_retry(_write)


def export_tracks_features_for_traza(
    updated_since_iso: Optional[str] = None,
    limit: int = 500,
    offset: int = 0,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Exporta pistas analizadas en Sonic Anima al formato esperado por POST /api/v1/music/features/batch."""
    params: List[Any] = []
    since_clause = ""
    if updated_since_iso and updated_since_iso.strip():
        since_val = updated_since_iso.strip()
        since_clause = (
            "AND (t.traza_track_id IS NULL OR t.updated_at >= ? OR COALESCE(t.analyzed_at, '') >= ? "
            "OR COALESCE(tl.llm_analyzed_at, '') >= ?)"
        )
        params.extend([since_val, since_val, since_val])

    params.extend([max(1, min(1000, int(limit))), max(0, int(offset))])

    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        rows = conn.execute(
            f"""
            SELECT t.id, t.file_path, t.title, t.artist, t.album, t.genre,
                   t.musical_key, t.camelot_code, t.is_live, t.is_instrumental,
                   t.preset_analyzed, t.scalar_metrics_json, t.external_metadata_json,
                   t.analyzed_at, t.updated_at, t.macro_genre, t.clean_subgenres_json,
                   t.traza_track_id,
                   tl.emotional_tone, tl.lyric_valence, lmt.slug AS lyric_theme_slug,
                   (SELECT upr.plex_key FROM user_plex_ratings upr
                    WHERE upr.track_id = t.id ORDER BY upr.id ASC LIMIT 1) AS plex_key
            FROM tracks t
            LEFT JOIN track_lyrics tl ON tl.track_id = t.id
            LEFT JOIN lyric_macro_themes lmt ON lmt.id = tl.macro_theme_id
            WHERE t.status = 'COMPLETED'
            {since_clause}
            ORDER BY t.id ASC
            LIMIT ? OFFSET ?;
            """,
            params,
        ).fetchall()

    items: List[Dict[str, Any]] = []
    for r in rows:
        try:
            sm = json.loads(r["scalar_metrics_json"] or "{}")
            if not isinstance(sm, dict):
                sm = {}
        except Exception:
            sm = {}
        try:
            ext = json.loads(r["external_metadata_json"] or "{}")
            if not isinstance(ext, dict):
                ext = {}
        except Exception:
            ext = {}
        try:
            clean_subs = json.loads(r["clean_subgenres_json"] or "[]")
            if not isinstance(clean_subs, list):
                clean_subs = []
        except Exception:
            clean_subs = []

        genres: List[str] = []
        seen_g: Set[str] = set()
        for raw_g in [*clean_subs, str(r["genre"] or "")]:
            for part in str(raw_g or "").split(";"):
                g_clean = part.strip()
                if not g_clean:
                    continue
                low = g_clean.lower()
                if low not in seen_g:
                    seen_g.add(low)
                    genres.append(g_clean)

        mbid = (
            str(
                ext.get("recording_mbid")
                or ext.get("musicbrainz_recording_id")
                or ext.get("mbid")
                or ""
            ).strip()
            or None
        )

        plex_rating_key: Optional[str] = None
        raw_pk = str(r["plex_key"] or "").strip()
        if raw_pk:
            for cand in (raw_pk, *(raw_pk.split(":", 2))):
                c_str = cand.strip()
                if c_str.isdigit():
                    plex_rating_key = c_str
                    break

        dur_sec = _safe_float(sm.get("duration_sec"))
        duration_ms = int(round(dur_sec * 1000)) if (dur_sec is not None and dur_sec > 0) else None

        is_instr = bool(int(r["is_instrumental"] or 0) == 1)
        vocal_score = _safe_float(sm.get("vocal_score"))
        if is_instr:
            instrumentalness = 1.0
            vocal_presence = 0.0
        elif vocal_score is not None:
            vocal_presence = round(_clamp_unit(vocal_score), 4)
            instrumentalness = round(_clamp_unit(1.0 - vocal_score), 4)
        else:
            instrumentalness = None
            vocal_presence = None

        derived = _derive_traza_mood_and_acoustics(
            sm=sm,
            lyric_valence_raw=r["lyric_valence"],
            emotional_tone=str(r["emotional_tone"] or ""),
        )
        extra_dict = {
            **{k: v for k, v in derived["extra"].items() if v is not None},
            "presetAnalyzed": str(r["preset_analyzed"] or "NONE"),
        }

        payload: Dict[str, Any] = {
            "clientRef": str(int(r["id"])),
            "trackId": int(r["traza_track_id"]) if r["traza_track_id"] is not None else None,
            "plexRatingKey": plex_rating_key,
            "filePath": str(r["file_path"] or "").strip() or None,
            "mbid": mbid,
            "artistName": str(r["artist"] or "").strip() or None,
            "trackTitle": str(r["title"] or "").strip() or None,
            "albumTitle": str(r["album"] or "").strip() or None,
            "durationMs": duration_ms,
            "bpm": derived["bpm"],
            "beatStability": derived["beatStability"],
            "musicalKey": str(r["musical_key"] or "").strip() or None,
            "camelotCode": str(r["camelot_code"] or "").strip() or None,
            "energy": derived["energy"],
            "valence": derived["valence"],
            "arousal": derived["arousal"],
            "danceability": derived["danceability"],
            "acousticness": derived["acousticness"],
            "instrumentalness": instrumentalness,
            "vocalPresence": vocal_presence,
            "loudnessLufs": derived["loudnessLufs"],
            "dynamicRangeDb": derived["dynamicRangeDb"],
            "isLive": bool(int(r["is_live"] or 0) == 1),
            "mood": derived["mood"],
            "moods": derived["moods"],
            "macroGenre": str(r["macro_genre"] or "").strip() or None,
            "genres": genres[:32],
            "lyricTheme": str(r["lyric_theme_slug"] or "").strip() or None,
            "extra": extra_dict,
            "analyzedAt": _parse_iso_unix(r["analyzed_at"]),
        }
        items.append({k: v for k, v in payload.items() if v is not None})

    return items


def apply_traza_track_ratings(
    items: List[Dict[str, Any]],
    matcher_index: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Aplica cambios incrementales de estrellas (0..5★) recibidos desde Traza sobre SQLite local."""
    if not items:
        return 0
    if matcher_index is None:
        matcher_index = _db.build_local_tracks_matcher_index(db_path)

    traza_id_map = get_traza_track_id_map(db_path)
    plex_matcher = _db.build_local_plex_matcher_index(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    updates: List[Tuple[float, Optional[int], str, int]] = []

    for it in items:
        raw_tz_id = it.get("trackId")
        tz_id = int(raw_tz_id) if raw_tz_id is not None else None
        local_id = traza_id_map.get(tz_id) if tz_id is not None else None

        if local_id is None and (it.get("plexFilePath") or it.get("artistName")):
            local_id, _method = _db.match_plex_track_in_index(
                str(it.get("plexFilePath") or ""),
                str(it.get("artistName") or ""),
                str(it.get("albumTitle") or ""),
                str(it.get("title") or ""),
                plex_matcher,
            )
        if local_id is None and it.get("artistName") and it.get("title"):
            local_id = _db.match_track_in_index(
                str(it.get("artistName") or ""),
                str(it.get("title") or ""),
                matcher_index,
            )
        if local_id is None:
            continue

        stars = round(max(0.0, min(5.0, float(it.get("rating") or 0.0))), 1)
        updates.append((stars, tz_id, now_iso, int(local_id)))

    if not updates:
        return 0

    def _write() -> int:
        with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
            before = conn.total_changes
            conn.executemany(
                """
                UPDATE tracks
                SET user_rating = CASE
                        WHEN ABS(COALESCE(user_rating, 0.0) - ROUND(COALESCE(user_rating, 0.0))) = 0.5
                             AND CAST(FLOOR(COALESCE(user_rating, 0.0) + 0.5) AS INTEGER) = CAST(? AS INTEGER)
                        THEN user_rating
                        ELSE ?
                    END,
                    traza_track_id = COALESCE(traza_track_id, ?),
                    updated_at = ?
                WHERE id = ? AND (
                    (
                        COALESCE(user_rating, 0.0) != ?
                        AND NOT (
                            ABS(COALESCE(user_rating, 0.0) - ROUND(COALESCE(user_rating, 0.0))) = 0.5
                            AND CAST(FLOOR(COALESCE(user_rating, 0.0) + 0.5) AS INTEGER) = CAST(? AS INTEGER)
                        )
                    )
                    OR (traza_track_id IS NULL AND ? IS NOT NULL)
                );
                """,
                [(st, st, tz, ts, lid, st, st, tz) for st, tz, ts, lid in updates],
            )
            conn.executemany(
                """
                UPDATE user_plex_ratings
                SET user_rating = ?, updated_at = ?
                WHERE track_id = ?
                  AND COALESCE(user_rating, 0.0) != ?
                  AND NOT (
                      ABS(COALESCE(user_rating, 0.0) - ROUND(COALESCE(user_rating, 0.0))) = 0.5
                      AND CAST(FLOOR(COALESCE(user_rating, 0.0) + 0.5) AS INTEGER) = CAST(? AS INTEGER)
                  );
                """,
                [(st, ts, lid, st, st) for st, _tz, ts, lid in updates],
            )
            conn.commit()
            return max(0, conn.total_changes - before)

    updated = _db._run_db_write_with_retry(_write)
    if updated > 0:
        _db.invalidate_lastfm_overlay_cache()
    return updated


def get_traza_sync_summary(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Resumen del estado de sincronización con Traza en Sonic Anima."""
    with _db.get_db_connection(db_path if db_path is not None else _db.DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS completed_tracks,
                COALESCE(SUM(CASE WHEN traza_track_id IS NOT NULL THEN 1 ELSE 0 END), 0) AS linked_tracks
            FROM tracks
            WHERE status = 'COMPLETED';
            """
        ).fetchone()
        cursor_row = conn.execute(
            "SELECT value FROM app_settings WHERE key = 'traza_last_scrobble_id';"
        ).fetchone()
        push_row = conn.execute(
            "SELECT value FROM app_settings WHERE key = 'traza_last_features_push_at';"
        ).fetchone()
        rating_row = conn.execute(
            "SELECT value FROM app_settings WHERE key = 'traza_last_ratings_sync_ts';"
        ).fetchone()

    return {
        "completed_tracks": int(row["completed_tracks"] or 0) if row else 0,
        "linked_tracks": int(row["linked_tracks"] or 0) if row else 0,
        "last_scrobble_cursor": int(cursor_row["value"]) if cursor_row and str(cursor_row["value"]).isdigit() else 0,
        "last_features_push_at": str(push_row["value"]) if push_row and push_row["value"] else None,
        "last_ratings_sync_ts": int(rating_row["value"]) if rating_row and str(rating_row["value"]).isdigit() else 0,
    }







