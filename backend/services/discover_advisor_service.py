"""Asesor Explicativo Bajo Demanda para Descubrimiento & Joyas Olvidadas usando LM Studio."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import DB_PATH
from database import get_db_connection
from services.lmstudio_client import (
    call_lmstudio_chat,
    extract_json_dict,
    resolve_lmstudio_runtime,
)

_CACHE_TTL_SEC = 900.0  # 15 minutos
_CACHE_MAX_ENTRIES = 128
_ADVISOR_CACHE_LOCK = threading.Lock()
_ADVISOR_EXPLAIN_CACHE: "OrderedDict[str, Tuple[float, Dict[str, Any]]]" = OrderedDict()
_ADVISOR_BRIEFING_CACHE: "OrderedDict[str, Tuple[float, Dict[str, Any]]]" = OrderedDict()

_EXPLAIN_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "explanation": {"type": "string"},
        "listening_tip": {"type": "string"},
        "connection_points": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["headline", "explanation", "listening_tip", "connection_points"],
    "additionalProperties": False,
}

_BRIEFING_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "taste_pulse": {"type": "string"},
        "top_picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity_key": {"type": "string"},
                    "label": {"type": "string"},
                    "pitch": {"type": "string"},
                },
                "required": ["entity_key", "label", "pitch"],
                "additionalProperties": False,
            },
        },
        "forgotten_spotlight": {
            "type": ["object", "null"],
            "properties": {
                "entity_key": {"type": "string"},
                "label": {"type": "string"},
                "pitch": {"type": "string"},
            },
            "required": ["entity_key", "label", "pitch"],
            "additionalProperties": False,
        },
    },
    "required": ["title", "taste_pulse", "top_picks", "forgotten_spotlight"],
    "additionalProperties": False,
}


def _seed_window_days(seed_window: str) -> Optional[int]:
    return {
        "30d": 30,
        "90d": 90,
        "180d": 180,
        "365d": 365,
    }.get(str(seed_window or "180d").strip().lower())


def _collect_user_taste_profile(seed_window: str, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Recopila contexto real de gustos del usuario: scrobbles recientes, favoritos Plex 4★–5★ y géneros."""
    top_recent_artists: List[Dict[str, Any]] = []
    plex_favorites: List[Dict[str, Any]] = []
    top_genres: List[str] = []

    days = _seed_window_days(seed_window)
    cutoff_epoch = 0
    if days is not None:
        cutoff_epoch = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())

    with get_db_connection(db_path) as conn:
        if str(seed_window).lower() != "plex_favorites":
            scrobble_rows = conn.execute(
                """
                SELECT artist, COUNT(*) AS plays
                FROM user_scrobbles
                WHERE timestamp_epoch >= ? AND TRIM(COALESCE(artist, '')) != ''
                GROUP BY LOWER(artist)
                ORDER BY plays DESC
                LIMIT 8;
                """,
                (cutoff_epoch,),
            ).fetchall()
            if scrobble_rows:
                top_recent_artists = [
                    {"artist": str(r["artist"]), "plays": int(r["plays"] or 0)}
                    for r in scrobble_rows
                ]
            else:
                fb_rows = conn.execute(
                    """
                    SELECT artist, SUM(COALESCE(user_play_count, 0)) AS plays
                    FROM tracks
                    WHERE status = 'COMPLETED' AND COALESCE(user_play_count, 0) > 0
                      AND TRIM(COALESCE(artist, '')) != ''
                    GROUP BY LOWER(artist)
                    ORDER BY plays DESC
                    LIMIT 8;
                    """
                ).fetchall()
                top_recent_artists = [
                    {"artist": str(r["artist"]), "plays": int(r["plays"] or 0)}
                    for r in fb_rows
                ]

        fav_rows = conn.execute(
            """
            SELECT artist, title, album, user_rating, genre, COALESCE(macro_genre, '') AS macro_genre
            FROM tracks
            WHERE status = 'COMPLETED' AND COALESCE(user_rating, 0.0) >= 4.0
            ORDER BY user_rating DESC, COALESCE(user_play_count, 0) DESC, id ASC
            LIMIT 8;
            """
        ).fetchall()
        plex_favorites = [
            {
                "artist": str(r["artist"] or ""),
                "title": str(r["title"] or ""),
                "album": str(r["album"] or ""),
                "rating": round(float(r["user_rating"] or 0.0), 1),
                "genre": str(r["macro_genre"] or r["genre"] or "").strip(),
            }
            for r in fav_rows
        ]

        genre_rows = conn.execute(
            """
            SELECT
                CASE
                    WHEN TRIM(COALESCE(macro_genre, '')) != '' THEN macro_genre
                    ELSE TRIM(COALESCE(genre, ''))
                END AS eff_genre,
                COUNT(*) AS cnt
            FROM tracks
            WHERE status = 'COMPLETED'
              AND (COALESCE(user_rating, 0.0) >= 4.0 OR COALESCE(user_play_count, 0) > 0)
              AND (TRIM(COALESCE(macro_genre, '')) != '' OR TRIM(COALESCE(genre, '')) != '')
            GROUP BY eff_genre
            ORDER BY cnt DESC
            LIMIT 5;
            """
        ).fetchall()
        top_genres = [str(r["eff_genre"]) for r in genre_rows if str(r["eff_genre"]).strip()]

    return {
        "seed_window": seed_window,
        "top_recent_artists": top_recent_artists,
        "plex_favorites": plex_favorites,
        "top_genres": top_genres,
    }


def _collect_local_item_context(
    track_ids: List[int],
    representative_track_id: Optional[int],
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """Lee métricas DSP reales, taxonomía limpia y análisis lírico de pistas locales del candidato."""
    ids = [int(x) for x in (track_ids or []) if x is not None][:25]
    if representative_track_id and int(representative_track_id) not in ids:
        ids.insert(0, int(representative_track_id))
    if not ids:
        return {}

    placeholders = ",".join("?" for _ in ids)
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT
                t.id, t.title, t.artist, t.album, t.genre, t.year,
                t.camelot_code, t.musical_key, t.scalar_metrics_json,
                COALESCE(t.macro_genre, '') AS macro_genre,
                COALESCE(t.clean_subgenres_json, '[]') AS clean_subgenres_json,
                tl.summary AS lyric_summary,
                tl.emotional_tone AS lyric_tone,
                lmt.name AS macro_theme_name
            FROM tracks t
            LEFT JOIN track_lyrics tl ON tl.track_id = t.id
            LEFT JOIN lyric_macro_themes lmt ON lmt.id = tl.macro_theme_id
            WHERE t.id IN ({placeholders});
            """,
            ids,
        ).fetchall()

    if not rows:
        return {}

    bpms: List[float] = []
    lufs_vals: List[float] = []
    dyn_vals: List[float] = []
    harm_vals: List[float] = []
    subgenres: List[str] = []
    macro_genre = ""
    keys: List[str] = []
    lyric_snippets: List[str] = []
    macro_themes: List[str] = []

    for r in rows:
        if not macro_genre and str(r["macro_genre"] or "").strip():
            macro_genre = str(r["macro_genre"]).strip()
        try:
            subs = json.loads(str(r["clean_subgenres_json"] or "[]"))
            if isinstance(subs, list):
                for s in subs:
                    sc = str(s).strip()
                    if sc and sc not in subgenres:
                        subgenres.append(sc)
        except Exception:
            pass
        if r["camelot_code"] and len(keys) < 3:
            k_lbl = f"{r['camelot_code']} ({r['musical_key']})" if r["musical_key"] else str(r["camelot_code"])
            if k_lbl not in keys:
                keys.append(k_lbl)
        if r["lyric_summary"] and len(lyric_snippets) < 2:
            lyric_snippets.append(f"{r['title']}: {str(r['lyric_summary']).strip()[:180]}")
        if r["macro_theme_name"] and str(r["macro_theme_name"]) not in macro_themes:
            macro_themes.append(str(r["macro_theme_name"]))
        sm_raw = r["scalar_metrics_json"]
        if sm_raw and sm_raw != "{}":
            try:
                sm = json.loads(sm_raw)
                if sm.get("bpm"):
                    bpms.append(float(sm["bpm"]))
                if sm.get("lufs_integrated_approx") is not None:
                    lufs_vals.append(float(sm["lufs_integrated_approx"]))
                if sm.get("dynamic_range_db") is not None:
                    dyn_vals.append(float(sm["dynamic_range_db"]))
                if sm.get("harmonic_ratio") is not None:
                    harm_vals.append(float(sm["harmonic_ratio"]))
            except Exception:
                pass

    return {
        "macro_genre": macro_genre,
        "clean_subgenres": subgenres[:4],
        "bpm_avg": round(sum(bpms) / len(bpms), 1) if bpms else None,
        "lufs_avg": round(sum(lufs_vals) / len(lufs_vals), 1) if lufs_vals else None,
        "dynamic_range_avg": round(sum(dyn_vals) / len(dyn_vals), 1) if dyn_vals else None,
        "harmonic_ratio_avg": round(sum(harm_vals) / len(harm_vals), 2) if harm_vals else None,
        "keys": keys,
        "lyric_themes": macro_themes[:3],
        "lyric_summaries": lyric_snippets,
    }


def _cache_get(cache: OrderedDict, key: str) -> Optional[Dict[str, Any]]:
    now = time.monotonic()
    with _ADVISOR_CACHE_LOCK:
        entry = cache.get(key)
        if entry is None:
            return None
        ts, val = entry
        if (now - ts) > _CACHE_TTL_SEC:
            cache.pop(key, None)
            return None
        cache.move_to_end(key)
        return dict(val)


def _cache_set(cache: OrderedDict, key: str, value: Dict[str, Any]) -> None:
    with _ADVISOR_CACHE_LOCK:
        cache[key] = (time.monotonic(), dict(value))
        cache.move_to_end(key)
        while len(cache) > _CACHE_MAX_ENTRIES:
            cache.popitem(last=False)


def explain_recommendation_item(payload: Dict[str, Any], db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Genera bajo demanda una explicación curatorial personalizada para una tarjeta de recomendación."""
    entity_key = str(payload.get("entity_key") or "").strip()
    seed_window = str(payload.get("seed_window") or "180d").strip()
    force_refresh = bool(payload.get("force_refresh", False))
    requested_model = payload.get("model")

    cache_key = f"{entity_key}::{seed_window}::{requested_model or 'default'}"
    if not force_refresh:
        cached = _cache_get(_ADVISOR_EXPLAIN_CACHE, cache_key)
        if cached is not None:
            cached["cached"] = True
            return cached

    runtime = resolve_lmstudio_runtime(model_override=requested_model, use_cache=True)
    if not runtime["reachable"]:
        raise RuntimeError(str(runtime["error"]))

    taste = _collect_user_taste_profile(seed_window, db_path=db_path)
    local_ctx: Dict[str, Any] = {}
    if payload.get("scope") == "local":
        local_ctx = _collect_local_item_context(
            list(payload.get("track_ids") or []),
            payload.get("representative_track_id"),
            db_path=db_path,
        )

    recent_txt = (
        ", ".join(f"{a['artist']} ({a['plays']} esc.)" for a in taste["top_recent_artists"][:6])
        or "sin scrobbles recientes registrados"
    )
    plex_txt = (
        "; ".join(
            f"{f['artist']} - {f['title'] or f['album']} ({f['rating']}★)"
            for f in taste["plex_favorites"][:6]
        )
        or "sin valoraciones 4★–5★ en Plex aún"
    )

    system_msg = (
        "Eres el asesor musical personal de Sonic Anima.\n"
        "Explica en español natural, cercano, directo y sin relleno corporativo POR QUÉ este candidato encaja con el usuario, "
        "cruzando sus artistas escuchados recientemente en Last.fm, sus favoritos 4★–5★ de Plex, las métricas acústicas MERT/CLAP/DSP y su letra si existe.\n"
        "Prohibido inventar datos que no aparezcan en el contexto. Sé conciso y específico.\n"
        "Devuelve EXCLUSIVAMENTE un JSON válido con: headline, explanation, listening_tip, connection_points (2-3 chips cortos)."
    )
    user_msg = json.dumps(
        {
            "candidato": {
                "scope": payload.get("scope"),
                "entity_type": payload.get("entity_type"),
                "badge_kind": payload.get("badge_kind"),
                "artist": payload.get("artist"),
                "title": payload.get("title"),
                "album": payload.get("album"),
                "genre": payload.get("genre"),
                "year": payload.get("year"),
                "score_total": payload.get("score"),
                "social_score": payload.get("social_score"),
                "acoustic_score": payload.get("acoustic_score"),
                "reason_primary": payload.get("reason_primary"),
                "reason_secondary": payload.get("reason_secondary"),
                "similar_to": payload.get("similar_to") or [],
                "user_play_count": payload.get("user_play_count", 0),
                "plex_view_count": payload.get("plex_view_count", 0),
                "user_rating": payload.get("user_rating", 0.0),
                "last_played_at": payload.get("last_played_at"),
                "local_audio_and_lyrics": local_ctx,
            },
            "perfil_usuario": {
                "ventana": seed_window,
                "escuchas_recientes_lastfm": recent_txt,
                "favoritos_plex": plex_txt,
                "generos_dominantes": taste["top_genres"],
            },
        },
        ensure_ascii=False,
    )

    res = call_lmstudio_chat(
        [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
        base_url=str(runtime["base_url"]),
        model_name=str(runtime["model"]),
        json_schema=_EXPLAIN_JSON_SCHEMA,
        schema_name="discover_advisor_explain",
        expect_json=True,
        temperature=0.35,
        max_tokens=480,
        reasoning_effort="none",
        timeout_sec=90.0,
        priority="interactive",
    )
    parsed = extract_json_dict(res.get("content") or "") or {}
    headline = str(parsed.get("headline") or "").strip()
    explanation = str(parsed.get("explanation") or "").strip()
    listening_tip = str(parsed.get("listening_tip") or "").strip()
    raw_pts = parsed.get("connection_points") or []
    pts = [str(p).strip() for p in raw_pts if str(p).strip()][:4] if isinstance(raw_pts, list) else []

    if not headline and not explanation:
        raise RuntimeError("LM Studio devolvió una respuesta vacía o inválida para el asesor.")

    out = {
        "entity_key": entity_key,
        "headline": headline or f"Conexión directa con {payload.get('artist')}",
        "explanation": explanation,
        "listening_tip": listening_tip,
        "connection_points": pts,
        "model_used": str(res.get("model") or runtime["model"]),
        "latency_ms": float(res.get("latency_ms") or 0.0),
        "cached": False,
    }
    _cache_set(_ADVISOR_EXPLAIN_CACHE, cache_key, out)
    return out


def generate_rediscovery_briefing(payload: Dict[str, Any], db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Genera bajo demanda un briefing editorial de redescubrimiento sobre los candidatos visibles."""
    scope = str(payload.get("scope") or "local").strip()
    category = str(payload.get("category") or "all").strip()
    seed_window = str(payload.get("seed_window") or "180d").strip()
    force_refresh = bool(payload.get("force_refresh", False))
    requested_model = payload.get("model")
    raw_items = list(payload.get("items") or [])[:15]

    if not raw_items:
        raise ValueError("No hay candidatos visibles para generar el briefing de redescubrimiento.")

    sig_keys = "|".join(str(it.get("entity_key") or "") for it in raw_items[:10])
    cache_key = f"{scope}::{category}::{seed_window}::{requested_model or 'default'}::{sig_keys}"
    if not force_refresh:
        cached = _cache_get(_ADVISOR_BRIEFING_CACHE, cache_key)
        if cached is not None:
            cached["cached"] = True
            return cached

    runtime = resolve_lmstudio_runtime(model_override=requested_model, use_cache=True)
    if not runtime["reachable"]:
        raise RuntimeError(str(runtime["error"]))

    taste = _collect_user_taste_profile(seed_window, db_path=db_path)
    valid_keys = {str(it.get("entity_key") or ""): it for it in raw_items if it.get("entity_key")}

    compact_candidates = []
    for it in raw_items:
        compact_candidates.append(
            {
                "entity_key": it.get("entity_key"),
                "entity_type": it.get("entity_type"),
                "badge_kind": it.get("badge_kind"),
                "artist": it.get("artist"),
                "title": it.get("title"),
                "album": it.get("album"),
                "genre": it.get("genre"),
                "score": it.get("score"),
                "reason_primary": it.get("reason_primary"),
                "similar_to": (it.get("similar_to") or [])[:3],
                "unheard_tracks": it.get("unheard_tracks", 0),
                "user_play_count": it.get("user_play_count", 0),
                "user_rating": it.get("user_rating", 0.0),
            }
        )

    system_msg = (
        "Eres el curador musical de Sonic Anima.\n"
        "Redacta un 'Briefing de Redescubrimiento' breve, perspicaz y en español natural cruzando el momento musical del usuario "
        "(scrobbles recientes + favoritos 4★–5★ de Plex) con los candidatos proporcionados.\n"
        "Reglas estrictas:\n"
        "- Usa ÚNICAMENTE valores exactos de `entity_key` presentes en la lista de candidatos.\n"
        "- Selecciona 3 o 4 `top_picks` variados y, si hay alguna joya olvidada o disco al 0% interesante en librería, destácala en `forgotten_spotlight` (si no aplica, usa null).\n"
        "- Responde EXCLUSIVAMENTE con JSON válido: title, taste_pulse, top_picks, forgotten_spotlight."
    )
    user_msg = json.dumps(
        {
            "vista": {"scope": scope, "category": category, "seed_window": seed_window},
            "perfil_usuario": taste,
            "candidatos": compact_candidates,
        },
        ensure_ascii=False,
    )

    res = call_lmstudio_chat(
        [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
        base_url=str(runtime["base_url"]),
        model_name=str(runtime["model"]),
        json_schema=_BRIEFING_JSON_SCHEMA,
        schema_name="discover_rediscovery_briefing",
        expect_json=True,
        temperature=0.35,
        max_tokens=720,
        reasoning_effort="none",
        timeout_sec=110.0,
        priority="interactive",
    )
    parsed = extract_json_dict(res.get("content") or "") or {}
    title = str(parsed.get("title") or "").strip()
    taste_pulse = str(parsed.get("taste_pulse") or "").strip()

    clean_picks: List[Dict[str, str]] = []
    seen_pick_keys: set[str] = set()
    for p in parsed.get("top_picks") or []:
        if not isinstance(p, dict):
            continue
        ek = str(p.get("entity_key") or "").strip()
        if ek not in valid_keys or ek in seen_pick_keys:
            continue
        seen_pick_keys.add(ek)
        cand = valid_keys[ek]
        default_label = (
            f"{cand.get('artist')} — {cand.get('title') or cand.get('album')}"
            if (cand.get("title") or cand.get("album"))
            else str(cand.get("artist") or ek)
        )
        clean_picks.append(
            {
                "entity_key": ek,
                "label": str(p.get("label") or default_label).strip(),
                "pitch": str(p.get("pitch") or "").strip(),
            }
        )
        if len(clean_picks) >= 4:
            break

    forgotten_spot = None
    raw_fs = parsed.get("forgotten_spotlight")
    if isinstance(raw_fs, dict):
        ek = str(raw_fs.get("entity_key") or "").strip()
        if ek in valid_keys:
            cand = valid_keys[ek]
            default_label = (
                f"{cand.get('artist')} — {cand.get('title') or cand.get('album')}"
                if (cand.get("title") or cand.get("album"))
                else str(cand.get("artist") or ek)
            )
            forgotten_spot = {
                "entity_key": ek,
                "label": str(raw_fs.get("label") or default_label).strip(),
                "pitch": str(raw_fs.get("pitch") or "").strip(),
            }

    if not title and not taste_pulse and not clean_picks:
        raise RuntimeError("LM Studio devolvió un briefing vacío o inválido.")

    out = {
        "title": title or "Briefing de Redescubrimiento",
        "taste_pulse": taste_pulse,
        "top_picks": clean_picks,
        "forgotten_spotlight": forgotten_spot,
        "model_used": str(res.get("model") or runtime["model"]),
        "latency_ms": float(res.get("latency_ms") or 0.0),
        "cached": False,
    }
    _cache_set(_ADVISOR_BRIEFING_CACHE, cache_key, out)
    return out
