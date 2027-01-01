"""Agente conversacional Tool-Calling + RAG Tri-Modal (E5 + CLAP Centrado + Reranker) para Sonic Anima."""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
import unicodedata
from urllib.parse import urlparse, urlunparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import httpx
import numpy as np

from config import DB_PATH
from database import (
    CANONICAL_LYRIC_MACRO_THEMES,
    CANONICAL_MACRO_GENRES,
    fetch_full_plain_lyrics_by_ids,
    fetch_scrobble_counts_by_track_in_range,
    fetch_topic_scope_info,
    get_app_setting,
    search_lyrics_fts_bm25,
)
from services.neural_rag_engine import (
    build_lyric_passage_text,
    encode_e5_query,
    rerank_candidates,
    score_acoustic_query,
)

logger = logging.getLogger("sonic_anima.chatbot_agent")

MACRO_THEME_BY_ID: Dict[int, Dict[str, Any]] = {
    int(t["id"]): t for t in CANONICAL_LYRIC_MACRO_THEMES
}

RAG_AGENT_MAX_ITERATIONS = 5
RAG_FINAL_MAX_TOKENS = 8192
RAG_TOOL_MAX_TOKENS = 8192

_SPANISH_STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "a", "en", "con", "sin", "por", "para", "sobre", "entre", "hacia", "desde",
    "que", "como", "cuando", "donde", "quien", "cual", "cuyas", "cuyos", "pero",
    "mas", "menos", "muy", "poco", "algo", "todo", "toda", "todos", "todas",
    "cancion", "canciones", "pista", "pistas", "tema", "temas", "letra", "letras",
    "musica", "musical", "song", "songs", "track", "tracks", "lyrics", "the",
    "and", "or", "for", "with", "about", "into", "from", "that", "this",
}


# ---------------------------------------------------------------------------
# Helpers compartidos de texto, métricas acústicas y serialización DTO
# ---------------------------------------------------------------------------


_COMBINING_MARKS_TABLE: Dict[int, None] = {
    c: None for c in range(sys.maxunicode + 1) if unicodedata.combining(chr(c))
}


def _strip_accents(text: str) -> str:
    if not text:
        return ""
    if text.isascii():
        return text
    return unicodedata.normalize("NFKD", text).translate(_COMBINING_MARKS_TABLE)


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", _strip_accents(str(text or "").lower())).strip()


def _norm_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _norm_text(text)).strip()


def clean_tone_label(raw: Any) -> str:
    """Normaliza etiquetas de tono emocional aunque vengan como lista serializada."""
    if isinstance(raw, list):
        parts = [str(x).strip(" '\"") for x in raw if str(x).strip(" '\"")]
        return ", ".join(parts)
    text = str(raw or "").strip()
    if not text:
        return ""
    if text.startswith("[") and text.endswith("]"):
        parsed_list: Any = None
        try:
            parsed_list = json.loads(text)
        except Exception:
            try:
                parsed_list = ast.literal_eval(text)
            except Exception:
                parsed_list = None
        if isinstance(parsed_list, list):
            parts = [str(x).strip(" '\"") for x in parsed_list if str(x).strip(" '\"")]
            if parts:
                return ", ".join(parts)
        stripped = re.sub(r"[\[\]'\"]+", "", text)
        return re.sub(r"\s*,\s*", ", ", stripped).strip(" ,")
    return text.strip(" '\"")


def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def compute_acoustic_intensity(item: Dict[str, Any]) -> Optional[float]:
    """Calcula una puntuación de intensidad acústica percibida (0..1) resistente al nivel de máster/remaster."""
    if "_acoustic_intensity" in item:
        return item["_acoustic_intensity"]

    weighted_sum = 0.0
    total_weight = 0.0

    peak_rms = float(item.get("rms_energy_p90") or 0.0)
    if peak_rms <= 0.0:
        peak_rms = float(item.get("rms_energy_mean") or 0.0)
    if peak_rms > 0.0:
        s_peak = _clamp01((peak_rms - 0.06) / 0.22)
        weighted_sum += 0.24 * s_peak
        total_weight += 0.24

    onset_dens = float(item.get("onset_density_per_sec") or 0.0)
    if onset_dens > 0.0:
        s_onset = _clamp01((onset_dens - 1.2) / 4.0)
        weighted_sum += 0.28 * s_onset
        total_weight += 0.28

    bpm = float(item.get("bpm") or 0.0)
    if bpm > 0.0:
        s_bpm = _clamp01((bpm - 70.0) / 95.0)
        weighted_sum += 0.18 * s_bpm
        total_weight += 0.18

    cent_p90 = float(item.get("spectral_centroid_p90") or 0.0)
    cent_mean = float(item.get("spectral_centroid_mean") or 0.0)
    if cent_p90 > 0.0:
        s_cent = _clamp01((cent_p90 - 1600.0) / 2800.0)
        weighted_sum += 0.16 * s_cent
        total_weight += 0.16
    elif cent_mean > 0.0:
        s_cent = _clamp01((cent_mean - 1100.0) / 2300.0)
        weighted_sum += 0.16 * s_cent
        total_weight += 0.16

    zcr = float(item.get("zero_crossing_rate_mean") or 0.0)
    if zcr > 0.0:
        s_zcr = _clamp01((zcr - 0.025) / 0.060)
        weighted_sum += 0.14 * s_zcr
        total_weight += 0.14

    res = None if total_weight <= 0.0 else round(weighted_sum / total_weight, 3)
    item["_acoustic_intensity"] = res
    return res


def serialize_matched_track(sc: float, it: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": int(it["id"]),
        "title": str(it.get("title") or ""),
        "artist": str(it.get("artist") or ""),
        "album": str(it.get("album") or ""),
        "genre": str(it.get("genre") or it.get("macro_genre") or ""),
        "macro_genre_id": int(it.get("macro_genre_id") or 0),
        "macro_genre": str(it.get("macro_genre") or ""),
        "clean_subgenres": [str(s) for s in (it.get("clean_subgenres") or [])],
        "year": int(it["year"]) if it.get("year") is not None else None,
        "bpm": float(it.get("bpm") or 0.0),
        "camelot_code": str(it.get("camelot_code") or ""),
        "macro_theme_id": it.get("macro_theme_id"),
        "macro_theme_name": it.get("macro_theme_name"),
        "macro_theme_color": it.get("macro_theme_color"),
        "sub_topics": [str(s) for s in (it.get("sub_topics") or [])],
        "summary": str(it.get("summary") or ""),
        "emotional_tone": clean_tone_label(it.get("emotional_tone")),
        "key_quote": str(it.get("key_quote") or ""),
        "lyric_valence": float(it["lyric_valence"]) if it.get("lyric_valence") is not None else None,
        "poetic_density": float(it["poetic_density"]) if it.get("poetic_density") is not None else None,
        "user_play_count": int(it.get("user_play_count") or 0),
        "user_rating": round(float(it.get("user_rating") or 0.0), 2),
        "file_added_at": it.get("file_added_at") or None,
        "last_played_at": it.get("last_played_at") or None,
        "is_live": bool(it.get("is_live")),
        "score": round(float(sc), 4),
    }


def _strip_thinking_blocks(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _strip_tool_call_blocks(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<tool_call>" in cleaned.lower():
        cleaned = re.sub(r"<tool_call>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _strip_non_answer_blocks(text: str) -> str:
    return _strip_tool_call_blocks(_strip_thinking_blocks(text))


def _trim_to_last_complete_block(text: str) -> str:
    t = text.rstrip()
    cut = max(t.rfind("\n\n"), t.rfind("\n- "), t.rfind("\n### "))
    sentence_end = max(t.rfind(". "), t.rfind(".\n"), t.rfind(".)"), t.rfind('."'))
    if t.endswith((".", "!", "?")):
        sentence_end = len(t) - 1
    candidate = max(cut, sentence_end + 1 if sentence_end >= 0 else -1)
    if candidate > len(t) * 0.6:
        t = t[:candidate].rstrip()
    if t.count("**") % 2 == 1:
        t = t[: t.rfind("**")].rstrip()
    return t


def sanitize_llm_base_url(base_url: str) -> str:
    """Canoniza una URL de servidor LLM (local o LAN) añadiendo http:// y /v1 en puerto 1234 si faltan."""
    raw = (base_url or "").strip().rstrip("/")
    if not raw:
        return ""
    if not re.match(r"^https?://", raw, flags=re.IGNORECASE):
        raw = f"http://{raw}"
    try:
        parsed = urlparse(raw)
        if parsed.scheme and parsed.netloc:
            path = (parsed.path or "").rstrip("/")
            if parsed.port == 1234 and not path:
                path = "/v1"
            return urlunparse((parsed.scheme.lower(), parsed.netloc, path, "", "", "")).rstrip("/")
    except Exception:
        pass
    return raw


def _normalize_llm_url(base_url: str) -> str:
    url = sanitize_llm_base_url(base_url)
    if "://localhost" in url.lower():
        url = re.sub(r"://localhost\b", "://127.0.0.1", url, count=1, flags=re.IGNORECASE)
    return url


def _is_openai_endpoint(url: str) -> bool:
    low = url.lower()
    return "/v1" in low or ":1234" in low or ":8000" in low or ":8080" in low


def detect_llm_backend_label(base_url: str) -> str:
    """Devuelve 'lmstudio' para endpoints compatibles OpenAI (/v1, :1234, :8000, :8080) u 'ollama'."""
    return "lmstudio" if _is_openai_endpoint(base_url) else "ollama"


def get_local_llm_api_key(api_key_override: Optional[str] = None) -> str:
    """Devuelve la API Key configurada para LM Studio / servidor LLM local (SQLite o variable de entorno)."""
    if api_key_override is not None:
        return str(api_key_override).strip()
    stored_key = ""
    try:
        stored_key = get_app_setting("lyrics_llm_api_key", "") or ""
    except Exception:
        stored_key = ""
    return (stored_key or os.getenv("LMSTUDIO_API_KEY", "")).strip()


def get_local_llm_auth_headers(api_key_override: Optional[str] = None) -> Dict[str, str]:
    """Construye cabeceras HTTP de autenticación Bearer si hay API Key de LM Studio configurada."""
    api_key = get_local_llm_api_key(api_key_override=api_key_override)
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}"}


def _as_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, (list, tuple, set)):
        out: List[str] = []
        for x in val:
            s = str(x or "").strip()
            if s:
                out.append(s)
        return out
    return [str(val).strip()] if str(val).strip() else []


def _as_int_list(val: Any) -> List[int]:
    if val is None:
        return []
    if isinstance(val, (int, float)):
        return [int(val)]
    if isinstance(val, str):
        val = [x.strip() for x in val.split(",") if x.strip()]
    out: List[int] = []
    if isinstance(val, (list, tuple, set)):
        for x in val:
            try:
                out.append(int(x))
            except Exception:
                continue
    return out


def _as_num_range(val: Any) -> Optional[Tuple[Optional[float], Optional[float]]]:
    if not isinstance(val, (list, tuple)) or len(val) == 0:
        return None
    lo: Optional[float] = None
    hi: Optional[float] = None
    try:
        if val[0] is not None and str(val[0]).strip() != "":
            lo = float(val[0])
    except Exception:
        lo = None
    if len(val) >= 2:
        try:
            if val[1] is not None and str(val[1]).strip() != "":
                hi = float(val[1])
        except Exception:
            hi = None
    if lo is None and hi is None:
        return None
    return lo, hi


_DATE_YMD_RE = re.compile(r"^(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?")


def _extract_date_ymd(raw: Any) -> str:
    """Extrae una fecha comparable 'YYYY-MM-DD' de un timestamp ISO-8601 o cadena de fecha."""
    s = str(raw or "").strip()
    if not s:
        return ""
    m = _DATE_YMD_RE.match(s)
    if not m:
        return ""
    yr = int(m.group(1))
    if yr < 1970 or yr > 2100:
        return ""
    mo = int(m.group(2)) if m.group(2) else 1
    dy = int(m.group(3)) if m.group(3) else 1
    mo = max(1, min(12, mo))
    dy = max(1, min(31, dy))
    return f"{yr:04d}-{mo:02d}-{dy:02d}"


def _normalize_date_bound(raw: Any, is_upper: bool = False) -> Optional[str]:
    """Normaliza un límite de fecha ('YYYY', 'YYYY-MM' o 'YYYY-MM-DD') para comparación lexicográfica."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    m = _DATE_YMD_RE.match(s)
    if not m:
        return None
    yr = int(m.group(1))
    if yr < 1970 or yr > 2100:
        return None
    if m.group(2) is None:
        return f"{yr:04d}-12-31" if is_upper else f"{yr:04d}-01-01"
    mo = max(1, min(12, int(m.group(2))))
    if m.group(3) is None:
        return f"{yr:04d}-{mo:02d}-31" if is_upper else f"{yr:04d}-{mo:02d}-01"
    dy = max(1, min(31, int(m.group(3))))
    return f"{yr:04d}-{mo:02d}-{dy:02d}"


def _as_date_range(val: Any) -> Optional[Tuple[Optional[str], Optional[str]]]:
    if not isinstance(val, (list, tuple)) or len(val) == 0:
        return None
    lo = _normalize_date_bound(val[0], is_upper=False)
    hi = _normalize_date_bound(val[1], is_upper=True) if len(val) >= 2 else None
    if lo is None and hi is None:
        return None
    return lo, hi


def _tonal_mode_of(item: Dict[str, Any]) -> Optional[int]:
    tm = item.get("tonal_mode")
    if tm in (0, 1):
        return int(tm)
    cam = str(item.get("camelot_code") or "").strip().upper()
    if cam.endswith("A"):
        return 0
    if cam.endswith("B"):
        return 1
    return None


def _camelot_mode_label(item: Dict[str, Any]) -> str:
    cam = str(item.get("camelot_code") or "").strip().upper()
    tm = _tonal_mode_of(item)
    mode_s = "Menor" if tm == 0 else ("Mayor" if tm == 1 else "")
    if cam and mode_s:
        return f"{cam} ({mode_s})"
    return cam or mode_s or "N/A"


# ---------------------------------------------------------------------------
# Esquema OpenAI Function-Calling (6 herramientas del agente musicólogo)
# ---------------------------------------------------------------------------

AGENT_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "resolve_library_entities",
            "description": (
                "Resuelve nombres aproximados o ambiguos de artistas, álbumes, canciones, "
                "géneros/etiquetas y macro-temas contra el catálogo real de la biblioteca. "
                "Úsala primero si el usuario menciona entidades específicas o con posibles erratas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "artists": {"type": "array", "items": {"type": "string"}, "description": "Nombres de artistas o bandas a buscar."},
                    "albums": {"type": "array", "items": {"type": "string"}, "description": "Títulos de álbumes a resolver."},
                    "tracks": {"type": "array", "items": {"type": "string"}, "description": "Títulos de canciones a localizar."},
                    "genres_or_tags": {"type": "array", "items": {"type": "string"}, "description": "Macro-géneros canónicos, subgéneros limpios o etiquetas Last.fm/audio."},
                    "themes": {"type": "array", "items": {"type": "string"}, "description": "Temas líricos o conceptos a mapear a macro-temas."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_tracks_hybrid",
            "description": (
                "Búsqueda híbrida tri-modal sobre toda la biblioteca: combina búsqueda semántica en letras "
                "(E5 768D + FTS5 + Cross-Encoder Reranker), búsqueda acústica/sonora (CLAP 512D centrado + DSP) "
                "y filtros exactos de metadatos, BPM, Camelot, energía, año de lanzamiento, fecha de añadido a la librería (file_added_at), "
                "Plex (rating/estrellas) y Last.fm (scrobbles)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "lyric_query": {"type": "string", "description": "Descripción semántica o temática del contenido de la letra, historia o metáforas."},
                    "acoustic_query": {"type": "string", "description": "Descripción de sonido, timbre, instrumentación, atmósfera sonora o energía musical."},
                    "artists": {"type": "array", "items": {"type": "string"}, "description": "Incluir solo pistas de estos artistas."},
                    "exclude_artists": {"type": "array", "items": {"type": "string"}, "description": "Excluir pistas de estos artistas."},
                    "albums": {"type": "array", "items": {"type": "string"}, "description": "Filtrar por estos álbumes."},
                    "genres": {"type": "array", "items": {"type": "string"}, "description": "Filtrar por macro-géneros canónicos, subgéneros limpios o géneros."},
                    "tags": {"type": "array", "items": {"type": "string"}, "description": "Filtrar por subgéneros limpios o etiquetas externas."},
                    "macro_themes": {"type": "array", "items": {"type": "string"}, "description": "Nombres o IDs de macro-temas líricos."},
                    "moods": {"type": "array", "items": {"type": "string"}, "description": "Tonos emocionales o estados de ánimo."},
                    "explicit_language": {"type": "string", "description": "Código ISO de idioma de la letra (ej. 'es', 'en', 'ja', 'fr')."},
                    "is_instrumental": {"type": "boolean", "description": "true solo instrumentales, false solo con letra/voz."},
                    "bpm_range": {"type": "array", "items": {"type": "number"}, "description": "Rango [min_bpm, max_bpm]. Usa 0 o número grande si un extremo es abierto."},
                    "energy_range": {"type": "array", "items": {"type": "number"}, "description": "Rango [min, max] de intensidad acústica percibida (0.0 a 1.0)."},
                    "brightness_range": {"type": "array", "items": {"type": "number"}, "description": "Rango [min_hz, max_hz] de centroide espectral (oscuro <1800, brillante >2800)."},
                    "dynamic_range_min": {"type": "number", "description": "Rango dinámico mínimo en dB (ej. 14 para másters muy dinámicos)."},
                    "camelot_keys": {"type": "array", "items": {"type": "string"}, "description": "Códigos Camelot (ej. '8A', '5B') o modo ('minor', 'major', 'menor', 'mayor')."},
                    "duration_seconds_range": {"type": "array", "items": {"type": "number"}, "description": "Duración en segundos [min_s, max_s]."},
                    "poetic_density_range": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Rango [min, max] de densidad poética lírica (0.0 a 1.0; alta densidad >= 0.65).",
                    },
                    "year_range": {"type": "array", "items": {"type": "integer"}, "description": "Años de lanzamiento del disco [min_year, max_year]."},
                    "added_date_range": {
                        "type": "array",
                        "items": {"type": ["string", "null"]},
                        "description": "Rango de fecha en que el archivo se añadió a la librería [fecha_min, fecha_max] en formato 'YYYY-MM-DD', 'YYYY-MM' o 'YYYY' (usa null para extremo abierto). Distinto de year_range.",
                    },
                    "added_within_days": {
                        "type": "integer",
                        "description": "Filtrar solo pistas añadidas a la biblioteca en los últimos N días (ej. 30, 90, 180, 365).",
                    },
                    "last_played_date_range": {
                        "type": "array",
                        "items": {"type": ["string", "null"]},
                        "description": "Rango de fecha de última reproducción en Last.fm [fecha_min, fecha_max] ('YYYY-MM-DD', 'YYYY-MM' o 'YYYY'). Distinto de added_date_range.",
                    },
                    "last_played_within_days": {
                        "type": "integer",
                        "description": "Filtrar pistas reproducidas en Last.fm en los últimos N días (ej. 30, 90, 180).",
                    },
                    "not_played_since_days": {
                        "type": "integer",
                        "description": "Filtrar pistas que sí tienen scrobbles (>0) pero cuya última escucha en Last.fm fue hace más de N días (ej. 365 para favoritos en barbecho).",
                    },
                    "played_date_range": {
                        "type": "array",
                        "items": {"type": ["string", "null"]},
                        "description": (
                            "Rango cronológico histórico en el historial real de `user_scrobbles` [fecha_min, fecha_max] "
                            "('YYYY-MM-DD', 'YYYY-MM' o 'YYYY'). Encuentra pistas reproducidas durante ese periodo "
                            "aunque se volvieran a escuchar después (a diferencia de `last_played_date_range`, que solo mira la última fecha)."
                        ),
                    },
                    "played_in_period_min_plays": {
                        "type": "integer",
                        "description": "Mínimo de scrobbles registrados específicamente dentro de `played_date_range` (por defecto 1).",
                    },
                    "min_rating": {"type": "number", "description": "Valoración Plex mínima (0 a 5 estrellas)."},
                    "max_rating": {"type": "number", "description": "Valoración Plex máxima (0 a 5 estrellas)."},
                    "only_unrated": {"type": "boolean", "description": "true para pistas sin puntuar en Plex (rating == 0)."},
                    "only_favorites": {"type": "boolean", "description": "true para favoritas (rating >= 4.0)."},
                    "only_unplayed": {"type": "boolean", "description": "true para pistas con 0 reproducciones (Last.fm == 0)."},
                    "min_play_count": {"type": "integer", "description": "Mínimo de reproducciones en Last.fm."},
                    "max_play_count": {"type": "integer", "description": "Máximo de reproducciones en Last.fm (ej. 0 o 1)."},
                    "is_live": {"type": "boolean", "description": "true para grabaciones en directo/live, false para estudio."},
                    "dynamic_range_max": {"type": "number", "description": "Rango dinámico máximo en dB (ej. 7.0 para másters densos/comprimidos)."},
                    "odd_or_ternary_meter": {"type": "boolean", "description": "true para compases irregulares o ternarios (3/4, 5/4, 7/8 o meter_complexity >= 0.30)."},
                    "meter_complexity_min": {"type": "number", "description": "Complejidad métrica mínima (0.0 a 1.0, ej. 0.32)."},
                    "beat_stability_range": {"type": "array", "items": {"type": "number"}, "description": "Rango [min, max] de estabilidad de pulso (0.0 orgánico/rubato a 1.0 metronómico)."},
                    "harmonic_ratio_min": {"type": "number", "description": "Proporción armónica mínima (0.0 a 1.0, ej. 0.80 para acústico/tonal)."},
                    "percussive_ratio_min": {"type": "number", "description": "Proporción percusiva mínima (0.0 a 1.0, ej. 0.24 para ritmos marcados)."},
                    "structural_variation_min": {"type": "number", "description": "Variación estructural temporal mínima (clap_temporal_variation, ej. 0.10 para temas progresivos/cambiantes)."},
                    "lufs_range": {"type": "array", "items": {"type": "number"}, "description": "Rango aproximado [min_lufs, max_lufs] (ej. [-40, -16] para másters abiertos sin loudness war)."},
                    "has_audio_llm_notes": {"type": "boolean", "description": "true para limitar a pistas con análisis guardado del Laboratorio Acústico (AudioLab)."},
                    "only_active_galaxy_selection": {"type": "boolean", "description": "true para restringir a las pistas actualmente seleccionadas en la galaxia 3D."},
                    "sort_by": {
                        "type": "string",
                        "enum": [
                            "relevance", "most_played", "most_played_in_period", "highest_rated", "fastest_bpm",
                            "slowest_bpm", "most_poetic", "highest_energy", "most_dynamic",
                            "newest", "oldest", "recently_added", "earliest_added",
                            "recently_played", "longest_unplayed", "most_progressive", "most_complex_meter",
                        ],
                        "description": (
                            "Criterio de ordenación ('newest'/'oldest'=año disco; 'recently_added'/'earliest_added'=alta en disco; "
                            "'recently_played'/'longest_unplayed'=última escucha Last.fm; 'most_played_in_period'=más escuchadas dentro de played_date_range)."
                        ),
                    },
                    "limit": {"type": "integer", "description": "Máximo de resultados detallados a inspeccionar (por defecto 18, máximo 35)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_entity_profile_and_stats",
            "description": (
                "Obtiene el perfil estadístico, temático y acústico completo de un artista, un álbum "
                "(incluyendo su análisis conceptual holístico de lyric_albums si existe), un género o de toda la biblioteca ('global'). "
                "NOTA: Para entity_type='artist' YA incluye 'discography_by_album' con el desglose temático, emocional y acústico "
                "completo de TODOS los álbumes del artista; no llames después a un solo álbum individual si te preguntan por su discografía. "
                "Si un nombre coincide tanto con un artista como con un álbum homónimo, prioriza entity_type='artist' salvo que el usuario pida explícitamente el álbum/disco."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_type": {"type": "string", "enum": ["artist", "album", "genre", "sub_topic", "global"], "description": "Tipo de entidad a perfilar ('sub_topic' incluye comparativa automática frente a su macro-tema padre)."},
                    "entity_name": {"type": "string", "description": "Nombre del artista, álbum, género o sub-tema (vacío para 'global' o sub-tema activo)."},
                },
                "required": ["entity_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_similar_or_contrasting_music",
            "description": (
                "Calcula centroides vectoriales en espacio CLAP 512D centrado (audio) y/o E5 768D (letras) "
                "a partir de canciones, artistas o álbumes semilla, con opción de restar referencias negativas "
                "o desplazar la energía y temática lírica."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "seed_track_ids": {"type": "array", "items": {"type": "integer"}, "description": "IDs de pistas semilla positivas."},
                    "seed_artists": {"type": "array", "items": {"type": "string"}, "description": "Artistas semilla positivos."},
                    "seed_albums": {"type": "array", "items": {"type": "string"}, "description": "Álbumes semilla positivos."},
                    "negative_track_ids": {"type": "array", "items": {"type": "integer"}, "description": "IDs de pistas a alejar (contraste negativo)."},
                    "negative_artists": {"type": "array", "items": {"type": "string"}, "description": "Artistas de referencia a evitar/contrastar."},
                    "similarity_dimension": {"type": "string", "enum": ["both", "lyrics", "audio", "lastfm_collab"], "description": "Dimensión de similitud: CLAP/E5 o grafo colaborativo Last.fm local."},
                    "use_lastfm_graph": {"type": "boolean", "description": "true para combinar la similitud vectorial con vecinos colaborativos de Last.fm en la biblioteca."},
                    "target_energy_shift": {"type": "string", "enum": ["same", "more_energetic", "softer"], "description": "Desplazamiento deseado de intensidad acústica."},
                    "target_lyric_theme": {"type": "string", "description": "Matiz o tema lírico hacia el que orientar la recomendación."},
                    "exclude_seed_artists": {"type": "boolean", "description": "true para descubrir otros artistas distintos a las semillas."},
                    "genres": {"type": "array", "items": {"type": "string"}, "description": "Opcional: limitar recomendaciones a estos macro-géneros, subgéneros o géneros."},
                    "added_date_range": {
                        "type": "array",
                        "items": {"type": ["string", "null"]},
                        "description": "Opcional: limitar recomendaciones a pistas añadidas a la librería en el rango [fecha_min, fecha_max] ('YYYY-MM-DD', 'YYYY-MM' o 'YYYY').",
                    },
                    "only_unplayed": {"type": "boolean", "description": "true para recomendar solo pistas no reproducidas."},
                    "only_unrated": {"type": "boolean", "description": "true para recomendar solo pistas sin puntuar en Plex."},
                    "is_live": {"type": "boolean", "description": "Opcional: true solo en directo, false solo estudio."},
                    "limit": {"type": "integer", "description": "Cantidad de pistas a devolver (por defecto 15)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_library_entities",
            "description": (
                "Compara de 2 a 4 artistas, álbumes o géneros lado a lado calculando métricas DSP, "
                "distribución de macro-temas y tonos, escuchas, valoración y similitud coseno acústica (CLAP) y lírica (E5)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_type": {"type": "string", "enum": ["artist", "album", "genre", "sub_topic"], "description": "Tipo de entidades a comparar."},
                    "entity_names": {"type": "array", "items": {"type": "string"}, "description": "Lista de 2 a 4 nombres a comparar."},
                },
                "required": ["entity_type", "entity_names"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_full_track_lyrics",
            "description": (
                "Recupera la letra íntegra desde SQLite junto con metadatos completos para analizar "
                "metáforas, narrativa o citar versos exactos de hasta 5 canciones concretas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "track_ids": {"type": "array", "items": {"type": "integer"}, "description": "Lista de hasta 5 track_id a leer completos."},
                },
                "required": ["track_ids"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Caja de herramientas ejecutables sobre rag_bundle + SQLite
# ---------------------------------------------------------------------------


DEFAULT_RAG_FUSION_WEIGHTS: Dict[str, float] = {
    "w_stanza": 0.82,
    "w_e5": 0.72,
    "w_bm25": 0.28,
    "w_lyric_hybrid": 0.52,
    "w_acoustic_hybrid": 0.48,
    "w_reranker": 0.58,
    "top_rerank_n": 40.0,
    "enable_reranker": 1.0,
}


class LibraryAgentToolbox:
    """Ejecuta herramientas agénticas sobre el bundle RAG y acumula evidencia trazable."""

    def __init__(
        self,
        bundle: Dict[str, Any],
        db_path: Path = DB_PATH,
        top_k: int = 40,
        macro_theme_id_default: Optional[int] = None,
        active_galaxy_track_ids: Optional[List[int]] = None,
        topic_id_default: Optional[int] = None,
        fusion_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.fusion_weights: Dict[str, float] = dict(DEFAULT_RAG_FUSION_WEIGHTS)
        if fusion_weights:
            for k, v in fusion_weights.items():
                if k in self.fusion_weights and v is not None:
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(fv):
                        continue
                    if k in ("w_stanza", "w_reranker"):
                        fv = max(0.0, min(1.0, fv))
                    elif k == "top_rerank_n":
                        fv = float(max(1, min(200, int(fv))))
                    elif k == "enable_reranker":
                        fv = 1.0 if fv >= 0.5 else 0.0
                    else:
                        fv = max(0.0, fv)
                    self.fusion_weights[k] = fv
        self.bundle = bundle
        self.db_path = db_path
        self.top_k = max(1, min(300, int(top_k)))
        self.macro_theme_id_default = macro_theme_id_default
        self.topic_id_default: Optional[int] = int(topic_id_default) if topic_id_default is not None else None
        if self.topic_id_default is not None:
            topic_info = fetch_topic_scope_info(self.topic_id_default, db_path=db_path)
            self.topic_scope_track_ids: Optional[set[int]] = set(topic_info.get("track_ids") or ())
            self.topic_scope_name: str = str(topic_info.get("name") or "")
        else:
            self.topic_scope_track_ids = None
            self.topic_scope_name = ""
        self.active_galaxy_set: Optional[set[int]] = (
            {int(x) for x in active_galaxy_track_ids}
            if active_galaxy_track_ids
            else None
        )

        self.corpus: List[Dict[str, Any]] = bundle.get("corpus") or []
        self.n_tracks = len(self.corpus)
        self.id_to_pos: Dict[int, int] = {
            int(it["id"]): idx for idx, it in enumerate(self.corpus)
        }
        self.emb_matrix: np.ndarray = bundle.get("emb_matrix")
        self.e5_centered_matrix: Optional[np.ndarray] = bundle.get("e5_centered_matrix")
        self.e5_is_centered: bool = bool(bundle.get("e5_is_centered", False))
        self.lyric_valid_mask: Optional[np.ndarray] = bundle.get("lyric_valid_mask")
        self.chunk_emb_matrix: Optional[np.ndarray] = bundle.get("chunk_emb_matrix")
        self.chunk_texts: List[str] = bundle.get("chunk_texts") or []
        self.track_chunk_ranges: Optional[np.ndarray] = bundle.get("track_chunk_ranges")
        self.clap_matrix: Optional[np.ndarray] = bundle.get("clap_matrix")
        self.clap_valid_mask: Optional[np.ndarray] = bundle.get("clap_valid_mask")

        self.artist_catalog: List[Dict[str, Any]] = bundle.get("artist_catalog") or []
        self.album_catalog: List[Dict[str, Any]] = bundle.get("album_catalog") or []
        self.track_catalog: List[Dict[str, Any]] = bundle.get("track_catalog") or []
        self.genre_catalog: List[Dict[str, Any]] = bundle.get("genre_catalog") or []
        self.album_profile_by_key: Dict[Tuple[str, str], Dict[str, Any]] = (
            bundle.get("album_profile_by_key") or {}
        )
        self.album_profiles_by_album_norm: Dict[str, List[Dict[str, Any]]] = (
            bundle.get("album_profiles_by_album_norm") or {}
        )

        self.retrieval_steps: List[str] = []
        self.detected_filters: Dict[str, Any] = {}
        self.evidence_scores: Dict[int, float] = {}
        self.evidence_order: List[int] = []
        self.primary_result_ids: List[int] = []
        self._call_cache: Dict[str, Dict[str, Any]] = {}
        self._prev_search_id_sets: List[set[int]] = []

    def add_step(self, label: str) -> None:
        self.retrieval_steps.append(f"Paso {len(self.retrieval_steps) + 1} {label}")

    def register_tracks(
        self,
        scored_positions: Sequence[Tuple[float, int]],
        replace_primary: bool = True,
        max_register: int = 250,
    ) -> None:
        registered_now: List[int] = []
        for sc, idx in scored_positions[:max_register]:
            if 0 <= idx < self.n_tracks:
                tid = int(self.corpus[idx]["id"])
                prev = self.evidence_scores.get(tid)
                if prev is None or sc > prev:
                    self.evidence_scores[tid] = float(sc)
                if tid not in self.evidence_order:
                    self.evidence_order.append(tid)
                registered_now.append(tid)
        if replace_primary and registered_now:
            self.primary_result_ids = registered_now

    def build_matched_outputs(self) -> Tuple[List[Dict[str, Any]], List[int]]:
        ordered_ids: List[int] = []
        seen: set[int] = set()
        for tid in self.primary_result_ids + self.evidence_order:
            if tid not in seen:
                seen.add(tid)
                ordered_ids.append(tid)
            if len(ordered_ids) >= 250:
                break

        matched_tracks: List[Dict[str, Any]] = []
        for tid in ordered_ids[: self.top_k]:
            pos = self.id_to_pos.get(tid)
            if pos is None:
                continue
            sc = self.evidence_scores.get(tid, 0.5)
            matched_tracks.append(serialize_matched_track(sc, self.corpus[pos]))
        return matched_tracks, ordered_ids[:250]

    # ---- Resolución contra catálogos ----

    def _match_catalog_entries(
        self,
        queries: Sequence[str],
        catalog: List[Dict[str, Any]],
        max_per_query: int = 2,
    ) -> List[Dict[str, Any]]:
        matched: List[Dict[str, Any]] = []
        seen_norms: set[str] = set()
        for raw_q in queries:
            q_lit = _norm_text(raw_q)
            q_alnum = _norm_alnum(raw_q)
            if not q_lit or len(q_lit) < 2:
                continue
            scored: List[Tuple[float, Dict[str, Any]]] = []
            for entry in catalog:
                nk = entry.get("norm_key") or ""
                rkeys = entry.get("raw_norm_keys") or set()
                aliases = entry.get("aliases") or ()
                best = 0.0
                if q_lit == nk or q_lit in rkeys:
                    best = 1.0
                elif q_alnum in aliases:
                    best = 0.96
                elif len(q_alnum) >= 4 and any(q_alnum == al for al in aliases):
                    best = 0.95
                elif len(q_alnum) >= 4 and (q_alnum in nk or (len(nk) >= 4 and nk in q_alnum)):
                    shorter = min(len(q_alnum), len(nk))
                    longer = max(len(q_alnum), len(nk), 1)
                    best = 0.80 + 0.12 * (shorter / longer)
                else:
                    # Comparación difusa solo si comparten primera letra o longitud razonable
                    ratio = SequenceMatcher(None, q_lit, nk).ratio()
                    if ratio >= 0.78:
                        best = ratio * 0.90
                if best > 0.0:
                    scored.append((best, entry))
            if not scored:
                continue
            scored.sort(key=lambda x: (-x[0], -len(x[1].get("indices") or ())))
            # Si existe coincidencia exacta o por alias (>=0.95), evitar expandir con subcadenas/difusas (ej. "Death Metal" -> "Metal")
            min_accept = 0.95 if scored[0][0] >= 0.95 else 0.0
            added = 0
            for sc, ent in scored:
                if sc < min_accept:
                    break
                nk = ent["norm_key"]
                if nk not in seen_norms:
                    seen_norms.add(nk)
                    matched.append(ent)
                    added += 1
                    if added >= max_per_query:
                        break
        return matched

    def _indices_for_artists(self, names: Sequence[str]) -> Tuple[set[int], List[str]]:
        if not names:
            return set(), []
        entries = self._match_catalog_entries(names, self.artist_catalog, max_per_query=2)
        idxs: set[int] = set()
        labels: List[str] = []
        for ent in entries:
            idxs.update(ent.get("indices") or ())
            labels.append(ent["canonical"])
        if not idxs:
            # Respaldo por subcadena normalizada si un artista ignorado o atípico no estaba en catálogo
            q_norms = [_norm_text(n) for n in names if _norm_text(n)]
            for i, it in enumerate(self.corpus):
                an = _norm_text(it.get("artist") or "")
                if any(qn == an or (len(qn) >= 4 and qn in an) for qn in q_norms):
                    idxs.add(i)
            labels = list(names)
        return idxs, labels

    def _indices_for_albums(self, names: Sequence[str]) -> Tuple[set[int], List[str]]:
        if not names:
            return set(), []
        entries = self._match_catalog_entries(names, self.album_catalog, max_per_query=2)
        idxs: set[int] = set()
        labels: List[str] = []
        for ent in entries:
            idxs.update(ent.get("indices") or ())
            labels.append(ent["canonical"])
        if not idxs:
            q_norms = [_norm_text(n) for n in names if _norm_text(n)]
            for i, it in enumerate(self.corpus):
                aln = _norm_text(it.get("album") or "")
                if any(qn == aln or (len(qn) >= 4 and qn in aln) for qn in q_norms):
                    idxs.add(i)
            labels = list(names)
        return idxs, labels

    def _indices_for_genres(self, names: Sequence[str]) -> Tuple[set[int], List[str]]:
        if not names:
            return set(), []
        entries = self._match_catalog_entries(names, self.genre_catalog, max_per_query=2)
        idxs: set[int] = set()
        labels: List[str] = []
        covered_norms: set[str] = set()
        for ent in entries:
            idxs.update(ent.get("indices") or ())
            labels.append(ent["canonical"])
            covered_norms.add(_norm_text(ent.get("norm_key") or ""))
            for al in (ent.get("aliases") or ()):
                covered_norms.add(_norm_text(al))

        missing_norms = [
            _norm_text(n)
            for n in names
            if _norm_text(n)
            and _norm_text(n) not in covered_norms
            and _norm_alnum(n) not in covered_norms
        ]
        # Ampliar por etiquetas externas/genre/taxonomía saneada si algún término no existía en genre_catalog
        if missing_norms:
            for i, it in enumerate(self.corpus):
                if i in idxs:
                    continue
                g_low = _norm_text(it.get("genre") or "")
                mg_low = _norm_text(it.get("macro_genre") or "")
                subs_low = [_norm_text(sg) for sg in (it.get("clean_subgenres") or [])]
                tags_low = [_norm_text(tg) for tg in (it.get("external_tags") or [])]
                if any(
                    qn == g_low
                    or qn == mg_low
                    or (len(qn) >= 4 and (qn in g_low or qn in mg_low))
                    or any(qn == sg or (len(qn) >= 4 and qn in sg) for sg in subs_low)
                    or any(qn == tg or (len(qn) >= 4 and qn in tg) for tg in tags_low)
                    for qn in missing_norms
                ):
                    idxs.add(i)
        return idxs, labels or list(names)

    def _resolve_macro_theme_ids(self, theme_inputs: Sequence[str]) -> Tuple[set[int], List[str]]:
        mids: set[int] = set()
        names: List[str] = []
        for raw in theme_inputs:
            s = str(raw or "").strip()
            if not s:
                continue
            if s.isdigit():
                mid = int(s)
                if mid in MACRO_THEME_BY_ID:
                    mids.add(mid)
                    names.append(MACRO_THEME_BY_ID[mid]["name"])
                continue
            qn = _norm_text(s)
            best_mid = None
            best_sc = 0.0
            for tid, mobj in MACRO_THEME_BY_ID.items():
                mn = _norm_text(mobj["name"])
                md = _norm_text(mobj["description"])
                if qn == mn or qn == _norm_text(mobj["slug"]):
                    best_mid = tid
                    best_sc = 1.0
                    break
                if qn in mn or mn in qn:
                    sc = 0.9
                elif qn in md:
                    sc = 0.78
                else:
                    sc = SequenceMatcher(None, qn, mn).ratio()
                if sc > best_sc and sc >= 0.55:
                    best_sc = sc
                    best_mid = tid
            if best_mid is not None:
                mids.add(best_mid)
                names.append(MACRO_THEME_BY_ID[best_mid]["name"])
        return mids, names

    @staticmethod
    def _compact_track_view(
        item: Dict[str, Any],
        score: float = 0.0,
        matched_stanza: str = "",
        lastfm_neighbor: bool = False,
        period_scrobble_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        stanza_clean = re.sub(r"\s+", " ", str(matched_stanza or "")).strip()[:420]
        plain_snip = re.sub(r"\s+", " ", str(item.get("plain_snippet") or "")).strip()[:280]
        out: Dict[str, Any] = {
            "track_id": int(item["id"]),
            "title": str(item.get("title") or ""),
            "artist": str(item.get("artist") or ""),
            "album": str(item.get("album") or ""),
            "year": int(item["year"]) if item.get("year") is not None else None,
            "genre": str(item.get("genre") or ""),
            "macro_genre": str(item.get("macro_genre") or ""),
            "subgenres": [str(s) for s in (item.get("clean_subgenres") or [])[:3]],
            "tags": list(item.get("external_tags") or [])[:6],
            "bpm": round(float(item.get("bpm") or 0.0), 1),
            "camelot": _camelot_mode_label(item),
            "intensity": compute_acoustic_intensity(item),
            "dynamic_range_db": round(float(item["dynamic_range_db"]), 1) if item.get("dynamic_range_db") is not None else None,
            "duration_sec": round(float(item.get("duration_sec") or 0.0), 1),
            "is_instrumental": bool(item.get("is_instrumental")),
            "user_rating": round(float(item.get("user_rating") or 0.0), 2),
            "user_play_count": int(item.get("user_play_count") or 0),
            "file_added_at": _extract_date_ymd(item.get("file_added_at")) or None,
            "language": str(item.get("language") or ""),
            "macro_theme": str(item.get("macro_theme_name") or ""),
            "sub_topics": list(item.get("sub_topics") or [])[:4],
            "emotional_tone": clean_tone_label(item.get("emotional_tone")),
            "lyric_valence": round(float(item["lyric_valence"]), 2) if item.get("lyric_valence") is not None else None,
            "poetic_density": round(float(item["poetic_density"]), 2) if item.get("poetic_density") is not None else None,
            "summary": str(item.get("summary") or "")[:360],
            "key_quote": str(item.get("key_quote") or "")[:220],
            "lyric_snippet": stanza_clean if stanza_clean else (plain_snip if not item.get("summary") else plain_snip[:160]),
            "role_in_album": str(item.get("role_in_album") or ""),
            "score": round(float(score), 4),
        }
        if item.get("is_live"):
            out["is_live"] = True
        lp_ymd = _extract_date_ymd(item.get("last_played_at"))
        if lp_ymd:
            out["last_played_at"] = lp_ymd
        bpb = item.get("beats_per_bar")
        if bpb is not None and int(bpb) != 4:
            out["beats_per_bar"] = int(bpb)
        mc = item.get("meter_complexity")
        if mc is not None and float(mc) >= 0.25:
            out["meter_complexity"] = round(float(mc), 2)
        bs = item.get("beat_stability")
        if bs is not None:
            out["beat_stability"] = round(float(bs), 2)
        hr = item.get("harmonic_ratio")
        if hr is not None:
            out["harmonic_ratio"] = round(float(hr), 2)
        pr = item.get("percussive_ratio")
        if pr is not None:
            out["percussive_ratio"] = round(float(pr), 2)
        sv = item.get("clap_temporal_variation")
        if sv is not None and float(sv) >= 0.08:
            out["structural_variation"] = round(float(sv), 3)
        lufs = item.get("lufs_integrated_approx")
        if lufs is not None:
            out["lufs"] = round(float(lufs), 1)
        al_notes = str(item.get("audio_llm_summary") or "").strip()
        if al_notes:
            out["audio_lab_notes"] = al_notes[:260]
        if lastfm_neighbor:
            out["lastfm_neighbor"] = True
        if period_scrobble_info:
            out["period_play_count"] = int(period_scrobble_info.get("period_plays") or 0)
            if period_scrobble_info.get("first_played_in_period"):
                out["first_played_in_period"] = str(period_scrobble_info["first_played_in_period"])
            if period_scrobble_info.get("last_played_in_period"):
                out["last_played_in_period"] = str(period_scrobble_info["last_played_in_period"])
        return out

    def _find_homonymous_artist(self, entity_name: str, album_track_count: int) -> Optional[Dict[str, Any]]:
        """Devuelve la entrada del artista homónimo si comparte nombre y supera en pistas al álbum."""
        target_norm = _norm_text(entity_name)
        if not target_norm:
            return None
        best_art: Optional[Dict[str, Any]] = None
        for art_entry in self.artist_catalog:
            if _norm_text(art_entry.get("canonical") or "") == target_norm:
                if best_art is None or len(art_entry.get("indices") or ()) > len(best_art.get("indices") or ()):
                    best_art = art_entry
        if best_art is not None and len(best_art.get("indices") or ()) > album_track_count:
            return best_art
        return None

    # ---- Tool 1: resolve_library_entities ----

    def tool_resolve_library_entities(self, args: Dict[str, Any]) -> Dict[str, Any]:
        artists_q = _as_str_list(args.get("artists"))
        albums_q = _as_str_list(args.get("albums"))
        tracks_q = _as_str_list(args.get("tracks"))
        genres_q = _as_str_list(args.get("genres_or_tags"))
        themes_q = _as_str_list(args.get("themes"))

        matched_artists = [
            {"canonical": e["canonical"], "track_count": len(e["indices"])}
            for e in self._match_catalog_entries(artists_q, self.artist_catalog, max_per_query=3)
        ]
        matched_artist_norms = {_norm_text(a["canonical"]) for a in matched_artists}

        has_homonymous = False
        matched_albums = []
        for e in self._match_catalog_entries(albums_q, self.album_catalog, max_per_query=3):
            artists_in_alb = Counter(str(self.corpus[i].get("artist") or "") for i in e["indices"] if self.corpus[i].get("artist"))
            alb_entry: Dict[str, Any] = {
                "canonical": e["canonical"],
                "track_count": len(e["indices"]),
                "top_artists": [a for a, _ in artists_in_alb.most_common(3)],
            }
            hom_art = self._find_homonymous_artist(e["canonical"], len(e["indices"]))
            if hom_art is not None:
                has_homonymous = True
                art_cnt = len(hom_art["indices"])
                alb_entry["homonymous_artist"] = {
                    "canonical": hom_art["canonical"],
                    "track_count": art_cnt,
                }
                hom_norm = _norm_text(hom_art["canonical"])
                if hom_norm not in matched_artist_norms:
                    matched_artists.append({
                        "canonical": hom_art["canonical"],
                        "track_count": art_cnt,
                    })
                    matched_artist_norms.add(hom_norm)
            matched_albums.append(alb_entry)

        matched_tracks = []
        for e in self._match_catalog_entries(tracks_q, self.track_catalog, max_per_query=3):
            for idx in e["indices"][:3]:
                it = self.corpus[idx]
                matched_tracks.append({
                    "track_id": int(it["id"]),
                    "title": str(it.get("title") or ""),
                    "artist": str(it.get("artist") or ""),
                    "album": str(it.get("album") or ""),
                    "year": it.get("year"),
                })
        # Respaldo literal en todo el corpus (incl. pistas tituladas intro/untitled excluidas del track_catalog)
        if tracks_q and not matched_tracks:
            q_norms = [_norm_text(t) for t in tracks_q if _norm_text(t)]
            for it in self.corpus:
                tn = _norm_text(it.get("title") or "")
                if any(qn == tn or (len(qn) >= 4 and qn in tn) for qn in q_norms):
                    matched_tracks.append({
                        "track_id": int(it["id"]),
                        "title": str(it.get("title") or ""),
                        "artist": str(it.get("artist") or ""),
                        "album": str(it.get("album") or ""),
                        "year": it.get("year"),
                    })
                    if len(matched_tracks) >= 8:
                        break

        matched_genres = [
            {"canonical": e["canonical"], "track_count": len(e["indices"])}
            for e in self._match_catalog_entries(genres_q, self.genre_catalog, max_per_query=3)
        ]
        mids, mnames = self._resolve_macro_theme_ids(themes_q)
        matched_themes = [
            {"macro_theme_id": mid, "name": MACRO_THEME_BY_ID[mid]["name"]}
            for mid in sorted(mids)
        ]
        # Si pidieron tags/subgéneros no presentes en genre_catalog, contar apariciones en external_tags y clean_subgenres
        matched_tags = []
        if genres_q:
            tag_counter: Counter = Counter()
            for gq in genres_q:
                gn = _norm_text(gq)
                for it in self.corpus:
                    for tg in list(it.get("external_tags") or []) + list(it.get("clean_subgenres") or []):
                        tgn = _norm_text(tg)
                        if gn == tgn or (len(gn) >= 4 and gn in tgn):
                            tag_counter[tg] += 1
            matched_tags = [{"tag": t, "track_count": c} for t, c in tag_counter.most_common(6)]

        self.add_step("(Agente -> Catálogo): Resolución de entidades en la biblioteca.")
        res: Dict[str, Any] = {
            "artists": matched_artists,
            "albums": matched_albums,
            "tracks": matched_tracks,
            "genres": matched_genres,
            "external_tags": matched_tags,
            "macro_themes": matched_themes,
        }
        if has_homonymous:
            res["disambiguation_note"] = (
                "Se detectó al menos un álbum homónimo cuyo nombre coincide con un artista que tiene más pistas en la biblioteca. "
                "Usa `entity_type='artist'` o `artists=[...]` salvo que el usuario haya pedido explícitamente el álbum, disco o EP."
            )
        return res

    # ---- Tool 2: search_tracks_hybrid ----

    def tool_search_tracks_hybrid(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if self.n_tracks == 0:
            return {"total_matching_filters": 0, "tracks": [], "note": "Biblioteca vacía."}

        lyric_query = str(args.get("lyric_query") or "").strip()
        acoustic_query = str(args.get("acoustic_query") or "").strip()
        artists_in = _as_str_list(args.get("artists"))
        exclude_artists_in = _as_str_list(args.get("exclude_artists"))
        albums_in = _as_str_list(args.get("albums"))
        genres_in = _as_str_list(args.get("genres"))
        tags_in = _as_str_list(args.get("tags"))
        macro_themes_in = _as_str_list(args.get("macro_themes"))
        moods_in = _as_str_list(args.get("moods"))
        explicit_lang = _norm_text(str(args.get("explicit_language") or ""))
        is_instrumental = args.get("is_instrumental")
        bpm_rng = _as_num_range(args.get("bpm_range"))
        energy_rng = _as_num_range(args.get("energy_range"))
        bright_rng = _as_num_range(args.get("brightness_range"))
        dr_min = float(args["dynamic_range_min"]) if args.get("dynamic_range_min") is not None else None
        camelot_in = _as_str_list(args.get("camelot_keys"))
        dur_rng = _as_num_range(args.get("duration_seconds_range"))
        poetic_rng = _as_num_range(args.get("poetic_density_range"))
        if poetic_rng is None and args.get("min_poetic_density") is not None:
            try:
                poetic_rng = (float(args["min_poetic_density"]), None)
            except Exception:
                poetic_rng = None
        year_rng = _as_num_range(args.get("year_range"))
        added_rng = _as_date_range(args.get("added_date_range"))
        added_within_days: Optional[int] = None
        if args.get("added_within_days") is not None:
            try:
                awd = int(args["added_within_days"])
                if awd > 0:
                    added_within_days = awd
            except Exception:
                added_within_days = None
        if added_within_days is not None:
            cutoff_ymd = (datetime.now(timezone.utc) - timedelta(days=added_within_days)).strftime("%Y-%m-%d")
            if added_rng is None:
                added_rng = (cutoff_ymd, None)
            else:
                lo_eff = max(cutoff_ymd, added_rng[0]) if added_rng[0] else cutoff_ymd
                added_rng = (lo_eff, added_rng[1])
        last_played_rng = _as_date_range(args.get("last_played_date_range"))
        last_played_within_days: Optional[int] = None
        if args.get("last_played_within_days") is not None:
            try:
                lpwd = int(args["last_played_within_days"])
                if lpwd > 0:
                    last_played_within_days = lpwd
            except Exception:
                last_played_within_days = None
        if last_played_within_days is not None:
            cutoff_lp = (datetime.now(timezone.utc) - timedelta(days=last_played_within_days)).strftime("%Y-%m-%d")
            if last_played_rng is None:
                last_played_rng = (cutoff_lp, None)
            else:
                lo_lp = max(cutoff_lp, last_played_rng[0]) if last_played_rng[0] else cutoff_lp
                last_played_rng = (lo_lp, last_played_rng[1])
        not_played_since_days: Optional[int] = None
        if args.get("not_played_since_days") is not None:
            try:
                npsd = int(args["not_played_since_days"])
                if npsd > 0:
                    not_played_since_days = npsd
            except Exception:
                not_played_since_days = None
        not_played_cutoff = (
            (datetime.now(timezone.utc) - timedelta(days=not_played_since_days)).strftime("%Y-%m-%d")
            if not_played_since_days is not None
            else None
        )
        played_rng = _as_date_range(args.get("played_date_range"))
        played_in_period_min_plays = 1
        if args.get("played_in_period_min_plays") is not None:
            try:
                played_in_period_min_plays = max(1, int(args["played_in_period_min_plays"]))
            except Exception:
                played_in_period_min_plays = 1
        period_scrobbles: Dict[int, Dict[str, Any]] = {}
        if played_rng is not None:
            period_scrobbles = fetch_scrobble_counts_by_track_in_range(
                played_rng[0],
                played_rng[1],
                db_path=self.db_path,
            )

        min_rating = float(args["min_rating"]) if args.get("min_rating") is not None else None
        max_rating = float(args["max_rating"]) if args.get("max_rating") is not None else None
        only_unrated = bool(args.get("only_unrated"))
        only_favorites = bool(args.get("only_favorites"))
        only_unplayed = bool(args.get("only_unplayed"))
        min_play_count = int(args["min_play_count"]) if args.get("min_play_count") is not None else None
        max_play_count = int(args["max_play_count"]) if args.get("max_play_count") is not None else None
        is_live_filter = args.get("is_live")
        dr_max = float(args["dynamic_range_max"]) if args.get("dynamic_range_max") is not None else None
        odd_or_ternary_meter = bool(args.get("odd_or_ternary_meter"))
        meter_complexity_min = (
            float(args["meter_complexity_min"]) if args.get("meter_complexity_min") is not None else None
        )
        beat_stab_rng = _as_num_range(args.get("beat_stability_range"))
        harmonic_ratio_min = (
            float(args["harmonic_ratio_min"]) if args.get("harmonic_ratio_min") is not None else None
        )
        percussive_ratio_min = (
            float(args["percussive_ratio_min"]) if args.get("percussive_ratio_min") is not None else None
        )
        structural_variation_min = (
            float(args["structural_variation_min"]) if args.get("structural_variation_min") is not None else None
        )
        lufs_rng = _as_num_range(args.get("lufs_range"))
        has_audio_llm_notes = args.get("has_audio_llm_notes")
        only_galaxy = bool(args.get("only_active_galaxy_selection"))
        sort_by = str(args.get("sort_by") or "relevance").strip().lower()
        limit = max(1, min(35, int(args.get("limit") or 18)))

        # Construcción de conjuntos por índice para filtros de entidades
        artist_idx_set, artist_labels = self._indices_for_artists(artists_in)
        excl_artist_set, excl_labels = self._indices_for_artists(exclude_artists_in)
        album_idx_set, album_labels = self._indices_for_albums(albums_in)
        genre_idx_set, genre_labels = self._indices_for_genres(genres_in)

        tag_norms = [_norm_text(t) for t in tags_in if _norm_text(t)]
        mood_norms = [_norm_text(m) for m in moods_in if _norm_text(m)]

        macro_ids: set[int] = set()
        macro_labels: List[str] = []
        if macro_themes_in:
            macro_ids, macro_labels = self._resolve_macro_theme_ids(macro_themes_in)
        elif (
            self.topic_scope_track_ids is None
            and self.macro_theme_id_default is not None
            and not artists_in
            and not albums_in
        ):
            macro_ids = {int(self.macro_theme_id_default)}
            if self.macro_theme_id_default in MACRO_THEME_BY_ID:
                macro_labels = [MACRO_THEME_BY_ID[self.macro_theme_id_default]["name"]]

        # Parseo de filtro Camelot / Modo
        req_camelots: set[str] = set()
        req_tonal_mode: Optional[int] = None
        for ck in camelot_in:
            cu = ck.strip().upper()
            if cu in ("MINOR", "MENOR", "A"):
                req_tonal_mode = 0
            elif cu in ("MAJOR", "MAYOR", "B"):
                req_tonal_mode = 1
            elif re.match(r"^(?:[1-9]|1[0-2])[AB]$", cu):
                req_camelots.add(cu)
            else:
                low_c = _norm_text(ck)
                if "minor" in low_c or "menor" in low_c:
                    req_tonal_mode = 0
                elif "major" in low_c or "mayor" in low_c:
                    req_tonal_mode = 1

        # Guardar detected_filters para la UI
        applied_filters: Dict[str, Any] = {}
        if artist_labels:
            applied_filters["artists"] = artist_labels
        if excl_labels:
            applied_filters["exclude_artists"] = excl_labels
        if album_labels:
            applied_filters["albums"] = album_labels
        if genre_labels:
            applied_filters["genres"] = genre_labels
        if tags_in:
            applied_filters["tags"] = tags_in
        if macro_labels:
            applied_filters["macro_themes"] = macro_labels
        if self.topic_scope_track_ids is not None:
            applied_filters["sub_topic"] = (
                self.topic_scope_name or f"Sub-tema #{self.topic_id_default}"
            )
        if moods_in:
            applied_filters["moods"] = moods_in
        if explicit_lang:
            applied_filters["language"] = explicit_lang
        if is_instrumental is not None:
            applied_filters["is_instrumental"] = bool(is_instrumental)
        if bpm_rng:
            applied_filters["bpm_range"] = [bpm_rng[0], bpm_rng[1]]
        if energy_rng:
            applied_filters["energy_range"] = [energy_rng[0], energy_rng[1]]
        if camelot_in:
            applied_filters["camelot_keys"] = camelot_in
        if poetic_rng is not None:
            applied_filters["poetic_density_range"] = [poetic_rng[0], poetic_rng[1]]
        if added_rng is not None:
            applied_filters["added_date_range"] = [added_rng[0], added_rng[1]]
        if added_within_days is not None:
            applied_filters["added_within_days"] = added_within_days
        if last_played_rng is not None:
            applied_filters["last_played_date_range"] = [last_played_rng[0], last_played_rng[1]]
        if last_played_within_days is not None:
            applied_filters["last_played_within_days"] = last_played_within_days
        if not_played_since_days is not None:
            applied_filters["not_played_since_days"] = not_played_since_days
        if played_rng is not None:
            applied_filters["played_date_range"] = [played_rng[0], played_rng[1]]
            if played_in_period_min_plays > 1:
                applied_filters["played_in_period_min_plays"] = played_in_period_min_plays
        if min_rating is not None:
            applied_filters["min_rating"] = min_rating
        if max_rating is not None:
            applied_filters["max_rating"] = max_rating
        if only_unrated:
            applied_filters["only_unrated"] = True
        if only_favorites:
            applied_filters["only_favorites"] = True
        if only_unplayed:
            applied_filters["only_unplayed"] = True
        if min_play_count is not None:
            applied_filters["min_play_count"] = min_play_count
        if max_play_count is not None:
            applied_filters["max_play_count"] = max_play_count
        if is_live_filter is not None:
            applied_filters["is_live"] = bool(is_live_filter)
        if dr_max is not None:
            applied_filters["dynamic_range_max"] = dr_max
        if odd_or_ternary_meter:
            applied_filters["odd_or_ternary_meter"] = True
        if meter_complexity_min is not None:
            applied_filters["meter_complexity_min"] = meter_complexity_min
        if beat_stab_rng is not None:
            applied_filters["beat_stability_range"] = [beat_stab_rng[0], beat_stab_rng[1]]
        if harmonic_ratio_min is not None:
            applied_filters["harmonic_ratio_min"] = harmonic_ratio_min
        if percussive_ratio_min is not None:
            applied_filters["percussive_ratio_min"] = percussive_ratio_min
        if structural_variation_min is not None:
            applied_filters["structural_variation_min"] = structural_variation_min
        if lufs_rng is not None:
            applied_filters["lufs_range"] = [lufs_rng[0], lufs_rng[1]]
        if has_audio_llm_notes is not None:
            applied_filters["has_audio_llm_notes"] = bool(has_audio_llm_notes)
        if lyric_query:
            applied_filters["lyric_query"] = lyric_query
        if acoustic_query:
            applied_filters["acoustic_query"] = acoustic_query
        self.detected_filters.update(applied_filters)

        # Filtrado estricto sobre las N pistas
        candidates: List[int] = []
        for idx, it in enumerate(self.corpus):
            if artists_in and idx not in artist_idx_set:
                continue
            if exclude_artists_in and idx in excl_artist_set:
                continue
            if albums_in and idx not in album_idx_set:
                continue
            if genres_in and idx not in genre_idx_set:
                continue
            if only_galaxy and self.active_galaxy_set is not None and int(it["id"]) not in self.active_galaxy_set:
                continue
            if macro_ids:
                if it.get("macro_theme_id") not in macro_ids:
                    continue
            if self.topic_scope_track_ids is not None and int(it["id"]) not in self.topic_scope_track_ids:
                continue
            if tag_norms:
                it_tags = {_norm_text(tg) for tg in (it.get("external_tags") or [])}
                it_tags.update(_norm_text(sg) for sg in (it.get("clean_subgenres") or []) if _norm_text(sg))
                mg_it = _norm_text(it.get("macro_genre") or "")
                if mg_it:
                    it_tags.add(mg_it)
                g_it = _norm_text(it.get("genre") or "")
                sub_it = [_norm_text(sb) for sb in (it.get("sub_topics") or [])]
                if not any(
                    tn in it_tags
                    or tn == g_it
                    or (len(tn) >= 4 and (tn in g_it or any(tn in x for x in it_tags) or any(tn in sb for sb in sub_it)))
                    for tn in tag_norms
                ):
                    continue
            if mood_norms:
                tone_n = _norm_text(clean_tone_label(it.get("emotional_tone")))
                sum_n = _norm_text(it.get("summary") or "")
                if not any(mn in tone_n or mn in sum_n for mn in mood_norms):
                    continue
            if explicit_lang:
                it_lang = _norm_text(it.get("language") or "")
                if it_lang != explicit_lang and not it_lang.startswith(explicit_lang[:2]):
                    continue
            if is_instrumental is True:
                if not it.get("is_instrumental"):
                    continue
            elif is_instrumental is False:
                if it.get("is_instrumental") or str(it.get("lyrics_status") or "") not in ("found", "synced"):
                    continue

            if bpm_rng is not None:
                bpm_v = float(it.get("bpm") or 0.0)
                if bpm_v <= 0.0:
                    continue
                if bpm_rng[0] is not None and bpm_v < bpm_rng[0]:
                    continue
                if bpm_rng[1] is not None and bpm_v > bpm_rng[1]:
                    continue

            if energy_rng is not None:
                inten_v = compute_acoustic_intensity(it)
                if inten_v is None:
                    continue
                if energy_rng[0] is not None and inten_v < energy_rng[0]:
                    continue
                if energy_rng[1] is not None and inten_v > energy_rng[1]:
                    continue

            if bright_rng is not None:
                cent_v = float(it.get("spectral_centroid_mean") or 0.0)
                if cent_v <= 0.0:
                    continue
                if bright_rng[0] is not None and cent_v < bright_rng[0]:
                    continue
                if bright_rng[1] is not None and cent_v > bright_rng[1]:
                    continue

            if dr_min is not None:
                dr_v = it.get("dynamic_range_db")
                if dr_v is None or float(dr_v) < dr_min:
                    continue
            if dr_max is not None:
                dr_v = it.get("dynamic_range_db")
                if dr_v is None or float(dr_v) > dr_max:
                    continue

            if is_live_filter is True:
                if not it.get("is_live"):
                    continue
            elif is_live_filter is False:
                if it.get("is_live"):
                    continue

            if odd_or_ternary_meter:
                bpb_v = it.get("beats_per_bar")
                mc_v = float(it.get("meter_complexity") or 0.0)
                is_odd = (bpb_v is not None and int(bpb_v) not in (0, 4)) or mc_v >= 0.30
                if not is_odd:
                    continue

            if meter_complexity_min is not None:
                mc_raw = it.get("meter_complexity")
                if mc_raw is None or float(mc_raw) < meter_complexity_min:
                    continue

            if beat_stab_rng is not None:
                bs_raw = it.get("beat_stability")
                if bs_raw is None:
                    continue
                bs_f = float(bs_raw)
                if beat_stab_rng[0] is not None and bs_f < beat_stab_rng[0]:
                    continue
                if beat_stab_rng[1] is not None and bs_f > beat_stab_rng[1]:
                    continue

            if harmonic_ratio_min is not None:
                hr_raw = it.get("harmonic_ratio")
                if hr_raw is None or float(hr_raw) < harmonic_ratio_min:
                    continue

            if percussive_ratio_min is not None:
                pr_raw = it.get("percussive_ratio")
                if pr_raw is None or float(pr_raw) < percussive_ratio_min:
                    continue

            if structural_variation_min is not None:
                sv_raw = it.get("clap_temporal_variation")
                if sv_raw is None or float(sv_raw) < structural_variation_min:
                    continue

            if lufs_rng is not None:
                lf_raw = it.get("lufs_integrated_approx")
                if lf_raw is None:
                    continue
                lf_f = float(lf_raw)
                if lufs_rng[0] is not None and lf_f < lufs_rng[0]:
                    continue
                if lufs_rng[1] is not None and lf_f > lufs_rng[1]:
                    continue

            if has_audio_llm_notes is True:
                if not str(it.get("audio_llm_summary") or "").strip():
                    continue
            elif has_audio_llm_notes is False:
                if str(it.get("audio_llm_summary") or "").strip():
                    continue

            if req_camelots or req_tonal_mode is not None:
                cam_u = str(it.get("camelot_code") or "").strip().upper()
                tm_v = _tonal_mode_of(it)
                if req_camelots and cam_u not in req_camelots:
                    continue
                if req_tonal_mode is not None and tm_v != req_tonal_mode:
                    continue

            if dur_rng is not None:
                dur_v = float(it.get("duration_sec") or 0.0)
                if dur_v <= 0.0:
                    continue
                if dur_rng[0] is not None and dur_v < dur_rng[0]:
                    continue
                if dur_rng[1] is not None and dur_v > dur_rng[1]:
                    continue

            if poetic_rng is not None:
                pd_v = it.get("poetic_density")
                if pd_v is None:
                    continue
                pd_f = float(pd_v)
                if poetic_rng[0] is not None and pd_f < poetic_rng[0]:
                    continue
                if poetic_rng[1] is not None and pd_f > poetic_rng[1]:
                    continue

            if year_rng is not None:
                yr_v = it.get("year")
                if yr_v is None:
                    continue
                if year_rng[0] is not None and int(yr_v) < int(year_rng[0]):
                    continue
                if year_rng[1] is not None and int(yr_v) > int(year_rng[1]):
                    continue

            if added_rng is not None:
                add_ymd = _extract_date_ymd(it.get("file_added_at"))
                if not add_ymd:
                    continue
                if added_rng[0] is not None and add_ymd < added_rng[0]:
                    continue
                if added_rng[1] is not None and add_ymd > added_rng[1]:
                    continue

            rat_v = float(it.get("user_rating") or 0.0)
            if only_unrated and rat_v > 0.0:
                continue
            if only_favorites and rat_v < 4.0:
                continue
            if min_rating is not None and rat_v < min_rating:
                continue
            if max_rating is not None and rat_v > max_rating:
                continue

            plays_v = int(it.get("user_play_count") or 0)
            if only_unplayed and plays_v > 0:
                continue
            if min_play_count is not None and plays_v < min_play_count:
                continue
            if max_play_count is not None and plays_v > max_play_count:
                continue

            if last_played_rng is not None:
                lp_ymd = _extract_date_ymd(it.get("last_played_at"))
                if not lp_ymd:
                    continue
                if last_played_rng[0] is not None and lp_ymd < last_played_rng[0]:
                    continue
                if last_played_rng[1] is not None and lp_ymd > last_played_rng[1]:
                    continue

            if not_played_cutoff is not None:
                lp_ymd = _extract_date_ymd(it.get("last_played_at"))
                if plays_v <= 0 or not lp_ymd or lp_ymd >= not_played_cutoff:
                    continue

            if played_rng is not None:
                p_info = period_scrobbles.get(int(it["id"]))
                if not p_info or int(p_info.get("period_plays") or 0) < played_in_period_min_plays:
                    continue

            candidates.append(idx)

        total_filtered = len(candidates)
        if total_filtered == 0:
            self.add_step("(Agente -> search_tracks_hybrid): 0 pistas cumplieron los filtros aplicados.")
            return {
                "total_matching_filters": 0,
                "tracks": [],
                "applied_filters": applied_filters,
            }

        cand_arr = np.array(candidates, dtype=np.int64)
        base_scores = np.zeros(len(candidates), dtype=np.float32)
        used_reranker = False
        acoustic_meta: Dict[str, Any] = {}

        # Puntuación lírica (E5 768D holístico + Multi-Vector MaxSim por estrofas + FTS5 BM25)
        lyric_scores = np.zeros(len(candidates), dtype=np.float32)
        best_stanza_by_pos: Dict[int, str] = {}
        if lyric_query:
            q_e5 = encode_e5_query(lyric_query)
            if self.emb_matrix is not None and self.emb_matrix.shape[0] == self.n_tracks:
                holistic_cos = (self.emb_matrix[cand_arr] @ q_e5).astype(np.float32)
                raw_cos = holistic_cos.copy()
                if (
                    self.chunk_emb_matrix is not None
                    and self.chunk_emb_matrix.shape[0] > 0
                    and self.track_chunk_ranges is not None
                    and len(self.track_chunk_ranges) == self.n_tracks
                    and len(self.chunk_texts) == self.chunk_emb_matrix.shape[0]
                ):
                    all_chunk_sims = self.chunk_emb_matrix @ q_e5
                    for loc_i, pos in enumerate(candidates):
                        c_start = int(self.track_chunk_ranges[pos, 0])
                        c_end = int(self.track_chunk_ranges[pos, 1])
                        if c_end > c_start:
                            sub_sims = all_chunk_sims[c_start:c_end]
                            best_rel = int(np.argmax(sub_sims))
                            best_sim = float(sub_sims[best_rel])
                            best_stanza_by_pos[pos] = self.chunk_texts[c_start + best_rel]
                            h_sim = float(holistic_cos[loc_i])
                            w_st = float(self.fusion_weights.get("w_stanza", 0.82))
                            combined_sim = w_st * best_sim + (1.0 - w_st) * h_sim
                            if combined_sim > h_sim:
                                raw_cos[loc_i] = combined_sim
                if self.lyric_valid_mask is not None and len(self.lyric_valid_mask) == self.n_tracks:
                    raw_cos = np.where(self.lyric_valid_mask[cand_arr], raw_cos, 0.0)
                e5_norm = np.clip((raw_cos - 0.55) / 0.45, 0.0, 1.0).astype(np.float32)
                if float(np.max(e5_norm)) <= 0.05:
                    e5_norm = np.clip(raw_cos, 0.0, 1.0).astype(np.float32)
            else:
                e5_norm = np.zeros(len(candidates), dtype=np.float32)

            fts_terms = [
                w for w in re.findall(r"[\wáéíóúñü'-]{3,}", lyric_query.lower())
                if w not in _SPANISH_STOPWORDS
            ]
            bm25_map = search_lyrics_fts_bm25(fts_terms, limit=180, db_path=self.db_path) if fts_terms else {}
            bm25_vec = np.array(
                [bm25_map.get(int(self.corpus[idx]["id"]), 0.0) for idx in candidates],
                dtype=np.float32,
            )
            w_e5 = float(self.fusion_weights.get("w_e5", 0.72))
            w_bm25 = float(self.fusion_weights.get("w_bm25", 0.28))
            lyric_scores = (w_e5 * e5_norm + w_bm25 * bm25_vec).astype(np.float32)

        # Puntuación acústica (CLAP centrado + prototipos + DSP)
        acoustic_scores = np.zeros(len(candidates), dtype=np.float32)
        if acoustic_query:
            full_ac_scores, acoustic_meta = score_acoustic_query(acoustic_query, self.bundle)
            acoustic_scores = full_ac_scores[cand_arr]

        # Combinación preliminar
        if lyric_query and acoustic_query:
            w_ly = float(self.fusion_weights.get("w_lyric_hybrid", 0.52))
            w_ac = float(self.fusion_weights.get("w_acoustic_hybrid", 0.48))
            base_scores = w_ly * lyric_scores + w_ac * acoustic_scores
        elif lyric_query:
            base_scores = lyric_scores
        elif acoustic_query:
            base_scores = acoustic_scores
        else:
            # Consulta puramente estructurada -> pequeño tie-breaker por calidad/escuchas
            base_scores = np.array(
                [
                    0.50
                    + min(0.25, float(self.corpus[idx].get("user_rating") or 0.0) * 0.05)
                    + min(0.25, np.log1p(max(0, int(self.corpus[idx].get("user_play_count") or 0))) * 0.05)
                    for idx in candidates
                ],
                dtype=np.float32,
            )

        # Reranker Neuronal Cross-Encoder BGE-v2-m3 sobre Top-N candidatos solo cuando hay consulta lírica
        enable_rr = bool(float(self.fusion_weights.get("enable_reranker", 1.0)) >= 0.5)
        if lyric_query and enable_rr and len(candidates) > 1:
            rerank_query_text = " | ".join(p for p in (lyric_query, acoustic_query) if p).strip()
            prelim_order = np.argsort(base_scores)[::-1]
            top_rerank_n = min(max(1, int(self.fusion_weights.get("top_rerank_n", 40))), len(candidates))
            rerank_local_idxs = prelim_order[:top_rerank_n]
            passage_texts: List[str] = []
            for loc_i in rerank_local_idxs:
                pos = candidates[int(loc_i)]
                it = self.corpus[pos]
                matched_stanza = best_stanza_by_pos.get(pos, "")
                txt = build_lyric_passage_text(
                    summary=str(it.get("summary") or ""),
                    themes=[str(it.get("macro_theme_name") or "")],
                    mood=clean_tone_label(it.get("emotional_tone")),
                    plain_lyrics=matched_stanza or str(it.get("plain_snippet") or ""),
                    subthemes=it.get("sub_topics") or [],
                    artist=str(it.get("artist") or ""),
                    title=str(it.get("title") or ""),
                    genre=str(it.get("genre") or ""),
                )
                passage_texts.append(txt)
            rr_scores = rerank_candidates(rerank_query_text, passage_texts, batch_size=32)
            if len(rr_scores) == top_rerank_n:
                used_reranker = True
                w_rr = float(self.fusion_weights.get("w_reranker", 0.58))
                base_scores[rerank_local_idxs] = (
                    w_rr * rr_scores + (1.0 - w_rr) * base_scores[rerank_local_idxs]
                )

        # Ordenación final respetando `sort_by`
        ranked_pairs: List[Tuple[float, int]] = [
            (float(base_scores[loc_i]), int(candidates[loc_i]))
            for loc_i in range(len(candidates))
        ]
        if sort_by != "relevance" and (lyric_query or acoustic_query) and len(ranked_pairs) > max(limit * 3, 60):
            # Mantener el bloque relevante antes de aplicar orden determinista por atributo
            ranked_pairs.sort(key=lambda x: -x[0])
            ranked_pairs = ranked_pairs[: max(limit * 3, 60)]

        if sort_by == "most_played_in_period" or (sort_by == "most_played" and played_rng is not None):
            ranked_pairs.sort(
                key=lambda x: (
                    -int((period_scrobbles.get(int(self.corpus[x[1]]["id"])) or {}).get("period_plays") or 0),
                    -int(self.corpus[x[1]].get("user_play_count") or 0),
                    -x[0],
                )
            )
        elif sort_by == "most_played":
            ranked_pairs.sort(key=lambda x: (-int(self.corpus[x[1]].get("user_play_count") or 0), -float(self.corpus[x[1]].get("user_rating") or 0.0), -x[0]))
        elif sort_by == "highest_rated":
            ranked_pairs.sort(key=lambda x: (-float(self.corpus[x[1]].get("user_rating") or 0.0), -int(self.corpus[x[1]].get("user_play_count") or 0), -x[0]))
        elif sort_by == "fastest_bpm":
            ranked_pairs.sort(key=lambda x: (-float(self.corpus[x[1]].get("bpm") or 0.0), -x[0]))
        elif sort_by == "slowest_bpm":
            ranked_pairs.sort(key=lambda x: (float(self.corpus[x[1]].get("bpm") or 9999.0), -x[0]))
        elif sort_by == "most_poetic":
            ranked_pairs.sort(key=lambda x: (-float(self.corpus[x[1]].get("poetic_density") or 0.0), -x[0]))
        elif sort_by == "highest_energy":
            ranked_pairs.sort(key=lambda x: (-float(compute_acoustic_intensity(self.corpus[x[1]]) or 0.0), -x[0]))
        elif sort_by == "most_dynamic":
            ranked_pairs.sort(key=lambda x: (-float(self.corpus[x[1]].get("dynamic_range_db") or 0.0), -x[0]))
        elif sort_by == "newest":
            ranked_pairs.sort(key=lambda x: (-int(self.corpus[x[1]].get("year") or 0), -x[0]))
        elif sort_by == "oldest":
            ranked_pairs.sort(key=lambda x: (int(self.corpus[x[1]].get("year") or 9999), -x[0]))
        elif sort_by == "recently_added":
            ranked_pairs.sort(
                key=lambda x: (
                    0 if _extract_date_ymd(self.corpus[x[1]].get("file_added_at")) else 1,
                    "" if not _extract_date_ymd(self.corpus[x[1]].get("file_added_at")) else str(self.corpus[x[1]].get("file_added_at") or ""),
                    x[0],
                ),
                reverse=True,
            )
            # Mantener pistas sin file_added_at siempre al final
            ranked_pairs.sort(key=lambda x: 0 if _extract_date_ymd(self.corpus[x[1]].get("file_added_at")) else 1)
        elif sort_by == "earliest_added":
            ranked_pairs.sort(
                key=lambda x: (
                    0 if _extract_date_ymd(self.corpus[x[1]].get("file_added_at")) else 1,
                    str(self.corpus[x[1]].get("file_added_at") or "9999-99-99"),
                    -x[0],
                )
            )
        elif sort_by == "recently_played":
            ranked_pairs.sort(
                key=lambda x: (
                    0 if _extract_date_ymd(self.corpus[x[1]].get("last_played_at")) else 1,
                    "" if not _extract_date_ymd(self.corpus[x[1]].get("last_played_at")) else str(_extract_date_ymd(self.corpus[x[1]].get("last_played_at"))),
                    x[0],
                ),
                reverse=True,
            )
            ranked_pairs.sort(key=lambda x: 0 if _extract_date_ymd(self.corpus[x[1]].get("last_played_at")) else 1)
        elif sort_by == "longest_unplayed":
            ranked_pairs.sort(
                key=lambda x: (
                    0 if _extract_date_ymd(self.corpus[x[1]].get("last_played_at")) else 1,
                    str(_extract_date_ymd(self.corpus[x[1]].get("last_played_at")) or "9999-99-99"),
                    -x[0],
                )
            )
        elif sort_by == "most_progressive":
            ranked_pairs.sort(key=lambda x: (-float(self.corpus[x[1]].get("clap_temporal_variation") or 0.0), -x[0]))
        elif sort_by == "most_complex_meter":
            ranked_pairs.sort(key=lambda x: (-float(self.corpus[x[1]].get("meter_complexity") or 0.0), -x[0]))
        else:
            ranked_pairs.sort(key=lambda x: -x[0])

        self.register_tracks(ranked_pairs, replace_primary=True, max_register=250)

        modes_used: List[str] = []
        if lyric_query:
            modes_used.append("E5-MaxSim+FTS5" if best_stanza_by_pos else "E5+FTS5")
        if acoustic_query:
            modes_used.append("CLAP-512D" if acoustic_meta.get("used_clap") else "DSP")
        if used_reranker:
            modes_used.append("Reranker BGE-v2-m3")
        if not modes_used:
            modes_used.append("Filtros SQL/DSP")
        self.add_step(
            f"(Agente -> search_tracks_hybrid · {' + '.join(modes_used)}): "
            f"{total_filtered} candidatas, devueltas top {min(limit, total_filtered)}."
        )

        out_tracks = [
            self._compact_track_view(
                self.corpus[idx],
                sc,
                matched_stanza=best_stanza_by_pos.get(idx, ""),
                period_scrobble_info=(
                    period_scrobbles.get(int(self.corpus[idx]["id"]))
                    if played_rng is not None
                    else None
                ),
            )
            for sc, idx in ranked_pairs[:limit]
        ]
        payload: Dict[str, Any] = {
            "total_matching_filters": total_filtered,
            "modes_used": modes_used,
            "acoustic_cues": acoustic_meta.get("matched_cues") or [],
            "tracks": out_tracks,
        }
        if played_rng is not None:
            payload["period_total_scrobbles"] = sum(
                int((period_scrobbles.get(int(self.corpus[idx]["id"])) or {}).get("period_plays") or 0)
                for _, idx in ranked_pairs
            )
        if total_filtered > len(out_tracks):
            payload["sample_note"] = (
                f"Mostrando solo las top {len(out_tracks)} de {total_filtered} pistas que cumplen los filtros; "
                "que una canción no aparezca en esta muestra NO significa que no exista en la biblioteca."
            )
        out_ids = {int(t["track_id"]) for t in out_tracks}
        if out_ids:
            has_high_overlap = any(
                (len(out_ids & prev_ids) / len(out_ids)) >= 0.85
                for prev_ids in self._prev_search_id_sets
                if prev_ids
            )
            if has_high_overlap:
                payload["overlap_note"] = (
                    "Esta búsqueda devolvió casi las mismas pistas que una llamada anterior. "
                    "Si buscas canciones o artistas concretos mencionados por el usuario, usa resolve_library_entities "
                    "o filtra por artists=[...]; si ya tienes suficiente contexto, redacta la respuesta final."
                )
            self._prev_search_id_sets.append(out_ids)
        return payload

    # ---- Tool 3 & Tool 5: perfilador reutilizable para entidad o comparación ----

    def _compute_entity_stats(
        self,
        entity_type: str,
        entity_name: str = "",
    ) -> Tuple[Optional[Dict[str, Any]], List[int]]:
        etype = (entity_type or "global").strip().lower()
        canonical_name = "Biblioteca Completa"
        indices: List[int] = []

        if etype == "global":
            indices = list(range(self.n_tracks))
        elif etype == "artist":
            idx_set, labels = self._indices_for_artists([entity_name])
            if not idx_set:
                return None, []
            indices = sorted(idx_set)
            canonical_name = labels[0] if labels else entity_name
        elif etype == "album":
            idx_set, labels = self._indices_for_albums([entity_name])
            if not idx_set:
                return None, []
            indices = sorted(idx_set)
            canonical_name = labels[0] if labels else entity_name
        elif etype == "genre":
            idx_set, labels = self._indices_for_genres([entity_name])
            if not idx_set:
                return None, []
            indices = sorted(idx_set)
            canonical_name = labels[0] if labels else entity_name
        elif etype == "sub_topic":
            q_sub = _norm_text(entity_name)
            if self.topic_scope_track_ids is not None and (
                not q_sub or q_sub == _norm_text(self.topic_scope_name)
            ):
                indices = [
                    i for i, it in enumerate(self.corpus)
                    if it.get("id") is not None and int(it["id"]) in self.topic_scope_track_ids
                ]
                canonical_name = self.topic_scope_name or entity_name or f"Sub-tema #{self.topic_id_default}"
            else:
                if not q_sub:
                    return None, []
                exact_idxs: List[int] = []
                partial_idxs: List[int] = []
                matched_lbls: Counter = Counter()
                for i, it in enumerate(self.corpus):
                    for sb in (it.get("sub_topics") or []):
                        sb_s = str(sb).strip()
                        sb_n = _norm_text(sb_s)
                        if not sb_n:
                            continue
                        if sb_n == q_sub:
                            exact_idxs.append(i)
                            matched_lbls[sb_s] += 1
                            break
                        if len(q_sub) >= 4 and (q_sub in sb_n or sb_n in q_sub):
                            partial_idxs.append(i)
                            matched_lbls[sb_s] += 1
                            break
                indices = exact_idxs if exact_idxs else partial_idxs
                if not indices:
                    return None, []
                canonical_name = matched_lbls.most_common(1)[0][0] if matched_lbls else entity_name
        else:
            return None, []

        macro_cnt: Counter = Counter()
        sub_cnt: Counter = Counter()
        mood_cnt: Counter = Counter()
        genre_cnt: Counter = Counter()
        subgenre_cnt: Counter = Counter()
        tag_cnt: Counter = Counter()
        lang_cnt: Counter = Counter()
        cam_cnt: Counter = Counter()
        artist_cnt: Counter = Counter()
        album_cnt: Counter = Counter()

        bpms: List[float] = []
        intensities: List[float] = []
        drs: List[float] = []
        valences: List[float] = []
        poetics: List[float] = []
        ratings: List[float] = []
        years: List[int] = []
        added_dates: List[str] = []
        added_year_cnt: Counter = Counter()
        last_played_dates: List[str] = []
        beat_stabs: List[float] = []
        meter_complexities: List[float] = []
        struct_vars: List[float] = []

        total_plays = 0
        analyzed_count = 0
        instrumental_count = 0
        live_count = 0
        unrated_played_count = 0
        favorites_unplayed_count = 0
        audio_lab_count = 0
        minor_count = 0
        major_count = 0

        for idx in indices:
            it = self.corpus[idx]
            if it.get("llm_status") == "analyzed":
                analyzed_count += 1
            if it.get("is_instrumental"):
                instrumental_count += 1
            if it.get("is_live"):
                live_count += 1
            if str(it.get("audio_llm_summary") or "").strip():
                audio_lab_count += 1
            plays_here = int(it.get("user_play_count") or 0)
            rating_here = float(it.get("user_rating") or 0.0)
            total_plays += plays_here
            if plays_here >= 3 and rating_here == 0.0:
                unrated_played_count += 1
            if rating_here >= 4.0 and plays_here == 0:
                favorites_unplayed_count += 1
            if rating_here > 0:
                ratings.append(rating_here)
            if it.get("year"):
                years.append(int(it["year"]))
            add_ymd = _extract_date_ymd(it.get("file_added_at"))
            if add_ymd:
                added_dates.append(add_ymd)
                added_year_cnt[int(add_ymd[:4])] += 1
            lp_ymd = _extract_date_ymd(it.get("last_played_at"))
            if lp_ymd:
                last_played_dates.append(lp_ymd)
            if it.get("beat_stability") is not None:
                beat_stabs.append(float(it["beat_stability"]))
            if it.get("meter_complexity") is not None:
                meter_complexities.append(float(it["meter_complexity"]))
            if it.get("clap_temporal_variation") is not None:
                struct_vars.append(float(it["clap_temporal_variation"]))
            if it.get("macro_theme_name"):
                macro_cnt[str(it["macro_theme_name"])] += 1
            for sb in (it.get("sub_topics") or []):
                if str(sb).strip():
                    sub_cnt[str(sb).strip()] += 1
            tone = clean_tone_label(it.get("emotional_tone"))
            if tone:
                mood_cnt[tone] += 1
            mg_val = str(it.get("macro_genre") or "").strip()
            if mg_val:
                genre_cnt[mg_val] += 1
            elif it.get("genre"):
                genre_cnt[str(it["genre"])] += 1
            for sg in (it.get("clean_subgenres") or [])[:6]:
                if str(sg).strip():
                    subgenre_cnt[str(sg).strip()] += 1
            for tg in (it.get("external_tags") or [])[:6]:
                tag_cnt[tg] += 1
            if it.get("language"):
                lang_cnt[str(it["language"]).lower()] += 1
            if it.get("camelot_code"):
                cam_cnt[str(it["camelot_code"]).upper()] += 1
            tm = _tonal_mode_of(it)
            if tm == 0:
                minor_count += 1
            elif tm == 1:
                major_count += 1
            if it.get("artist"):
                artist_cnt[str(it["artist"])] += 1
            if it.get("album"):
                album_cnt[str(it["album"])] += 1
            if float(it.get("bpm") or 0.0) > 0:
                bpms.append(float(it["bpm"]))
            inten = compute_acoustic_intensity(it)
            if inten is not None:
                intensities.append(float(inten))
            if it.get("dynamic_range_db") is not None:
                drs.append(float(it["dynamic_range_db"]))
            if it.get("lyric_valence") is not None:
                valences.append(float(it["lyric_valence"]))
            if it.get("poetic_density") is not None:
                poetics.append(float(it["poetic_density"]))

        # Perfiles conceptuales de álbumes vinculados + desglose cronológico por álbum para artistas
        linked_album_profiles: List[Dict[str, Any]] = []
        album_profile_by_norm: Dict[str, Dict[str, Any]] = {}
        discography_by_album: List[Dict[str, Any]] = []
        artist_album_buckets: List[List[int]] = []

        if etype == "album":
            ap_norm = _norm_text(canonical_name)
            for ap in (self.album_profiles_by_album_norm.get(ap_norm) or [])[:3]:
                linked_album_profiles.append({
                    "album_name": ap.get("album_name"),
                    "artist_name": ap.get("artist_name"),
                    "narrative_type": ap.get("narrative_type"),
                    "cohesion_score": ap.get("cohesion_score"),
                    "concept_summary": ap.get("concept_summary"),
                    "narrative_arc": ap.get("narrative_arc"),
                    "full_story": str(ap.get("full_story") or "")[:3500],
                    "story_acts": ap.get("story_acts") or [],
                    "emotional_progression": ap.get("emotional_progression"),
                    "recurring_motifs": ap.get("recurring_motifs"),
                    "track_roles": (ap.get("track_roles") or [])[:24],
                })
        elif etype == "artist":
            a_norm = _norm_text(canonical_name)
            for (ap_a, ap_alb), ap in self.album_profile_by_key.items():
                if ap_a == a_norm or a_norm in ap_a or ap_a in a_norm:
                    if ap_alb not in album_profile_by_norm:
                        album_profile_by_norm[ap_alb] = ap
                    linked_album_profiles.append({
                        "album_name": ap.get("album_name"),
                        "year": ap.get("year"),
                        "cohesion_score": ap.get("cohesion_score"),
                        "concept_summary": str(ap.get("concept_summary") or "")[:360],
                        "narrative_arc": str(ap.get("narrative_arc") or "")[:240],
                    })
                    if len(linked_album_profiles) >= 12:
                        break

            # Agrupar pistas reales del artista por álbum normalizado para devolver evolución álbum a álbum
            by_album_idxs: Dict[str, List[int]] = defaultdict(list)
            by_album_display: Dict[str, Counter] = defaultdict(Counter)
            for i in indices:
                alb_raw = str(self.corpus[i].get("album") or "").strip()
                if not alb_raw:
                    continue
                alb_k = _norm_text(alb_raw)
                by_album_idxs[alb_k].append(i)
                by_album_display[alb_k][alb_raw] += 1

            alb_entries: List[Tuple[int, int, str, List[int]]] = []
            for alb_k, a_idxs in by_album_idxs.items():
                yrs = [int(self.corpus[i]["year"]) for i in a_idxs if self.corpus[i].get("year")]
                min_yr = min(yrs) if yrs else 9999
                disp_name = by_album_display[alb_k].most_common(1)[0][0]
                alb_entries.append((min_yr, -len(a_idxs), disp_name, a_idxs))
            alb_entries.sort(key=lambda x: (x[0], x[1], x[2]))

            for min_yr, _, disp_name, a_idxs in alb_entries[:25]:
                a_macro: Counter = Counter()
                a_sub: Counter = Counter()
                a_mood: Counter = Counter()
                a_macro_genre: Counter = Counter()
                a_subgenres: Counter = Counter()
                a_bpms: List[float] = []
                a_added: List[str] = []
                a_plays = 0
                a_analyzed = 0
                for idx in a_idxs:
                    it_a = self.corpus[idx]
                    if it_a.get("llm_status") == "analyzed":
                        a_analyzed += 1
                    a_plays += int(it_a.get("user_play_count") or 0)
                    a_ymd = _extract_date_ymd(it_a.get("file_added_at"))
                    if a_ymd:
                        a_added.append(a_ymd)
                    if it_a.get("macro_theme_name"):
                        a_macro[str(it_a["macro_theme_name"])] += 1
                    for sb in (it_a.get("sub_topics") or []):
                        if str(sb).strip():
                            a_sub[str(sb).strip()] += 1
                    if int(it_a.get("macro_genre_id") or 0) > 0 and str(it_a.get("macro_genre") or "").strip():
                        a_macro_genre[str(it_a["macro_genre"]).strip()] += 1
                    for sg in (it_a.get("clean_subgenres") or [])[:4]:
                        if str(sg).strip():
                            a_subgenres[str(sg).strip()] += 1
                    tn = clean_tone_label(it_a.get("emotional_tone"))
                    if tn:
                        a_mood[tn] += 1
                    if float(it_a.get("bpm") or 0.0) > 0:
                        a_bpms.append(float(it_a["bpm"]))

                ap_match = album_profile_by_norm.get(_norm_text(disp_name))
                sorted_alb_tracks = sorted(
                    a_idxs,
                    key=lambda i: (
                        -int(self.corpus[i].get("user_play_count") or 0),
                        -float(self.corpus[i].get("user_rating") or 0.0),
                        -float(self.corpus[i].get("poetic_density") or 0.0),
                    ),
                )
                artist_album_buckets.append(sorted_alb_tracks)
                sample_tracks = [
                    {
                        "title": str(self.corpus[i].get("title") or ""),
                        "macro_theme": str(self.corpus[i].get("macro_theme_name") or ""),
                        "summary": str(self.corpus[i].get("summary") or "")[:160],
                    }
                    for i in sorted_alb_tracks[:3]
                ]
                alb_summary_obj: Dict[str, Any] = {
                    "album_name": disp_name,
                    "year": None if min_yr == 9999 else min_yr,
                    "added_date_range": [min(a_added), max(a_added)] if a_added else None,
                    "track_count": len(a_idxs),
                    "analyzed_lyrics_count": a_analyzed,
                    "total_scrobbles": a_plays,
                    "avg_bpm": round(float(np.mean(a_bpms)), 1) if a_bpms else None,
                    "top_macro_themes": [{"name": k, "count": c} for k, c in a_macro.most_common(3)],
                    "top_sub_topics": [k for k, _ in a_sub.most_common(5)],
                    "dominant_mood": a_mood.most_common(1)[0][0] if a_mood else "",
                    "sample_tracks": sample_tracks,
                }
                if a_macro_genre:
                    alb_summary_obj["macro_genre"] = a_macro_genre.most_common(1)[0][0]
                if a_subgenres:
                    alb_summary_obj["subgenres"] = [k for k, _ in a_subgenres.most_common(4)]
                if ap_match:
                    alb_summary_obj["concept_summary"] = str(ap_match.get("concept_summary") or "")[:320]
                    alb_summary_obj["narrative_arc"] = str(ap_match.get("narrative_arc") or "")[:200]
                discography_by_album.append(alb_summary_obj)

        # Pistas representativas ordenadas por escuchas + rating (round-robin entre álbumes si es artista multi-álbum)
        base_sorted_idxs = sorted(
            indices,
            key=lambda i: (
                -int(self.corpus[i].get("user_play_count") or 0),
                -float(self.corpus[i].get("user_rating") or 0.0),
                -float(self.corpus[i].get("poetic_density") or 0.0),
            ),
        )
        if etype == "artist" and len(artist_album_buckets) > 1:
            sorted_idxs: List[int] = []
            seen_rr: set[int] = set()
            max_bucket_len = max(len(b) for b in artist_album_buckets)
            for pos in range(max_bucket_len):
                for bucket in artist_album_buckets:
                    if pos < len(bucket):
                        cidx = bucket[pos]
                        if cidx not in seen_rr:
                            seen_rr.add(cidx)
                            sorted_idxs.append(cidx)
            for cidx in base_sorted_idxs:
                if cidx not in seen_rr:
                    seen_rr.add(cidx)
                    sorted_idxs.append(cidx)
        else:
            sorted_idxs = base_sorted_idxs
        sample_limit = 20 if etype in ("artist", "album") else 12
        rep_tracks = [self._compact_track_view(self.corpus[i], 0.9) for i in sorted_idxs[:sample_limit]]

        mode_tot = minor_count + major_count
        stats_dict: Dict[str, Any] = {
            "entity_type": etype,
            "name": canonical_name,
            "track_count": len(indices),
            "analyzed_lyrics_count": analyzed_count,
            "instrumental_count": instrumental_count,
            "live_tracks_count": live_count,
            "audio_lab_analyzed_count": audio_lab_count,
            "total_scrobbles": total_plays,
            "unrated_played_count": unrated_played_count,
            "favorites_unplayed_count": favorites_unplayed_count,
            "rated_tracks_count": len(ratings),
            "avg_rating": round(float(np.mean(ratings)), 2) if ratings else None,
            "year_range": [min(years), max(years)] if years else None,
            "added_date_range": [min(added_dates), max(added_dates)] if added_dates else None,
            "last_played_range": [min(last_played_dates), max(last_played_dates)] if last_played_dates else None,
            "added_by_year": [
                {"year": y, "count": c}
                for y, c in sorted(added_year_cnt.items(), reverse=True)[:10]
            ],
            "top_genres": [{"name": k, "count": c} for k, c in genre_cnt.most_common(6)],
            "top_subgenres": [{"name": k, "count": c} for k, c in subgenre_cnt.most_common(8)],
            "top_tags": [{"name": k, "count": c} for k, c in tag_cnt.most_common(8)],
            "top_languages": [{"lang": k, "count": c} for k, c in lang_cnt.most_common(5)],
            "top_macro_themes": [{"name": k, "count": c} for k, c in macro_cnt.most_common(8)],
            "top_sub_topics": [{"name": k, "count": c} for k, c in sub_cnt.most_common(12)],
            "top_moods": [{"name": k, "count": c} for k, c in mood_cnt.most_common(6)],
            "avg_bpm": round(float(np.mean(bpms)), 1) if bpms else None,
            "bpm_min_max": [round(min(bpms), 1), round(max(bpms), 1)] if bpms else None,
            "avg_intensity": round(float(np.mean(intensities)), 3) if intensities else None,
            "avg_dynamic_range_db": round(float(np.mean(drs)), 1) if drs else None,
            "avg_beat_stability": round(float(np.mean(beat_stabs)), 3) if beat_stabs else None,
            "avg_meter_complexity": round(float(np.mean(meter_complexities)), 3) if meter_complexities else None,
            "avg_structural_variation": round(float(np.mean(struct_vars)), 3) if struct_vars else None,
            "minor_mode_pct": round(100.0 * minor_count / mode_tot, 1) if mode_tot else None,
            "top_camelot": [k for k, _ in cam_cnt.most_common(4)],
            "avg_lyric_valence": round(float(np.mean(valences)), 3) if valences else None,
            "avg_poetic_density": round(float(np.mean(poetics)), 3) if poetics else None,
            "top_artists" if etype in ("global", "genre", "sub_topic") else "top_albums": [
                {"name": k, "count": c}
                for k, c in (artist_cnt if etype in ("global", "genre", "sub_topic") else album_cnt).most_common(10)
            ],
            "album_concept_profiles": linked_album_profiles,
            "representative_tracks": rep_tracks,
        }
        if discography_by_album:
            stats_dict["discography_by_album"] = discography_by_album

        if etype == "artist":
            lfm_map = self.bundle.get("lastfm_artist_neighbors") or {}
            nb_pairs = lfm_map.get(canonical_name)
            if nb_pairs is None:
                c_norm = _norm_text(canonical_name)
                for k_art, pairs in lfm_map.items():
                    if _norm_text(k_art) == c_norm:
                        nb_pairs = pairs
                        break
            if nb_pairs:
                art_idx_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                for it_c in self.corpus:
                    ar_c = str(it_c.get("artist") or "").strip()
                    if ar_c:
                        art_idx_map[_norm_text(ar_c)].append(it_c)
                lfm_neighbors_out: List[Dict[str, Any]] = []
                for nb_name, nb_sc in nb_pairs[:8]:
                    nb_tracks = art_idx_map.get(_norm_text(nb_name), [])
                    lfm_neighbors_out.append({
                        "artist": nb_name,
                        "lastfm_match": round(float(nb_sc), 3),
                        "library_tracks": len(nb_tracks),
                        "library_scrobbles": sum(int(t.get("user_play_count") or 0) for t in nb_tracks),
                    })
                stats_dict["lastfm_library_neighbors"] = lfm_neighbors_out

        if etype == "sub_topic" and indices:
            sub_macro_ids = Counter(
                int(self.corpus[i]["macro_theme_id"])
                for i in indices
                if self.corpus[i].get("macro_theme_id") is not None
            )
            if sub_macro_ids:
                parent_mid = sub_macro_ids.most_common(1)[0][0]
                parent_name = str(MACRO_THEME_BY_ID.get(parent_mid, {}).get("name") or f"Macro #{parent_mid}")
                idx_set_sub = set(indices)
                sib_idxs = [
                    i for i, it_c in enumerate(self.corpus)
                    if it_c.get("macro_theme_id") == parent_mid and i not in idx_set_sub
                ]
                if not sib_idxs:
                    sib_idxs = [i for i, it_c in enumerate(self.corpus) if it_c.get("macro_theme_id") == parent_mid]
                if sib_idxs:
                    sib_bpms = [float(self.corpus[i]["bpm"]) for i in sib_idxs if float(self.corpus[i].get("bpm") or 0) > 0]
                    sib_ints = [float(v) for v in (compute_acoustic_intensity(self.corpus[i]) for i in sib_idxs) if v is not None]
                    sib_drs = [float(self.corpus[i]["dynamic_range_db"]) for i in sib_idxs if self.corpus[i].get("dynamic_range_db") is not None]
                    sib_vals = [float(self.corpus[i]["lyric_valence"]) for i in sib_idxs if self.corpus[i].get("lyric_valence") is not None]
                    sib_poets = [float(self.corpus[i]["poetic_density"]) for i in sib_idxs if self.corpus[i].get("poetic_density") is not None]
                    sib_modes = [_tonal_mode_of(self.corpus[i]) for i in sib_idxs]
                    sib_minor = sum(1 for m in sib_modes if m == 0)
                    sib_major = sum(1 for m in sib_modes if m == 1)
                    sib_mtot = sib_minor + sib_major
                    sib_genres = Counter(
                        str(self.corpus[i].get("macro_genre") or self.corpus[i].get("genre") or "").strip()
                        for i in sib_idxs
                        if str(self.corpus[i].get("macro_genre") or self.corpus[i].get("genre") or "").strip()
                    )
                    sib_subg = Counter(
                        str(sg).strip()
                        for i in sib_idxs
                        for sg in (self.corpus[i].get("clean_subgenres") or [])[:4]
                        if str(sg).strip()
                    )
                    stats_dict["parent_macro_comparison"] = {
                        "parent_macro_theme_id": parent_mid,
                        "parent_macro_theme_name": parent_name,
                        "sibling_track_count": len(sib_idxs),
                        "avg_bpm": round(float(np.mean(sib_bpms)), 1) if sib_bpms else None,
                        "avg_intensity": round(float(np.mean(sib_ints)), 3) if sib_ints else None,
                        "avg_dynamic_range_db": round(float(np.mean(sib_drs)), 1) if sib_drs else None,
                        "avg_lyric_valence": round(float(np.mean(sib_vals)), 3) if sib_vals else None,
                        "avg_poetic_density": round(float(np.mean(sib_poets)), 3) if sib_poets else None,
                        "minor_mode_pct": round(100.0 * sib_minor / sib_mtot, 1) if sib_mtot else None,
                        "top_genres": [{"name": k, "count": c} for k, c in sib_genres.most_common(5)],
                        "top_subgenres": [{"name": k, "count": c} for k, c in sib_subg.most_common(6)],
                    }

        return stats_dict, sorted_idxs

    def tool_get_entity_profile_and_stats(self, args: Dict[str, Any]) -> Dict[str, Any]:
        etype = str(args.get("entity_type") or "global").strip().lower()
        ename = str(args.get("entity_name") or "").strip()
        stats, sorted_idxs = self._compute_entity_stats(etype, ename)
        if stats is None:
            self.add_step(f"(Agente -> get_entity_profile_and_stats): No se encontró {etype} '{ename}'.")
            return {"found": False, "error": f"No se encontró ningún {etype} coincidente con '{ename}'."}

        if etype != "global":
            self.register_tracks(
                [(0.95 - 0.002 * k, idx) for k, idx in enumerate(sorted_idxs[:100])],
                replace_primary=(not self.primary_result_ids),
                max_register=100,
            )
            self.detected_filters[f"profile_{etype}"] = stats["name"]

        alb_n = len(stats.get("discography_by_album") or [])
        alb_suffix = f" en {alb_n} álbumes" if (etype == "artist" and alb_n > 0) else ""
        self.add_step(
            f"(Agente -> get_entity_profile_and_stats): Perfil de {etype} '{stats['name']}' ({stats['track_count']} pistas{alb_suffix})."
        )
        out: Dict[str, Any] = {"found": True, **stats}
        if etype == "album":
            alb_track_count = int(stats.get("track_count") or 0)
            best_art = self._find_homonymous_artist(stats["name"], alb_track_count)
            if best_art is not None:
                art_canonical = best_art["canonical"]
                art_idxs = best_art["indices"]
                art_track_count = len(art_idxs)
                art_albums = {
                    _norm_text(self.corpus[i].get("album") or "")
                    for i in art_idxs
                    if (self.corpus[i].get("album") or "").strip()
                }
                art_analyzed = sum(1 for i in art_idxs if self.corpus[i].get("llm_status") == "analyzed")
                out["homonymous_artist_warning"] = (
                    f"ATENCIÓN: '{stats['name']}' corresponde solo al álbum homónimo "
                    f"({alb_track_count} pistas, {stats.get('analyzed_lyrics_count', 0)} con letra analizada), "
                    f"pero existe el artista homónimo '{art_canonical}' con {art_track_count} pistas en "
                    f"{len(art_albums)} álbumes ({art_analyzed} con letra analizada). "
                    f"Si el usuario no pidió explícitamente este álbum/disco, llama ahora a "
                    f"get_entity_profile_and_stats(entity_type='artist', entity_name='{art_canonical}') "
                    f"o search_tracks_hybrid(artists=['{art_canonical}'], ...) para consultar al artista."
                )
        return out

    # ---- Tool 4: find_similar_or_contrasting_music ----

    def tool_find_similar_or_contrasting_music(self, args: Dict[str, Any]) -> Dict[str, Any]:
        seed_tids = set(_as_int_list(args.get("seed_track_ids")))
        seed_artists = _as_str_list(args.get("seed_artists"))
        seed_albums = _as_str_list(args.get("seed_albums"))
        neg_tids = set(_as_int_list(args.get("negative_track_ids")))
        neg_artists = _as_str_list(args.get("negative_artists"))
        dim = str(args.get("similarity_dimension") or "both").strip().lower()
        use_lastfm_graph = bool(args.get("use_lastfm_graph", False)) or dim == "lastfm_collab"
        energy_shift = str(args.get("target_energy_shift") or "same").strip().lower()
        theme_shift = str(args.get("target_lyric_theme") or "").strip()
        exclude_seed_artists = bool(args.get("exclude_seed_artists", True))
        genres_in = _as_str_list(args.get("genres"))
        added_rng = _as_date_range(args.get("added_date_range"))
        only_unplayed = bool(args.get("only_unplayed", False))
        only_unrated = bool(args.get("only_unrated", False))
        is_live_filter = args.get("is_live")
        limit = max(1, min(30, int(args.get("limit") or 15)))

        pos_indices: set[int] = set()
        for tid in seed_tids:
            if tid in self.id_to_pos:
                pos_indices.add(self.id_to_pos[tid])
        if seed_artists:
            a_idxs, _ = self._indices_for_artists(seed_artists)
            pos_indices.update(a_idxs)
        if seed_albums:
            al_idxs, _ = self._indices_for_albums(seed_albums)
            pos_indices.update(al_idxs)

        if not pos_indices:
            self.add_step("(Agente -> find_similar_or_contrasting_music): Sin semillas válidas.")
            return {"error": "No se encontraron pistas/artistas/álbumes semilla para calcular similitud.", "tracks": []}

        neg_indices: set[int] = set()
        for tid in neg_tids:
            if tid in self.id_to_pos:
                neg_indices.add(self.id_to_pos[tid])
        if neg_artists:
            na_idxs, _ = self._indices_for_artists(neg_artists)
            neg_indices.update(na_idxs)

        seed_artist_norms = {
            _norm_text(self.corpus[i].get("artist") or "")
            for i in pos_indices
            if self.corpus[i].get("artist")
        }
        genre_set, _ = self._indices_for_genres(genres_in)

        def _centroid(mat: Optional[np.ndarray], mask: Optional[np.ndarray], idxs: Iterable[int]) -> Optional[np.ndarray]:
            if mat is None or mat.shape[0] != self.n_tracks:
                return None
            valid_rows = [
                i for i in idxs
                if (mask is None or bool(mask[i])) and float(np.linalg.norm(mat[i])) > 1e-6
            ]
            if not valid_rows:
                return None
            vec = np.mean(mat[valid_rows], axis=0).astype(np.float32)
            nrm = float(np.linalg.norm(vec))
            return (vec / nrm).astype(np.float32) if nrm > 1e-6 else None

        pos_clap = _centroid(self.clap_matrix, self.clap_valid_mask, pos_indices)
        neg_clap = _centroid(self.clap_matrix, self.clap_valid_mask, neg_indices)
        if pos_clap is not None and neg_clap is not None:
            comb = pos_clap - 0.5 * neg_clap
            nrm = float(np.linalg.norm(comb))
            if nrm > 1e-6:
                pos_clap = (comb / nrm).astype(np.float32)

        use_centered_e5 = (not theme_shift) and (self.e5_centered_matrix is not None)
        e5_mat = self.e5_centered_matrix if use_centered_e5 else self.emb_matrix
        pos_e5 = _centroid(e5_mat, self.lyric_valid_mask, pos_indices)
        neg_e5 = _centroid(e5_mat, self.lyric_valid_mask, neg_indices)
        if pos_e5 is not None and neg_e5 is not None:
            comb = pos_e5 - 0.5 * neg_e5
            nrm = float(np.linalg.norm(comb))
            if nrm > 1e-6:
                pos_e5 = (comb / nrm).astype(np.float32)

        if theme_shift:
            t_vec = encode_e5_query(theme_shift)
            if pos_e5 is not None:
                comb = 0.55 * pos_e5 + 0.45 * t_vec
                nrm = float(np.linalg.norm(comb))
                pos_e5 = (comb / nrm).astype(np.float32) if nrm > 1e-6 else t_vec
            else:
                pos_e5 = t_vec

        seed_intens = [
            float(compute_acoustic_intensity(self.corpus[i]))
            for i in pos_indices
            if compute_acoustic_intensity(self.corpus[i]) is not None
        ]
        seed_mean_inten = float(np.mean(seed_intens)) if seed_intens else 0.5

        clap_cos = np.zeros(self.n_tracks, dtype=np.float32)
        if pos_clap is not None and self.clap_matrix is not None:
            raw_c = self.clap_matrix @ pos_clap
            if self.clap_valid_mask is not None:
                raw_c = np.where(self.clap_valid_mask, raw_c, -0.5)
            clap_cos = np.clip((raw_c + 0.15) / 1.15, 0.0, 1.0).astype(np.float32)

        e5_cos = np.zeros(self.n_tracks, dtype=np.float32)
        if pos_e5 is not None and e5_mat is not None:
            raw_e = e5_mat @ pos_e5
            if self.lyric_valid_mask is not None:
                raw_e = np.where(self.lyric_valid_mask, raw_e, -0.5 if (use_centered_e5 and self.e5_is_centered) else 0.0)
            if use_centered_e5 and self.e5_is_centered:
                e5_cos = np.clip((raw_e + 0.15) / 1.15, 0.0, 1.0).astype(np.float32)
            else:
                e5_cos = np.clip((raw_e - 0.50) / 0.50, 0.0, 1.0).astype(np.float32)
                if float(np.max(e5_cos)) <= 0.05:
                    e5_cos = np.clip(raw_e, 0.0, 1.0).astype(np.float32)

        if dim == "audio" and pos_clap is not None:
            total_sc = clap_cos
        elif dim == "lyrics" and pos_e5 is not None:
            total_sc = e5_cos
        elif pos_clap is not None and pos_e5 is not None:
            total_sc = 0.52 * clap_cos + 0.48 * e5_cos
        elif pos_clap is not None:
            total_sc = clap_cos
        else:
            total_sc = e5_cos

        lastfm_sim_vec = np.zeros(self.n_tracks, dtype=np.float32)
        lastfm_neighbor_indices: set[int] = set()
        if use_lastfm_graph:
            lfm_artist_map: Dict[str, List[Tuple[str, float]]] = self.bundle.get("lastfm_artist_neighbors") or {}
            lfm_track_map: Dict[int, List[Tuple[int, float]]] = self.bundle.get("lastfm_track_neighbors") or {}
            lfm_artist_norm_lookup = {_norm_text(k): v for k, v in lfm_artist_map.items()}
            neighbor_artist_scores: Dict[str, float] = {}
            for s_art in seed_artist_norms:
                for nb_name, nb_sc in lfm_artist_norm_lookup.get(s_art, []):
                    nb_norm = _norm_text(nb_name)
                    if nb_norm and float(nb_sc) > neighbor_artist_scores.get(nb_norm, 0.0):
                        neighbor_artist_scores[nb_norm] = float(nb_sc)
            neighbor_track_scores: Dict[int, float] = {}
            for i_pos in pos_indices:
                tid_p = int(self.corpus[i_pos]["id"])
                for nb_tid, nb_sc in lfm_track_map.get(tid_p, []):
                    if float(nb_sc) > neighbor_track_scores.get(int(nb_tid), 0.0):
                        neighbor_track_scores[int(nb_tid)] = float(nb_sc)
            for idx_l, it_l in enumerate(self.corpus):
                tid_l = int(it_l["id"])
                ar_l = _norm_text(it_l.get("artist") or "")
                sc_t = neighbor_track_scores.get(tid_l, 0.0)
                sc_a = neighbor_artist_scores.get(ar_l, 0.0)
                comb_lfm = max(sc_t, 0.85 * sc_a)
                if comb_lfm > 0.0:
                    lastfm_sim_vec[idx_l] = float(np.clip(comb_lfm, 0.0, 1.0))
                    lastfm_neighbor_indices.add(idx_l)
            if dim == "lastfm_collab":
                total_sc = np.where(
                    lastfm_sim_vec > 0.0,
                    0.75 * lastfm_sim_vec + 0.25 * total_sc,
                    0.15 * total_sc,
                ).astype(np.float32)
            else:
                total_sc = (0.55 * lastfm_sim_vec + 0.45 * total_sc).astype(np.float32)

        ranked: List[Tuple[float, int]] = []
        for idx, it in enumerate(self.corpus):
            if idx in pos_indices or idx in neg_indices:
                continue
            if exclude_seed_artists and _norm_text(it.get("artist") or "") in seed_artist_norms:
                continue
            if genres_in and idx not in genre_set:
                continue
            if only_unplayed and int(it.get("user_play_count") or 0) > 0:
                continue
            if only_unrated and float(it.get("user_rating") or 0.0) > 0.0:
                continue
            if is_live_filter is True and not it.get("is_live"):
                continue
            if is_live_filter is False and it.get("is_live"):
                continue
            if added_rng is not None:
                add_ymd = _extract_date_ymd(it.get("file_added_at"))
                if not add_ymd:
                    continue
                if added_rng[0] is not None and add_ymd < added_rng[0]:
                    continue
                if added_rng[1] is not None and add_ymd > added_rng[1]:
                    continue
            if self.active_galaxy_set is not None and self.detected_filters.get("only_active_galaxy_selection"):
                if int(it["id"]) not in self.active_galaxy_set:
                    continue

            sc = float(total_sc[idx])
            if energy_shift in ("more_energetic", "softer"):
                it_en = compute_acoustic_intensity(it)
                if it_en is not None:
                    diff = float(it_en) - seed_mean_inten
                    if energy_shift == "more_energetic":
                        sc += 0.18 * np.clip(diff / 0.30, -0.5, 1.0)
                    else:
                        sc += 0.18 * np.clip(-diff / 0.30, -0.5, 1.0)
            ranked.append((float(np.clip(sc, 0.0, 1.0)), idx))

        ranked.sort(key=lambda x: -x[0])
        self.register_tracks(ranked, replace_primary=True, max_register=250)
        self.add_step(
            f"(Agente -> find_similar_or_contrasting_music · dim={dim}): "
            f"{len(pos_indices)} semillas -> top {min(limit, len(ranked))} resultados."
        )
        return {
            "seed_count": len(pos_indices),
            "similarity_dimension": dim,
            "used_lastfm_graph": use_lastfm_graph,
            "tracks": [
                self._compact_track_view(
                    self.corpus[i],
                    sc,
                    lastfm_neighbor=(i in lastfm_neighbor_indices),
                )
                for sc, i in ranked[:limit]
            ],
        }

    # ---- Tool 5: compare_library_entities ----

    def tool_compare_library_entities(self, args: Dict[str, Any]) -> Dict[str, Any]:
        etype = str(args.get("entity_type") or "artist").strip().lower()
        names = _as_str_list(args.get("entity_names"))[:4]
        if len(names) < 2:
            return {"error": "Se necesitan al menos 2 entidades para comparar."}

        profiles: List[Dict[str, Any]] = []
        idx_groups: List[Tuple[str, List[int]]] = []
        combined_rep_idxs: List[Tuple[float, int]] = []

        for nm in names:
            st, s_idxs = self._compute_entity_stats(etype, nm)
            if st is None:
                profiles.append({"name": nm, "found": False})
                continue
            profiles.append({"found": True, **st})
            idx_groups.append((st["name"], s_idxs))
            for k, i in enumerate(s_idxs[:18]):
                combined_rep_idxs.append((0.92 - 0.005 * k, i))

        pairwise_similarities: List[Dict[str, Any]] = []
        for a_i in range(len(idx_groups)):
            for b_i in range(a_i + 1, len(idx_groups)):
                name_a, idxs_a = idx_groups[a_i]
                name_b, idxs_b = idx_groups[b_i]
                audio_sim = None
                lyric_sim = None
                if self.clap_matrix is not None and self.clap_valid_mask is not None:
                    va = [i for i in idxs_a if self.clap_valid_mask[i]]
                    vb = [i for i in idxs_b if self.clap_valid_mask[i]]
                    if va and vb:
                        ca = np.mean(self.clap_matrix[va], axis=0)
                        cb = np.mean(self.clap_matrix[vb], axis=0)
                        na, nb = float(np.linalg.norm(ca)), float(np.linalg.norm(cb))
                        if na > 1e-6 and nb > 1e-6:
                            audio_sim = round(float(np.dot(ca / na, cb / nb)), 3)
                e5_cmp_mat = self.e5_centered_matrix if self.e5_centered_matrix is not None else self.emb_matrix
                if e5_cmp_mat is not None:
                    la = [i for i in idxs_a if self.lyric_valid_mask is None or self.lyric_valid_mask[i]]
                    lb = [i for i in idxs_b if self.lyric_valid_mask is None or self.lyric_valid_mask[i]]
                    if la and lb:
                        ca = np.mean(e5_cmp_mat[la], axis=0)
                        cb = np.mean(e5_cmp_mat[lb], axis=0)
                        na, nb = float(np.linalg.norm(ca)), float(np.linalg.norm(cb))
                        if na > 1e-6 and nb > 1e-6:
                            lyric_sim = round(float(np.dot(ca / na, cb / nb)), 3)
                pairwise_similarities.append({
                    "pair": [name_a, name_b],
                    "centered_clap_audio_similarity": audio_sim,
                    "e5_lyric_similarity": lyric_sim,
                })

        if combined_rep_idxs:
            self.register_tracks(combined_rep_idxs, replace_primary=True, max_register=120)

        self.add_step(
            f"(Agente -> compare_library_entities): Comparados {', '.join(nm for nm, _ in idx_groups)}."
        )
        return {
            "entity_type": etype,
            "profiles": profiles,
            "pairwise_similarities": pairwise_similarities,
        }

    # ---- Tool 6: get_full_track_lyrics ----

    def tool_get_full_track_lyrics(self, args: Dict[str, Any]) -> Dict[str, Any]:
        tids = _as_int_list(args.get("track_ids"))[:5]
        if not tids:
            return {"error": "Debes indicar al menos un track_id válido."}

        lyrics_map = fetch_full_plain_lyrics_by_ids(tids, db_path=self.db_path)
        items_out: List[Dict[str, Any]] = []
        reg_pairs: List[Tuple[float, int]] = []
        for rank, tid in enumerate(tids):
            pos = self.id_to_pos.get(tid)
            if pos is None:
                continue
            it = self.corpus[pos]
            reg_pairs.append((0.98 - 0.01 * rank, pos))
            full_lyr = lyrics_map.get(tid, "")
            items_out.append({
                "track_id": tid,
                "title": str(it.get("title") or ""),
                "artist": str(it.get("artist") or ""),
                "album": str(it.get("album") or ""),
                "year": it.get("year"),
                "file_added_at": _extract_date_ymd(it.get("file_added_at")) or None,
                "user_play_count": int(it.get("user_play_count") or 0),
                "last_played_at": _extract_date_ymd(it.get("last_played_at")) or None,
                "genre": str(it.get("genre") or ""),
                "macro_genre": str(it.get("macro_genre") or ""),
                "subgenres": [str(s) for s in (it.get("clean_subgenres") or [])[:3]],
                "bpm": round(float(it.get("bpm") or 0.0), 1),
                "camelot": _camelot_mode_label(it),
                "intensity": compute_acoustic_intensity(it),
                "dynamic_range_db": it.get("dynamic_range_db"),
                "macro_theme": str(it.get("macro_theme_name") or ""),
                "sub_topics": list(it.get("sub_topics") or []),
                "emotional_tone": clean_tone_label(it.get("emotional_tone")),
                "summary": str(it.get("summary") or ""),
                "plain_lyrics": full_lyr[:5500] if full_lyr else "(Sin letra almacenada)",
            })
        if reg_pairs:
            self.register_tracks(reg_pairs, replace_primary=(not self.primary_result_ids), max_register=10)
        self.add_step(f"(Agente -> get_full_track_lyrics): Letra completa recuperada de {len(items_out)} pistas.")
        return {"tracks": items_out}

    def execute(self, tool_name: str, raw_args: Any) -> Dict[str, Any]:
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}

        dispatch = {
            "resolve_library_entities": self.tool_resolve_library_entities,
            "search_tracks_hybrid": self.tool_search_tracks_hybrid,
            "get_entity_profile_and_stats": self.tool_get_entity_profile_and_stats,
            "find_similar_or_contrasting_music": self.tool_find_similar_or_contrasting_music,
            "compare_library_entities": self.tool_compare_library_entities,
            "get_full_track_lyrics": self.tool_get_full_track_lyrics,
        }
        fn = dispatch.get(tool_name)
        if fn is None:
            return {"error": f"Herramienta desconocida: {tool_name}"}
        try:
            call_key = f"{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        except Exception:
            call_key = ""
        if call_key and call_key in self._call_cache:
            cached = self._call_cache[call_key]
            return {
                "duplicate_call": True,
                "total_matching_filters": cached.get("total_matching_filters"),
                "returned_count": len(cached.get("tracks") or []) if isinstance(cached.get("tracks"), list) else None,
                "note": (
                    "Ya ejecutaste exactamente esta misma herramienta con los mismos parámetros en un paso anterior. "
                    "NO repitas la misma llamada: cambia de herramienta (p. ej. resolve_library_entities o filtra por artists=[...]) "
                    "o redacta directamente la respuesta final con los datos ya recuperados."
                ),
            }
        try:
            res = fn(args)
            if call_key and isinstance(res, dict) and "error" not in res:
                self._call_cache[call_key] = res
            return res
        except Exception as exc:
            logger.exception("Error ejecutando herramienta %s: %s", tool_name, exc)
            return {"error": f"Fallo al ejecutar {tool_name}: {exc}"}


# ---------------------------------------------------------------------------
# Construcción de prompts del sistema y parseo de tool calls
# ---------------------------------------------------------------------------


def _build_agent_system_prompt(
    bundle: Dict[str, Any],
    active_galaxy_count: int,
    scope_note: str = "",
) -> str:
    corpus = bundle.get("corpus") or []
    macro_list = ", ".join(f"{m['id']}:{m['name']}" for m in CANONICAL_LYRIC_MACRO_THEMES)
    macro_genre_list = ", ".join(g["name"] for g in CANONICAL_MACRO_GENRES)
    galaxy_note = (
        f"Además, el usuario tiene actualmente {active_galaxy_count} pistas seleccionadas/visibles en la Galaxia 3D "
        f"(puedes restringir a esa selección con `only_active_galaxy_selection=true` solo si el usuario alude explícitamente a su selección actual/galaxia)."
        if active_galaxy_count > 0
        else ""
    )
    scope_line = f"{scope_note}\n" if scope_note else ""
    today_ymd = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return (
        "Eres el musicólogo agéntico e investigador de biblioteca de Sonic Anima. "
        f"La biblioteca indexada contiene {len(corpus)} pistas reales con métricas acústicas DSP, embeddings de audio CLAP 512D, "
        "análisis lírico neural E5 768D, etiquetas Last.fm/MusicBrainz, valoraciones de Plex (0-5 estrellas) y fecha de añadido del archivo a la librería (`file_added_at`, basada en `st_mtime`). "
        f"Fecha actual de referencia: {today_ymd}.\n\n"
        "REGLAS ESTRICTAS DE ACTUACIÓN:\n"
        "1. NUNCA inventes canciones, artistas, álbumes, estadísticas, BPM ni versos. Usa SIEMPRE las herramientas disponibles para consultar la base de datos antes de responder.\n"
        "2. Puedes encadenar múltiples llamadas a herramientas (Multi-Hop) cuando la petición sea compleja, ambigua o comparativa: por ejemplo, resolver entidades primero, consultar perfiles/estadísticas o buscar semillas, y luego buscar similitudes o leer letras íntegras (`get_full_track_lyrics`). "
        "Si el usuario cita canciones o artistas concretos como ejemplo (p. ej., `como \"Canción\" (Artista)`), búscalos explícitamente usando `resolve_library_entities(tracks=[...], artists=[...])` o `search_tracks_hybrid(artists=[...])` además de la búsqueda general filtrada, y NO repitas la misma búsqueda general con filtros idénticos o casi idénticos. "
        "Cuando te pregunten por los temas o evolución a lo largo de los álbumes/discografía de un artista, llama a `get_entity_profile_and_stats(entity_type='artist', entity_name=...)` que YA devuelve `discography_by_album` con todos sus álbumes desglosados; NUNCA consultes un único álbum suelto para responder sobre toda la discografía. "
        "DESAMBIGUACIÓN DE HOMÓNIMOS: cuando un artista y un álbum compartan el mismo nombre (álbum homónimo), "
        "asume SIEMPRE `entity_type='artist'` y `artists=[...]` salvo que el usuario mencione explícitamente \"el álbum\", \"el disco\" o \"el EP\"; "
        "si una herramienta devuelve `homonymous_artist_warning`, corrige de inmediato consultando al artista antes de responder.\n"
        "3. INTERPRETACIÓN ACÚSTICA, ESCUCHA Y TEMPORAL: RMS/LUFS miden volumen medio del máster, NO intensidad musical. Un remaster dinámico con DR alto (>=14 dB), Crest alto, intensidad percibida alta (>=0.65) o alta densidad de ataques (>=3.8/s) es dinámico y explosivo, NUNCA suave. En Camelot, 'A' es siempre modo Menor y 'B' es siempre modo Mayor. Distingue SIEMPRE cuatro dimensiones temporales distintas: año de lanzamiento del disco (`year_range`, `newest`/`oldest`), fecha de alta en disco (`added_date_range`, `added_within_days`, `recently_added`/`earliest_added`, campo `file_added_at`), fecha de última reproducción en Last.fm (`last_played_date_range`, `last_played_within_days`, `not_played_since_days`, `recently_played`/`longest_unplayed`, campo `last_played_at`) e historial cronológico real de scrobbles (`played_date_range`, `played_in_period_min_plays`, `sort_by='most_played_in_period'`). Para preguntas sobre etapas pasadas (p. ej. \"qué escuchaba en verano de 2025\" o \"lo más reproducido en 2024\"), usa SIEMPRE `played_date_range` (no `last_played_date_range`), porque busca en `user_scrobbles` aunque la canción volviera a sonar después. Puedes filtrar brechas Plex×Last.fm (`only_unrated`, `min_rating`, `max_rating`, `max_play_count`, `only_unplayed`), directos (`is_live`), métrica/pulso/estructura (`odd_or_ternary_meter`, `meter_complexity_min`, `beat_stability_range`, `harmonic_ratio_min`, `percussive_ratio_min`, `structural_variation_min`, `lufs_range`), notas del Laboratorio Acústico (`has_audio_llm_notes`), álgebra vectorial/grafo Last.fm (`find_similar_or_contrasting_music` con `similarity_dimension`, `negative_artists`, `target_energy_shift`, `target_lyric_theme`, `use_lastfm_graph`) y perfiles comparativos de sub-tema (`get_entity_profile_and_stats(entity_type='sub_topic')`, que incluye `parent_macro_comparison`).\n"
        f"4. Macro-temas líricos canónicos (`macro_themes`): [{macro_list}].\n"
        f"   Macro-géneros musicales canónicos (`genres`, 2 niveles con subgéneros limpios): [{macro_genre_list}]. Distingue siempre entre `genres` (estilo musical) y `macro_themes` (temática de las letras).\n"
        f"{scope_line}"
        f"{galaxy_note}\n"
        "5. Responde SIEMPRE en español claro, bien estructurado en Markdown (tablas comparativas cuando ayuden, encabezados '###', listas con '- ', negritas '**texto**'), "
        "citando títulos exactos, artistas, métricas reales y citas clave devueltas por las herramientas. Si una búsqueda no encuentra coincidencias exactas tras revisar filtros, dilo con honestidad y sugiere ajustar algún criterio. "
        "NUNCA afirmes que una canción o artista \"no existe en la base de datos\" solo porque no haya salido en una muestra Top-N de cientos o miles de candidatas (`total_matching_filters > len(tracks)`); verifícalo antes explícitamente con `resolve_library_entities` o `artists=[...]`, o aclara simplemente que no entró dentro del recorte Top-N devuelto."
    )


def _extract_inline_tool_calls_from_text(content: str) -> List[Dict[str, Any]]:
    """Fallback por si algún modelo local emite <tool_call>...</tool_call> (JSON o XML Qwen3.5) en texto."""
    if not content:
        return []
    calls: List[Dict[str, Any]] = []
    for idx, match in enumerate(re.finditer(r"<tool_call>(.*?)</tool_call>", content, flags=re.DOTALL | re.IGNORECASE)):
        inner = match.group(1).strip()
        if not inner:
            continue
        if inner.startswith("{"):
            try:
                obj = json.loads(inner)
                name = str(obj.get("name") or "").strip()
                arguments = obj.get("arguments")
                if name:
                    calls.append({
                        "id": f"inline_tc_{idx}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments, ensure_ascii=False)
                            if isinstance(arguments, dict)
                            else str(arguments or "{}"),
                        },
                    })
            except Exception:
                continue
            continue

        fn_match = re.search(r"<function\s*=\s*[\"']?([a-zA-Z0-9_.-]+)[\"']?\s*>", inner, flags=re.IGNORECASE)
        if not fn_match:
            continue
        fn_name = fn_match.group(1).strip()
        parsed_args: Dict[str, Any] = {}
        for p_match in re.finditer(
            r"<parameter\s*=\s*[\"']?([a-zA-Z0-9_.-]+)[\"']?\s*>(.*?)</parameter>",
            inner,
            flags=re.DOTALL | re.IGNORECASE,
        ):
            param_name = p_match.group(1).strip()
            val_str = p_match.group(2).strip()
            try:
                parsed_args[param_name] = json.loads(val_str)
            except json.JSONDecodeError:
                parsed_args[param_name] = val_str
        calls.append({
            "id": f"inline_tc_{idx}",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": json.dumps(parsed_args, ensure_ascii=False),
            },
        })
    return calls


# ---------------------------------------------------------------------------
# Cliente unificado OpenAI (LM Studio) & Ollama con Tools
# ---------------------------------------------------------------------------


_XML_TOOL_FALLBACK_LOCK = threading.Lock()
_XML_TOOL_FALLBACK_MODELS: set[Tuple[str, str]] = set()


def _is_xml_tool_fallback_model(url: str, model_name: str) -> bool:
    key = (url.rstrip("/"), (model_name or "").strip().lower())
    with _XML_TOOL_FALLBACK_LOCK:
        return key in _XML_TOOL_FALLBACK_MODELS


def _mark_xml_tool_fallback_model(url: str, model_name: str) -> None:
    key = (url.rstrip("/"), (model_name or "").strip().lower())
    with _XML_TOOL_FALLBACK_LOCK:
        _XML_TOOL_FALLBACK_MODELS.add(key)


def _build_xml_tool_fallback_messages(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, str]]:
    """Convierte mensajes OpenAI tool-calling a protocolo XML <tool_call>/<tool_response> para modelos sin tool_use nativo."""
    tool_instruction = ""
    if tools:
        compact_tools = []
        for t in tools:
            fn = t.get("function") or {}
            compact_tools.append({
                "name": fn.get("name"),
                "description": fn.get("description"),
                "parameters": fn.get("parameters"),
            })
        tool_instruction = (
            "\n\n[MODO HERRAMIENTAS XML]\n"
            "Dispones de las siguientes herramientas JSON:\n"
            f"{json.dumps(compact_tools, ensure_ascii=False)}\n\n"
            "Cuando necesites consultar la biblioteca, responde ÚNICAMENTE con una o más etiquetas:\n"
            '<tool_call>{"name": "<nombre_herramienta>", "arguments": {<parámetros>}}</tool_call>\n'
            "No incluyas prosa junto a <tool_call>. Cuando ya dispongas de resultados suficientes en <tool_response>, "
            "redacta directamente la respuesta final al usuario sin emitir <tool_call>."
        )

    out: List[Dict[str, str]] = []
    injected_system = False
    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        content = str(msg.get("content") or "")

        if role == "system":
            if tool_instruction and not injected_system:
                out.append({"role": "system", "content": f"{content}{tool_instruction}".strip()})
                injected_system = True
            else:
                out.append({"role": "system", "content": content})
            continue

        if role == "assistant" and msg.get("tool_calls"):
            tc_blocks: List[str] = []
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        args_obj = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        args_obj = raw_args
                else:
                    args_obj = raw_args if raw_args is not None else {}
                tc_blocks.append(
                    "<tool_call>"
                    + json.dumps({"name": fn_name, "arguments": args_obj}, ensure_ascii=False)
                    + "</tool_call>"
                )
            joined = "\n".join(tc_blocks)
            combined = f"{content}\n{joined}".strip() if content.strip() else joined
            out.append({"role": "assistant", "content": combined})
            continue

        if role == "tool":
            t_name = str(msg.get("name") or "tool").strip()
            safe_content = (
                content.replace("</tool_response>", "&lt;/tool_response&gt;")
                .replace("<tool_call", "&lt;tool_call")
                .replace("</tool_call>", "&lt;/tool_call&gt;")
            )
            out.append({
                "role": "user",
                "content": f'<tool_response name="{t_name}">\n{safe_content}\n</tool_response>',
            })
            continue

        out.append({"role": role, "content": content})

    if tool_instruction and not injected_system:
        out.insert(0, {"role": "system", "content": tool_instruction.strip()})
    return out


def _call_llm_with_tools_sync(
    messages: List[Dict[str, Any]],
    base_url: str,
    model_name: str,
    tools: Optional[List[Dict[str, Any]]],
    max_tokens: int,
    num_ctx: int,
    client: httpx.Client,
) -> Tuple[str, List[Dict[str, Any]], str]:
    url = _normalize_llm_url(base_url)
    if _is_openai_endpoint(url):
        from services.lmstudio_client import (
            LM_STUDIO_IDLE_TTL_SEC,
            _is_no_models_loaded_error,
            ensure_lmstudio_model_loaded_sync,
            force_load_lmstudio_model_sync,
        )

        ensure_lmstudio_model_loaded_sync(
            url,
            model_name,
            context_length=num_ctx,
            http_client=client,
        )
        oai_url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"
        use_xml_fallback = _is_xml_tool_fallback_model(url, model_name)
        eff_messages: List[Dict[str, Any]] = (
            _build_xml_tool_fallback_messages(messages, tools) if use_xml_fallback else messages
        )
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": eff_messages,
            "temperature": 0.15 if tools else 0.25,
            "max_tokens": max_tokens,
            "ttl": LM_STUDIO_IDLE_TTL_SEC,
        }
        if tools and not use_xml_fallback:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        resp = client.post(oai_url, json=payload)
        if _is_no_models_loaded_error(resp):
            if force_load_lmstudio_model_sync(
                url,
                model_name,
                context_length=num_ctx,
                http_client=client,
            ):
                resp = client.post(oai_url, json=payload)
        if getattr(resp, "status_code", 200) in (400, 422) and "ttl" in payload:
            try:
                err_txt = str(getattr(resp, "text", "") or "").lower()
            except Exception:
                err_txt = ""
            if "ttl" in err_txt or "unrecognized key" in err_txt:
                payload = {k: v for k, v in payload.items() if k != "ttl"}
                resp = client.post(oai_url, json=payload)
        if getattr(resp, "status_code", 200) in (400, 422) and not use_xml_fallback and tools:
            logger.info(
                "Modelo %s en %s rechazó tools nativos (HTTP %s); usando fallback XML <tool_call>.",
                model_name,
                url,
                resp.status_code,
            )
            _mark_xml_tool_fallback_model(url, model_name)
            fb_payload: Dict[str, Any] = {
                "model": model_name,
                "messages": _build_xml_tool_fallback_messages(messages, tools),
                "temperature": 0.15 if tools else 0.25,
                "max_tokens": max_tokens,
                "ttl": LM_STUDIO_IDLE_TTL_SEC,
            }
            resp = client.post(oai_url, json=fb_payload)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return "", [], "stop"
        msg = choices[0].get("message") or {}
        raw_content = str(msg.get("content") or "")
        content = _strip_non_answer_blocks(raw_content)
        tool_calls = list(msg.get("tool_calls") or [])
        if not tool_calls and "<tool_call>" in raw_content.lower():
            tool_calls = _extract_inline_tool_calls_from_text(raw_content)
        fr = "length" if choices[0].get("finish_reason") == "length" else "stop"
        return content, tool_calls, fr

    # Ollama nativo /api/chat
    ol_payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.15 if tools else 0.25,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
        },
    }
    if tools:
        ol_payload["tools"] = tools
    resp = client.post(f"{url}/api/chat", json=ol_payload)
    resp.raise_for_status()
    data = resp.json()
    msg = data.get("message") or {}
    raw_content = str(msg.get("content") or "")
    content = _strip_non_answer_blocks(raw_content)
    raw_tcs = list(msg.get("tool_calls") or [])
    norm_tcs: List[Dict[str, Any]] = []
    for idx, tc in enumerate(raw_tcs):
        fn = tc.get("function") or {}
        norm_tcs.append({
            "id": str(tc.get("id") or f"ol_tc_{idx}"),
            "type": "function",
            "function": {
                "name": str(fn.get("name") or ""),
                "arguments": json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                if isinstance(fn.get("arguments"), dict)
                else str(fn.get("arguments") or "{}"),
            },
        })
    if not norm_tcs and "<tool_call>" in raw_content.lower():
        norm_tcs = _extract_inline_tool_calls_from_text(raw_content)
    fr = "length" if data.get("done_reason") == "length" else "stop"
    return content, norm_tcs, fr


def _describe_tool_invocation(fn_name: str, raw_args: Any) -> str:
    """Construye una descripción legible en español de la herramienta que va a ejecutar el agente."""
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except Exception:
            args = {}
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        args = {}

    if fn_name == "resolve_library_entities":
        parts = []
        for k, lbl in (("artists", "artistas"), ("albums", "álbumes"), ("tracks", "canciones"), ("genres_or_tags", "géneros")):
            vals = _as_str_list(args.get(k))
            if vals:
                parts.append(f"{lbl}: {', '.join(vals[:2])}")
        detail = f" ({'; '.join(parts)})" if parts else ""
        return f"🏷️ Resolviendo nombres en el catálogo{detail}..."

    if fn_name == "search_tracks_hybrid":
        modes = []
        if args.get("lyric_query"):
            modes.append("semántica E5 768D + FTS5")
        if args.get("acoustic_query"):
            modes.append("sonido CLAP 512D + DSP")
        if args.get("artists"):
            modes.append(f"artista: {', '.join(_as_str_list(args.get('artists'))[:2])}")
        if args.get("genres"):
            modes.append(f"género: {', '.join(_as_str_list(args.get('genres'))[:2])}")
        if args.get("bpm_range"):
            modes.append("filtro BPM")
        if args.get("added_date_range") or args.get("added_within_days"):
            modes.append("fecha de añadido")
        if args.get("lyric_query") or args.get("acoustic_query"):
            modes.append("Reranker BGE-v2-m3")
        detail = f" ({' · '.join(modes)})" if modes else " (filtros SQL/DSP)"
        return f"🔍 Buscando pistas en la biblioteca{detail}..."

    if fn_name == "get_entity_profile_and_stats":
        etype = str(args.get("entity_type") or "global").strip()
        ename = str(args.get("entity_name") or "").strip()
        target = f"{etype} «{ename}»" if ename else "biblioteca completa"
        return f"📊 Calculando perfil estadístico y temático de {target}..."

    if fn_name == "find_similar_or_contrasting_music":
        dim = str(args.get("similarity_dimension") or "both")
        return f"🧭 Calculando centroides vectoriales ({dim}) para encontrar música afín..."

    if fn_name == "compare_library_entities":
        names = _as_str_list(args.get("entity_names"))
        return f"⚖️ Comparando perfiles y similitud coseno entre {', '.join(names[:3])}..."

    if fn_name == "get_full_track_lyrics":
        tids = _as_int_list(args.get("track_ids"))
        return f"📖 Leyendo letras íntegras desde SQLite ({len(tids)} pistas)..."

    return f"⚙️ Ejecutando herramienta {fn_name}..."


async def _stream_llm_turn_with_tools(
    messages: List[Dict[str, Any]],
    base_url: str,
    model_name: str,
    tools: Optional[List[Dict[str, Any]]],
    max_tokens: int,
    num_ctx: int,
    async_client: httpx.AsyncClient,
) -> AsyncIterator[Dict[str, Any]]:
    """
    Emite eventos internos por turno:
    - {"kind": "status", "detail": "..."} para preparación de herramientas y cambios de fase.
    - {"kind": "reasoning_delta", "content": "...", "model": "..."} para deltas incrementales de razonamiento.
    - {"kind": "delta", "content": "..."} solo para prosa final limpia (fuera de <think> / <tool_call>).
    - {"kind": "turn_end", "content": "...", "tool_calls": [...], "finish_reason": "..."}
    """
    url = _normalize_llm_url(base_url)
    accum_text_parts: List[str] = []
    tc_acc: Dict[int, Dict[str, Any]] = {}
    finish_reason = "stop"
    announced_tools: set[str] = set()

    # Máquina de estados ligera para filtrar <think>...</think> o <tool_call>...</tool_call> en tiempo real
    in_think = False
    in_tool_xml = False
    hold_buf = ""

    def _push_live_text(chunk: str) -> List[str]:
        nonlocal in_think, in_tool_xml, hold_buf
        hold_buf += chunk
        emitted: List[str] = []
        while hold_buf:
            low = hold_buf.lower()
            if in_think:
                end_idx = low.find("</think>")
                if end_idx != -1:
                    hold_buf = hold_buf[end_idx + 8 :]
                    in_think = False
                    continue
                if len(hold_buf) > 12:
                    hold_buf = hold_buf[-10:]
                break
            if in_tool_xml:
                end_idx = low.find("</tool_call>")
                if end_idx != -1:
                    hold_buf = hold_buf[end_idx + 12 :]
                    in_tool_xml = False
                    continue
                if len(hold_buf) > 32768:
                    # Evitar crecimiento ilimitado si el modelo nunca cierra </tool_call>
                    in_tool_xml = False
                    hold_buf = hold_buf[-1024:]
                break

            t_idx = low.find("<think>")
            c_idx = low.find("<tool_call>")
            candidates_idx = [i for i in (t_idx, c_idx) if i != -1]
            if candidates_idx:
                first = min(candidates_idx)
                if first > 0:
                    emitted.append(hold_buf[:first])
                if first == t_idx:
                    hold_buf = hold_buf[first + 7 :]
                    in_think = True
                else:
                    hold_buf = hold_buf[first + 11 :]
                    in_tool_xml = True
                continue

            # Guardar posible prefijo parcial '<th...' o '<tool...'
            last_lt = hold_buf.rfind("<")
            if last_lt != -1 and len(hold_buf) - last_lt <= 12:
                if last_lt > 0:
                    emitted.append(hold_buf[:last_lt])
                    hold_buf = hold_buf[last_lt:]
                break

            emitted.append(hold_buf)
            hold_buf = ""
        return emitted

    if _is_openai_endpoint(url):
        from services.lmstudio_client import (
            LM_STUDIO_IDLE_TTL_SEC,
            ensure_lmstudio_model_loaded_async,
            force_load_lmstudio_model_async,
        )

        await ensure_lmstudio_model_loaded_async(
            url,
            model_name,
            context_length=num_ctx,
            async_client=async_client,
        )
        oai_url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"
        use_xml_fallback = _is_xml_tool_fallback_model(url, model_name)
        eff_messages: List[Dict[str, Any]] = (
            _build_xml_tool_fallback_messages(messages, tools) if use_xml_fallback else messages
        )
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": eff_messages,
            "stream": True,
            "temperature": 0.15 if tools else 0.25,
            "max_tokens": max_tokens,
            "ttl": LM_STUDIO_IDLE_TTL_SEC,
        }
        if tools and not use_xml_fallback:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        async def _consume_oai_stream(resp: httpx.Response) -> AsyncIterator[Dict[str, Any]]:
            nonlocal finish_reason
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = data.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = "length" if c0["finish_reason"] == "length" else "stop"
                delta = c0.get("delta") or {}

                # Emitir progreso vivo durante reasoning_content de Qwen3.5 / Qwen4
                r_chunk = str(delta.get("reasoning_content") or delta.get("reasoning") or "")
                if r_chunk and not tc_acc and not accum_text_parts:
                    yield {"kind": "reasoning_delta", "content": r_chunk, "model": model_name}

                # Acumular tool_calls incrementales
                for tc in (delta.get("tool_calls") or []):
                    t_idx = int(tc.get("index") or 0)
                    slot = tc_acc.setdefault(
                        t_idx,
                        {"id": f"oai_tc_{t_idx}", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                        fn_cur = slot["function"]["name"].strip()
                        if fn_cur and fn_cur not in announced_tools and len(fn_cur) >= 6:
                            announced_tools.add(fn_cur)
                            yield {"kind": "status", "detail": f"🛠️ Preparando herramienta {fn_cur}..."}
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += str(fn["arguments"])

                txt_chunk = str(delta.get("content") or "")
                if txt_chunk:
                    accum_text_parts.append(txt_chunk)
                    if not tc_acc:
                        for clean_piece in _push_live_text(txt_chunk):
                            if clean_piece:
                                yield {"kind": "delta", "content": clean_piece}

        needs_xml_retry = False
        needs_load_retry = False
        needs_ttl_strip = False
        async with async_client.stream("POST", oai_url, json=payload) as resp:
            status = getattr(resp, "status_code", 200)
            if status in (400, 422):
                err_txt = ""
                try:
                    if hasattr(resp, "aread"):
                        err_bytes = await resp.aread()
                        err_txt = err_bytes.decode("utf-8", "ignore").lower()
                except Exception:
                    err_txt = ""
                if status == 400 and (
                    "no models loaded" in err_txt
                    or ("model" in err_txt and "not loaded" in err_txt)
                ):
                    needs_load_retry = True
                elif "ttl" in payload and ("ttl" in err_txt or "unrecognized key" in err_txt):
                    needs_ttl_strip = True
                elif not use_xml_fallback and tools:
                    logger.info(
                        "Modelo %s en %s rechazó tools nativos en stream (HTTP %s); activando fallback XML <tool_call>.",
                        model_name,
                        url,
                        status,
                    )
                    _mark_xml_tool_fallback_model(url, model_name)
                    needs_xml_retry = True
                else:
                    resp.raise_for_status()
            else:
                resp.raise_for_status()
                async for out_ev in _consume_oai_stream(resp):
                    yield out_ev

        if needs_load_retry:
            loaded = await force_load_lmstudio_model_async(
                url,
                model_name,
                context_length=num_ctx,
                async_client=async_client,
            )
            if not loaded:
                raise RuntimeError(f"No hay modelo cargado en LM Studio y falló la carga automática de {model_name}.")
            async with async_client.stream("POST", oai_url, json=payload) as retry_resp:
                if getattr(retry_resp, "status_code", 200) in (400, 422) and not use_xml_fallback and tools:
                    _mark_xml_tool_fallback_model(url, model_name)
                    needs_xml_retry = True
                else:
                    retry_resp.raise_for_status()
                    async for out_ev in _consume_oai_stream(retry_resp):
                        yield out_ev

        if needs_ttl_strip:
            payload.pop("ttl", None)
            async with async_client.stream("POST", oai_url, json=payload) as retry_resp:
                if getattr(retry_resp, "status_code", 200) in (400, 422) and not use_xml_fallback and tools:
                    _mark_xml_tool_fallback_model(url, model_name)
                    needs_xml_retry = True
                else:
                    retry_resp.raise_for_status()
                    async for out_ev in _consume_oai_stream(retry_resp):
                        yield out_ev

        if needs_xml_retry:
            fb_payload: Dict[str, Any] = {
                "model": model_name,
                "messages": _build_xml_tool_fallback_messages(messages, tools),
                "stream": True,
                "temperature": 0.15 if tools else 0.25,
                "max_tokens": max_tokens,
            }
            if not needs_ttl_strip:
                fb_payload["ttl"] = LM_STUDIO_IDLE_TTL_SEC
            async with async_client.stream("POST", oai_url, json=fb_payload) as fb_resp:
                fb_resp.raise_for_status()
                async for out_ev in _consume_oai_stream(fb_resp):
                    yield out_ev
    else:
        ol_payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": 0.15 if tools else 0.25,
                "num_predict": max_tokens,
                "num_ctx": num_ctx,
            },
        }
        if tools:
            ol_payload["tools"] = tools

        async with async_client.stream("POST", f"{url}/api/chat", json=ol_payload) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                if not raw_line.strip():
                    continue
                try:
                    data = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                msg = data.get("message") or {}
                r_chunk = str(msg.get("thinking") or "")
                if r_chunk and not tc_acc and not accum_text_parts:
                    yield {"kind": "reasoning_delta", "content": r_chunk, "model": model_name}
                for idx, tc in enumerate(msg.get("tool_calls") or []):
                    fn = tc.get("function") or {}
                    tc_acc[idx] = {
                        "id": str(tc.get("id") or f"ol_tc_{idx}"),
                        "type": "function",
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                            if isinstance(fn.get("arguments"), dict)
                            else str(fn.get("arguments") or "{}"),
                        },
                    }
                txt_chunk = str(msg.get("content") or "")
                if txt_chunk:
                    accum_text_parts.append(txt_chunk)
                    if not tc_acc:
                        for clean_piece in _push_live_text(txt_chunk):
                            if clean_piece:
                                yield {"kind": "delta", "content": clean_piece}
                if data.get("done"):
                    finish_reason = "length" if data.get("done_reason") == "length" else "stop"

    if hold_buf and not in_think and not in_tool_xml and not tc_acc:
        yield {"kind": "delta", "content": hold_buf}

    raw_full = "".join(accum_text_parts)
    tool_calls_out = [tc_acc[k] for k in sorted(tc_acc.keys())]
    if not tool_calls_out and "<tool_call>" in raw_full.lower():
        tool_calls_out = _extract_inline_tool_calls_from_text(raw_full)

    yield {
        "kind": "turn_end",
        "content": _strip_non_answer_blocks(raw_full),
        "tool_calls": tool_calls_out,
        "finish_reason": finish_reason,
    }


def _build_scope_note(toolbox: LibraryAgentToolbox) -> str:
    """Construye una nota concisa para el system prompt cuando hay ámbito temático activo."""
    if toolbox.topic_scope_track_ids is not None:
        label = toolbox.topic_scope_name or f"Sub-tema #{toolbox.topic_id_default}"
        return (
            f"ÁMBITO ACTIVO DEL USUARIO: Las búsquedas híbridas de canciones están limitadas "
            f"estrictamente al sub-tema «{label}» ({len(toolbox.topic_scope_track_ids)} pistas en el sub-tema)."
        )
    if toolbox.macro_theme_id_default is not None:
        m_name = MACRO_THEME_BY_ID.get(int(toolbox.macro_theme_id_default), {}).get("name") or f"Macro-tema #{toolbox.macro_theme_id_default}"
        return (
            f"ÁMBITO ACTIVO DEL USUARIO: Las búsquedas generales están limitadas "
            f"por defecto al macro-tema «{m_name}»."
        )
    return ""


def _build_initial_messages(
    query: str,
    history: Optional[List[Dict[str, str]]],
    bundle: Dict[str, Any],
    active_galaxy_track_ids: Optional[List[int]],
    scope_note: str = "",
) -> List[Dict[str, Any]]:
    sys_prompt = _build_agent_system_prompt(
        bundle,
        active_galaxy_count=len(active_galaxy_track_ids) if active_galaxy_track_ids else 0,
        scope_note=scope_note,
    )
    messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    for m in (history or [])[-8:]:
        role = str(m.get("role") or "").strip().lower()
        content = str(m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:2500]})
    messages.append({"role": "user", "content": query.strip()})
    return messages


_MAX_TOOL_RESULT_CHARS = 12000


def _estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    total_chars = 0
    for m in messages:
        total_chars += len(str(m.get("content") or ""))
        if m.get("tool_calls"):
            total_chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return int(total_chars / 3.4) + len(messages) * 8


def _truncate_tool_payload_json(result_obj: Any, max_chars: int = _MAX_TOOL_RESULT_CHARS) -> str:
    raw = json.dumps(result_obj, ensure_ascii=False)
    if len(raw) <= max_chars:
        return raw
    if isinstance(result_obj, dict):
        compact = dict(result_obj)
        if isinstance(compact.get("tracks"), list):
            new_tracks = []
            for t in compact["tracks"]:
                if isinstance(t, dict) and isinstance(t.get("plain_lyrics"), str) and len(t["plain_lyrics"]) > 1200:
                    tc = dict(t)
                    tc["plain_lyrics"] = tc["plain_lyrics"][:1200] + "\n[...truncado por presupuesto de contexto...]"
                    new_tracks.append(tc)
                else:
                    new_tracks.append(t)
            compact["tracks"] = new_tracks
        raw = json.dumps(compact, ensure_ascii=False)
        if len(raw) <= max_chars:
            return raw
    return raw[: max(256, max_chars - 64)] + ' ... [truncado por presupuesto de contexto]'


def _fit_messages_to_context_window(
    messages: List[Dict[str, Any]],
    context_window: int,
    reserve_tokens: int = 2400,
) -> List[Dict[str, Any]]:
    """Compacta respuestas de herramientas antiguas e historial si se excede la ventana de contexto."""
    budget = max(4096, int(context_window or 32768) - max(512, int(reserve_tokens)))
    if _estimate_messages_tokens(messages) <= budget:
        return messages

    out = [dict(m) for m in messages]
    # Identificar el último índice de role="tool" para preservarlo íntegro
    last_tool_idx = -1
    for i in range(len(out) - 1, -1, -1):
        if out[i].get("role") == "tool":
            last_tool_idx = i
            break

    # Paso 1: compactar respuestas de herramientas anteriores
    for i, m in enumerate(out):
        if _estimate_messages_tokens(out) <= budget:
            return out
        if m.get("role") == "tool" and i != last_tool_idx:
            raw_c = str(m.get("content") or "")
            if len(raw_c) > 600:
                summary_txt = raw_c[:500] + "... [compactado por presupuesto de contexto]"
                try:
                    parsed = json.loads(raw_c)
                    if isinstance(parsed, dict) and isinstance(parsed.get("tracks"), list):
                        ids = [t.get("id") for t in parsed["tracks"][:15] if isinstance(t, dict) and t.get("id")]
                        summary_txt = json.dumps(
                            {"compactado": True, "track_ids": ids, "count": len(parsed["tracks"])},
                            ensure_ascii=False,
                        )
                except Exception:
                    pass
                out[i] = {**m, "content": summary_txt}

    # Paso 2: recortar historial previo (manteniendo system [0] y la pregunta actual + tool calls recientes)
    if _estimate_messages_tokens(out) > budget:
        keep_prefix = out[:1]
        rest = out[1:]
        # Localizar último mensaje user real antes del bucle de tools
        last_user_idx = -1
        for i in range(len(rest) - 1, -1, -1):
            if rest[i].get("role") == "user":
                last_user_idx = i
                break
        if last_user_idx > 0:
            history_part = rest[:last_user_idx]
            tail_part = rest[last_user_idx:]
            while history_part and _estimate_messages_tokens(keep_prefix + history_part + tail_part) > budget:
                history_part.pop(0)
            out = keep_prefix + history_part + tail_part

    return out


def _append_tool_calls_to_messages(
    messages: List[Dict[str, Any]],
    assistant_content: str,
    tool_calls: List[Dict[str, Any]],
    toolbox: LibraryAgentToolbox,
) -> None:
    messages.append({
        "role": "assistant",
        "content": assistant_content or "",
        "tool_calls": tool_calls,
    })
    for tc in tool_calls:
        tc_id = str(tc.get("id") or "tc_0")
        fn = tc.get("function") or {}
        fn_name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        result_obj = toolbox.execute(fn_name, raw_args)
        messages.append({
            "role": "tool",
            "tool_call_id": tc_id,
            "name": fn_name,
            "content": _truncate_tool_payload_json(result_obj),
        })


def _mark_last_tool_response_final(messages: List[Dict[str, Any]], matched_count: int) -> None:
    """Añade una nota al último resultado de herramienta indicando que debe redactar la respuesta final."""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if msg.get("role") != "tool":
            continue
        raw = msg.get("content")
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            return
        if isinstance(parsed, dict):
            updated_payload = dict(parsed)
            updated_payload["_system_note"] = (
                f"Límite máximo de llamadas a herramientas alcanzado ({matched_count} pistas acumuladas en contexto). "
                "NO invoques más herramientas ni emitas <tool_call>. Redacta ahora directamente la respuesta final completa "
                "en español para el usuario usando únicamente la información ya recuperada."
            )
            messages[idx] = {**msg, "content": json.dumps(updated_payload, ensure_ascii=False)}
        return


# ---------------------------------------------------------------------------
# Puntos de entrada públicos: Síncrono y SSE Streaming
# ---------------------------------------------------------------------------


def run_agentic_lyrics_chat(
    query: str,
    bundle: Dict[str, Any],
    base_url: str,
    model_name: str,
    context_window: int = 32768,
    history: Optional[List[Dict[str, str]]] = None,
    top_k: int = 40,
    macro_theme_id: Optional[int] = None,
    active_galaxy_track_ids: Optional[List[int]] = None,
    db_path: Path = DB_PATH,
    used_backend: Optional[str] = None,
    topic_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Ejecuta el agente Tool-Calling síncrono sobre LM Studio / Ollama sin fallback heurístico."""
    t0 = time.perf_counter()
    eff_backend = (used_backend or "").strip() or detect_llm_backend_label(base_url)
    toolbox = LibraryAgentToolbox(
        bundle=bundle,
        db_path=db_path,
        top_k=top_k,
        macro_theme_id_default=macro_theme_id,
        active_galaxy_track_ids=active_galaxy_track_ids,
        topic_id_default=topic_id,
    )
    messages = _build_initial_messages(
        query,
        history,
        bundle,
        active_galaxy_track_ids,
        scope_note=_build_scope_note(toolbox),
    )

    answer = ""
    answer_truncated = False

    with httpx.Client(
        timeout=httpx.Timeout(180.0, connect=8.0),
        headers=get_local_llm_auth_headers(),
    ) as client:
        for step_idx in range(RAG_AGENT_MAX_ITERATIONS):
            is_last_turn = step_idx == (RAG_AGENT_MAX_ITERATIONS - 1)
            tools_param = None if is_last_turn else AGENT_TOOLS_SCHEMA
            max_tok = RAG_FINAL_MAX_TOKENS if is_last_turn else RAG_TOOL_MAX_TOKENS

            if is_last_turn:
                _mark_last_tool_response_final(messages, len(toolbox.build_matched_outputs()[0]))

            fitted_messages = _fit_messages_to_context_window(messages, context_window, reserve_tokens=max_tok + 400)
            from services.lmstudio_client import llm_priority_slot

            with llm_priority_slot(priority="interactive"):
                content, tool_calls, fr = _call_llm_with_tools_sync(
                    messages=fitted_messages,
                    base_url=base_url,
                    model_name=model_name,
                    tools=tools_param,
                    max_tokens=max_tok,
                    num_ctx=context_window,
                    client=client,
                )
            if tool_calls and not is_last_turn:
                _append_tool_calls_to_messages(messages, content, tool_calls, toolbox)
                continue

            if is_last_turn and not content.strip():
                retry_messages = list(messages) + [
                    {
                        "role": "user",
                        "content": (
                            "No puedes llamar más herramientas. Redacta directamente la respuesta final "
                            "en español con las pistas ya recuperadas."
                        ),
                    }
                ]
                with llm_priority_slot(priority="interactive"):
                    content, _, fr = _call_llm_with_tools_sync(
                        messages=retry_messages,
                        base_url=base_url,
                        model_name=model_name,
                        tools=None,
                        max_tokens=RAG_FINAL_MAX_TOKENS,
                        num_ctx=context_window,
                        client=client,
                    )

            answer = content
            answer_truncated = (fr == "length")
            break

    if not answer.strip():
        raise RuntimeError(f"El modelo ({model_name}) devolvió una respuesta vacía sin texto ni herramientas.")

    if answer_truncated:
        answer = _trim_to_last_complete_block(answer) + "\n\n_(Respuesta truncada por el límite de longitud del modelo.)_"

    matched_tracks, matched_ids = toolbox.build_matched_outputs()
    toolbox.add_step(f"(LLM {model_name}): Síntesis final con {len(matched_tracks)} pistas en contexto.")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "answer": answer.strip(),
        "matched_tracks": matched_tracks,
        "matched_track_ids": matched_ids,
        "detected_filters": toolbox.detected_filters,
        "retrieval_steps": toolbox.retrieval_steps,
        "used_backend": eff_backend,
        "used_model": model_name,
        "latency_ms": latency_ms,
        "truncated": answer_truncated,
    }


async def stream_agentic_lyrics_chat(
    query: str,
    bundle: Dict[str, Any],
    base_url: str,
    model_name: str,
    context_window: int = 32768,
    history: Optional[List[Dict[str, str]]] = None,
    top_k: int = 40,
    macro_theme_id: Optional[int] = None,
    active_galaxy_track_ids: Optional[List[int]] = None,
    db_path: Path = DB_PATH,
    used_backend: Optional[str] = None,
    topic_id: Optional[int] = None,
    is_disconnected: Optional[Any] = None,
) -> AsyncIterator[str]:
    """Generador SSE asíncrono: emite pasos de herramientas en vivo, deltas y done."""
    t0 = time.perf_counter()
    eff_backend = (used_backend or "").strip() or detect_llm_backend_label(base_url)

    def _sse(event_name: str, payload: Dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    toolbox = LibraryAgentToolbox(
        bundle=bundle,
        db_path=db_path,
        top_k=top_k,
        macro_theme_id_default=macro_theme_id,
        active_galaxy_track_ids=active_galaxy_track_ids,
        topic_id_default=topic_id,
    )
    messages = _build_initial_messages(
        query,
        history,
        bundle,
        active_galaxy_track_ids,
        scope_note=_build_scope_note(toolbox),
    )

    def _emit_meta() -> str:
        m_tracks, m_ids = toolbox.build_matched_outputs()
        return _sse(
            "meta",
            {
                "matched_tracks": m_tracks,
                "matched_track_ids": m_ids,
                "detected_filters": toolbox.detected_filters,
                "retrieval_steps": list(toolbox.retrieval_steps),
                "used_backend": eff_backend,
                "used_model": model_name,
            },
        )

    yield _emit_meta()

    answer_parts: List[str] = []
    answer_truncated = False

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(180.0, connect=8.0),
            headers=get_local_llm_auth_headers(),
        ) as async_client:
            for step_idx in range(RAG_AGENT_MAX_ITERATIONS):
                if is_disconnected is not None and await is_disconnected():
                    return
                is_last_turn = step_idx == (RAG_AGENT_MAX_ITERATIONS - 1)
                tools_param = None if is_last_turn else AGENT_TOOLS_SCHEMA
                max_tok = RAG_FINAL_MAX_TOKENS if is_last_turn else RAG_TOOL_MAX_TOKENS

                if is_last_turn:
                    _mark_last_tool_response_final(messages, len(toolbox.build_matched_outputs()[0]))
                    yield _sse("status", {"detail": f" Redactando respuesta final con {model_name}..."})
                elif step_idx == 0:
                    yield _sse("status", {"detail": f" {model_name} analizando consulta y eligiendo herramientas..."})
                else:
                    yield _sse("status", {"detail": f" {model_name} evaluando resultados (paso {step_idx + 1})..."})

                turn_tool_calls: List[Dict[str, Any]] = []
                turn_content = ""
                turn_fr = "stop"

                max_attempts = 2 if is_last_turn else 1
                for attempt_idx in range(max_attempts):
                    if is_disconnected is not None and await is_disconnected():
                        return
                    cur_messages = _fit_messages_to_context_window(messages, context_window, reserve_tokens=max_tok + 400)
                    if attempt_idx > 0:
                        if answer_parts:
                            yield _sse("reset_delta", {"reason": "retry"})
                        answer_parts.clear()
                        yield _sse("status", {"detail": " Reintentando redacción final..."})
                        cur_messages = list(cur_messages) + [
                            {
                                "role": "user",
                                "content": (
                                    "No puedes llamar más herramientas. Redacta directamente la respuesta final "
                                    "en español con las pistas ya recuperadas."
                                ),
                            }
                        ]

                    turn_tool_calls = []
                    turn_content = ""
                    turn_fr = "stop"
                    sent_writing_status = False

                    from services.lmstudio_client import async_llm_priority_slot

                    async with async_llm_priority_slot(priority="interactive"):
                        async for ev in _stream_llm_turn_with_tools(
                            messages=cur_messages,
                            base_url=base_url,
                            model_name=model_name,
                            tools=tools_param,
                            max_tokens=max_tok,
                            num_ctx=context_window,
                            async_client=async_client,
                        ):
                            if ev["kind"] == "status":
                                yield _sse("status", {"detail": ev["detail"]})
                            elif ev["kind"] == "reasoning_delta":
                                yield _sse("reasoning_delta", {"content": ev["content"], "model": ev.get("model", "")})
                            elif ev["kind"] == "delta":
                                piece = ev["content"]
                                if piece:
                                    if not sent_writing_status:
                                        sent_writing_status = True
                                        yield _sse("status", {"detail": " Redactando respuesta final..."})
                                    # Si estamos seguros de que no habrá tool_call en este turno, emitir al instante
                                    if is_last_turn or "<tool_call" not in piece:
                                        answer_parts.append(piece)
                                        yield _sse("delta", {"content": piece})
                            elif ev["kind"] == "turn_end":
                                turn_content = ev["content"]
                                turn_tool_calls = ev["tool_calls"]
                                turn_fr = ev["finish_reason"]

                    if not is_last_turn or "".join(answer_parts).strip() or turn_content.strip():
                        break

                if turn_tool_calls and not is_last_turn:
                    # Ejecutar cada herramienta secuencialmente emitiendo estado vivo antes y meta actualizada después
                    if answer_parts:
                        yield _sse("reset_delta", {"reason": "tool_call"})
                    answer_parts.clear()
                    messages.append({
                        "role": "assistant",
                        "content": turn_content or "",
                        "tool_calls": turn_tool_calls,
                    })
                    for tc in turn_tool_calls:
                        if is_disconnected is not None and await is_disconnected():
                            return
                        tc_id = str(tc.get("id") or "tc_0")
                        fn = tc.get("function") or {}
                        fn_name = str(fn.get("name") or "")
                        raw_args = fn.get("arguments")
                        yield _sse("status", {"detail": _describe_tool_invocation(fn_name, raw_args)})
                        await asyncio.sleep(0)
                        t_tool0 = time.perf_counter()
                        prev_steps_len = len(toolbox.retrieval_steps)
                        result_obj = await asyncio.to_thread(toolbox.execute, fn_name, raw_args)
                        tool_ms = round((time.perf_counter() - t_tool0) * 1000.0)
                        if len(toolbox.retrieval_steps) > prev_steps_len:
                            toolbox.retrieval_steps[-1] = f"{toolbox.retrieval_steps[-1]} ({tool_ms} ms)"
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": fn_name,
                            "content": _truncate_tool_payload_json(result_obj),
                        })
                        yield _emit_meta()
                    continue

                if not "".join(answer_parts).strip() and turn_content.strip():
                    answer_parts.append(turn_content.strip())
                    yield _sse("delta", {"content": turn_content.strip()})

                answer_truncated = (turn_fr == "length")
                break
    except Exception as exc:
        logger.error("Error durante streaming del chatbot agéntico: %s", exc)
        yield _sse("error", {"detail": f"Error en el servidor LLM ({model_name}): {exc}"})
        return

    final_answer = "".join(answer_parts).strip()
    if not final_answer:
        yield _sse("error", {"detail": f"El modelo {model_name} no generó respuesta."})
        return

    if answer_truncated:
        trunc_note = "\n\n_(Respuesta truncada por el límite de longitud del modelo.)_"
        final_answer += trunc_note
        yield _sse("delta", {"content": trunc_note})

    matched_tracks, matched_ids = toolbox.build_matched_outputs()
    toolbox.add_step(f"(LLM {model_name}): Síntesis final con {len(matched_tracks)} pistas en contexto.")
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    yield _sse(
        "done",
        {
            "answer": final_answer,
            "matched_tracks": matched_tracks,
            "matched_track_ids": matched_ids,
            "detected_filters": toolbox.detected_filters,
            "retrieval_steps": toolbox.retrieval_steps,
            "used_backend": eff_backend,
            "used_model": model_name,
            "latency_ms": latency_ms,
            "truncated": answer_truncated,
        },
    )
