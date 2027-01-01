"""Servicio de captura de letras locales (.lrc, .txt, tags embebidos) y remotas (LRCLIB)."""

from __future__ import annotations

import asyncio
from collections import defaultdict
import json
import logging
import os
import re
import threading
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import quote

import httpx
import mutagen

from config import DB_PATH
from database import (
    compute_partial_hash,
    fetch_tracks_for_lyrics_capture,
    get_app_setting,
    get_db_connection,
    prune_missing_tracks_in_db,
    save_track_lyrics_atomic,
    save_track_lyrics_batch,
    sync_instrumental_tracks_to_lyrics,
    update_track_file_identity,
)
from services.lyrics_tag_writer import embed_lyrics_in_audio_file

logger = logging.getLogger("sonic_anima.lyrics")

LRCLIB_BASE_URL = "https://lrclib.net/api"
LYRICS_OVH_BASE_URL = "https://api.lyrics.ovh/v1"
GENIUS_API_BASE_URL = "https://api.genius.com"
HTTP_USER_AGENT = "SonicAnima/1.0 (https://local.sonic-anima)"

_LRC_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_LRC_INLINE_TIME_RE = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")
_LRC_META_RE = re.compile(r"^\[(ar|ti|al|au|length|by|offset|re|ve|tool):.*\]$", re.IGNORECASE)
_NOISE_TITLE_RE = re.compile(
    r"\s*(?:[\(\[](?:feat\.?|ft\.?|with|official\s*(?:audio|video|lyric)|(?:\d{4}\s+)?remaster(?:ed)?(?:\s*\d{4})?|radio\s*edit|album\s*version|explicit|clean|live|bonus\s*track|re-?issue|deluxe|anniversary)[^\)\]]*[\)\]]"
    r"|-\s*(?:\d{4}\s+)?remaster(?:ed)?(?:\s*\d{4})?\b.*$)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Utilidades de formato .LRC y detección de idioma
# ---------------------------------------------------------------------------


def has_lrc_timestamps(text: str) -> bool:
    if not text:
        return False
    return len(_LRC_TIME_RE.findall(text)) >= 2


def parse_lrc_to_plain(lrc_text: str) -> str:
    """Elimina marcas de tiempo [mm:ss.xx], <mm:ss.xx> y cabeceras LRC dejando texto limpio."""
    if not lrc_text:
        return ""
    lines: List[str] = []
    for raw_line in lrc_text.replace("\r\n", "\n").split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        if _LRC_META_RE.match(stripped):
            continue
        cleaned = _LRC_INLINE_TIME_RE.sub("", _LRC_TIME_RE.sub("", stripped)).strip()
        if cleaned:
            lines.append(cleaned)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines).strip()


def _format_ms_to_lrc_tag(ms: int) -> str:
    ms = max(0, int(ms))
    total_cs = ms // 10
    minutes = total_cs // 6000
    rem = total_cs % 6000
    seconds = rem // 100
    cs = rem % 100
    return f"[{minutes:02d}:{seconds:02d}.{cs:02d}]"


def _read_text_file_safe(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, OSError):
            continue
    return ""


def clean_artist_title(artist: str, title: str) -> Tuple[str, str]:
    c_artist = re.sub(r"\s+(?:feat\.?|ft\.?|x|&)\s+.*$", "", artist or "", flags=re.IGNORECASE).strip()
    c_title = _NOISE_TITLE_RE.sub("", title or "").strip()
    c_title = re.sub(r"^\d{1,2}\s*[-–.]\s*", "", c_title).strip()
    return c_artist or (artist or "").strip(), c_title or (title or "").strip()


_INVALID_ARTISTS = {
    "",
    "unknown",
    "unknown artist",
    "artista desconocido",
    "desconocido",
    "various artists",
    "varios artistas",
    "va",
    "n/a",
    "none",
    "null",
}
_INVALID_TITLES = {
    "",
    "unknown",
    "unknown title",
    "untitled",
    "sin titulo",
    "desconocido",
    "n/a",
    "none",
    "null",
}
_INVALID_ALBUMS = {
    "",
    "unknown",
    "unknown album",
    "album desconocido",
    "desconocido",
    "n/a",
    "none",
    "null",
}
_GENERIC_TRACK_TITLE_RE = re.compile(
    r"^(?:track|pista|audio|song|cancion)\s*[-_#]?\s*\d{1,3}$",
    re.IGNORECASE,
)
_NOISE_ALBUM_RE = re.compile(
    r"\s*(?:"
    r"\([^)]*(?:deluxe|bonus\s*track|remaster(?:ed)?|anniversary|special\s*edition|expanded|explicit|clean|re-?issue|redux|edition|version|\b(?:19|20)\d{2}\b)[^)]*\)"
    r"|\[[^\]]*\]"
    r"|\s+-\s+(?:ep|single)\b.*$"
    r")",
    re.IGNORECASE,
)
_BRACKET_SUFFIX_RE = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]")
_COLLAB_SPLIT_RE = re.compile(
    r"\s*(?:,|;|&|/)\s*|\s+(?:feat\.?|ft\.?|with|x)\s+",
    re.IGNORECASE,
)
_EXPLICIT_INSTRUMENTAL_META_RE = re.compile(
    r"(?:[\(\[\-]\s*(?:instrumental(?:\s+version|\s+mix|\s+edit)?|instrumentals|score|karaoke|backing\s+track)\b"
    r"|\bthe\s+[^\(\)\[\]]*\binstrumentals\b"
    r"|\binstrumental\s+edition\b)",
    re.IGNORECASE,
)
_INSTRUMENTAL_LYRICS_RE = re.compile(
    r"(?:^\s*[\[\(]?\s*(?:this\s+song\s+is\s+)?instrumental\s*[\]\)]?\s*$"
    r"|^\s*[\(\[]\s*instrumental\s*[\)\]]"
    r"|\((?:instrumental|score)\)\s*$"
    r"|\b(?:this\s+song\s+is\s+instrumental|no\s+lyrics|sin\s+letra)\b)",
    re.IGNORECASE,
)
_INVALID_LYRICS_PLACEHOLDER_RE = re.compile(
    r"(?:^\s*\[(?:music|composed|written|produced|lyrics|inst)\s*:.*\]\s*$"
    r"|^\s*(?:gutterals\s+(?:and|&)\s+samples|samples\s+(?:and|&)\s+gutterals)\s*$)",
    re.IGNORECASE,
)
_AMBIGUOUS_SHORT_TITLES = {
    "intro",
    "outro",
    "interlude",
    "untitled",
    "prologue",
    "epilogue",
    "prelude",
    "skit",
    "instrumental",
}


def _normalize_meta_text(text: str) -> str:
    stripped = "".join(
        ch for ch in unicodedata.normalize("NFKD", text or "")
        if not unicodedata.combining(ch)
    )
    return re.sub(r"\s+", " ", stripped.lower()).strip()


def _norm_alnum(text: str) -> str:
    norm = _normalize_meta_text(text)
    norm = re.sub(r"['’]", "", norm)
    norm = re.sub(r"[^\w\s]|_", " ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _strip_brackets(text: str) -> str:
    return _BRACKET_SUFFIX_RE.sub("", text or "").strip()


def clean_album_name(album: str) -> str:
    """Limpia comillas y sufijos de edición en nombres de álbum; vacía si es genérico."""
    text = (album or "").strip().strip('"\'“”‘’«»').strip()
    if not text or _normalize_meta_text(text) in _INVALID_ALBUMS:
        return ""
    cleaned = _NOISE_ALBUM_RE.sub("", text).strip().strip('"\'“”‘’«»').strip()
    if cleaned and _normalize_meta_text(cleaned) in _INVALID_ALBUMS:
        return ""
    return cleaned or text


def _artists_match(target_artist: str, candidate_artist: str) -> bool:
    """Comprueba identidad normalizada de artista (sin subcadenas arbitrarias como Boris -> Boris Moiseev)."""
    raw_t = _norm_alnum(target_artist)
    raw_c = _norm_alnum(candidate_artist)
    if not raw_t or not raw_c:
        return False
    if raw_t == raw_c:
        return True

    amp_t = _norm_alnum(re.sub(r"\s*&\s*", " and ", target_artist or ""))
    amp_c = _norm_alnum(re.sub(r"\s*&\s*", " and ", candidate_artist or ""))
    if amp_t and amp_t == amp_c:
        return True

    clean_t = _norm_alnum(_strip_brackets(clean_artist_title(target_artist, "")[0]))
    clean_c = _norm_alnum(_strip_brackets(clean_artist_title(candidate_artist, "")[0]))
    if clean_t and clean_c and clean_t == clean_c:
        return True

    tokens_t = {
        tok
        for part in (target_artist, _strip_brackets(target_artist))
        for seg in _COLLAB_SPLIT_RE.split(part or "")
        for tok in (_norm_alnum(_strip_brackets(seg)),)
        if tok
    }
    tokens_c = {
        tok
        for part in (candidate_artist, _strip_brackets(candidate_artist))
        for seg in _COLLAB_SPLIT_RE.split(part or "")
        for tok in (_norm_alnum(_strip_brackets(seg)),)
        if tok
    }
    return bool(tokens_t & tokens_c)


def _titles_match(target_title: str, candidate_title: str) -> bool:
    """Comprueba identidad normalizada de título (sin subcadenas arbitrarias como Luna -> Golubaya luna)."""
    raw_t = _norm_alnum(target_title)
    raw_c = _norm_alnum(candidate_title)
    if not raw_t or not raw_c:
        return False
    if raw_t == raw_c:
        return True

    clean_t = _norm_alnum(_strip_brackets(clean_artist_title("", target_title)[1]))
    clean_c = _norm_alnum(_strip_brackets(clean_artist_title("", candidate_title)[1]))
    return bool(clean_t and clean_c and clean_t == clean_c)


def _albums_match(target_album: str, candidate_album: str) -> bool:
    """Comprueba coincidencia de álbum normalizado (sin bloquear cuando alguno está vacío)."""
    clean_a = clean_album_name(target_album)
    clean_b = clean_album_name(candidate_album)
    if not clean_a or not clean_b:
        return True
    na = _norm_alnum(clean_a)
    nb = _norm_alnum(clean_b)
    if not na or not nb:
        return True
    if na == nb:
        return True
    if min(len(na), len(nb)) >= 4 and (na.startswith(nb + " ") or nb.startswith(na + " ")):
        return True
    return False


def _max_lrc_timestamp_sec(synced_lrc: str) -> float:
    """Devuelve el timestamp máximo en segundos de una letra .LRC."""
    if not synced_lrc:
        return 0.0
    matches = _LRC_TIME_RE.findall(synced_lrc)
    if not matches:
        return 0.0
    return float(max(int(m) * 60 + int(s) for m, s, _ in matches))


def is_explicit_instrumental_metadata(title: str, album: str = "") -> bool:
    """Detecta pistas marcadas explícitamente como instrumentales/score en título o álbum."""
    if "vocal" in (title or "").lower():
        return False
    return bool(
        _EXPLICIT_INSTRUMENTAL_META_RE.search(title or "")
        or _EXPLICIT_INSTRUMENTAL_META_RE.search(album or "")
    )


def _classify_extracted_lyrics_text(plain_text: str, title: str = "", artist: str = "") -> str:
    """Clasifica un texto candidato en 'valid', 'instrumental' o 'invalid'."""
    p = (plain_text or "").strip()
    if len(p) < 15:
        return "invalid"
    if len(p) < 160 and _INSTRUMENTAL_LYRICS_RE.search(p):
        return "instrumental"
    if len(p) < 120 and _INVALID_LYRICS_PLACEHOLDER_RE.search(p):
        return "invalid"
    non_empty = [ln.strip() for ln in p.splitlines() if ln.strip()]
    if len(non_empty) == 1:
        norm_p = _norm_alnum(p)
        if norm_p and (
            (title and norm_p == _norm_alnum(title))
            or (title and artist and norm_p == _norm_alnum(f"{artist} {title}"))
        ):
            return "invalid"
    return "valid"


_VALID_SHORT_TRAILING_WORDS = {
    "a", "i", "o", "y", "u", "e",
    "in", "on", "to", "it", "me", "my", "up", "go", "no", "so", "do", "we", "he", "be", "us",
    "or", "of", "at", "by", "as", "if", "is", "am", "oh", "ah", "la", "na", "ya", "yo",
    "tu", "te", "se", "el", "un", "en", "de", "es", "si", "ni", "lo", "le", "mi", "su", "ti",
    "al", "an", "uh", "hm", "mm", "da", "ja", "du", "zu", "im", "er", "et", "ou", "je", "ne",
    "ce", "ça", "ma", "ta", "sa", "va", "vu", "di", "il", "ci", "vi", "ko", "wo", "wa", "ka",
    "ga", "mo", "hi", "ok", "tv", "dj", "id", "ex", "em", "ye", "ay", "eh", "ow", "oo",
    "ll", "ve", "nt", "st", "nd", "rd", "th", "sh", "fa", "pa", "hu",
}

_SUSPICIOUS_DIRTY_PATTERNS = (
    re.compile(
        r"not for commercial use|not licensed to display|lyrics licensed|powered by musixmatch|lyrics provided by",
        re.IGNORECASE,
    ),
    re.compile(
        r"\d*embed\s*$|you might also like|see .* liveget tickets|contributors?translations?|read more",
        re.IGNORECASE,
    ),
    re.compile(
        r"we do not have the lyrics|lyrics coming soon|lyrics not available|no lyrics available|add lyrics|submit lyrics|instrumental only",
        re.IGNORECASE,
    ),
    re.compile(
        r"<br\s*/?>|</?p>|&amp;|&quot;|&#\d+;|&apos;|&nbsp;",
        re.IGNORECASE,
    ),
    re.compile(r"Ã[¡©­³º±¼¶¤]|â€™|â€œ|â€\x9d|â€“|â€”|Ãƒ|ï¿½"),
)

_OVH_PAROLES_HEADER_RE = re.compile(
    r"^\s*paroles\s+de\s+la\s+chanson\s+.+?\s+par\s+.+?(?:\r?\n)+",
    re.IGNORECASE,
)


def _ends_abruptly_midword(text: str) -> bool:
    """Detecta cortes a mitad de palabra o fragmentos sospechosos al final de un texto."""
    s = (text or "").rstrip()
    if not s:
        return False
    if s[-1] in ".!?)\"'»…]}":
        return False

    m_line_frag = re.search(r"(?:^|\n)([A-ZÁÉÍÓÚÑ][a-záéíóúñ]{0,2})$", s)
    if m_line_frag:
        frag = m_line_frag.group(1)
        if frag.lower() not in {
            "no", "oh", "ah", "go", "so", "do", "we", "he", "me", "my", "to", "in", "on", "up",
            "ya", "yo", "si", "sí", "él", "tú", "la", "el", "en", "de", "y", "a", "o", "i",
        }:
            return True

    m_short = re.search(r"(?:^|\s)([a-zA-Z]{1,2})$", s)
    if m_short:
        low = m_short.group(1).lower()
        if low == "re":
            return True
        if low not in _VALID_SHORT_TRAILING_WORDS:
            return True

    return False


def _matches_suspicious_dirty_pattern(plain_text: str) -> bool:
    return any(pat.search(plain_text or "") for pat in _SUSPICIOUS_DIRTY_PATTERNS)


def is_suspicious_lyrics_text(plain_text: str) -> bool:
    """Detecta si una letra parece truncada (~255/1024), sucia o aplastada sin saltos de línea."""
    p = (plain_text or "").strip()
    if not p:
        return True
    clen = len(p)
    blen = len(p.encode("utf-8"))

    # 1. Cortes duros alrededor de 255 caracteres/bytes
    if (250 <= clen <= 256) or (250 <= blen <= 256):
        if _ends_abruptly_midword(p) or (clen in (254, 255) and p[-1] not in ".!?)\"'»…]}"):
            return True

    # 2. Cortes abruptos alrededor de 1024 bytes
    if ((995 <= clen <= 1026) or (1018 <= blen <= 1026)) and _ends_abruptly_midword(p):
        return True

    # 3. Muro de texto sin saltos de línea o bug de comillas CSV ""
    non_empty_lines = [ln for ln in p.splitlines() if ln.strip()]
    if p.lstrip().startswith('""') or (clen >= 300 and len(non_empty_lines) <= 2):
        return True

    # 4. Avisos de licencia, basura de scraper, HTML, mojibake o elipsis corta
    if _matches_suspicious_dirty_pattern(p):
        return True
    if clen < 600 and (p.endswith("...") or p.endswith("…")):
        return True

    return False


def is_remote_better_than_suspicious_local(local_plain: str, remote_plain: str) -> bool:
    """Valida si una letra remota mejora objetivamente un tag local sospechoso."""
    rem = (remote_plain or "").strip()
    loc = (local_plain or "").strip()
    if not rem or is_suspicious_lyrics_text(rem):
        return False
    if not loc:
        return True

    loc_lines = [ln for ln in loc.splitlines() if ln.strip()]
    rem_lines = [ln for ln in rem.splitlines() if ln.strip()]
    is_wall = loc.lstrip().startswith('""') or (len(loc) >= 300 and len(loc_lines) <= 2)
    if is_wall:
        return len(rem_lines) >= 5 and len(rem) >= int(len(loc) * 0.75)

    if _matches_suspicious_dirty_pattern(loc):
        return len(rem) >= int(len(loc) * 0.7)

    return len(rem) >= max(len(loc) + 60, int(len(loc) * 1.25))


def is_searchable_artist_title(artist: str, title: str) -> bool:
    """Descarta metadatos genéricos/vacíos antes de consultar APIs remotas."""
    raw_a = _normalize_meta_text(artist)
    raw_t = _normalize_meta_text(title)
    if raw_a in _INVALID_ARTISTS or raw_t in _INVALID_TITLES:
        return False
    if _GENERIC_TRACK_TITLE_RE.match(raw_t):
        return False

    c_artist, c_title = clean_artist_title(artist, title)
    clean_a = _normalize_meta_text(c_artist)
    clean_t = _normalize_meta_text(c_title)
    if clean_a in _INVALID_ARTISTS or clean_t in _INVALID_TITLES:
        return False
    if _GENERIC_TRACK_TITLE_RE.match(clean_t):
        return False
    return True


_LANG_STOPWORDS: Dict[str, set] = {
    "es": {
        "que", "de", "y", "la", "el", "en", "no", "te", "me", "mi", "por", "para",
        "como", "cuando", "amor", "vida", "corazón", "corazon", "noche", "solo",
        "sin", "con", "una", "un", "es", "tu", "tú", "yo", "si", "pero", "más", "mas",
        "todo", "nada", "siempre", "quiero", "eres", "soy",
    },
    "en": {
        "the", "you", "i", "and", "to", "my", "in", "of", "me", "it", "we", "is",
        "love", "on", "for", "that", "all", "your", "know", "when", "heart", "night",
        "baby", "feel", "never", "just", "with", "this", "don't", "dont", "i'm", "im",
        "can't", "cant", "like", "what", "one",
    },
    "pt": {
        "eu", "você", "voce", "não", "nao", "meu", "minha", "com", "por", "para",
        "coração", "coracao", "saudade", "amor", "tudo", "mais", "um", "uma", "em",
        "que", "se", "é", "pra", "vocês", "nosso", "nossa",
    },
    "fr": {
        "je", "tu", "il", "elle", "nous", "vous", "le", "la", "les", "des", "un",
        "une", "est", "dans", "pour", "avec", "mon", "ton", "amour", "cœur", "coeur",
        "tout", "suis", "pas", "plus", "qui", "quoi", "sans",
    },
    "de": {
        "ich", "du", "und", "die", "der", "das", "ist", "nicht", "ein", "eine",
        "mein", "dein", "mit", "liebe", "herz", "welt", "nacht", "wir", "ihr",
        "mich", "dich", "auf", "für", "fur",
    },
    "it": {
        "io", "tu", "che", "non", "per", "con", "il", "la", "mio", "mia", "amore",
        "cuore", "vita", "sempre", "tutto", "più", "piu", "sono", "sei", "nel",
        "della", "notte", "quando",
    },
}


_CYRILLIC_HOMOGLYPHS = str.maketrans(
    {
        "\u0435": "e",
        "\u0430": "a",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0445": "x",
        "\u0443": "y",
        "\u0456": "i",
    }
)


def detect_lyrics_language(text: str) -> str:
    """Detector heurístico rápido multilingüe sin dependencias externas."""
    if not text or len(text.strip()) < 12:
        return ""
    sample = text[:2500]
    ja_count = len(re.findall(r"[\u3040-\u309f\u30a0-\u30ff]", sample))
    ko_count = len(re.findall(r"[\uac00-\ud7af]", sample))
    ru_count = len(re.findall(r"[\u0400-\u04ff]", sample))
    zh_count = len(re.findall(r"[\u4e00-\u9fff]", sample))
    latin_count = len(re.findall(r"[a-zA-ZÀ-ÿ]", sample))

    if ja_count >= 5 and ja_count >= latin_count * 0.08:
        return "ja"
    if ko_count >= 5 and ko_count >= latin_count * 0.08:
        return "ko"
    if (ru_count >= 8 and ru_count >= latin_count * 0.15) or (latin_count == 0 and ru_count >= 3):
        return "ru"
    if zh_count >= 5 and zh_count >= latin_count * 0.08:
        return "zh"

    normalized_sample = sample.lower().translate(_CYRILLIC_HOMOGLYPHS)
    tokens = re.findall(r"[a-zA-ZÀ-ÿ']+", normalized_sample)
    if not tokens:
        return ""

    token_count = max(1, len(tokens))
    scores: Dict[str, float] = {}
    for lang, vocab in _LANG_STOPWORDS.items():
        hits = sum(1 for tok in tokens if tok in vocab)
        scores[lang] = hits / token_count

    if any(ch in normalized_sample for ch in ("ñ", "¡", "¿")):
        scores["es"] += 0.08
    if any(ch in normalized_sample for ch in ("ã", "õ")):
        scores["pt"] += 0.10
    if any(ch in normalized_sample for ch in ("ß", "ä", "ö", "ü")):
        scores["de"] += 0.06
    if any(ch in normalized_sample for ch in ("ç", "ê", "à", "ù")):
        scores["fr"] += 0.03

    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < 0.04:
        return "other"
    return best_lang


# ---------------------------------------------------------------------------
# Extracción local (.lrc, .txt y tags embebidos via Mutagen)
# ---------------------------------------------------------------------------


def extract_local_lyrics(
    file_path: Union[str, Path],
    title: str = "",
    artist: str = "",
) -> Dict[str, Any]:
    """Busca letra en .lrc adyacente, tags embebidos (mutagen) o .txt adyacente."""
    path = Path(file_path)
    if not path.exists():
        return {"found": False}

    # 1) Archivo .lrc hermano
    for lrc_candidate in (path.with_suffix(".lrc"), path.with_suffix(".LRC")):
        if lrc_candidate.exists() and lrc_candidate.is_file():
            raw = _read_text_file_safe(lrc_candidate).strip()
            if raw:
                if has_lrc_timestamps(raw):
                    plain = parse_lrc_to_plain(raw)
                    cls = _classify_extracted_lyrics_text(plain, title, artist)
                    if cls == "instrumental":
                        return {"found": False, "instrumental": True, "source": "local_instrumental"}
                    if cls == "valid":
                        return {
                            "found": True,
                            "lyrics_status": "synced",
                            "source": "local_lrc",
                            "is_synced": 1,
                            "synced_lrc": raw,
                            "plain_lyrics": plain,
                            "language": detect_lyrics_language(plain),
                        }
                else:
                    plain_only = (
                        parse_lrc_to_plain(raw)
                        if (_LRC_TIME_RE.search(raw) or _LRC_INLINE_TIME_RE.search(raw))
                        else raw
                    )
                    cls = _classify_extracted_lyrics_text(plain_only, title, artist)
                    if cls == "instrumental":
                        return {"found": False, "instrumental": True, "source": "local_instrumental"}
                    if cls == "valid":
                        return {
                            "found": True,
                            "lyrics_status": "found",
                            "source": "local_lrc",
                            "is_synced": 0,
                            "synced_lrc": "",
                            "plain_lyrics": plain_only,
                            "language": detect_lyrics_language(plain_only),
                        }

    # 2) Tags embebidos con mutagen
    try:
        audio = mutagen.File(str(path), easy=False)
    except Exception:
        audio = None

    if audio is not None and getattr(audio, "tags", None):
        tags = audio.tags
        synced_text = ""
        plain_text = ""

        # ID3 (MP3 / AIFF / WAV con ID3)
        if hasattr(tags, "getall"):
            sylt_frames = tags.getall("SYLT") or []
            if sylt_frames:
                parts: List[str] = []
                for frame in sylt_frames:
                    for item in getattr(frame, "text", []) or []:
                        if isinstance(item, (tuple, list)) and len(item) >= 2:
                            txt, ts_ms = str(item[0]).strip(), int(item[1])
                            if txt:
                                parts.append(f"{_format_ms_to_lrc_tag(ts_ms)}{txt}")
                if len(parts) >= 2:
                    synced_text = "\n".join(parts)

            uslt_frames = tags.getall("USLT") or []
            for frame in uslt_frames:
                cand = str(getattr(frame, "text", "") or "").strip()
                if len(cand) > len(plain_text):
                    plain_text = cand

            txxx_frames = tags.getall("TXXX") or []
            for frame in txxx_frames:
                desc = str(getattr(frame, "desc", "") or "").upper()
                val = "\n".join(str(v) for v in (getattr(frame, "text", []) or [])).strip()
                if "SYNCEDLYRICS" in desc and len(val) > len(synced_text) and has_lrc_timestamps(val):
                    synced_text = val
                elif "LYRICS" in desc and len(val) > len(plain_text):
                    plain_text = val

        # Vorbis / FLAC / Opus / MP4 / APE / ASF
        try:
            for key in list(tags.keys()):
                key_u = str(key).upper()
                if key_u in ("©LYR", "\xa9LYR", "LYRICS", "UNSYNCEDLYRICS", "UNSYNCED LYRICS", "WM/LYRICS"):
                    val_raw = tags[key]
                    cand = "\n".join(str(v) for v in val_raw) if isinstance(val_raw, list) else str(val_raw)
                    cand = cand.strip()
                    if has_lrc_timestamps(cand) and len(cand) > len(synced_text):
                        synced_text = cand
                    elif len(cand) > len(plain_text):
                        plain_text = cand
                elif key_u in ("SYNCEDLYRICS", "SYNCED LYRICS", "LYRICSSYNCED"):
                    val_raw = tags[key]
                    cand = "\n".join(str(v) for v in val_raw) if isinstance(val_raw, list) else str(val_raw)
                    cand = cand.strip()
                    if has_lrc_timestamps(cand) and len(cand) > len(synced_text):
                        synced_text = cand
        except Exception:
            pass

        if has_lrc_timestamps(plain_text) and not synced_text:
            synced_text = plain_text
            plain_text = parse_lrc_to_plain(synced_text)

        if synced_text and not plain_text:
            plain_text = parse_lrc_to_plain(synced_text)

        if plain_text and (_LRC_TIME_RE.search(plain_text) or _LRC_INLINE_TIME_RE.search(plain_text)):
            plain_text = parse_lrc_to_plain(plain_text)

        cls = _classify_extracted_lyrics_text(plain_text, title, artist)
        if cls == "instrumental":
            return {"found": False, "instrumental": True, "source": "local_instrumental"}
        if cls == "valid":
            is_sync = 1 if synced_text else 0
            return {
                "found": True,
                "lyrics_status": "synced" if is_sync else "found",
                "source": "embedded_tag",
                "is_synced": is_sync,
                "synced_lrc": synced_text,
                "plain_lyrics": plain_text,
                "language": detect_lyrics_language(plain_text),
            }

    # 3) Archivo .txt adyacente
    txt_path = path.with_suffix(".txt")
    if txt_path.exists() and txt_path.is_file() and txt_path.stat().st_size <= 64 * 1024:
        raw_txt = _read_text_file_safe(txt_path).strip()
        non_empty = [ln for ln in raw_txt.splitlines() if ln.strip()]
        if len(non_empty) >= 4 and len(raw_txt) >= 30 and not raw_txt.lstrip().startswith(("REM ", "FILE ", "TRACK ")):
            if has_lrc_timestamps(raw_txt):
                plain = parse_lrc_to_plain(raw_txt)
                cls = _classify_extracted_lyrics_text(plain, title, artist)
                if cls == "instrumental":
                    return {"found": False, "instrumental": True, "source": "local_instrumental"}
                if cls == "valid":
                    return {
                        "found": True,
                        "lyrics_status": "synced",
                        "source": "local_txt",
                        "is_synced": 1,
                        "synced_lrc": raw_txt,
                        "plain_lyrics": plain,
                        "language": detect_lyrics_language(plain),
                    }
            else:
                plain_only = (
                    parse_lrc_to_plain(raw_txt)
                    if (_LRC_TIME_RE.search(raw_txt) or _LRC_INLINE_TIME_RE.search(raw_txt))
                    else raw_txt
                )
                cls = _classify_extracted_lyrics_text(plain_only, title, artist)
                if cls == "instrumental":
                    return {"found": False, "instrumental": True, "source": "local_instrumental"}
                if cls == "valid":
                    return {
                        "found": True,
                        "lyrics_status": "found",
                        "source": "local_txt",
                        "is_synced": 0,
                        "synced_lrc": "",
                        "plain_lyrics": plain_only,
                        "language": detect_lyrics_language(plain_only),
                    }

    return {"found": False}


# ---------------------------------------------------------------------------
# Cliente HTTP Asíncrono: LRCLIB
# ---------------------------------------------------------------------------


class _AsyncRateLimiter:
    def __init__(self, min_interval_sec: float = 0.25):
        self.min_interval = max(0.05, float(min_interval_sec))
        self._lock = asyncio.Lock()
        self._last_ts = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_ts = time.monotonic()


def _parse_lrclib_payload(
    item: Dict[str, Any],
    title: str = "",
    artist: str = "",
) -> Optional[Dict[str, Any]]:
    if not isinstance(item, dict):
        return None
    if item.get("instrumental"):
        return {
            "found": False,
            "instrumental": True,
        }
    synced = str(item.get("syncedLyrics") or "").strip()
    plain = str(item.get("plainLyrics") or "").strip()
    if plain and (_LRC_TIME_RE.search(plain) or _LRC_INLINE_TIME_RE.search(plain)):
        plain = parse_lrc_to_plain(plain)
    if synced and has_lrc_timestamps(synced):
        synced_plain = parse_lrc_to_plain(synced)
        if synced_plain and (
            not plain
            or len(synced_plain) >= max(len(plain) + 40, int(len(plain) * 1.15))
        ):
            plain = synced_plain
    elif synced and not plain:
        plain = parse_lrc_to_plain(synced)
    cls = _classify_extracted_lyrics_text(plain, title, artist)
    if cls == "instrumental":
        return {
            "found": False,
            "instrumental": True,
        }
    if cls != "valid":
        return None
    is_sync = 1 if (synced and has_lrc_timestamps(synced)) else 0
    return {
        "found": True,
        "lyrics_status": "synced" if is_sync else "found",
        "source": "lrclib",
        "is_synced": is_sync,
        "synced_lrc": synced if is_sync else "",
        "plain_lyrics": plain,
        "language": detect_lyrics_language(plain),
    }


async def _get_with_429_retry(
    client: httpx.AsyncClient,
    limiter: _AsyncRateLimiter,
    url: str,
    params: Dict[str, Any],
) -> httpx.Response:
    await limiter.acquire()
    resp = await client.get(url, params=params)
    if resp.status_code == 429:
        await asyncio.sleep(1.5)
        await limiter.acquire()
        resp = await client.get(url, params=params)
    return resp


async def fetch_lrclib_lyrics(
    client: httpx.AsyncClient,
    limiter: _AsyncRateLimiter,
    artist: str,
    title: str,
    album: str = "",
    duration_sec: float = 0.0,
) -> Dict[str, Any]:
    """Consulta LRCLIB /api/get con fallback a /api/search."""
    if not artist or not title:
        return {"found": False}

    raw_artist = artist.strip()
    raw_title = title.strip()
    raw_album = (album or "").strip()
    valid_raw_album = raw_album if clean_album_name(raw_album) else ""
    c_artist, c_title = clean_artist_title(artist, title)
    c_album = clean_album_name(album)
    attempts: List[Tuple[str, Dict[str, Any]]] = []

    p1: Dict[str, Any] = {"artist_name": raw_artist, "track_name": raw_title}
    if valid_raw_album:
        p1["album_name"] = valid_raw_album
    if duration_sec and duration_sec > 5:
        p1["duration"] = int(round(duration_sec))
    attempts.append((f"{LRCLIB_BASE_URL}/get", p1))

    if (c_artist.lower(), c_title.lower(), c_album.lower()) != (
        raw_artist.lower(),
        raw_title.lower(),
        valid_raw_album.lower(),
    ):
        p2: Dict[str, Any] = {"artist_name": c_artist, "track_name": c_title}
        if c_album:
            p2["album_name"] = c_album
        if duration_sec and duration_sec > 5:
            p2["duration"] = int(round(duration_sec))
        attempts.append((f"{LRCLIB_BASE_URL}/get", p2))

    saw_instrumental = False
    suspicious_fallback: Optional[Dict[str, Any]] = None
    for url, params in attempts:
        try:
            resp = await _get_with_429_retry(client, limiter, url, params)
            if resp.status_code == 200:
                parsed = _parse_lrclib_payload(resp.json(), title=title, artist=artist)
                if parsed:
                    if parsed.get("found"):
                        plain_cand = str(parsed.get("plain_lyrics") or "")
                        if not is_suspicious_lyrics_text(plain_cand):
                            return parsed
                        if suspicious_fallback is None or len(plain_cand) > len(
                            str(suspicious_fallback.get("plain_lyrics") or "")
                        ):
                            suspicious_fallback = parsed
                    elif parsed.get("instrumental"):
                        saw_instrumental = True
        except Exception as exc:
            logger.debug("LRCLIB /get error for %s - %s: %s", artist, title, exc)

    # Fallback a /api/search (con fallback sin album_name si el filtro de álbum en LRCLIB devuelve [])
    search_queries: List[Dict[str, Any]] = [{"artist_name": c_artist, "track_name": c_title}]
    if c_album:
        search_queries = [
            {"artist_name": c_artist, "track_name": c_title, "album_name": c_album},
            {"artist_name": c_artist, "track_name": c_title},
        ]

    for search_params in search_queries:
        try:
            resp = await _get_with_429_retry(client, limiter, f"{LRCLIB_BASE_URL}/search", search_params)
            if resp.status_code == 200:
                hits = resp.json()
                if isinstance(hits, list) and hits:
                    best_parsed: Optional[Dict[str, Any]] = None
                    best_score = -1e9
                    for item in hits[:15]:
                        if not isinstance(item, dict):
                            continue
                        item_plain = str(item.get("plainLyrics") or item.get("syncedLyrics") or "")
                        if not item_plain.strip():
                            continue
                        cand_artist = str(item.get("artistName") or "")
                        cand_title = str(item.get("trackName") or "")
                        if not _artists_match(artist, cand_artist):
                            continue
                        if not _titles_match(title, cand_title):
                            continue
                        cand_album = clean_album_name(str(item.get("albumName") or ""))
                        if c_album and cand_album and not _albums_match(album, cand_album):
                            continue

                        d_hit = float(item.get("duration") or 0.0)
                        score = 4.0
                        if duration_sec > 5 and d_hit > 5:
                            diff = abs(d_hit - duration_sec)
                            if diff > 25.0:
                                continue
                            if diff <= 12.0:
                                score += max(0.0, 4.0 - diff * 0.25)
                            else:
                                score -= 2.0

                        item_synced = str(item.get("syncedLyrics") or "")
                        if item_synced and duration_sec > 5:
                            if _max_lrc_timestamp_sec(item_synced) > duration_sec + 12.0:
                                continue

                        parsed_cand = _parse_lrclib_payload(item, title=title, artist=artist)
                        if not parsed_cand:
                            continue
                        if parsed_cand.get("instrumental"):
                            saw_instrumental = True
                            continue
                        if not parsed_cand.get("found"):
                            continue

                        cand_plain = str(parsed_cand.get("plain_lyrics") or "")
                        if c_album and cand_album and _albums_match(album, cand_album):
                            score += 3.0
                        if parsed_cand.get("is_synced"):
                            score += 3.0
                        score += min(len(cand_plain), 2500) / 250.0
                        if is_suspicious_lyrics_text(cand_plain):
                            score -= 10.0
                        if score > best_score:
                            best_score = score
                            best_parsed = parsed_cand
                    if best_parsed is not None and (best_score >= 0.0 or not is_suspicious_lyrics_text(best_parsed.get("plain_lyrics", ""))):
                        if suspicious_fallback is None or not is_suspicious_lyrics_text(
                            best_parsed.get("plain_lyrics", "")
                        ):
                            return best_parsed
                        if len(str(best_parsed.get("plain_lyrics") or "")) > len(
                            str(suspicious_fallback.get("plain_lyrics") or "")
                        ):
                            return best_parsed
                    break
        except Exception as exc:
            logger.debug("LRCLIB /search error for %s - %s: %s", artist, title, exc)

    if suspicious_fallback is not None and not _matches_suspicious_dirty_pattern(
        str(suspicious_fallback.get("plain_lyrics") or "")
    ):
        return suspicious_fallback
    if saw_instrumental:
        return {"found": False, "instrumental": True}
    return {"found": False}


def _clean_ovh_lyrics(raw_text: str) -> str:
    txt = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    txt = _OVH_PAROLES_HEADER_RE.sub("", txt).strip()
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


async def fetch_lyrics_ovh(
    client: httpx.AsyncClient,
    limiter: _AsyncRateLimiter,
    artist: str,
    title: str,
) -> Dict[str, Any]:
    """Consulta api.lyrics.ovh como respaldo para letras estáticas."""
    if not is_searchable_artist_title(artist, title):
        return {"found": False}

    c_artist, c_title = clean_artist_title(artist, title)
    attempts = [(artist.strip(), title.strip())]
    if (c_artist.lower(), c_title.lower()) != (artist.strip().lower(), title.strip().lower()):
        attempts.append((c_artist, c_title))

    for art, tit in attempts:
        if not art or not tit:
            continue
        url = f"{LYRICS_OVH_BASE_URL}/{quote(art, safe='')}/{quote(tit, safe='')}"
        try:
            resp = await _get_with_429_retry(client, limiter, url, {})
            if resp.status_code != 200:
                continue
            payload = resp.json()
            raw = str(payload.get("lyrics") or "") if isinstance(payload, dict) else ""
            plain = _clean_ovh_lyrics(raw)
            if not plain:
                continue
            if _classify_extracted_lyrics_text(plain, tit, art) != "valid":
                continue
            if is_suspicious_lyrics_text(plain):
                continue
            return {
                "found": True,
                "lyrics_status": "found",
                "source": "lyrics_ovh",
                "is_synced": 0,
                "synced_lrc": "",
                "plain_lyrics": plain,
                "language": detect_lyrics_language(plain),
            }
        except Exception as exc:
            logger.debug("lyrics.ovh error for %s - %s: %s", art, tit, exc)
    return {"found": False}


async def fetch_remote_lyrics(
    client: httpx.AsyncClient,
    lrclib_limiter: _AsyncRateLimiter,
    ovh_limiter: _AsyncRateLimiter,
    artist: str,
    title: str,
    album: str = "",
    duration_sec: float = 0.0,
    use_ovh_fallback: bool = True,
) -> Dict[str, Any]:
    """Consulta LRCLIB y cae a api.lyrics.ovh si LRCLIB no encuentra coincidencia."""
    res = await fetch_lrclib_lyrics(client, lrclib_limiter, artist, title, album, duration_sec)
    if res.get("found") or res.get("instrumental"):
        return res
    if use_ovh_fallback:
        return await fetch_lyrics_ovh(client, ovh_limiter, artist, title)
    return res


# ---------------------------------------------------------------------------
# Genius API Oficial (solo localización de URL/metadatos) + Limpiador Manual
# ---------------------------------------------------------------------------

_GENIUS_API_LIMITER = _AsyncRateLimiter(0.35)
_GENIUS_PSEUDO_ARTIST_RE = re.compile(
    r"\bgenius\b.*(?:traducci|translat|romaniz|annotat|español|english)",
    re.IGNORECASE,
)
_GENIUS_CONTRIBUTORS_RE = re.compile(r"^\s*\d+\s*contributors?\b.*$", re.IGNORECASE)
_GENIUS_TRANSLATIONS_RE = re.compile(r"^\s*translations?\b.*$", re.IGNORECASE)
_GENIUS_HEADER_LYRICS_RE = re.compile(r"^.{1,120}\blyrics\s*$", re.IGNORECASE)
_GENIUS_YOU_MIGHT_LIKE_RE = re.compile(r"^\s*you\s+might\s+also\s+like\s*$", re.IGNORECASE)
_GENIUS_SEE_LIVE_RE = re.compile(
    r"^\s*see\s+.+?\s+live(?:\s*get\s+tickets\s+as\s+low\s+as\s+\$\d+.*)?\s*$",
    re.IGNORECASE,
)
_GENIUS_GET_TICKETS_RE = re.compile(r"^\s*get\s+tickets\s+as\s+low\s+as\s+\$\d+.*$", re.IGNORECASE)
_GENIUS_READ_MORE_RE = re.compile(r"^\s*(?:\.\.\.|…)?\s*read\s+more\s*$", re.IGNORECASE)
_GENIUS_EMBED_LINE_RE = re.compile(r"^\s*(?:\d+\s*)?embed\s*$", re.IGNORECASE)
_GENIUS_TRAILING_EMBED_RE = re.compile(r"(?:\d+\s*Embed|(?<![a-zA-Z])Embed)\s*$")
_GENIUS_INLINE_LIVE_TICKETS_RE = re.compile(
    r"See\s+.+?\s+Live\s*Get\s+tickets\s+as\s+low\s+as\s+\$\d+[^\n]*",
    re.IGNORECASE,
)
_GENIUS_TRANSLATION_LANGS = {
    "english",
    "español",
    "spanish",
    "français",
    "french",
    "deutsch",
    "german",
    "italiano",
    "italian",
    "português",
    "portuguese",
    "türkçe",
    "turkish",
    "polski",
    "nederlands",
    "svenska",
    "русский",
    "日本語",
    "한국어",
    "中文",
    "العربية",
    "हिन्दी",
    "romanization",
}


def clean_pasted_lyrics_text(raw_text: str, strip_genius_noise: bool = True) -> Dict[str, Any]:
    """Limpia texto pegado manualmente (opcionalmente eliminando ruido de Genius) y detecta .LRC/idioma."""
    text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if strip_genius_noise and text:
        text = _GENIUS_INLINE_LIVE_TICKETS_RE.sub("", text)
        raw_lines = text.split("\n")
        cleaned_lines: List[str] = []
        non_empty_seen = 0
        in_translations_block = False
        header_active = True

        for raw_ln in raw_lines:
            ln = raw_ln.strip()
            if not ln:
                in_translations_block = False
                if cleaned_lines and cleaned_lines[-1] != "":
                    cleaned_lines.append("")
                continue

            non_empty_seen += 1
            if ln.startswith("[") and ln.endswith("]"):
                header_active = False
                in_translations_block = False

            if _GENIUS_CONTRIBUTORS_RE.match(ln):
                in_translations_block = False
                continue
            if _GENIUS_TRANSLATIONS_RE.match(ln):
                in_translations_block = True
                continue
            if in_translations_block and ln.lower() in _GENIUS_TRANSLATION_LANGS:
                continue
            in_translations_block = False

            if header_active and non_empty_seen <= 5:
                if _GENIUS_HEADER_LYRICS_RE.match(ln):
                    continue
                if ln.endswith("… Read More") or ln.endswith("... Read More") or _GENIUS_READ_MORE_RE.match(ln):
                    continue

            if _GENIUS_YOU_MIGHT_LIKE_RE.match(ln):
                continue
            if _GENIUS_SEE_LIVE_RE.match(ln) or _GENIUS_GET_TICKETS_RE.match(ln):
                continue
            if _GENIUS_READ_MORE_RE.match(ln) or _GENIUS_EMBED_LINE_RE.match(ln):
                continue

            if cleaned_lines or non_empty_seen > 3:
                header_active = False
            cleaned_lines.append(raw_ln.rstrip())

        text = "\n".join(cleaned_lines).strip()
        text = _GENIUS_TRAILING_EMBED_RE.sub("", text).strip()
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if has_lrc_timestamps(text):
        plain = parse_lrc_to_plain(text)
        synced = text
        is_sync = 1
        status = "synced"
    else:
        plain = (
            parse_lrc_to_plain(text)
            if (_LRC_TIME_RE.search(text) or _LRC_INLINE_TIME_RE.search(text))
            else text
        )
        synced = ""
        is_sync = 0
        status = "found"

    return {
        "plain_lyrics": plain,
        "synced_lrc": synced,
        "is_synced": is_sync,
        "lyrics_status": status,
        "language": detect_lyrics_language(plain),
    }


def build_genius_web_search_url(artist: str, title: str) -> str:
    """Construye la URL directa de búsqueda web en Genius para abrir en el navegador del usuario."""
    c_artist, c_title = clean_artist_title(artist, title)
    query = " ".join(part for part in (c_artist, c_title) if part).strip() or f"{artist} {title}".strip()
    return f"https://genius.com/search?q={quote(query)}"


async def lookup_genius_song_metadata(
    artist: str,
    title: str,
    track_id: int = 0,
    access_token: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Consulta la API oficial de Genius (api.genius.com/search) para localizar la URL exacta sin scraping."""
    token = (
        access_token
        if access_token is not None
        else (get_app_setting("genius_access_token", "") or os.getenv("GENIUS_ACCESS_TOKEN", ""))
    ).strip()
    search_url = build_genius_web_search_url(artist, title)

    if not token:
        return {
            "track_id": track_id,
            "has_token": False,
            "matched": False,
            "genius_song_id": None,
            "genius_title": "",
            "genius_artist": "",
            "genius_url": search_url,
            "search_url": search_url,
            "lyrics_state": "",
            "message": "Sin token Genius API: abre la búsqueda directa en tu navegador y pega la letra.",
        }

    c_artist, c_title = clean_artist_title(artist, title)
    queries: List[str] = []
    q1 = " ".join(part for part in (c_artist, c_title) if part).strip()
    q2 = " ".join(part for part in ((artist or "").strip(), (title or "").strip()) if part).strip()
    if q1:
        queries.append(q1)
    if q2 and q2.lower() != q1.lower():
        queries.append(q2)

    if not queries:
        return {
            "track_id": track_id,
            "has_token": True,
            "matched": False,
            "genius_song_id": None,
            "genius_title": "",
            "genius_artist": "",
            "genius_url": search_url,
            "search_url": search_url,
            "lyrics_state": "",
            "message": "Metadatos insuficientes para buscar en Genius.",
        }

    async def _run_queries(http_client: httpx.AsyncClient) -> Dict[str, Any]:
        headers = {"Authorization": f"Bearer {token}", "User-Agent": HTTP_USER_AGENT}
        for q in queries:
            try:
                await _GENIUS_API_LIMITER.acquire()
                resp = await http_client.get(
                    f"{GENIUS_API_BASE_URL}/search",
                    params={"q": q},
                    headers=headers,
                )
                if resp.status_code in (401, 403):
                    return {
                        "track_id": track_id,
                        "has_token": True,
                        "matched": False,
                        "genius_song_id": None,
                        "genius_title": "",
                        "genius_artist": "",
                        "genius_url": search_url,
                        "search_url": search_url,
                        "lyrics_state": "",
                        "message": "Token de Genius API rechazado (401/403); usa la búsqueda directa en navegador.",
                    }
                if resp.status_code != 200:
                    continue
                payload = resp.json()
                hits = (payload.get("response") or {}).get("hits") or []
                best_hit: Optional[Dict[str, Any]] = None
                best_score = -1
                for hit in hits[:12]:
                    if not isinstance(hit, dict) or hit.get("type") != "song":
                        continue
                    res = hit.get("result") or {}
                    if not isinstance(res, dict):
                        continue
                    res_title = str(res.get("title") or res.get("title_with_featured") or "").strip()
                    primary_artist = str((res.get("primary_artist") or {}).get("name") or "").strip()
                    artist_names = str(res.get("artist_names") or primary_artist).strip()
                    if _GENIUS_PSEUDO_ARTIST_RE.search(primary_artist) or _GENIUS_PSEUDO_ARTIST_RE.search(artist_names):
                        continue
                    artist_ok = _artists_match(artist, primary_artist) or _artists_match(artist, artist_names)
                    title_ok = _titles_match(title, res_title)
                    if not (artist_ok and title_ok):
                        continue
                    lyrics_state = str(res.get("lyrics_state") or "").strip().lower()
                    score = 10 if lyrics_state == "complete" else 5
                    if score > best_score:
                        best_score = score
                        best_hit = res
                if best_hit is not None:
                    g_title = str(best_hit.get("title") or "").strip()
                    g_artist = str(
                        best_hit.get("artist_names")
                        or (best_hit.get("primary_artist") or {}).get("name")
                        or ""
                    ).strip()
                    g_url = str(best_hit.get("url") or "").strip() or search_url
                    g_state = str(best_hit.get("lyrics_state") or "").strip()
                    return {
                        "track_id": track_id,
                        "has_token": True,
                        "matched": True,
                        "genius_song_id": best_hit.get("id"),
                        "genius_title": g_title,
                        "genius_artist": g_artist,
                        "genius_url": g_url,
                        "search_url": search_url,
                        "lyrics_state": g_state,
                        "message": f"Canción localizada en Genius: {g_artist} — {g_title}",
                    }
            except Exception as exc:
                logger.debug("Genius API lookup error for %s - %s: %s", artist, title, exc)

        return {
            "track_id": track_id,
            "has_token": True,
            "matched": False,
            "genius_song_id": None,
            "genius_title": "",
            "genius_artist": "",
            "genius_url": search_url,
            "search_url": search_url,
            "lyrics_state": "",
            "message": "Sin coincidencia exacta en Genius API; abre la búsqueda web para localizarla.",
        }

    if client is not None:
        return await _run_queries(client)
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(10.0, connect=5.0),
        follow_redirects=True,
    ) as local_client:
        return await _run_queries(local_client)


def save_manual_track_lyrics(
    track_id: int,
    lyrics_text: str,
    clean_genius_noise: bool = True,
    language: Optional[str] = None,
    save_sidecar: bool = False,
    embed_in_file: bool = True,
    mark_instrumental: bool = False,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """Guarda letras introducidas/pegadas manualmente (con limpieza opcional de Genius, tags embebidos y sidecar)."""
    with get_db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, file_path, title, artist FROM tracks WHERE id = ?;",
            (track_id,),
        ).fetchone()
    if not row:
        raise KeyError(f"Pista {track_id} no encontrada.")

    title = str(row["title"] or "")
    artist = str(row["artist"] or "")
    file_path_str = str(row["file_path"] or "")

    if mark_instrumental:
        save_track_lyrics_atomic(
            track_id=track_id,
            lyrics_status="instrumental",
            source="manual_instrumental",
            language="",
            is_synced=0,
            plain_lyrics="",
            synced_lrc="",
            error_message="",
            reset_llm=True,
            db_path=db_path,
            title=title,
            artist=artist,
        )
        return {
            "found": False,
            "lyrics_status": "instrumental",
            "source": "manual_instrumental",
            "embedded_in_file": False,
            "embed_warning": "",
        }

    parsed = clean_pasted_lyrics_text(lyrics_text, strip_genius_noise=clean_genius_noise)
    plain = str(parsed["plain_lyrics"] or "").strip()
    if len(plain) < 10:
        raise ValueError("La letra introducida está vacía o es demasiado corta (mínimo 10 caracteres).")

    eff_lang = (language or "").strip().lower() or str(parsed["language"] or "")
    is_sync = int(parsed["is_synced"])
    synced_lrc = str(parsed["synced_lrc"] or "")

    save_track_lyrics_atomic(
        track_id=track_id,
        lyrics_status=parsed["lyrics_status"],
        source="manual",
        language=eff_lang,
        is_synced=is_sync,
        plain_lyrics=plain,
        synced_lrc=synced_lrc,
        error_message="",
        reset_llm=True,
        db_path=db_path,
        title=title,
        artist=artist,
    )

    embedded_in_file = False
    embed_warning = ""
    if embed_in_file and file_path_str:
        try:
            embed_lyrics_in_audio_file(
                file_path_str,
                plain_lyrics=plain,
                synced_lrc=synced_lrc,
                language=eff_lang,
            )
            audio_path = Path(file_path_str)
            new_size = audio_path.stat().st_size
            new_hash = compute_partial_hash(audio_path)
            update_track_file_identity(
                track_id=track_id,
                file_size_bytes=new_size,
                partial_hash=new_hash,
                db_path=db_path,
            )
            embedded_in_file = True
        except FileNotFoundError:
            logger.warning("No se encontró el archivo para incrustar letra (track_id=%s): %s", track_id, file_path_str)
            embed_warning = "Letra guardada en la base de datos, pero no se encontró el archivo original en disco/NAS."
        except ValueError as exc:
            logger.info("Omitida escritura de letra embebida (track_id=%s): %s", track_id, exc)
            embed_warning = f"Letra guardada en la base de datos, pero no se incrustó en el archivo: {exc}"
        except Exception as exc:
            logger.warning("Error escribiendo letra en metadatos de %s: %s", file_path_str, exc)
            embed_warning = f"Letra guardada en la base de datos, pero falló la escritura de metadatos en el archivo: {exc}"

    if save_sidecar and file_path_str:
        audio_path = Path(file_path_str)
        if audio_path.parent.exists():
            sidecar_path = audio_path.with_suffix(".lrc" if is_sync else ".txt")
            sidecar_content = synced_lrc if is_sync else plain
            try:
                sidecar_path.write_text(sidecar_content + "\n", encoding="utf-8")
            except OSError as exc:
                logger.warning("No se pudo escribir sidecar %s: %s", sidecar_path, exc)

    return {
        "found": True,
        "lyrics_status": parsed["lyrics_status"],
        "source": "manual",
        "is_synced": is_sync,
        "synced_lrc": synced_lrc,
        "plain_lyrics": plain,
        "language": eff_lang,
        "embedded_in_file": embedded_in_file,
        "embed_warning": embed_warning,
    }


# ---------------------------------------------------------------------------
# Orquestador de Captura Masiva y On-Demand
# ---------------------------------------------------------------------------


class LyricsCaptureOrchestrator:
    """Ejecuta captura masiva de letras en segundo plano con pausa, reanudación y cancelación."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._active_elapsed_accum = 0.0
        self._active_tick_start: Optional[float] = None
        self._status: Dict[str, Any] = {
            "is_running": False,
            "is_paused": False,
            "phase": "idle",
            "total": 0,
            "processed": 0,
            "found": 0,
            "synced": 0,
            "instrumental_skipped": 0,
            "not_found": 0,
            "errors": 0,
            "current_track": "",
            "message": "",
            "started_at": None,
            "finished_at": None,
            "elapsed_seconds": 0.0,
            "eta_seconds": None,
            "avg_query_seconds": None,
            "queries_completed": 0,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            out = dict(self._status)
            if (
                out["is_running"]
                and not out["is_paused"]
                and self._active_tick_start is not None
            ):
                out["elapsed_seconds"] = round(
                    self._active_elapsed_accum + (time.perf_counter() - self._active_tick_start),
                    1,
                )
            return out

    def pause(self) -> Dict[str, Any]:
        self._pause_event.set()
        with self._lock:
            if self._status["is_running"] and not self._status["is_paused"]:
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += time.perf_counter() - self._active_tick_start
                    self._active_tick_start = None
                    self._status["elapsed_seconds"] = round(self._active_elapsed_accum, 1)
                self._status["is_paused"] = True
                self._status["phase"] = "paused"
        return self.get_status()

    def resume(self) -> Dict[str, Any]:
        self._pause_event.clear()
        with self._lock:
            if self._status["is_running"] and self._status["is_paused"]:
                self._active_tick_start = time.perf_counter()
                self._status["is_paused"] = False
                self._status["phase"] = "capturing"
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        self._pause_event.clear()
        with self._lock:
            if self._status["is_running"]:
                self._status["message"] = "Deteniendo captura..."
        return self.get_status()

    def start(
        self,
        limit: int = 500,
        use_lrclib: bool = True,
        include_not_found: bool = False,
        include_instrumental: bool = False,
        force: bool = False,
        track_ids: Optional[List[int]] = None,
        chain_llm: bool = False,
        llm_backend: str = "ollama",
        llm_model_name: Optional[str] = None,
        llm_force: bool = False,
        auto_cluster_topics: bool = True,
        include_albums: bool = True,
        album_limit: int = 10000,
    ) -> Dict[str, Any]:
        with self._lock:
            already_running = bool(self._status["is_running"])
            if not already_running:
                self._stop_event.clear()
                self._pause_event.clear()
                self._active_elapsed_accum = 0.0
                self._active_tick_start = time.perf_counter()
                self._status = {
                    "is_running": True,
                    "is_paused": False,
                    "phase": "preparing",
                    "total": 0,
                    "processed": 0,
                    "found": 0,
                    "synced": 0,
                    "instrumental_skipped": 0,
                    "not_found": 0,
                    "errors": 0,
                    "current_track": "",
                    "message": "Preparando lote de pistas...",
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "finished_at": None,
                    "elapsed_seconds": 0.0,
                    "eta_seconds": None,
                    "avg_query_seconds": None,
                    "queries_completed": 0,
                }
        if already_running:
            return self.get_status()

        self._thread = threading.Thread(
            target=self._run_thread,
            args=(
                limit,
                use_lrclib,
                include_not_found,
                include_instrumental,
                force,
                track_ids,
                chain_llm,
                llm_backend,
                llm_model_name,
                llm_force,
                auto_cluster_topics,
                include_albums,
                album_limit,
            ),
            daemon=True,
        )
        self._thread.start()
        return self.get_status()

    def _run_thread(
        self,
        limit: int,
        use_lrclib: bool,
        include_not_found: bool,
        include_instrumental: bool,
        force: bool,
        track_ids: Optional[List[int]],
        chain_llm: bool = False,
        llm_backend: str = "ollama",
        llm_model_name: Optional[str] = None,
        llm_force: bool = False,
        auto_cluster_topics: bool = True,
        include_albums: bool = True,
        album_limit: int = 10000,
    ) -> None:
        try:
            asyncio.run(
                self._run_async(
                    limit=limit,
                    use_lrclib=use_lrclib,
                    include_not_found=include_not_found,
                    include_instrumental=include_instrumental,
                    force=force,
                    track_ids=track_ids,
                    chain_llm=chain_llm,
                )
            )
        except Exception as exc:
            logger.exception("Error inesperado en LyricsCaptureOrchestrator")
            with self._lock:
                self._status["phase"] = "error"
                self._status["message"] = f"Error de captura: {exc}"
        finally:
            should_chain = False
            with self._lock:
                if self._active_tick_start is not None:
                    self._active_elapsed_accum += time.perf_counter() - self._active_tick_start
                    self._active_tick_start = None
                self._status["elapsed_seconds"] = round(self._active_elapsed_accum, 1)
                self._status["eta_seconds"] = 0.0 if self._status["phase"] not in ("error", "stopped") else None
                self._status["is_running"] = False
                self._status["is_paused"] = False
                if self._status["phase"] not in ("error", "stopped"):
                    self._status["phase"] = "completed"
                    should_chain = bool(chain_llm) and not self._stop_event.is_set()
                self._status["finished_at"] = datetime.now(timezone.utc).isoformat()
            if should_chain:
                from services.lyrics_llm_service import lyrics_llm_orchestrator

                lyrics_llm_orchestrator.start(
                    limit=limit,
                    backend=llm_backend,
                    model_name=llm_model_name,
                    force=llm_force,
                    auto_cluster_topics=auto_cluster_topics,
                    track_ids=track_ids,
                    include_albums=include_albums,
                    album_limit=album_limit,
                )

    async def _run_async(
        self,
        limit: int,
        use_lrclib: bool,
        include_not_found: bool,
        include_instrumental: bool,
        force: bool,
        track_ids: Optional[List[int]],
        chain_llm: bool = False,
    ) -> None:
        with self._lock:
            if self._active_tick_start is None:
                self._active_tick_start = time.perf_counter()

        await asyncio.to_thread(prune_missing_tracks_in_db, self.db_path)

        inst_marked = 0
        if not include_instrumental and not track_ids:
            inst_marked = await asyncio.to_thread(sync_instrumental_tracks_to_lyrics, self.db_path)

        tracks = await asyncio.to_thread(
            fetch_tracks_for_lyrics_capture,
            limit,
            include_not_found,
            include_instrumental,
            force,
            track_ids,
            self.db_path,
        )

        with self._lock:
            self._status["total"] = len(tracks)
            self._status["instrumental_skipped"] = inst_marked
            self._status["phase"] = "capturing" if tracks else "completed"
            if tracks:
                self._status["message"] = f"Escaneando letras locales en {len(tracks)} pistas..."
            elif chain_llm:
                self._status["eta_seconds"] = 0.0
                self._status["message"] = (
                    "Todas las letras están capturadas. Pasando a extracción temática IA..."
                )
            else:
                self._status["eta_seconds"] = 0.0
                self._status["message"] = "No hay pistas pendientes de captura de letras."

        if not tracks:
            return

        # Fase 1: Extracción local (.lrc / tags embebidos / .txt) y filtrado de metadatos
        remote_queue: List[Dict[str, Any]] = []
        local_batch_size = 32
        ema_query_sec: Optional[float] = None
        queries_done = 0

        for idx in range(0, len(tracks), local_batch_size):
            while self._pause_event.is_set() and not self._stop_event.is_set():
                await asyncio.sleep(0.25)
            if self._stop_event.is_set():
                with self._lock:
                    self._status["phase"] = "stopped"
                    self._status["current_track"] = ""
                    self._status["eta_seconds"] = None
                    self._status["message"] = "Captura detenida por el usuario."
                return

            chunk_t0 = time.perf_counter()
            chunk = tracks[idx : idx + local_batch_size]
            first_t = chunk[0]
            with self._lock:
                self._status["current_track"] = (
                    f"{first_t.get('artist') or ''} — {first_t.get('title') or ''}".strip(" —")
                )
                self._status["message"] = (
                    f"Escaneando letras locales ({min(idx + len(chunk), len(tracks))}/{len(tracks)})..."
                )

            async def _extract_or_mark_local(item: Dict[str, Any]) -> Dict[str, Any]:
                item_title = str(item.get("title") or "")
                item_artist = str(item.get("artist") or "")
                item_album = str(item.get("album") or "")
                if not include_instrumental and is_explicit_instrumental_metadata(item_title, item_album):
                    return {"found": False, "instrumental": True, "source": "instrumental_tag"}
                return await asyncio.to_thread(
                    extract_local_lyrics,
                    item.get("file_path") or "",
                    item_title,
                    item_artist,
                )

            local_results = await asyncio.gather(
                *(_extract_or_mark_local(t) for t in chunk),
                return_exceptions=True,
            )

            batch_to_save: List[Dict[str, Any]] = []
            d_proc = d_found = d_sync = d_inst = d_nf = d_err = 0

            for t, local_res in zip(chunk, local_results):
                tid = int(t["id"])
                title = str(t.get("title") or "")
                artist = str(t.get("artist") or "")

                if isinstance(local_res, Exception):
                    batch_to_save.append(
                        {
                            "track_id": tid,
                            "title": title,
                            "artist": artist,
                            "lyrics_status": "error",
                            "source": "",
                            "language": "",
                            "is_synced": 0,
                            "plain_lyrics": "",
                            "synced_lrc": "",
                            "error_message": str(local_res)[:300],
                            "reset_llm": False,
                        }
                    )
                    d_proc += 1
                    d_err += 1
                    continue

                if local_res.get("found"):
                    if (
                        local_res.get("source") == "embedded_tag"
                        and use_lrclib
                        and is_searchable_artist_title(artist, title)
                        and is_suspicious_lyrics_text(local_res.get("plain_lyrics", ""))
                    ):
                        t_copy = dict(t)
                        t_copy["_local_fallback"] = local_res
                        remote_queue.append(t_copy)
                        continue

                    is_sync = int(local_res.get("is_synced", 0))
                    batch_to_save.append(
                        {
                            "track_id": tid,
                            "title": title,
                            "artist": artist,
                            "lyrics_status": local_res["lyrics_status"],
                            "source": local_res["source"],
                            "language": local_res.get("language", ""),
                            "is_synced": is_sync,
                            "plain_lyrics": local_res.get("plain_lyrics", ""),
                            "synced_lrc": local_res.get("synced_lrc", ""),
                            "error_message": "",
                            "reset_llm": True,
                        }
                    )
                    d_proc += 1
                    d_found += 1
                    if is_sync:
                        d_sync += 1
                    continue

                if local_res.get("instrumental"):
                    batch_to_save.append(
                        {
                            "track_id": tid,
                            "title": title,
                            "artist": artist,
                            "lyrics_status": "instrumental",
                            "source": str(local_res.get("source") or "local_instrumental"),
                            "language": "",
                            "is_synced": 0,
                            "plain_lyrics": "",
                            "synced_lrc": "",
                            "error_message": "",
                            "reset_llm": True,
                        }
                    )
                    d_proc += 1
                    d_inst += 1
                    continue

                if not use_lrclib or not is_searchable_artist_title(artist, title):
                    is_inst_dsp = (
                        int(t.get("is_instrumental") or 0) == 1
                        and float(t.get("vocal_score") or 0.0) < 0.08
                    )
                    if is_inst_dsp:
                        batch_to_save.append(
                            {
                                "track_id": tid,
                                "title": title,
                                "artist": artist,
                                "lyrics_status": "instrumental",
                                "source": "instrumental_dsp",
                                "language": "",
                                "is_synced": 0,
                                "plain_lyrics": "",
                                "synced_lrc": "",
                                "error_message": "",
                                "reset_llm": True,
                            }
                        )
                        d_proc += 1
                        d_inst += 1
                    else:
                        batch_to_save.append(
                            {
                                "track_id": tid,
                                "title": title,
                                "artist": artist,
                                "lyrics_status": "not_found",
                                "source": "",
                                "language": "",
                                "is_synced": 0,
                                "plain_lyrics": "",
                                "synced_lrc": "",
                                "error_message": "",
                                "reset_llm": True,
                            }
                        )
                        d_proc += 1
                        d_nf += 1
                else:
                    remote_queue.append(t)

            if batch_to_save:
                await asyncio.to_thread(save_track_lyrics_batch, batch_to_save, self.db_path)

            chunk_dt = max(0.001, time.perf_counter() - chunk_t0)
            effective_items = d_proc if d_proc > 0 else len(chunk)
            q_dt = max(0.001, chunk_dt / max(1, effective_items))
            ema_query_sec = q_dt if ema_query_sec is None else (0.25 * q_dt + 0.75 * ema_query_sec)
            queries_done += len(chunk)

            with self._lock:
                if batch_to_save:
                    self._status["processed"] += d_proc
                    self._status["found"] += d_found
                    self._status["synced"] += d_sync
                    self._status["instrumental_skipped"] += d_inst
                    self._status["not_found"] += d_nf
                    self._status["errors"] += d_err
                remaining = max(0, len(tracks) - self._status["processed"])
                self._status["avg_query_seconds"] = round(ema_query_sec, 3 if ema_query_sec < 0.1 else 2)
                self._status["queries_completed"] = queries_done
                self._status["eta_seconds"] = round(remaining * ema_query_sec, 1)

        # Fase 2: Consulta remota a LRCLIB + Lyrics.ovh con caché en memoria y guardado por lotes
        if remote_queue:
            with self._lock:
                self._status["message"] = f"Consultando LRCLIB / Lyrics.ovh para {len(remote_queue)} pistas..."

            ema_query_sec = None
            last_remote_tick = time.perf_counter()
            in_flight_done = 0

            lrclib_limiter = _AsyncRateLimiter(0.25)
            ovh_limiter = _AsyncRateLimiter(0.5)
            sem = asyncio.Semaphore(3)
            lrclib_cache: Dict[Tuple[str, str, int, str], Dict[str, Any]] = {}
            cache_locks: Dict[Tuple[str, str, int, str], asyncio.Lock] = defaultdict(asyncio.Lock)

            limits = httpx.Limits(max_connections=8, max_keepalive_connections=6)
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(14.0, connect=6.0),
                headers={"User-Agent": HTTP_USER_AGENT},
                limits=limits,
                follow_redirects=True,
            ) as client:

                async def _fetch_remote_one(t: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], str]]:
                    nonlocal ema_query_sec, last_remote_tick, queries_done, in_flight_done
                    while self._pause_event.is_set() and not self._stop_event.is_set():
                        await asyncio.sleep(0.25)
                    if self._stop_event.is_set():
                        return None

                    tid = int(t["id"])
                    title = str(t.get("title") or "")
                    artist = str(t.get("artist") or "")
                    album = str(t.get("album") or "")
                    duration = float(t.get("duration_sec") or 0.0)
                    local_fb: Optional[Dict[str, Any]] = t.get("_local_fallback")
                    label = f"{artist} — {title}".strip(" —")

                    c_artist, c_title = clean_artist_title(artist, title)
                    dur_bucket = int(round(duration / 5.0)) if duration > 5 else 0
                    album_key = (
                        clean_album_name(album).lower()
                        if (dur_bucket == 0 or c_title.lower() in _AMBIGUOUS_SHORT_TITLES)
                        else ""
                    )
                    cache_key = (c_artist.lower(), c_title.lower(), dur_bucket, album_key)

                    def _found_tuple(src_res: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
                        is_sync = int(src_res.get("is_synced", 0))
                        return (
                            {
                                "track_id": tid,
                                "title": title,
                                "artist": artist,
                                "lyrics_status": src_res["lyrics_status"],
                                "source": src_res["source"],
                                "language": src_res.get("language", ""),
                                "is_synced": is_sync,
                                "plain_lyrics": src_res.get("plain_lyrics", ""),
                                "synced_lrc": src_res.get("synced_lrc", ""),
                                "error_message": "",
                                "reset_llm": True,
                            },
                            "synced" if is_sync else "found",
                        )

                    result_tuple: Tuple[Dict[str, Any], str]
                    try:
                        remote_res = lrclib_cache.get(cache_key)
                        if remote_res is None:
                            async with cache_locks[cache_key]:
                                remote_res = lrclib_cache.get(cache_key)
                                if remote_res is None:
                                    async with sem:
                                        if self._stop_event.is_set():
                                            return None
                                        with self._lock:
                                            self._status["current_track"] = label
                                        remote_res = await fetch_remote_lyrics(
                                            client,
                                            lrclib_limiter,
                                            ovh_limiter,
                                            artist,
                                            title,
                                            album,
                                            duration,
                                        )
                                    lrclib_cache[cache_key] = remote_res

                        if local_fb is not None:
                            if remote_res.get("found") and is_remote_better_than_suspicious_local(
                                str(local_fb.get("plain_lyrics") or ""),
                                str(remote_res.get("plain_lyrics") or ""),
                            ):
                                result_tuple = _found_tuple(remote_res)
                            else:
                                result_tuple = _found_tuple(local_fb)
                        elif remote_res.get("found"):
                            result_tuple = _found_tuple(remote_res)
                        elif remote_res.get("instrumental"):
                            result_tuple = (
                                {
                                    "track_id": tid,
                                    "title": title,
                                    "artist": artist,
                                    "lyrics_status": "instrumental",
                                    "source": "lrclib_instrumental",
                                    "language": "",
                                    "is_synced": 0,
                                    "plain_lyrics": "",
                                    "synced_lrc": "",
                                    "error_message": "",
                                    "reset_llm": True,
                                },
                                "instrumental",
                            )
                        else:
                            result_tuple = (
                                {
                                    "track_id": tid,
                                    "title": title,
                                    "artist": artist,
                                    "lyrics_status": "not_found",
                                    "source": "",
                                    "language": "",
                                    "is_synced": 0,
                                    "plain_lyrics": "",
                                    "synced_lrc": "",
                                    "error_message": "",
                                    "reset_llm": True,
                                },
                                "not_found",
                            )
                    except Exception as exc:
                        if local_fb is not None:
                            result_tuple = _found_tuple(local_fb)
                        else:
                            result_tuple = (
                                {
                                    "track_id": tid,
                                    "title": title,
                                    "artist": artist,
                                    "lyrics_status": "error",
                                    "source": "",
                                    "language": "",
                                    "is_synced": 0,
                                    "plain_lyrics": "",
                                    "synced_lrc": "",
                                    "error_message": str(exc)[:300],
                                    "reset_llm": False,
                                },
                                "error",
                            )

                    with self._lock:
                        now_t = time.perf_counter()
                        q_dt = max(0.002, now_t - last_remote_tick)
                        last_remote_tick = now_t
                        ema_query_sec = (
                            q_dt
                            if ema_query_sec is None
                            else (0.25 * q_dt + 0.75 * ema_query_sec)
                        )
                        queries_done += 1
                        in_flight_done += 1
                        processed_so_far = self._status["processed"] + in_flight_done
                        remaining = max(0, len(tracks) - processed_so_far)
                        self._status["avg_query_seconds"] = round(
                            ema_query_sec, 3 if ema_query_sec < 0.1 else 2
                        )
                        self._status["queries_completed"] = queries_done
                        self._status["eta_seconds"] = round(remaining * ema_query_sec, 1)

                    return result_tuple

                # Ejecutar en mini-lotes para responder rápido al Stop y guardar en batch
                batch_size = 20
                for idx in range(0, len(remote_queue), batch_size):
                    if self._stop_event.is_set():
                        with self._lock:
                            self._status["phase"] = "stopped"
                            self._status["current_track"] = ""
                            self._status["eta_seconds"] = None
                            self._status["message"] = "Captura detenida por el usuario."
                        return
                    in_flight_done = 0
                    chunk = remote_queue[idx : idx + batch_size]
                    outcomes = await asyncio.gather(*(_fetch_remote_one(item) for item in chunk))
                    save_items: List[Dict[str, Any]] = []
                    d_proc = d_found = d_sync = d_inst = d_nf = d_err = 0
                    for out in outcomes:
                        if out is None:
                            continue
                        payload, kind = out
                        save_items.append(payload)
                        d_proc += 1
                        if kind == "synced":
                            d_found += 1
                            d_sync += 1
                        elif kind == "found":
                            d_found += 1
                        elif kind == "instrumental":
                            d_inst += 1
                        elif kind == "not_found":
                            d_nf += 1
                        elif kind == "error":
                            d_err += 1
                    if save_items:
                        await asyncio.to_thread(save_track_lyrics_batch, save_items, self.db_path)
                        with self._lock:
                            self._status["processed"] += d_proc
                            self._status["found"] += d_found
                            self._status["synced"] += d_sync
                            self._status["instrumental_skipped"] += d_inst
                            self._status["not_found"] += d_nf
                            self._status["errors"] += d_err
                            if ema_query_sec is not None:
                                remaining_after_batch = max(0, len(tracks) - self._status["processed"])
                                self._status["eta_seconds"] = round(
                                    remaining_after_batch * ema_query_sec, 1
                                )
                    if self._stop_event.is_set():
                        with self._lock:
                            self._status["phase"] = "stopped"
                            self._status["current_track"] = ""
                            self._status["eta_seconds"] = None
                            self._status["message"] = "Captura detenida por el usuario."
                        return

        with self._lock:
            self._status["current_track"] = ""
            self._status["eta_seconds"] = 0.0
            if self._active_tick_start is not None:
                self._status["elapsed_seconds"] = round(
                    self._active_elapsed_accum + (time.perf_counter() - self._active_tick_start),
                    1,
                )
            base_msg = (
                f"Captura completada: {self._status['found']} letras obtenidas "
                f"({self._status['synced']} sincronizadas .LRC), {self._status['not_found']} sin coincidencia."
            )
            self._status["message"] = (
                f"{base_msg} · Iniciando extracción temática IA..."
                if chain_llm
                else base_msg
            )

    async def capture_single_track(
        self,
        track_id: int,
        use_lrclib: bool = True,
    ) -> Dict[str, Any]:
        """Captura síncrona/bajo demanda de una sola pista desde el Inspector."""
        with get_db_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT id, file_path, title, artist, album, scalar_metrics_json, is_instrumental FROM tracks WHERE id = ?;",
                (track_id,),
            ).fetchone()
        if not row:
            return {"found": False, "lyrics_status": "error", "error": "Pista no encontrada"}

        t = dict(row)
        try:
            sm = json.loads(t.get("scalar_metrics_json") or "{}")
            t["duration_sec"] = float(sm.get("duration_sec") or 0.0)
        except Exception:
            t["duration_sec"] = 0.0

        t_title = str(t.get("title") or "")
        t_artist = str(t.get("artist") or "")
        t_album = str(t.get("album") or "")
        if is_explicit_instrumental_metadata(t_title, t_album):
            save_track_lyrics_atomic(
                track_id=track_id,
                lyrics_status="instrumental",
                source="instrumental_tag",
                reset_llm=True,
                db_path=self.db_path,
            )
            return {"found": False, "lyrics_status": "instrumental"}

        local_res = await asyncio.to_thread(
            extract_local_lyrics,
            t.get("file_path") or "",
            t_title,
            t_artist,
        )
        local_fallback: Optional[Dict[str, Any]] = None
        if local_res.get("found"):
            if (
                local_res.get("source") == "embedded_tag"
                and use_lrclib
                and is_searchable_artist_title(t_artist, t_title)
                and is_suspicious_lyrics_text(local_res.get("plain_lyrics", ""))
            ):
                local_fallback = local_res
            else:
                save_track_lyrics_atomic(
                    track_id=track_id,
                    lyrics_status=local_res["lyrics_status"],
                    source=local_res["source"],
                    language=local_res.get("language", ""),
                    is_synced=int(local_res.get("is_synced", 0)),
                    plain_lyrics=local_res.get("plain_lyrics", ""),
                    synced_lrc=local_res.get("synced_lrc", ""),
                    reset_llm=True,
                    db_path=self.db_path,
                )
                return local_res
        if local_res.get("instrumental"):
            save_track_lyrics_atomic(
                track_id=track_id,
                lyrics_status="instrumental",
                source=str(local_res.get("source") or "local_instrumental"),
                reset_llm=True,
                db_path=self.db_path,
            )
            return {"found": False, "lyrics_status": "instrumental"}

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(14.0, connect=6.0),
            headers={"User-Agent": HTTP_USER_AGENT},
            follow_redirects=True,
        ) as client:
            if use_lrclib and t_artist and t_title:
                res = await fetch_remote_lyrics(
                    client,
                    _AsyncRateLimiter(0.1),
                    _AsyncRateLimiter(0.25),
                    t_artist,
                    t_title,
                    t_album,
                    float(t.get("duration_sec") or 0.0),
                )
                if local_fallback is not None:
                    chosen = (
                        res
                        if res.get("found")
                        and is_remote_better_than_suspicious_local(
                            str(local_fallback.get("plain_lyrics") or ""),
                            str(res.get("plain_lyrics") or ""),
                        )
                        else local_fallback
                    )
                    save_track_lyrics_atomic(
                        track_id=track_id,
                        lyrics_status=chosen["lyrics_status"],
                        source=chosen["source"],
                        language=chosen.get("language", ""),
                        is_synced=int(chosen.get("is_synced", 0)),
                        plain_lyrics=chosen.get("plain_lyrics", ""),
                        synced_lrc=chosen.get("synced_lrc", ""),
                        reset_llm=True,
                        db_path=self.db_path,
                    )
                    return chosen
                if res.get("found"):
                    save_track_lyrics_atomic(
                        track_id=track_id,
                        lyrics_status=res["lyrics_status"],
                        source=res["source"],
                        language=res.get("language", ""),
                        is_synced=int(res.get("is_synced", 0)),
                        plain_lyrics=res.get("plain_lyrics", ""),
                        synced_lrc=res.get("synced_lrc", ""),
                        reset_llm=True,
                        db_path=self.db_path,
                    )
                    return res
                if res.get("instrumental"):
                    save_track_lyrics_atomic(
                        track_id=track_id,
                        lyrics_status="instrumental",
                        source="lrclib_instrumental",
                        reset_llm=True,
                        db_path=self.db_path,
                    )
                    return {"found": False, "lyrics_status": "instrumental"}

        if local_fallback is not None:
            save_track_lyrics_atomic(
                track_id=track_id,
                lyrics_status=local_fallback["lyrics_status"],
                source=local_fallback["source"],
                language=local_fallback.get("language", ""),
                is_synced=int(local_fallback.get("is_synced", 0)),
                plain_lyrics=local_fallback.get("plain_lyrics", ""),
                synced_lrc=local_fallback.get("synced_lrc", ""),
                reset_llm=True,
                db_path=self.db_path,
            )
            return local_fallback

        if int(t.get("is_instrumental") or 0) == 1:
            save_track_lyrics_atomic(
                track_id=track_id,
                lyrics_status="instrumental",
                source="instrumental_dsp",
                db_path=self.db_path,
            )
            return {"found": False, "lyrics_status": "instrumental"}

        # No sobrescribir letras curadas manualmente si no hubo hallazgo local/remoto
        with get_db_connection(self.db_path) as conn:
            existing_manual = conn.execute(
                "SELECT lyrics_status, source, language, is_synced, plain_lyrics, synced_lrc FROM track_lyrics WHERE track_id = ?;",
                (track_id,),
            ).fetchone()
        if existing_manual and str(existing_manual["source"] or "") in ("manual", "manual_instrumental"):
            return {
                "found": str(existing_manual["lyrics_status"] or "") in ("found", "synced"),
                "lyrics_status": str(existing_manual["lyrics_status"] or "found"),
                "source": str(existing_manual["source"] or "manual"),
                "language": str(existing_manual["language"] or ""),
                "is_synced": int(existing_manual["is_synced"] or 0),
                "plain_lyrics": str(existing_manual["plain_lyrics"] or ""),
                "synced_lrc": str(existing_manual["synced_lrc"] or ""),
            }

        save_track_lyrics_atomic(
            track_id=track_id,
            lyrics_status="not_found",
            source="",
            db_path=self.db_path,
        )
        return {"found": False, "lyrics_status": "not_found"}


lyrics_orchestrator = LyricsCaptureOrchestrator()
