"""Herramienta quirúrgica y segura para auditar, recuperar y retaggear letras en archivos FLAC/MP3.

Características principales:
- Auditoría basada en SQLite (sin saturar la red SMB leyendo miles de archivos).
- Detección de problemas reales en tags embebidos:
  * trunc_255: cortes duros alrededor de 250-256 caracteres/bytes.
  * trunc_1024: cortes abruptos alrededor de 995-1026 caracteres/bytes.
  * cloned: letras idénticas pegadas en canciones con títulos distintos.
  * wall_of_text: letras aplastadas sin saltos de línea o con comillas CSV `""`.
  * dirty_or_ellipsis: avisos de licencia, HTML, mojibake, basura de scrapers o cortes `...`.
- Cascada de fuentes: LRCLIB mejorado (elige variantes completas) -> api.lyrics.ovh -> syncedlyrics (opcional).
- Modo DRY-RUN por defecto; requiere `--apply` explícito para modificar archivos.
- Backup JSONL incremental por pista antes de escribir y soporte completo de `--rollback`.
- Sincronización atómica con `music_library.db` (FTS5 + estado LLM).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import quote

# Asegurar UTF-8 en consola Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import httpx
import mutagen
from mutagen.flac import FLAC
from mutagen.id3 import Encoding, SYLT, TXXX, USLT
from mutagen.mp3 import MP3

from config import DB_PATH
from database import get_db_connection, save_track_lyrics_atomic
from services.lyrics_service import (
    HTTP_USER_AGENT,
    LRCLIB_BASE_URL,
    _AsyncRateLimiter,
    _albums_match,
    _artists_match,
    _classify_extracted_lyrics_text,
    _max_lrc_timestamp_sec,
    _parse_lrclib_payload,
    _titles_match,
    clean_album_name,
    clean_artist_title,
    detect_lyrics_language,
    extract_local_lyrics,
    has_lrc_timestamps,
    is_searchable_artist_title,
    parse_lrc_to_plain,
)

logger = logging.getLogger("sonic_anima.retag_lyrics")

DEFAULT_BACKUP_DIR = BACKEND_DIR / ".lyrics_retag_backups"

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

_DIRTY_PATTERNS = {
    "musixmatch_license": re.compile(
        r"not for commercial use|not licensed to display|lyrics licensed|powered by musixmatch|lyrics provided by",
        re.IGNORECASE,
    ),
    "genius_garbage": re.compile(
        r"\d*embed\s*$|you might also like|see .* liveget tickets|contributors?translations?|read more",
        re.IGNORECASE,
    ),
    "placeholder_missing": re.compile(
        r"we do not have the lyrics|lyrics coming soon|lyrics not available|no lyrics available|add lyrics|submit lyrics|instrumental only",
        re.IGNORECASE,
    ),
    "url_watermark": re.compile(
        r"https?://|www\.[a-z0-9\-]+\.[a-z]{2,}|azlyrics|metrolyrics|lyricsmania|darklyrics|musica\.com|letras\.com",
        re.IGNORECASE,
    ),
    "html_tags_entities": re.compile(
        r"<br\s*/?>|</?p>|&amp;|&quot;|&#\d+;|&apos;|&nbsp;",
        re.IGNORECASE,
    ),
    "mojibake": re.compile(r"Ã[¡©­³º±¼¶¤]|â€™|â€œ|â€\x9d|â€“|â€”|Ãƒ|ï¿½"),
}

_OVH_PAROLES_HEADER_RE = re.compile(
    r"^\s*paroles\s+de\s+la\s+chanson\s+.+?\s+par\s+.+?(?:\r?\n)+",
    re.IGNORECASE,
)

_LANG_2_TO_ISO639_2 = {
    "es": "spa",
    "en": "eng",
    "fr": "fra",
    "de": "deu",
    "pt": "por",
    "it": "ita",
    "ja": "jpn",
    "ko": "kor",
    "ru": "rus",
    "zh": "zho",
}

_VORBIS_LYRIC_KEYS = (
    "lyrics",
    "unsyncedlyrics",
    "unsynced lyrics",
    "syncedlyrics",
    "synced lyrics",
    "lyricssynced",
)

SUPPORTED_MODES = ("audit", "p1", "p2", "p3", "custom")
SUPPORTED_ISSUES = ("trunc_255", "trunc_1024", "cloned", "wall_of_text", "dirty_or_ellipsis", "short_embedded")


@dataclass
class TrackAuditItem:
    track_id: int
    file_path: str
    artist: str
    title: str
    album: str
    fmt: str
    is_instrumental: int
    duration_sec: float
    lyrics_status: str
    source: str
    is_synced: int
    plain_lyrics: str
    synced_lrc: str
    issue_tags: List[str] = field(default_factory=list)
    priority: str = ""
    is_cloned_group_size: int = 0


def _ends_abruptly_midword(text: str) -> bool:
    """Detecta si un texto termina cortado a mitad de palabra o con un fragmento sospechoso."""
    s = (text or "").rstrip()
    if not s:
        return False
    if s[-1] in ".!?)\"'»…]}":
        return False

    # Caso especial: corte justo tras nueva línea con fragmento corto en mayúscula/mixto (ej. "\nRe")
    m_line_frag = re.search(r"(?:^|\n)([A-ZÁÉÍÓÚÑ][a-záéíóúñ]{0,2})$", s)
    if m_line_frag:
        frag = m_line_frag.group(1)
        if frag.lower() not in {"no", "oh", "ah", "go", "so", "do", "we", "he", "me", "my", "to", "in", "on", "up", "ya", "yo", "si", "sí", "él", "tú", "la", "el", "en", "de", "y", "a", "o", "i"}:
            return True

    # Fragmento de 1-2 letras al final de frase
    m_short = re.search(r"(?:^|\s)([a-zA-Z]{1,2})$", s)
    if m_short:
        raw_tok = m_short.group(1)
        low = raw_tok.lower()
        # 're solo es válido tras apóstrofe ("you're"); un "Re" suelto sin apóstrofe es sospechoso
        if low == "re":
            return True
        if low not in _VALID_SHORT_TRAILING_WORDS:
            return True

    return False


def _normalize_title_strict(title: str) -> str:
    t = re.sub(r"\s*[\(\[].*?[\)\]]", "", title or "")
    t = re.sub(
        r"\s*-\s*(?:remaster(?:ed)?|live|demo|edit|bonus|version|acoustic|instrumental|mix|remix).*$",
        "",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"^(?:the|a|an)\s+", "", t.strip(), flags=re.IGNORECASE)
    t = re.sub(r"\bpt\.?\s*i\b", "pt 1", t, flags=re.IGNORECASE)
    t = re.sub(r"\bpt\.?\s*ii\b", "pt 2", t, flags=re.IGNORECASE)
    t = re.sub(r"[^a-z0-9\s]", "", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def _normalize_lyrics_for_compare(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").lower()).strip()
    norm = re.sub(r"[^\w\s]", "", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _text_similarity_overlap(a: str, b: str) -> float:
    """Devuelve el máximo entre Jaccard de palabras y contención normalizada."""
    na = _normalize_lyrics_for_compare(a)
    nb = _normalize_lyrics_for_compare(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    wa = set(na.split())
    wb = set(nb.split())
    if not wa or not wb:
        return 0.0
    inter = len(wa & wb)
    jaccard = inter / len(wa | wb)
    containment = inter / min(len(wa), len(wb))
    return max(jaccard, containment * 0.95)


def detect_cloned_groups(items: Iterable[TrackAuditItem]) -> Dict[int, int]:
    """Identifica track_ids de tags embebidos que comparten letra idéntica con títulos distintos.

    Excluye remasters, directos, remixes o variantes prefijo de la misma canción.
    Devuelve {track_id: group_size}.
    """
    by_hash: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for item in items:
        if item.source != "embedded_tag" or item.lyrics_status not in ("found", "synced"):
            continue
        norm_pl = re.sub(r"\s+", " ", (item.plain_lyrics or "").lower()).strip()
        if len(norm_pl) < 60:
            continue
        norm_tit = _normalize_title_strict(item.title)
        if not norm_tit:
            continue
        by_hash[norm_pl].append((item.track_id, norm_tit))

    cloned_map: Dict[int, int] = {}
    for _, group in by_hash.items():
        distinct_titles = sorted({t for _, t in group if t}, key=len)
        if len(distinct_titles) < 2:
            continue
        non_sub: List[str] = []
        for t in distinct_titles:
            if not any((t.startswith(prev) or prev.startswith(t)) for prev in non_sub if len(prev) >= 6):
                non_sub.append(t)
        if len(non_sub) >= 2:
            for tid, _ in group:
                cloned_map[tid] = len(group)
    return cloned_map


def classify_embedded_issues(
    items: List[TrackAuditItem],
    include_short: bool = False,
) -> None:
    """Clasifica problemas de calidad en `items` mutando `issue_tags` y `priority` in-place."""
    # Precomputar clusters de álbum con longitudes 250..256 para detectar truncamientos por lote
    album_255_counts: Counter[Tuple[str, str]] = Counter()
    for item in items:
        if item.source == "embedded_tag" and item.lyrics_status in ("found", "synced") and item.plain_lyrics:
            pl = item.plain_lyrics
            clen = len(pl)
            blen = len(pl.encode("utf-8"))
            if (250 <= clen <= 256) or (250 <= blen <= 256):
                album_255_counts[(item.artist.strip().lower(), item.album.strip().lower())] += 1

    cloned_map = detect_cloned_groups(items)

    for item in items:
        tags: List[str] = []
        pl = item.plain_lyrics or ""
        fmt = (item.fmt or "").upper()

        if item.source == "embedded_tag" and item.lyrics_status in ("found", "synced") and pl:
            clen = len(pl)
            blen = len(pl.encode("utf-8"))
            alb_key = (item.artist.strip().lower(), item.album.strip().lower())

            # 1. trunc_255
            if (250 <= clen <= 256) or (250 <= blen <= 256):
                if album_255_counts[alb_key] >= 2 or _ends_abruptly_midword(pl):
                    tags.append("trunc_255")

            # 2. trunc_1024
            if ((995 <= clen <= 1026) or (1018 <= blen <= 1026)) and _ends_abruptly_midword(pl):
                tags.append("trunc_1024")

            # 3. cloned
            if item.track_id in cloned_map:
                tags.append("cloned")
                item.is_cloned_group_size = cloned_map[item.track_id]

            # 4. wall_of_text
            non_empty_lines = [ln for ln in pl.splitlines() if ln.strip()]
            if (clen >= 300 and len(non_empty_lines) <= 2) or pl.lstrip().startswith('""'):
                tags.append("wall_of_text")

            # 5. dirty_or_ellipsis
            has_dirty = any(pat.search(pl) for pat in _DIRTY_PATTERNS.values())
            stripped = pl.rstrip()
            short_ellipsis = clen < 600 and (stripped.endswith("...") or stripped.endswith("…"))
            if has_dirty or short_ellipsis:
                tags.append("dirty_or_ellipsis")

            if tags:
                item.issue_tags = tags
                if fmt in ("FLAC", "MP3"):
                    item.priority = "p1"
                continue

            # Opcional P3: letras sospechosamente cortas para canciones vocales largas
            if (
                include_short
                and item.is_instrumental == 0
                and item.duration_sec >= 150.0
                and clen < 250
                and fmt in ("FLAC", "MP3")
            ):
                item.issue_tags = ["short_embedded"]
                item.priority = "p3"
            continue

        if item.source == "lrclib" and item.lyrics_status in ("found", "synced") and pl and fmt in ("FLAC", "MP3"):
            item.priority = "p2"
        elif item.lyrics_status in ("not_found", "") and item.is_instrumental == 0 and fmt in ("FLAC", "MP3"):
            item.priority = "p3"


def audit_library_lyrics(
    db_path: Path = DB_PATH,
    include_short: bool = False,
) -> List[TrackAuditItem]:
    """Lee `tracks` + `track_lyrics` de SQLite y clasifica todas las pistas sin tocar archivos."""
    items: List[TrackAuditItem] = []
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                t.id,
                t.file_path,
                t.artist,
                t.title,
                t.album,
                t.format,
                t.is_instrumental,
                t.scalar_metrics_json,
                l.lyrics_status,
                l.source,
                l.is_synced,
                l.plain_lyrics,
                l.synced_lrc
            FROM tracks t
            LEFT JOIN track_lyrics l ON l.track_id = t.id
            ORDER BY t.artist COLLATE NOCASE, t.album COLLATE NOCASE, t.track_number, t.title COLLATE NOCASE
            """
        ).fetchall()

    for r in rows:
        dur = 0.0
        sm_raw = r["scalar_metrics_json"]
        if sm_raw:
            try:
                sm = json.loads(sm_raw)
                dur = float(sm.get("duration_sec") or sm.get("duration") or 0.0)
            except Exception:
                dur = 0.0

        items.append(
            TrackAuditItem(
                track_id=int(r["id"]),
                file_path=str(r["file_path"] or ""),
                artist=str(r["artist"] or ""),
                title=str(r["title"] or ""),
                album=str(r["album"] or ""),
                fmt=str(r["format"] or "").upper(),
                is_instrumental=int(r["is_instrumental"] or 0),
                duration_sec=dur,
                lyrics_status=str(r["lyrics_status"] or "not_found"),
                source=str(r["source"] or ""),
                is_synced=int(r["is_synced"] or 0),
                plain_lyrics=str(r["plain_lyrics"] or ""),
                synced_lrc=str(r["synced_lrc"] or ""),
            )
        )

    classify_embedded_issues(items, include_short=include_short)
    return items


def is_candidate_truncated_or_dirty(plain_text: str) -> bool:
    """Rechaza candidatos remotos que vengan truncados, vacíos o con basura/licencia."""
    p = (plain_text or "").strip()
    if len(p) < 25:
        return True
    clen = len(p)
    blen = len(p.encode("utf-8"))
    if ((250 <= clen <= 256) or (250 <= blen <= 256)) and _ends_abruptly_midword(p):
        return True
    if ((995 <= clen <= 1026) or (1018 <= blen <= 1026)) and _ends_abruptly_midword(p):
        return True
    if any(pat.search(p) for pat in _DIRTY_PATTERNS.values()):
        return True
    if p.lstrip().startswith('""'):
        return True
    return False


def should_replace_lyrics(
    mode: str,
    issue_tags: List[str],
    old_plain: str,
    new_plain: str,
    new_synced: str = "",
    existing_file_has_lyrics: bool = False,
    force_overwrite: bool = False,
) -> Tuple[bool, str]:
    """Decide de forma conservadora si la letra candidata debe reemplazar a la actual."""
    cand_plain = (new_plain or "").strip()
    if not cand_plain or is_candidate_truncated_or_dirty(cand_plain):
        return False, "candidate_invalid_or_truncated"

    old_clean = (old_plain or "").strip()
    issues = set(issue_tags or [])

    if mode == "p2":
        if existing_file_has_lyrics and not force_overwrite:
            return False, "file_already_has_embedded_lyrics"
        return True, "embed_lrclib_from_db"

    if mode == "p3":
        if not old_clean:
            return True, "fill_missing_lyrics"
        if "short_embedded" in issues:
            if len(cand_plain) >= max(int(len(old_clean) * 1.8), len(old_clean) + 150):
                return True, "replace_short_embedded_with_much_longer"
            return False, "candidate_not_substantially_longer_than_short_tag"
        return True, "fill_p3"

    # Modo p1 / custom con issues
    if "cloned" in issues:
        sim = _text_similarity_overlap(old_clean, cand_plain)
        if sim >= 0.85:
            # Esta pista probablemente es la dueña real de esa letra; solo corregir si además tiene otro problema
            other_issues = issues - {"cloned"}
            if not other_issues:
                return False, "owner_of_cloned_lyric"
        else:
            return True, "replace_cloned_with_track_specific"

    if issues & {"trunc_255", "trunc_1024"}:
        if len(cand_plain) >= max(len(old_clean) + 60, int(len(old_clean) * 1.25)):
            return True, "replace_truncated_with_longer"
        return False, "candidate_not_longer_enough_for_truncated"

    if "dirty_or_ellipsis" in issues:
        old_has_dirty = any(pat.search(old_clean) for pat in _DIRTY_PATTERNS.values())
        if old_has_dirty:
            if len(cand_plain) >= int(len(old_clean) * 0.7):
                return True, "replace_dirty_tag_with_clean"
            return False, "candidate_too_short_vs_dirty"
        if len(cand_plain) >= max(len(old_clean) + 60, int(len(old_clean) * 1.25)):
            return True, "replace_ellipsis_with_longer"
        return False, "candidate_not_longer_enough_for_ellipsis"

    if "wall_of_text" in issues:
        cand_lines = [ln for ln in cand_plain.splitlines() if ln.strip()]
        if len(cand_lines) >= 5 and not cand_plain.lstrip().startswith('""') and len(cand_plain) >= int(len(old_clean) * 0.75):
            return True, "replace_wall_of_text_with_formatted"
        return False, "candidate_not_well_formatted"

    if not old_clean:
        return True, "fill_empty"

    if force_overwrite and len(cand_plain) >= int(len(old_clean) * 0.9):
        return True, "force_overwrite"

    return False, "no_matching_replacement_rule"


# ---------------------------------------------------------------------------
# Cascada de fuentes remotas: LRCLIB mejorado -> api.lyrics.ovh -> syncedlyrics
# ---------------------------------------------------------------------------


async def _lrclib_get_json(
    client: httpx.AsyncClient,
    limiter: _AsyncRateLimiter,
    url: str,
    params: Dict[str, Any],
) -> Optional[Any]:
    await limiter.acquire()
    resp = await client.get(url, params=params)
    if resp.status_code == 429:
        await asyncio.sleep(1.5)
        await limiter.acquire()
        resp = await client.get(url, params=params)
    if resp.status_code == 200:
        return resp.json()
    return None


async def fetch_best_lrclib_lyrics(
    client: httpx.AsyncClient,
    limiter: _AsyncRateLimiter,
    artist: str,
    title: str,
    album: str = "",
    duration_sec: float = 0.0,
) -> Dict[str, Any]:
    """Consulta LRCLIB /api/get y /api/search eligiendo el candidato válido más completo."""
    if not is_searchable_artist_title(artist, title):
        return {"found": False}

    raw_artist = artist.strip()
    raw_title = title.strip()
    raw_album = (album or "").strip()
    valid_raw_album = raw_album if clean_album_name(raw_album) else ""
    c_artist, c_title = clean_artist_title(artist, title)
    c_album = clean_album_name(album)

    candidates: List[Tuple[float, Dict[str, Any]]] = []

    def _consider_item(item: Dict[str, Any], from_exact_get: bool = False) -> None:
        if not isinstance(item, dict):
            return
        parsed = _parse_lrclib_payload(item, title=title, artist=artist)
        if not parsed or not parsed.get("found"):
            return
        plain = parsed.get("plain_lyrics") or ""
        if is_candidate_truncated_or_dirty(plain):
            return

        cand_artist = str(item.get("artistName") or "")
        cand_title = str(item.get("trackName") or "")
        if not from_exact_get:
            if not _artists_match(artist, cand_artist):
                return
            if not _titles_match(title, cand_title):
                return

        cand_album = clean_album_name(str(item.get("albumName") or ""))
        if c_album and cand_album and not _albums_match(album, cand_album):
            return

        d_hit = float(item.get("duration") or 0.0)
        score = 4.0 if not from_exact_get else 6.0
        if duration_sec > 5 and d_hit > 5:
            diff = abs(d_hit - duration_sec)
            if diff > 25.0:
                return
            if diff <= 12.0:
                score += max(0.0, 4.0 - diff * 0.25)
            else:
                score -= 2.0

        item_synced = str(parsed.get("synced_lrc") or "")
        if item_synced and duration_sec > 5:
            if _max_lrc_timestamp_sec(item_synced) > duration_sec + 12.0:
                return

        if c_album and cand_album and _albums_match(album, cand_album):
            score += 3.0
        if parsed.get("is_synced"):
            score += 3.0
        # Premiar letras completas frente a variantes recortadas en LRCLIB
        score += min(len(plain), 2500) / 250.0
        candidates.append((score, parsed))

    # 1) /api/get exacto y limpio
    get_attempts: List[Dict[str, Any]] = []
    p1: Dict[str, Any] = {"artist_name": raw_artist, "track_name": raw_title}
    if valid_raw_album:
        p1["album_name"] = valid_raw_album
    if duration_sec > 5:
        p1["duration"] = int(round(duration_sec))
    get_attempts.append(p1)

    if (c_artist.lower(), c_title.lower(), c_album.lower()) != (
        raw_artist.lower(),
        raw_title.lower(),
        valid_raw_album.lower(),
    ):
        p2: Dict[str, Any] = {"artist_name": c_artist, "track_name": c_title}
        if c_album:
            p2["album_name"] = c_album
        if duration_sec > 5:
            p2["duration"] = int(round(duration_sec))
        get_attempts.append(p2)

    for params in get_attempts:
        try:
            data = await _lrclib_get_json(client, limiter, f"{LRCLIB_BASE_URL}/get", params)
            if isinstance(data, dict):
                _consider_item(data, from_exact_get=True)
        except Exception as exc:
            logger.debug("LRCLIB /get error for %s - %s: %s", artist, title, exc)

    # 2) /api/search siempre que no tengamos aún un hit sincronizado suficientemente largo,
    #    para poder descubrir variantes como "02 Cancer Culture" en LRCLIB
    search_queries: List[Dict[str, Any]] = [{"artist_name": c_artist, "track_name": c_title}]
    if c_album:
        search_queries = [
            {"artist_name": c_artist, "track_name": c_title, "album_name": c_album},
            {"artist_name": c_artist, "track_name": c_title},
        ]

    for sparams in search_queries:
        try:
            hits = await _lrclib_get_json(client, limiter, f"{LRCLIB_BASE_URL}/search", sparams)
            if isinstance(hits, list) and hits:
                for item in hits[:15]:
                    _consider_item(item, from_exact_get=False)
                if candidates:
                    break
        except Exception as exc:
            logger.debug("LRCLIB /search error for %s - %s: %s", artist, title, exc)

    if candidates:
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return candidates[0][1]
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
        url = f"https://api.lyrics.ovh/v1/{quote(art, safe='')}/{quote(tit, safe='')}"
        try:
            await limiter.acquire()
            resp = await client.get(url)
            if resp.status_code == 429:
                await asyncio.sleep(1.5)
                await limiter.acquire()
                resp = await client.get(url)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            raw = str(payload.get("lyrics") or "")
            plain = _clean_ovh_lyrics(raw)
            if not plain:
                continue
            if _classify_extracted_lyrics_text(plain, tit, art) != "valid":
                continue
            if is_candidate_truncated_or_dirty(plain):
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


async def fetch_syncedlyrics_optional(artist: str, title: str) -> Dict[str, Any]:
    """Respaldo opcional vía paquete `syncedlyrics` si está instalado."""
    try:
        import syncedlyrics  # type: ignore
    except ImportError:
        return {"found": False}

    c_artist, c_title = clean_artist_title(artist, title)
    query = f"{c_artist} {c_title}".strip()
    if not query:
        return {"found": False}
    try:
        raw = await asyncio.to_thread(syncedlyrics.search, query)
    except Exception as exc:
        logger.debug("syncedlyrics error for %s: %s", query, exc)
        return {"found": False}

    if not raw or not isinstance(raw, str):
        return {"found": False}
    raw = raw.strip()
    is_sync = 1 if has_lrc_timestamps(raw) else 0
    plain = parse_lrc_to_plain(raw) if is_sync else raw
    if _classify_extracted_lyrics_text(plain, title, artist) != "valid":
        return {"found": False}
    if is_candidate_truncated_or_dirty(plain):
        return {"found": False}
    return {
        "found": True,
        "lyrics_status": "synced" if is_sync else "found",
        "source": "syncedlyrics",
        "is_synced": is_sync,
        "synced_lrc": raw if is_sync else "",
        "plain_lyrics": plain,
        "language": detect_lyrics_language(plain),
    }


async def fetch_best_lyrics_cascade(
    client: httpx.AsyncClient,
    lrclib_limiter: _AsyncRateLimiter,
    ovh_limiter: _AsyncRateLimiter,
    item: TrackAuditItem,
    mode: str,
    enable_syncedlyrics: bool = False,
    force_overwrite: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Ejecuta la cascada LRCLIB -> api.lyrics.ovh -> syncedlyrics evaluando las reglas de reemplazo."""
    last_reason = "not_found_in_any_source"

    # 1. LRCLIB
    lrc_res = await fetch_best_lrclib_lyrics(
        client,
        lrclib_limiter,
        item.artist,
        item.title,
        album=item.album,
        duration_sec=item.duration_sec,
    )
    if lrc_res.get("found"):
        ok, reason = should_replace_lyrics(
            mode=mode,
            issue_tags=item.issue_tags,
            old_plain=item.plain_lyrics,
            new_plain=lrc_res.get("plain_lyrics", ""),
            new_synced=lrc_res.get("synced_lrc", ""),
            force_overwrite=force_overwrite,
        )
        if ok:
            return lrc_res, reason
        last_reason = f"lrclib_rejected:{reason}"
        # Si la pista es la dueña real de una letra clonada, no hace falta consultar más fuentes
        if reason == "owner_of_cloned_lyric":
            return None, reason

    # 2. api.lyrics.ovh
    ovh_res = await fetch_lyrics_ovh(client, ovh_limiter, item.artist, item.title)
    if ovh_res.get("found"):
        ok, reason = should_replace_lyrics(
            mode=mode,
            issue_tags=item.issue_tags,
            old_plain=item.plain_lyrics,
            new_plain=ovh_res.get("plain_lyrics", ""),
            new_synced="",
            force_overwrite=force_overwrite,
        )
        if ok:
            return ovh_res, reason
        last_reason = f"ovh_rejected:{reason}"

    # 3. syncedlyrics opcional
    if enable_syncedlyrics:
        sl_res = await fetch_syncedlyrics_optional(item.artist, item.title)
        if sl_res.get("found"):
            ok, reason = should_replace_lyrics(
                mode=mode,
                issue_tags=item.issue_tags,
                old_plain=item.plain_lyrics,
                new_plain=sl_res.get("plain_lyrics", ""),
                new_synced=sl_res.get("synced_lrc", ""),
                force_overwrite=force_overwrite,
            )
            if ok:
                return sl_res, reason
            last_reason = f"syncedlyrics_rejected:{reason}"

    return None, last_reason


# ---------------------------------------------------------------------------
# Lectura, escritura segura en FLAC / MP3 / .lrc y rollback
# ---------------------------------------------------------------------------


def _serialize_id3_lyric_frames(tags: Any) -> Dict[str, Any]:
    """Serializa frames USLT, SYLT y TXXX relacionados con letras a JSON."""
    uslt_list: List[Dict[str, Any]] = []
    sylt_list: List[Dict[str, Any]] = []
    txxx_list: List[Dict[str, Any]] = []

    if tags is None or not hasattr(tags, "getall"):
        return {"uslt": uslt_list, "sylt": sylt_list, "txxx": txxx_list}

    for frame in tags.getall("USLT"):
        uslt_list.append(
            {
                "encoding": int(getattr(frame, "encoding", Encoding.UTF16)),
                "lang": str(getattr(frame, "lang", "eng") or "eng"),
                "desc": str(getattr(frame, "desc", "") or ""),
                "text": str(getattr(frame, "text", "") or ""),
            }
        )

    for frame in tags.getall("SYLT"):
        sylt_list.append(
            {
                "encoding": int(getattr(frame, "encoding", Encoding.UTF16)),
                "lang": str(getattr(frame, "lang", "eng") or "eng"),
                "format": int(getattr(frame, "format", 2)),
                "type": int(getattr(frame, "type", 1)),
                "desc": str(getattr(frame, "desc", "") or ""),
                "text": [[str(item[0]), int(item[1])] for item in (getattr(frame, "text", []) or []) if len(item) >= 2],
            }
        )

    for frame in tags.getall("TXXX"):
        desc = str(getattr(frame, "desc", "") or "")
        if "LYRICS" in desc.upper():
            txxx_list.append(
                {
                    "encoding": int(getattr(frame, "encoding", Encoding.UTF16)),
                    "desc": desc,
                    "text": [str(v) for v in (getattr(frame, "text", []) or [])],
                }
            )

    return {"uslt": uslt_list, "sylt": sylt_list, "txxx": txxx_list}


def read_current_lyric_tags(file_path: str | Path) -> Dict[str, Any]:
    """Lee un snapshot exacto y restaurable de los tags de letra y .lrc de un archivo."""
    path = Path(file_path)
    ext = path.suffix.lower()
    snapshot: Dict[str, Any] = {
        "file_path": str(path),
        "ext": ext,
        "vorbis_keys": {},
        "id3_had_tags": False,
        "id3_frames": None,
        "lrc_path": str(path.with_suffix(".lrc")),
        "lrc_existed": False,
        "lrc_content": None,
    }

    lrc_path = path.with_suffix(".lrc")
    if lrc_path.exists() and lrc_path.is_file():
        snapshot["lrc_existed"] = True
        try:
            snapshot["lrc_content"] = lrc_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            snapshot["lrc_content"] = lrc_path.read_text(encoding="latin-1")

    if ext == ".flac":
        audio = FLAC(str(path))
        if audio.tags:
            vkeys: Dict[str, List[str]] = {}
            for k in list(audio.tags.keys()):
                if k.lower() in _VORBIS_LYRIC_KEYS:
                    vkeys[k] = [str(v) for v in audio.tags[k]]
            snapshot["vorbis_keys"] = vkeys
    elif ext == ".mp3":
        audio = MP3(str(path))
        snapshot["id3_had_tags"] = audio.tags is not None
        snapshot["id3_frames"] = _serialize_id3_lyric_frames(audio.tags)

    return snapshot


def write_lyrics_to_audio_file(
    file_path: str | Path,
    plain_lyrics: str,
    synced_lrc: str = "",
    language: str = "",
    write_lrc: bool = False,
) -> Dict[str, Any]:
    """Escribe letras en FLAC (Vorbis) o MP3 (ID3v2.3 UTF-16) y opcionalmente .lrc sidecar.

    Devuelve un registro serializable completo listo para guardarse en el JSONL de backup.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {path}")

    ext = path.suffix.lower()
    if ext == ".wav":
        raise ValueError("Formato WAV omitido (soporte de tags inconsistente)")
    if ext not in (".flac", ".mp3"):
        raise ValueError(f"Formato no soportado para retag: {ext}")

    before = read_current_lyric_tags(path)
    plain_clean = (plain_lyrics or "").strip()
    synced_clean = (synced_lrc or "").strip()
    has_sync = bool(synced_clean and has_lrc_timestamps(synced_clean))

    if ext == ".flac":
        audio = FLAC(str(path))
        if audio.tags is None:
            audio.add_tags()
        for existing_k in list(audio.tags.keys()):
            if existing_k.lower() in _VORBIS_LYRIC_KEYS:
                del audio.tags[existing_k]
        audio["LYRICS"] = [plain_clean]
        if has_sync:
            audio["SYNCEDLYRICS"] = [synced_clean]
        audio.save()
    elif ext == ".mp3":
        audio = MP3(str(path))
        if audio.tags is None:
            audio.add_tags()
        tags = audio.tags
        tags.delall("USLT")
        for frame in list(tags.getall("TXXX")):
            desc = str(getattr(frame, "desc", "") or "").upper()
            if desc in ("SYNCEDLYRICS", "SYNCED LYRICS", "LYRICSSYNCED"):
                tags.delall(frame.HashKey)
        iso_lang = _LANG_2_TO_ISO639_2.get((language or "").lower(), "und")
        tags.add(USLT(encoding=Encoding.UTF16, lang=iso_lang, desc="", text=plain_clean))
        if has_sync:
            tags.add(TXXX(encoding=Encoding.UTF16, desc="SYNCEDLYRICS", text=[synced_clean]))
        audio.save(v2_version=3)

    wrote_lrc = False
    if write_lrc and has_sync:
        lrc_path = path.with_suffix(".lrc")
        lrc_path.write_text(synced_clean + "\n", encoding="utf-8")
        wrote_lrc = True

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "file_path": str(path),
        "ext": ext,
        "wrote_lrc": wrote_lrc,
        "before": before,
    }


def _restore_snapshot(record: Dict[str, Any]) -> None:
    """Restaura un archivo concreto a su snapshot `before`."""
    before = record.get("before") or {}
    path = Path(record["file_path"])
    ext = str(before.get("ext") or path.suffix).lower()

    if not path.exists():
        raise FileNotFoundError(f"Archivo ausente durante rollback: {path}")

    if ext == ".flac":
        audio = FLAC(str(path))
        if audio.tags is not None:
            for existing_k in list(audio.tags.keys()):
                if existing_k.lower() in _VORBIS_LYRIC_KEYS:
                    del audio.tags[existing_k]
            for k, vals in (before.get("vorbis_keys") or {}).items():
                audio[k] = list(vals)
            audio.save()
    elif ext == ".mp3":
        audio = MP3(str(path))
        if not before.get("id3_had_tags"):
            if audio.tags is not None:
                audio.delete()
        else:
            if audio.tags is None:
                audio.add_tags()
            tags = audio.tags
            tags.delall("USLT")
            tags.delall("SYLT")
            for frame in list(tags.getall("TXXX")):
                desc = str(getattr(frame, "desc", "") or "").upper()
                if "LYRICS" in desc:
                    tags.delall(frame.HashKey)
            frames = before.get("id3_frames") or {}
            for u in frames.get("uslt") or []:
                tags.add(
                    USLT(
                        encoding=Encoding(u.get("encoding", Encoding.UTF16)),
                        lang=u.get("lang", "eng"),
                        desc=u.get("desc", ""),
                        text=u.get("text", ""),
                    )
                )
            for s in frames.get("sylt") or []:
                tags.add(
                    SYLT(
                        encoding=Encoding(s.get("encoding", Encoding.UTF16)),
                        lang=s.get("lang", "eng"),
                        format=int(s.get("format", 2)),
                        type=int(s.get("type", 1)),
                        desc=s.get("desc", ""),
                        text=[(str(t[0]), int(t[1])) for t in (s.get("text") or [])],
                    )
                )
            for tx in frames.get("txxx") or []:
                tags.add(
                    TXXX(
                        encoding=Encoding(tx.get("encoding", Encoding.UTF16)),
                        desc=tx.get("desc", ""),
                        text=list(tx.get("text") or []),
                    )
                )
            audio.save(v2_version=3)

    # Restaurar / eliminar .lrc sidecar si se tocó o existía
    lrc_path = Path(before.get("lrc_path") or path.with_suffix(".lrc"))
    if before.get("lrc_existed"):
        if before.get("lrc_content") is not None:
            lrc_path.write_text(str(before["lrc_content"]), encoding="utf-8")
    elif record.get("wrote_lrc") and lrc_path.exists():
        lrc_path.unlink()


def rollback_from_backup(
    backup_path: Path,
    db_path: Path = DB_PATH,
    sync_db: bool = True,
) -> Dict[str, int]:
    """Revierte en orden inverso todas las escrituras registradas en un archivo backup JSONL."""
    if not backup_path.exists():
        raise FileNotFoundError(f"No existe el backup: {backup_path}")

    records: List[Dict[str, Any]] = []
    with backup_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                records.append(json.loads(s))

    restored = 0
    errors = 0
    for rec in reversed(records):
        try:
            _restore_snapshot(rec)
            restored += 1
            if sync_db and rec.get("track_id"):
                track_id = int(rec["track_id"])
                local = extract_local_lyrics(
                    rec["file_path"],
                    title=str(rec.get("title") or ""),
                    artist=str(rec.get("artist") or ""),
                )
                if local.get("found"):
                    save_track_lyrics_atomic(
                        track_id=track_id,
                        lyrics_status=str(local["lyrics_status"]),
                        source=str(local["source"]),
                        language=str(local.get("language") or ""),
                        is_synced=int(local.get("is_synced") or 0),
                        plain_lyrics=str(local.get("plain_lyrics") or ""),
                        synced_lrc=str(local.get("synced_lrc") or ""),
                        reset_llm=True,
                        db_path=db_path,
                        refresh_counts=False,
                    )
                else:
                    save_track_lyrics_atomic(
                        track_id=track_id,
                        lyrics_status="not_found",
                        source="",
                        language="",
                        is_synced=0,
                        plain_lyrics="",
                        synced_lrc="",
                        reset_llm=True,
                        db_path=db_path,
                        refresh_counts=False,
                    )
        except Exception as exc:
            errors += 1
            logger.error("Error en rollback de %s: %s", rec.get("file_path"), exc)

    return {"total": len(records), "restored": restored, "errors": errors}


# ---------------------------------------------------------------------------
# Filtrado, reporte y orquestación CLI
# ---------------------------------------------------------------------------


def filter_audit_items(
    items: List[TrackAuditItem],
    mode: str,
    artist_filter: Optional[str] = None,
    album_filter: Optional[str] = None,
    track_ids: Optional[List[int]] = None,
    issue_filters: Optional[List[str]] = None,
    limit: Optional[int] = None,
) -> List[TrackAuditItem]:
    """Filtra pistas auditadas según modo y criterios CLI."""
    tid_set = set(track_ids or [])
    issue_set = set(issue_filters or [])
    art_q = (artist_filter or "").strip().lower()
    alb_q = (album_filter or "").strip().lower()

    selected: List[TrackAuditItem] = []
    for item in items:
        if mode == "p1" and item.priority != "p1":
            continue
        if mode == "p2" and item.priority != "p2":
            continue
        if mode == "p3" and item.priority != "p3":
            continue
        if mode == "custom":
            if item.fmt not in ("FLAC", "MP3"):
                continue
            if issue_set and not (set(item.issue_tags) & issue_set):
                continue

        if issue_set and mode != "custom" and not (set(item.issue_tags) & issue_set):
            continue
        if tid_set and item.track_id not in tid_set:
            continue
        if art_q and art_q not in item.artist.lower():
            continue
        if alb_q and alb_q not in item.album.lower():
            continue
        selected.append(item)
        if limit is not None and len(selected) >= limit:
            break

    return selected


def export_audit_csv(items: List[TrackAuditItem], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "track_id",
                "priority",
                "issues",
                "artist",
                "album",
                "title",
                "format",
                "duration_sec",
                "source",
                "lyrics_status",
                "is_synced",
                "chars",
                "file_path",
            ]
        )
        for it in items:
            writer.writerow(
                [
                    it.track_id,
                    it.priority,
                    "|".join(it.issue_tags),
                    it.artist,
                    it.album,
                    it.title,
                    it.fmt,
                    round(it.duration_sec, 1),
                    it.source,
                    it.lyrics_status,
                    it.is_synced,
                    len(it.plain_lyrics),
                    it.file_path,
                ]
            )


def print_audit_summary(items: List[TrackAuditItem]) -> None:
    prio_counts = Counter(it.priority or "ok" for it in items)
    issue_counts: Counter[str] = Counter()
    for it in items:
        for t in it.issue_tags:
            issue_counts[t] += 1

    print("=" * 72)
    print(f"AUDITORÍA DE LETRAS — {len(items)} pistas analizadas")
    print("=" * 72)
    print(f"  Prioridad 1 (P1 - tags embebidos con fallos) : {prio_counts['p1']}")
    print(f"  Prioridad 2 (P2 - LRCLIB en SQLite sin tag)   : {prio_counts['p2']}")
    print(f"  Prioridad 3 (P3 - not_found / cortas)         : {prio_counts['p3']}")
    print(f"  Correctas / instrumentales / WAV              : {prio_counts['ok']}")
    if issue_counts:
        print("\nDesglose de problemas detectados:")
        for tag, cnt in issue_counts.most_common():
            print(f"  - {tag:20s}: {cnt}")
    print("=" * 72)


async def process_candidates(
    candidates: List[TrackAuditItem],
    mode: str,
    apply_changes: bool,
    db_path: Path,
    backup_dir: Path,
    write_lrc: bool = False,
    sync_db: bool = True,
    force_overwrite: bool = False,
    enable_syncedlyrics: bool = False,
) -> Dict[str, Any]:
    """Procesa candidatos: busca/valida nuevas letras y aplica cambios si `apply_changes=True`."""
    stats: Counter[str] = Counter()
    results_log: List[Dict[str, Any]] = []

    banner = (
        "MODO APPLY (ESCRITURA REAL EN ARCHIVOS + BACKUP JSONL)"
        if apply_changes
        else "MODO DRY-RUN (SOLO LECTURA — NINGÚN ARCHIVO SERÁ MODIFICADO)"
    )
    print("\n" + "=" * 72)
    print(banner)
    print(f"Candidatos seleccionados: {len(candidates)} | mode={mode}")
    print("=" * 72)

    backup_file: Optional[Path] = None
    backup_fh = None
    if apply_changes and candidates:
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_file = backup_dir / f"backup_{mode}_{stamp}.jsonl"
        backup_fh = backup_file.open("a", encoding="utf-8")
        print(f"Backup incremental: {backup_file}")

    lrclib_limiter = _AsyncRateLimiter(0.25)
    ovh_limiter = _AsyncRateLimiter(0.5)

    try:
        async with httpx.AsyncClient(
            timeout=15.0,
            headers={"User-Agent": HTTP_USER_AGENT},
            follow_redirects=True,
        ) as client:
            for idx, item in enumerate(candidates, start=1):
                prefix = f"[{idx}/{len(candidates)}] #{item.track_id} {item.artist} - {item.title}"
                if item.fmt == "WAV":
                    stats["skipped_wav"] += 1
                    print(f"  SKIP (wav)   {prefix}")
                    continue

                if mode == "p2":
                    # Verificar en archivo real si ya tiene tag embebido para no pisar a ciegas
                    file_path_obj = Path(item.file_path)
                    if not file_path_obj.exists():
                        stats["missing_file"] += 1
                        print(f"  MISS (file)  {prefix}")
                        continue
                    existing_local = extract_local_lyrics(file_path_obj, item.title, item.artist)
                    has_emb = existing_local.get("found") and existing_local.get("source") == "embedded_tag"
                    ok, reason = should_replace_lyrics(
                        mode="p2",
                        issue_tags=item.issue_tags,
                        old_plain="",
                        new_plain=item.plain_lyrics,
                        new_synced=item.synced_lrc,
                        existing_file_has_lyrics=bool(has_emb),
                        force_overwrite=force_overwrite,
                    )
                    if not ok:
                        stats[f"skipped:{reason}"] += 1
                        print(f"  SKIP ({reason}) {prefix}")
                        continue
                    chosen = {
                        "found": True,
                        "lyrics_status": "synced" if (item.is_synced and item.synced_lrc) else "found",
                        "source": item.source or "lrclib",
                        "is_synced": int(bool(item.is_synced and item.synced_lrc)),
                        "synced_lrc": item.synced_lrc,
                        "plain_lyrics": item.plain_lyrics,
                        "language": detect_lyrics_language(item.plain_lyrics),
                    }
                    reason_str = reason
                else:
                    chosen, reason_str = await fetch_best_lyrics_cascade(
                        client=client,
                        lrclib_limiter=lrclib_limiter,
                        ovh_limiter=ovh_limiter,
                        item=item,
                        mode=mode,
                        enable_syncedlyrics=enable_syncedlyrics,
                        force_overwrite=force_overwrite,
                    )
                    if not chosen:
                        stats[f"unchanged:{reason_str}"] += 1
                        print(f"  KEEP ({reason_str}) {prefix} [old={len(item.plain_lyrics)}ch, issues={item.issue_tags}]")
                        results_log.append(
                            {
                                "track_id": item.track_id,
                                "artist": item.artist,
                                "title": item.title,
                                "album": item.album,
                                "action": "keep",
                                "reason": reason_str,
                                "old_len": len(item.plain_lyrics),
                            }
                        )
                        continue

                new_plain = str(chosen["plain_lyrics"])
                new_synced = str(chosen.get("synced_lrc") or "")
                new_lang = str(chosen.get("language") or detect_lyrics_language(new_plain))
                src_name = str(chosen.get("source") or "unknown")
                sync_flag = "synced" if (new_synced and has_lrc_timestamps(new_synced)) else "plain"

                entry = {
                    "track_id": item.track_id,
                    "artist": item.artist,
                    "title": item.title,
                    "album": item.album,
                    "issues": item.issue_tags,
                    "source": src_name,
                    "reason": reason_str,
                    "sync": sync_flag,
                    "old_len": len(item.plain_lyrics),
                    "new_len": len(new_plain),
                    "file_path": item.file_path,
                }

                if not apply_changes:
                    stats["would_update"] += 1
                    print(
                        f"  WOULD UPDATE {prefix} | {item.issue_tags or [mode]} "
                        f"| {len(item.plain_lyrics)}ch -> {len(new_plain)}ch ({src_name}, {sync_flag}) [{reason_str}]"
                    )
                    entry["action"] = "would_update"
                    results_log.append(entry)
                    continue

                # Escritura real en disco + backup JSONL + sincronización DB
                try:
                    rec = write_lyrics_to_audio_file(
                        file_path=item.file_path,
                        plain_lyrics=new_plain,
                        synced_lrc=new_synced,
                        language=new_lang,
                        write_lrc=write_lrc,
                    )
                    rec["track_id"] = item.track_id
                    rec["artist"] = item.artist
                    rec["title"] = item.title
                    rec["album"] = item.album
                    rec["new_source"] = src_name
                    if backup_fh is not None:
                        backup_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        backup_fh.flush()

                    if sync_db:
                        db_source = "local_lrc" if (write_lrc and sync_flag == "synced") else "embedded_tag"
                        save_track_lyrics_atomic(
                            track_id=item.track_id,
                            lyrics_status="synced" if sync_flag == "synced" else "found",
                            source=db_source,
                            language=new_lang,
                            is_synced=1 if sync_flag == "synced" else 0,
                            plain_lyrics=new_plain,
                            synced_lrc=new_synced if sync_flag == "synced" else "",
                            reset_llm=(mode != "p2"),
                            db_path=db_path,
                            title=item.title,
                            artist=item.artist,
                            refresh_counts=False,
                        )
                    stats["updated"] += 1
                    entry["action"] = "updated"
                    print(
                        f"  UPDATED      {prefix} | {len(item.plain_lyrics)}ch -> {len(new_plain)}ch ({src_name}, {sync_flag})"
                    )
                except Exception as exc:
                    stats["errors"] += 1
                    entry["action"] = "error"
                    entry["error"] = str(exc)
                    print(f"  ERROR        {prefix} | {exc}")
                results_log.append(entry)
    finally:
        if backup_fh is not None:
            backup_fh.close()

    print("\n" + "-" * 72)
    print("Resumen de ejecución:")
    for k, v in sorted(stats.items()):
        print(f"  {k:40s}: {v}")
    if backup_file is not None and stats.get("updated", 0) > 0:
        print(f"  Backup para --rollback                  : {backup_file}")
    print("-" * 72)

    return {
        "apply": apply_changes,
        "mode": mode,
        "backup_file": str(backup_file) if backup_file else None,
        "stats": dict(stats),
        "results": results_log,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auditoría y retaggeo quirúrgico de letras en FLAC/MP3 para Sonic Anima."
    )
    parser.add_argument("--mode", choices=SUPPORTED_MODES, default="audit", help="Modo de operación (default: audit)")
    parser.add_argument("--apply", action="store_true", help="Aplica cambios reales en archivos (por defecto es DRY-RUN)")
    parser.add_argument("--rollback", type=Path, default=None, help="Ruta a un archivo backup JSONL para revertir cambios")

    parser.add_argument("--artist", type=str, default=None, help="Filtrar por artista (subcadena sin distinción de mayúsculas)")
    parser.add_argument("--album", type=str, default=None, help="Filtrar por álbum (subcadena sin distinción de mayúsculas)")
    parser.add_argument("--track-id", type=int, action="append", default=None, help="Filtrar por track_id (repetible)")
    parser.add_argument(
        "--issue",
        choices=SUPPORTED_ISSUES,
        action="append",
        default=None,
        help="Filtrar por tipo de problema (repetible)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Máximo de pistas a procesar")
    parser.add_argument("--include-short", action="store_true", help="En P3/audit, incluir letras embebidas <250 chars en pistas >=150s")

    parser.add_argument("--write-lrc", action="store_true", help="Escribir también archivo .lrc junto al audio si hay letra sincronizada")
    parser.add_argument("--no-db-sync", action="store_true", help="No actualizar music_library.db tras retaggear archivos")
    parser.add_argument("--force-overwrite", action="store_true", help="Permite sobrescribir tags existentes en P2/custom")
    parser.add_argument("--enable-syncedlyrics", action="store_true", help="Habilita respaldo opcional de librería `syncedlyrics` si está instalada")

    parser.add_argument("--export-csv", type=Path, default=None, help="Exporta las pistas seleccionadas/auditadas a CSV")
    parser.add_argument("--report-json", type=Path, default=None, help="Guarda el reporte JSON completo de la ejecución")
    parser.add_argument("--db", type=Path, default=DB_PATH, help=f"Ruta a SQLite (default: {DB_PATH})")
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR, help=f"Directorio de backups JSONL (default: {DEFAULT_BACKUP_DIR})")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.rollback is not None:
        summary = rollback_from_backup(
            backup_path=args.rollback,
            db_path=args.db,
            sync_db=not args.no_db_sync,
        )
        print(f"Rollback completado: {summary}")
        return 0 if summary["errors"] == 0 else 1

    items = audit_library_lyrics(db_path=args.db, include_short=args.include_short)

    if args.mode == "audit":
        filtered = filter_audit_items(
            items,
            mode="audit",
            artist_filter=args.artist,
            album_filter=args.album,
            track_ids=args.track_id,
            issue_filters=args.issue,
            limit=args.limit,
        )
        print_audit_summary(filtered)
        if args.export_csv is not None:
            export_audit_csv(filtered, args.export_csv)
            print(f"CSV exportado: {args.export_csv}")
        return 0

    candidates = filter_audit_items(
        items,
        mode=args.mode,
        artist_filter=args.artist,
        album_filter=args.album,
        track_ids=args.track_id,
        issue_filters=args.issue,
        limit=args.limit,
    )
    if args.export_csv is not None:
        export_audit_csv(candidates, args.export_csv)
        print(f"CSV exportado: {args.export_csv}")

    report = asyncio.run(
        process_candidates(
            candidates=candidates,
            mode=args.mode,
            apply_changes=bool(args.apply),
            db_path=args.db,
            backup_dir=args.backup_dir,
            write_lrc=bool(args.write_lrc),
            sync_db=not args.no_db_sync,
            force_overwrite=bool(args.force_overwrite),
            enable_syncedlyrics=bool(args.enable_syncedlyrics),
        )
    )

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Reporte JSON guardado: {args.report_json}")

    return 0 if report["stats"].get("errors", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
