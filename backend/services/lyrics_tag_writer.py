"""Escritor seguro de etiquetas de letras embebidas en archivos FLAC y MP3."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict

from mutagen.flac import FLAC
from mutagen.id3 import Encoding, TXXX, USLT
from mutagen.mp3 import MP3

SUPPORTED_LYRIC_TAG_EXTENSIONS = (".flac", ".mp3")

LANG_2_TO_ISO639_2: Dict[str, str] = {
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

VORBIS_LYRIC_KEYS = (
    "lyrics",
    "unsyncedlyrics",
    "unsynced lyrics",
    "syncedlyrics",
    "synced lyrics",
    "lyricssynced",
)

_LRC_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")


def _has_lrc_timestamps(text: str) -> bool:
    if not text:
        return False
    return len(_LRC_TIME_RE.findall(text)) >= 2


def embed_lyrics_in_audio_file(
    file_path: str | Path,
    plain_lyrics: str,
    synced_lrc: str = "",
    language: str = "",
) -> Dict[str, Any]:
    """Escribe letras en metadatos embebidos de archivos FLAC (Vorbis) o MP3 (ID3v2.3 UTF-16)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {path}")

    ext = path.suffix.lower()
    if ext == ".wav":
        raise ValueError("El formato WAV no soporta metadatos de letras embebidos de forma estándar.")
    if ext not in SUPPORTED_LYRIC_TAG_EXTENSIONS:
        raise ValueError(f"Formato no soportado para escritura de letras: {ext or '(sin extensión)'}")

    plain_clean = (plain_lyrics or "").strip()
    synced_clean = (synced_lrc or "").strip()
    has_sync = bool(synced_clean and _has_lrc_timestamps(synced_clean))

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=f".lyricstmp{ext}",
        dir=str(path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        shutil.copy2(str(path), str(tmp_path))

        if ext == ".flac":
            audio = FLAC(str(tmp_path))
            if audio.tags is None:
                audio.add_tags()
            for existing_k in list(audio.tags.keys()):
                if existing_k.lower() in VORBIS_LYRIC_KEYS:
                    del audio.tags[existing_k]
            audio["LYRICS"] = [plain_clean]
            if has_sync:
                audio["SYNCEDLYRICS"] = [synced_clean]
            audio.save()
            verify = FLAC(str(tmp_path))
            if verify.tags is None:
                raise IOError("Verificación fallida tras escribir etiquetas FLAC.")
        elif ext == ".mp3":
            audio = MP3(str(tmp_path))
            if audio.tags is None:
                audio.add_tags()
            tags = audio.tags
            tags.delall("USLT")
            for frame in list(tags.getall("TXXX")):
                desc = str(getattr(frame, "desc", "") or "").upper()
                if desc in ("SYNCEDLYRICS", "SYNCED LYRICS", "LYRICSSYNCED"):
                    tags.delall(frame.HashKey)
            iso_lang = LANG_2_TO_ISO639_2.get((language or "").strip().lower(), "und")
            tags.add(USLT(encoding=Encoding.UTF16, lang=iso_lang, desc="", text=plain_clean))
            if has_sync:
                tags.add(TXXX(encoding=Encoding.UTF16, desc="SYNCEDLYRICS", text=[synced_clean]))
            audio.save(v2_version=3)
            verify = MP3(str(tmp_path))
            if verify.tags is None:
                raise IOError("Verificación fallida tras escribir etiquetas MP3.")

        os.replace(str(tmp_path), str(path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return {
        "written": True,
        "ext": ext,
        "file_path": str(path),
        "has_synced": has_sync,
    }
