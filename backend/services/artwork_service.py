"""Servicio de extracción, caché local en previews WebP y pre-procesado por lotes de carátulas.

Principios de diseño:
- Extrae estrictamente la imagen incrustada en la metadata individual de cada archivo de audio
  (FLAC Picture, ID3 APIC en MP3/WAV, MP4 covr, Ogg METADATA_BLOCK_PICTURE). Nunca lee portadas
  externas de carpeta ni descarga imágenes de internet ni copia entre canciones.
- Nunca almacena las imágenes originales a resolución completa en disco: genera únicamente
  previews WebP compactas (`sm` <= 128 px y `md` <= 320 px), deduplicadas por hash SHA-1 de la
  imagen en `backend/.artwork_cache/blobs/`.
- En caché hit (memoria -> SQLite -> disco local), nunca realiza `os.stat` ni lecturas sobre SMB/NAS.
- Nunca envenena la caché negativa si el NAS o archivo físico no está accesible temporalmente.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import logging
import os
from pathlib import Path
import shutil
import stat
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response
from mutagen import File as MutagenFile
from mutagen.flac import FLAC, Picture
from PIL import Image, ImageOps

from config import (
    ARTWORK_CACHE_DIR,
    ARTWORK_MD_MAX_PX,
    ARTWORK_MD_WEBP_QUALITY,
    ARTWORK_SM_MAX_PX,
    ARTWORK_SM_WEBP_QUALITY,
)
from database import (
    clear_artwork_cache_table,
    fetch_track_file_path_by_id,
    fetch_tracks_for_artwork_precache,
    get_artwork_cache_db_summary,
    get_track_artwork_cache_entry,
    upsert_track_artwork_cache,
    upsert_track_artwork_cache_batch,
)
from services.audio_streamer import ALLOWED_AUDIO_EXTENSIONS

logger = logging.getLogger("sonic_anima.artwork")

ARTWORK_BLOBS_DIR = ARTWORK_CACHE_DIR / "blobs"

# Índice en memoria: track_id -> (status, art_hash)
_ARTWORK_MEM_INDEX: Dict[int, Tuple[str, str]] = {}
_MEM_INDEX_LOCK = threading.Lock()

# Locks por track_id para single-flight y evitar trabajo duplicado en ráfagas
_TRACK_LOCKS_GUARD = threading.Lock()
_TRACK_LOCKS: Dict[int, threading.Lock] = {}

# Locks por prefijo de hash para evitar colisiones simultáneas de os.replace en Windows
_HASH_WRITE_LOCKS = [threading.Lock() for _ in range(64)]

# Límite estricto de lecturas concurrentes sobre SMB/NAS para no competir con audio streaming
_SMB_EXTRACT_SEMAPHORE = threading.BoundedSemaphore(6)

# Caché de tamaño en disco (TTL ~3s) para mantener /status en <1 ms
_DISK_USAGE_LOCK = threading.Lock()
_DISK_USAGE_CACHE: Dict[str, Any] = {"bytes": 0, "ts": 0.0}


def _get_track_lock(track_id: int) -> threading.Lock:
    with _TRACK_LOCKS_GUARD:
        lock = _TRACK_LOCKS.get(track_id)
        if lock is None:
            if len(_TRACK_LOCKS) > 50000:
                _TRACK_LOCKS.clear()
            lock = threading.Lock()
            _TRACK_LOCKS[track_id] = lock
        return lock


def _get_hash_lock(art_hash: str) -> threading.Lock:
    idx = int(art_hash[:4], 16) % len(_HASH_WRITE_LOCKS)
    return _HASH_WRITE_LOCKS[idx]


def get_artwork_blob_path(art_hash: str, size: str) -> Path:
    """Devuelve la ruta en disco del blob WebP (`sm` o `md`) para un hash de imagen."""
    clean_hash = str(art_hash or "").strip().lower()
    prefix = clean_hash[:2] if len(clean_hash) >= 2 else "00"
    return ARTWORK_BLOBS_DIR / prefix / f"{clean_hash}_{size}.webp"


def invalidate_disk_usage_cache() -> None:
    with _DISK_USAGE_LOCK:
        _DISK_USAGE_CACHE["ts"] = 0.0


def get_artwork_disk_bytes(force: bool = False) -> int:
    """Calcula el espacio en bytes ocupado en disco por los blobs WebP (con TTL de 3s)."""
    now = time.monotonic()
    with _DISK_USAGE_LOCK:
        if not force and (now - float(_DISK_USAGE_CACHE["ts"])) < 3.0:
            return int(_DISK_USAGE_CACHE["bytes"])

    total = 0
    if ARTWORK_BLOBS_DIR.exists():
        try:
            for root, _dirs, files in os.walk(ARTWORK_BLOBS_DIR):
                for fname in files:
                    if not fname.endswith(".webp"):
                        continue
                    try:
                        total += os.path.getsize(os.path.join(root, fname))
                    except OSError:
                        pass
        except OSError:
            pass

    with _DISK_USAGE_LOCK:
        _DISK_USAGE_CACHE["bytes"] = total
        _DISK_USAGE_CACHE["ts"] = time.monotonic()
    return total


def _extract_embedded_artwork_bytes_from_audio(audio: Any) -> Optional[bytes]:
    """Extrae la imagen incrustada desde un objeto mutagen ya abierto (`easy=False`)."""
    if audio is None:
        return None

    # 1. FLAC (pictures nativas)
    pictures = getattr(audio, "pictures", None)
    if isinstance(audio, FLAC) or pictures:
        if pictures:
            front = next((p for p in pictures if getattr(p, "type", None) == 3 and getattr(p, "data", None)), None)
            chosen = front or next((p for p in pictures if getattr(p, "data", None)), None)
            if chosen and chosen.data:
                return bytes(chosen.data)

    tags = getattr(audio, "tags", None)
    if tags is None:
        return None

    # 2. ID3 (MP3, WAV con tags ID3, AIFF)
    if hasattr(tags, "getall"):
        try:
            apics = tags.getall("APIC")
            if apics:
                front = next((a for a in apics if getattr(a, "type", None) == 3 and getattr(a, "data", None)), None)
                chosen = front or next((a for a in apics if getattr(a, "data", None)), None)
                if chosen and chosen.data:
                    return bytes(chosen.data)
        except Exception:
            pass

    if hasattr(tags, "keys"):
        try:
            apic_frames = [tags[k] for k in tags.keys() if str(k).startswith("APIC")]
            if apic_frames:
                front = next((a for a in apic_frames if getattr(a, "type", None) == 3 and getattr(a, "data", None)), None)
                chosen = front or next((a for a in apic_frames if getattr(a, "data", None)), None)
                if chosen and getattr(chosen, "data", None):
                    return bytes(chosen.data)
        except Exception:
            pass

    # 3. MP4 / M4A (átomo covr)
    try:
        if "covr" in tags and tags["covr"]:
            raw_covr = bytes(tags["covr"][0])
            if raw_covr:
                return raw_covr
    except Exception:
        pass

    # 4. Ogg Vorbis / Opus (METADATA_BLOCK_PICTURE en base64)
    try:
        if "metadata_block_picture" in tags and tags["metadata_block_picture"]:
            parsed_pics: List[Picture] = []
            for b64_val in tags["metadata_block_picture"]:
                try:
                    raw_pic = base64.b64decode(b64_val)
                    pic = Picture(raw_pic)
                    if pic.data:
                        parsed_pics.append(pic)
                except Exception:
                    continue
            if parsed_pics:
                front = next((p for p in parsed_pics if p.type == 3), parsed_pics[0])
                return bytes(front.data)
    except Exception:
        pass

    return None


def _extract_embedded_artwork_bytes(file_path: str) -> Optional[bytes]:
    """Extrae únicamente la imagen incrustada en la metadata del archivo individual."""
    try:
        audio = MutagenFile(file_path, easy=False)
    except Exception:
        return None
    return _extract_embedded_artwork_bytes_from_audio(audio)


def _to_rgb_image(img: Image.Image) -> Image.Image:
    """Normaliza orientación EXIF y convierte a RGB componiendo transparencias sobre fondo oscuro."""
    img = ImageOps.exif_transpose(img)
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (15, 23, 42, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg.convert("RGB")
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def _atomic_save_webp(img: Image.Image, target_path: Path, quality: int) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = target_path.parent / tmp_name
    try:
        img.save(tmp_path, format="WEBP", quality=quality, method=4)
        try:
            os.replace(tmp_path, target_path)
        except (PermissionError, FileExistsError):
            # Si otro worker DSP en paralelo escribió exactamente el mismo blob SHA-1 inmutable, es válido
            if target_path.is_file() and target_path.stat().st_size > 0:
                return
            raise
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _read_existing_webp_dimensions(sm_path: Path, md_path: Path) -> Optional[Tuple[int, int, int, int]]:
    try:
        with Image.open(sm_path) as im_sm:
            w_sm, h_sm = im_sm.size
        with Image.open(md_path) as im_md:
            w_md, h_md = im_md.size
        if w_sm > 0 and h_sm > 0 and w_md > 0 and h_md > 0:
            return int(w_sm), int(h_sm), int(w_md), int(h_md)
    except Exception:
        return None
    return None


def _encode_and_store_previews(raw_bytes: bytes) -> Optional[Tuple[str, int, int, int, int]]:
    """Genera y almacena únicamente las previews WebP `sm` y `md` (nunca la imagen original)."""
    if not raw_bytes:
        return None
    art_hash = hashlib.sha1(raw_bytes).hexdigest()[:20]
    sm_path = get_artwork_blob_path(art_hash, "sm")
    md_path = get_artwork_blob_path(art_hash, "md")

    with _get_hash_lock(art_hash):
        if sm_path.is_file() and md_path.is_file():
            existing_dims = _read_existing_webp_dimensions(sm_path, md_path)
            if existing_dims is not None:
                w_sm, h_sm, w_md, h_md = existing_dims
                return art_hash, w_sm, h_sm, w_md, h_md

        try:
            with Image.open(io.BytesIO(raw_bytes)) as src_img:
                rgb_img = _to_rgb_image(src_img)
        except Exception:
            return None

        md_img = rgb_img.copy()
        md_img.thumbnail((ARTWORK_MD_MAX_PX, ARTWORK_MD_MAX_PX), Image.Resampling.LANCZOS)
        w_md, h_md = md_img.size

        sm_img = md_img.copy()
        sm_img.thumbnail((ARTWORK_SM_MAX_PX, ARTWORK_SM_MAX_PX), Image.Resampling.LANCZOS)
        w_sm, h_sm = sm_img.size

        _atomic_save_webp(md_img, md_path, quality=ARTWORK_MD_WEBP_QUALITY)
        _atomic_save_webp(sm_img, sm_path, quality=ARTWORK_SM_WEBP_QUALITY)
        invalidate_disk_usage_cache()
        return art_hash, int(w_sm), int(h_sm), int(w_md), int(h_md)


def extract_and_cache_track_artwork(
    track_id: int,
    file_path: Optional[str] = None,
) -> Tuple[str, str, Optional[Tuple[int, float, int, int, int, int]]]:
    """Extrae la carátula incrustada de una pista individual y genera sus previews WebP.

    Devuelve `(status, art_hash, meta)`:
    - `status == "FOUND"`: `meta = (file_size_bytes, file_mtime, w_sm, h_sm, w_md, h_md)`
    - `status == "NONE"`: el archivo existe pero no contiene carátula incrustada (o imagen inválida)
    - `status == "UNAVAILABLE"`: archivo inaccesible / NAS desconectado (`meta = None`, no cachear negativo)
    """
    resolved_path = (file_path or "").strip() if file_path is not None else (fetch_track_file_path_by_id(track_id) or "")
    if not resolved_path:
        return "UNAVAILABLE", "", None

    ext = Path(resolved_path).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        try:
            st = os.stat(resolved_path)
            if not stat.S_ISREG(st.st_mode):
                return "UNAVAILABLE", "", None
            return "NONE", "", (int(st.st_size), float(st.st_mtime), 0, 0, 0, 0)
        except OSError:
            return "UNAVAILABLE", "", None

    try:
        st = os.stat(resolved_path)
        if not stat.S_ISREG(st.st_mode):
            return "UNAVAILABLE", "", None
        file_size = int(st.st_size)
        file_mtime = float(st.st_mtime)
    except OSError:
        return "UNAVAILABLE", "", None

    raw_bytes = _extract_embedded_artwork_bytes(resolved_path)
    if not raw_bytes:
        return "NONE", "", (file_size, file_mtime, 0, 0, 0, 0)

    encoded = _encode_and_store_previews(raw_bytes)
    if encoded is None:
        return "NONE", "", (file_size, file_mtime, 0, 0, 0, 0)

    art_hash, w_sm, h_sm, w_md, h_md = encoded
    return "FOUND", art_hash, (file_size, file_mtime, w_sm, h_sm, w_md, h_md)


def cache_embedded_artwork_from_mutagen(
    audio: Any,
    file_path: str,
    file_size: Optional[int] = None,
    file_mtime: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Genera previews WebP en una sola pasada reutilizando un objeto mutagen (`easy=False`) ya abierto.

    Devuelve únicamente metadatos ligeros aptos para IPC multiproceso (nunca bytes de imagen).
    """
    if audio is None:
        return None

    if file_size is None or file_mtime is None:
        try:
            st = os.stat(file_path)
            if not stat.S_ISREG(st.st_mode):
                return None
            file_size = int(st.st_size)
            file_mtime = float(st.st_mtime)
        except OSError:
            return None

    raw_bytes = _extract_embedded_artwork_bytes_from_audio(audio)
    if not raw_bytes:
        return {
            "status": "NONE",
            "art_hash": "",
            "file_size_bytes": int(file_size),
            "file_mtime": float(file_mtime),
            "width_sm": 0,
            "height_sm": 0,
            "width_md": 0,
            "height_md": 0,
        }

    encoded = _encode_and_store_previews(raw_bytes)
    if encoded is None:
        return {
            "status": "NONE",
            "art_hash": "",
            "file_size_bytes": int(file_size),
            "file_mtime": float(file_mtime),
            "width_sm": 0,
            "height_sm": 0,
            "width_md": 0,
            "height_md": 0,
        }

    art_hash, w_sm, h_sm, w_md, h_md = encoded
    return {
        "status": "FOUND",
        "art_hash": art_hash,
        "file_size_bytes": int(file_size),
        "file_mtime": float(file_mtime),
        "width_sm": int(w_sm),
        "height_sm": int(h_sm),
        "width_md": int(w_md),
        "height_md": int(h_md),
    }


def _etag_matches(if_none_match: Optional[str], etag: str) -> bool:
    if not if_none_match:
        return False
    raw = if_none_match.strip()
    if raw == "*":
        return True
    candidates = [part.strip() for part in raw.split(",")]
    for cand in candidates:
        if cand.startswith("W/"):
            cand = cand[2:].strip()
        if cand == etag:
            return True
    return False


def _build_webp_response(art_hash: str, size: str, if_none_match: Optional[str]) -> Optional[Response]:
    blob_path = get_artwork_blob_path(art_hash, size)
    if not blob_path.is_file():
        return None
    etag = f'"{art_hash}-{size}"'
    if _etag_matches(if_none_match, etag):
        return Response(
            status_code=304,
            headers={
                "ETag": etag,
                "Cache-Control": "public, max-age=86400",
                "Access-Control-Allow-Origin": "*",
            },
        )
    return FileResponse(
        str(blob_path),
        media_type="image/webp",
        headers={
            "ETag": etag,
            "Cache-Control": "public, max-age=86400",
            "Access-Control-Allow-Origin": "*",
        },
    )


def get_track_artwork_response(
    track_id: int,
    size: str = "sm",
    is_demo: bool = False,
    if_none_match: Optional[str] = None,
) -> Response:
    """Sirve la preview WebP (`sm` o `md`) de una pista, usando caché SSD local antes de tocar el NAS."""
    if size not in ("sm", "md"):
        raise HTTPException(status_code=400, detail="Tamaño de carátula inválido (usa 'sm' o 'md').")

    if is_demo:
        return Response(status_code=204, headers={"Cache-Control": "public, max-age=3600"})

    # 1. Fast path en memoria (cero I/O en NAS)
    with _MEM_INDEX_LOCK:
        mem_entry = _ARTWORK_MEM_INDEX.get(track_id)

    if mem_entry is not None:
        status, art_hash = mem_entry
        if status == "NONE":
            return Response(status_code=204, headers={"Cache-Control": "public, max-age=3600"})
        if status == "FOUND" and art_hash:
            resp = _build_webp_response(art_hash, size, if_none_match)
            if resp is not None:
                return resp

    # 2. Fast path en SQLite + disco local (cero I/O en NAS)
    # Nota: no cacheamos 'NONE' en RAM para reflejar de inmediato actualizaciones del compute_worker
    db_entry = get_track_artwork_cache_entry(track_id)
    if db_entry is not None:
        db_status = str(db_entry.get("status") or "")
        db_hash = str(db_entry.get("art_hash") or "")
        if db_status == "NONE":
            return Response(status_code=204, headers={"Cache-Control": "public, max-age=3600"})
        if db_status == "FOUND" and db_hash:
            resp = _build_webp_response(db_hash, size, if_none_match)
            if resp is not None:
                with _MEM_INDEX_LOCK:
                    _ARTWORK_MEM_INDEX[track_id] = ("FOUND", db_hash)
                return resp

    # 3. Cache miss (o blob borrado del disco): extracción single-flight controlada
    track_lock = _get_track_lock(track_id)
    with track_lock:
        # Re-comprobar memoria/SQLite tras adquirir lock
        with _MEM_INDEX_LOCK:
            mem_entry = _ARTWORK_MEM_INDEX.get(track_id)
        if mem_entry is not None:
            status, art_hash = mem_entry
            if status == "NONE":
                return Response(status_code=204, headers={"Cache-Control": "public, max-age=3600"})
            if status == "FOUND" and art_hash:
                resp = _build_webp_response(art_hash, size, if_none_match)
                if resp is not None:
                    return resp

        db_entry = get_track_artwork_cache_entry(track_id)
        if db_entry is not None and str(db_entry.get("status") or "") == "FOUND":
            db_hash = str(db_entry.get("art_hash") or "")
            if db_hash:
                resp = _build_webp_response(db_hash, size, if_none_match)
                if resp is not None:
                    with _MEM_INDEX_LOCK:
                        _ARTWORK_MEM_INDEX[track_id] = ("FOUND", db_hash)
                    return resp

        with _SMB_EXTRACT_SEMAPHORE:
            status, art_hash, meta = extract_and_cache_track_artwork(track_id)

        if status == "UNAVAILABLE" or meta is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})

        file_size, file_mtime, w_sm, h_sm, w_md, h_md = meta
        upsert_track_artwork_cache(
            track_id=track_id,
            status=status,
            art_hash=art_hash,
            file_size_bytes=file_size,
            file_mtime=file_mtime,
            width_sm=w_sm,
            height_sm=h_sm,
            width_md=w_md,
            height_md=h_md,
        )

        if status == "FOUND" and art_hash:
            with _MEM_INDEX_LOCK:
                _ARTWORK_MEM_INDEX[track_id] = ("FOUND", art_hash)
            resp = _build_webp_response(art_hash, size, if_none_match)
            if resp is not None:
                return resp
            return Response(status_code=204, headers={"Cache-Control": "no-store"})

        return Response(status_code=204, headers={"Cache-Control": "public, max-age=3600"})


def reset_artwork_cache_on_db_clear() -> None:
    """Limpia índice en memoria y blobs en disco cuando se vacía la base de datos o la caché."""
    with _MEM_INDEX_LOCK:
        _ARTWORK_MEM_INDEX.clear()
    if ARTWORK_BLOBS_DIR.exists():
        try:
            shutil.rmtree(ARTWORK_BLOBS_DIR)
        except OSError as exc:
            logger.warning(f"No se pudo eliminar completamente {ARTWORK_BLOBS_DIR}: {exc}")
    invalidate_disk_usage_cache()


class ArtworkPrecacheOrchestrator:
    """Orquestador en segundo plano para pre-generar previews WebP de carátulas por lotes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._state: str = "IDLE"
        self._paused: bool = False
        self._stop_requested: bool = False
        self._force_refresh: bool = False

        self._total_targets: int = 0
        self._processed: int = 0
        self._found: int = 0
        self._missing_art: int = 0
        self._unavailable: int = 0
        self._errors: int = 0
        self._current_track: str = ""
        self._started_at: Optional[str] = None
        self._finished_at: Optional[str] = None
        self._last_error: Optional[str] = None
        self._active_elapsed_sec: float = 0.0
        self._run_segment_start: Optional[float] = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._state in ("RUNNING", "PAUSED", "STOPPING")

    def _build_summary(self) -> Dict[str, Any]:
        db_sum = get_artwork_cache_db_summary()
        return {
            **db_sum,
            "disk_bytes": get_artwork_disk_bytes(),
            "sm_max_px": ARTWORK_SM_MAX_PX,
            "md_max_px": ARTWORK_MD_MAX_PX,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            elapsed = self._active_elapsed_sec
            if self._state == "RUNNING" and self._run_segment_start is not None:
                elapsed += max(0.0, time.monotonic() - self._run_segment_start)

            processed = self._processed
            total = self._total_targets
            speed = (processed / elapsed) if (elapsed > 0.2 and processed > 0) else 0.0
            remaining = max(0, total - processed)
            eta = (remaining / speed) if (speed > 0.05 and self._state in ("RUNNING", "PAUSED")) else None

            if total > 0:
                progress = round(min(100.0, (processed / total) * 100.0), 1)
            elif self._state == "COMPLETED":
                progress = 100.0
            else:
                progress = 0.0

            snapshot = {
                "state": self._state,
                "is_running": self._state in ("RUNNING", "STOPPING"),
                "is_paused": self._state == "PAUSED",
                "force_refresh": self._force_refresh,
                "total_targets": total,
                "processed": processed,
                "found": self._found,
                "missing_art": self._missing_art,
                "unavailable": self._unavailable,
                "errors": self._errors,
                "progress_pct": progress,
                "items_per_sec": round(speed, 2),
                "eta_seconds": round(eta, 1) if eta is not None else None,
                "current_track": self._current_track,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "last_error": self._last_error,
            }
        snapshot["summary"] = self._build_summary()
        return snapshot

    def start(self, force_refresh: bool = False, workers: int = 6) -> Dict[str, Any]:
        workers = max(1, min(12, int(workers)))
        with self._lock:
            if self._state in ("RUNNING", "PAUSED", "STOPPING"):
                raise RuntimeError("Ya hay un pre-procesado de carátulas en curso.")
            self._state = "RUNNING"
            self._paused = False
            self._stop_requested = False
            self._force_refresh = bool(force_refresh)
            self._total_targets = 0
            self._processed = 0
            self._found = 0
            self._missing_art = 0
            self._unavailable = 0
            self._errors = 0
            self._current_track = "Consultando biblioteca en SQLite..."
            self._started_at = datetime.now(timezone.utc).isoformat()
            self._finished_at = None
            self._last_error = None
            self._active_elapsed_sec = 0.0
            self._run_segment_start = time.monotonic()

            t = threading.Thread(
                target=self._run_loop,
                args=(bool(force_refresh), workers),
                daemon=True,
                name="ArtworkPrecacheWorker",
            )
            self._thread = t
            t.start()
        return self.get_status()

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            if self._state == "RUNNING":
                self._paused = True
                if self._run_segment_start is not None:
                    self._active_elapsed_sec += max(0.0, time.monotonic() - self._run_segment_start)
                    self._run_segment_start = None
                self._state = "PAUSED"
        return self.get_status()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            if self._state == "PAUSED":
                self._paused = False
                self._run_segment_start = time.monotonic()
                self._state = "RUNNING"
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if self._state in ("RUNNING", "PAUSED"):
                self._stop_requested = True
                self._paused = False
                if self._run_segment_start is not None:
                    self._active_elapsed_sec += max(0.0, time.monotonic() - self._run_segment_start)
                    self._run_segment_start = None
                self._state = "STOPPING"
        return self.get_status()

    def clear_cache(self) -> Dict[str, Any]:
        with self._lock:
            if self._state in ("RUNNING", "PAUSED", "STOPPING"):
                raise RuntimeError("Detén el pre-procesado en curso antes de limpiar la caché.")
            self._state = "IDLE"
            self._total_targets = 0
            self._processed = 0
            self._found = 0
            self._missing_art = 0
            self._unavailable = 0
            self._errors = 0
            self._current_track = ""
            self._started_at = None
            self._finished_at = None
            self._last_error = None
            self._active_elapsed_sec = 0.0
            self._run_segment_start = None

        clear_artwork_cache_table()
        reset_artwork_cache_on_db_clear()
        return self.get_status()

    def _run_loop(self, force_refresh: bool, workers: int) -> None:
        try:
            targets = fetch_tracks_for_artwork_precache(force_refresh=force_refresh)
            with self._lock:
                self._total_targets = len(targets)
                if len(targets) == 0:
                    self._current_track = ""
                    if self._run_segment_start is not None:
                        self._active_elapsed_sec += max(0.0, time.monotonic() - self._run_segment_start)
                        self._run_segment_start = None
                    self._finished_at = datetime.now(timezone.utc).isoformat()
                    self._state = "COMPLETED"
                    return

            chunk_size = max(16, workers * 4)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for start_idx in range(0, len(targets), chunk_size):
                    while True:
                        with self._lock:
                            if self._stop_requested:
                                break
                            is_paused = self._paused
                        if not is_paused:
                            break
                        time.sleep(0.25)

                    with self._lock:
                        if self._stop_requested:
                            break

                    chunk = targets[start_idx : start_idx + chunk_size]

                    def _extract_with_smb_limit(tid_arg: int, fpath_arg: str):
                        with _SMB_EXTRACT_SEMAPHORE:
                            return extract_and_cache_track_artwork(tid_arg, fpath_arg)

                    futures = {
                        executor.submit(
                            _extract_with_smb_limit,
                            int(row["id"]),
                            str(row.get("file_path") or ""),
                        ): row
                        for row in chunk
                    }

                    db_batch: List[Tuple[int, str, str, int, float, int, int, int, int, str]] = []
                    mem_updates: List[Tuple[int, str, str]] = []
                    now_iso = datetime.now(timezone.utc).isoformat()

                    for fut in as_completed(futures):
                        row = futures[fut]
                        tid = int(row["id"])
                        label = f"{row.get('artist') or 'Desconocido'} — {row.get('title') or tid}"
                        try:
                            status, art_hash, meta = fut.result()
                        except Exception as exc:
                            logger.warning(f"Error extrayendo carátula track_id={tid}: {exc}")
                            with self._lock:
                                self._processed += 1
                                self._errors += 1
                                self._current_track = label
                            continue

                        if status == "UNAVAILABLE" or meta is None:
                            with self._lock:
                                self._processed += 1
                                self._unavailable += 1
                                self._current_track = label
                            continue

                        file_size, file_mtime, w_sm, h_sm, w_md, h_md = meta
                        db_batch.append(
                            (
                                tid,
                                status,
                                art_hash,
                                file_size,
                                file_mtime,
                                w_sm,
                                h_sm,
                                w_md,
                                h_md,
                                now_iso,
                            )
                        )
                        mem_updates.append((tid, status, art_hash))

                        with self._lock:
                            self._processed += 1
                            if status == "FOUND":
                                self._found += 1
                            else:
                                self._missing_art += 1
                            self._current_track = label

                    if db_batch:
                        upsert_track_artwork_cache_batch(db_batch)
                        with _MEM_INDEX_LOCK:
                            for tid, st_val, h_val in mem_updates:
                                _ARTWORK_MEM_INDEX[tid] = (st_val, h_val)
                        invalidate_disk_usage_cache()

            with self._lock:
                if self._run_segment_start is not None:
                    self._active_elapsed_sec += max(0.0, time.monotonic() - self._run_segment_start)
                    self._run_segment_start = None
                self._finished_at = datetime.now(timezone.utc).isoformat()
                self._current_track = ""
                self._state = "IDLE" if self._stop_requested else "COMPLETED"
        except Exception as exc:
            logger.exception("Error inesperado en ArtworkPrecacheOrchestrator")
            with self._lock:
                if self._run_segment_start is not None:
                    self._active_elapsed_sec += max(0.0, time.monotonic() - self._run_segment_start)
                    self._run_segment_start = None
                self._last_error = str(exc)
                self._finished_at = datetime.now(timezone.utc).isoformat()
                self._state = "ERROR"


artwork_precache_orchestrator = ArtworkPrecacheOrchestrator()
